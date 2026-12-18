# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launcher-side cycle and shutdown management for the optional NICO collector."""

import json
import logging
import os
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone

from torch.distributed.elastic.multiprocessing.api import SignalException

from nvidia_resiliency_ext.attribution import nico
from nvidia_resiliency_ext.attribution.nico import COLLECTION_GRACE_SECONDS, PACKET_BYTES

COLLECTOR_SCRIPT = os.path.abspath(nico.__file__)
POLL_INTERVAL_SECONDS = 2.0
GRACEFUL_STOP_TIMEOUT = 0.2
_DATA_HEADER = re.compile(rb"cycleid=(0|[1-9][0-9]{0,19})\n")


@dataclass(frozen=True)
class _Cycle:
    cycle: int
    job_id: str
    attempt: int


@dataclass
class _CycleSummary:
    route: _Cycle
    received: int = 0
    enqueued: int = 0
    payload_bytes: int = 0

    def log(self, logger, node, boot_id, counters, invalid_packets):
        uds = {"messages_received": self.received}
        if invalid_packets:
            uds["invalid_packets"] = invalid_packets
        if counters is None:
            uds["stats_missing"] = True
        queue = {"messages_enqueued": self.enqueued, "bytes_enqueued": self.payload_bytes}
        if self.received != self.enqueued:
            queue["messages_dropped"] = self.received - self.enqueued
        report = {
            "node": node,
            "collected_at": (
                datetime.now(timezone.utc).isoformat() if counters is not None else None
            ),
            "job_id": self.route.job_id,
            "attempt": self.route.attempt,
            "cycle": self.route.cycle,
            "boot_id": boot_id,
            "nico": counters,
            "uds": uds,
            "nico_to_writer_queue": queue,
        }
        collector_issue = isinstance(counters, dict) and (
            counters.get("messages_sent", self.received) != self.received
            or any(value for key, value in counters.items() if key != "messages_sent")
        )
        incomplete = (
            counters is None
            or "invalid_packets" in uds
            or self.received != self.enqueued
            or collector_issue
        )
        log = logger.warning if incomplete else logger.info
        log("NICO cycle_stats %s", json.dumps(report, separators=(",", ":")))


class NicoManager:
    """Launcher hooks post notifications; the receiver owns the process and writer."""

    def __init__(self, log_prefix, writer_factory, poll_interval=POLL_INTERVAL_SECONDS):
        self.logger = logging.getLogger("nvrx")
        self.log_prefix = log_prefix
        self.writer_factory = writer_factory
        self.poll_interval = poll_interval
        self.error = None
        self.reader = None
        self.process = None
        self.writer = None
        self.closed = False
        self._shutdown_deadline = None
        self._routes = ()
        self._signal_once = threading.Semaphore(1)
        self._summary = None
        self.packet_drops = 0
        self._warned_drop_cycle = -1

    def start_cycle(self, cycle, job_id, attempt):
        if self.error is not None or self._closing:
            return
        with self._guard():
            if self.reader is None:
                self._start_receiver()
            self._notify_cycle(_Cycle(cycle, job_id, attempt))

    def request_shutdown(self):
        if self._closing:
            return
        with self._guard(shutdown=True):
            self._shutdown_deadline = time.monotonic() + COLLECTION_GRACE_SECONDS
            if self.process is not None:
                self._signal_collector()

    @contextmanager
    def _guard(self, *, shutdown=False):
        try:
            yield
        except SignalException:
            raise
        except Exception as exc:
            if self.error is None:
                self.error = type(exc).__name__
                self.logger.warning(
                    "NICO disabled during %s; workload continues: %s: %s",
                    "shutdown" if shutdown else "cycle start",
                    self.error,
                    str(exc)[:512],
                )
            if not shutdown:
                self.request_shutdown()

    def _publish(self, path, data, **options):
        """Only the receiver touches the writer, including setup and cleanup."""
        if self.writer is None:
            self.writer = self.writer_factory()
        return self.writer.publish(path, data, **options)

    def _start_receiver(self):
        self.channel, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            # Queue the first start directly in the socket, even before Popen completes.
            self.channel.setblocking(False)
            self.reader = threading.Thread(
                target=self._run,
                args=(child,),
                name="NicoRecords",
                daemon=True,
            )
            self.reader.start()
        except BaseException:
            self.reader = None
            child.close()
            self.channel.close()
            raise

    def _run(self, child):
        try:
            with child:
                self._node = socket.gethostname()
                if self._shutdown_deadline is not None:
                    return
                try:
                    self.process = self._spawn(child, self.poll_interval)
                except Exception as exc:
                    self.logger.warning("NICO startup failed; workload continues: %s", exc)
                    return
            try:
                # Shutdown can race with Popen.
                if self._shutdown_deadline is not None:
                    self._signal_collector()
                self._receive()
            finally:
                self._cleanup_process()
        except Exception as exc:
            self.logger.warning("NICO receiver stopped; workload continues: %s", exc)
        finally:
            self.closed = True
            self.channel.close()
            if self.writer is not None:
                try:
                    self.writer.close()
                except Exception as exc:
                    self.logger.warning("NICO writer cleanup failed: %s", exc)

    @staticmethod
    def _spawn(child, poll_interval):
        return subprocess.Popen(
            [
                sys.executable,
                "-u",
                COLLECTOR_SCRIPT,
                str(child.fileno()),
                str(poll_interval),
                str(os.getpid()),
            ],
            pass_fds=(child.fileno(),),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=None,  # Inherit launcher stderr for uncaught child tracebacks.
            start_new_session=True,
        )

    def _drop_packet(self, reason):
        self.packet_drops += 1
        # Rate-limit by the launcher's cycle, never by an untrusted packet ID.
        context = self.context
        cycle = context.cycle if context is not None else None
        if self._warned_drop_cycle != cycle:
            self._warned_drop_cycle = cycle
            self.logger.warning(
                "NICO dropping packet during cycle %s: %s (invalid packets: %s)",
                cycle,
                reason,
                self.packet_drops,
            )

    def _summary_for(self, route):
        # Only child datagrams are ordered. Launcher notifications can arrive early.
        if self._summary is None or self._summary.route != route:
            self._log_summary()
            self._summary = _CycleSummary(route)
        return self._summary

    def _log_summary(self, counters=None):
        summary, self._summary = self._summary, None
        if summary is not None:
            summary.log(self.logger, self._node, self._boot_id, counters, self.packet_drops)
            self.packet_drops = 0

    def _receive_lines(self, packet):
        header = _DATA_HEADER.match(packet)
        if not header or len(packet) <= header.end() + 1 or not packet.endswith(b"\n"):
            self._drop_packet("invalid cycle header or incomplete batch")
            return
        route = self._route(int(header[1]))
        if route is None:
            self._drop_packet("unknown or stale cycle")
            return
        try:
            payload = packet[header.end() :].decode("utf-8")
        except UnicodeDecodeError:
            self._drop_packet("invalid UTF-8")
            return
        summary = self._summary_for(route)
        lines = payload.count("\n")
        summary.received += lines
        # During the receiver's exit allowance, try the final batch without waiting.
        accepted = self._publish(
            os.path.splitext(self.log_prefix)[0] + f"_collector_cycle{route.cycle}.log",
            payload,
            can_wait=lambda: self.context is route and not self._shutdown_expired(allowance=0),
        )
        if accepted:
            summary.enqueued += lines
            summary.payload_bytes += len(packet) - header.end()

    def _signal_collector(self):
        # Startup and shutdown race for a single permit. Never wait or signal twice.
        if self._signal_once.acquire(blocking=False):
            try:
                self.process.send_signal(signal.SIGTERM)
            except OSError as exc:
                self.logger.warning("NICO SIGTERM forwarding failed; continuing: %s", exc)

    def _shutdown_expired(self, *, allowance=GRACEFUL_STOP_TIMEOUT):
        deadline = self._shutdown_deadline
        return deadline is not None and time.monotonic() >= deadline + allowance

    def _receive_stats(self, packet):
        try:
            counters = json.loads(packet)
        except (ValueError, RecursionError):
            self._drop_packet("invalid control datagram")
            return
        if (
            not isinstance(counters, dict)
            or not {"cycle", "messages_sent", "messages_dropped"} <= counters.keys()
            or any(type(value) is not int or value < 0 for value in counters.values())
        ):
            self._drop_packet("invalid stats packet")
            return
        route = self._route(counters.pop("cycle"))
        if route is None:
            self._drop_packet("unknown or stale cycle")
            return
        self._summary_for(route)
        self._log_summary(counters)
        return counters.get("collection_unavailable", False)

    def _receive(self):
        try:
            with open("/proc/sys/kernel/random/boot_id") as stream:
                self._boot_id = stream.read().strip()
        except OSError:
            self._boot_id = None
        exit_code = None
        unavailable = False
        try:
            while not self._shutdown_expired():
                try:
                    packet = self.channel.recv(PACKET_BYTES + 1)
                except BlockingIOError:
                    if exit_code is not None:
                        # Even a clean exit can mean the final unavailable packet was lost.
                        if self._shutdown_deadline is None and not unavailable:
                            raise OSError(f"collector exited unexpectedly with status {exit_code}")
                        return
                    # A final datagram can arrive between recv and poll. Only
                    # an empty socket observed after process exit ends the drain.
                    exit_code = self.process.poll()
                    if exit_code is None:
                        select.select([self.channel], [], [], 0.1)
                    continue
                if len(packet) > PACKET_BYTES:
                    self._drop_packet("oversized datagram")
                elif packet.startswith(b"{"):
                    if self._receive_stats(packet):
                        unavailable = True
                else:
                    self._receive_lines(packet)
        except (OSError, ValueError) as exc:
            if self._shutdown_deadline is None and not unavailable:
                self.logger.warning("NICO collection interrupted: %s", exc)
            elif isinstance(exc, ConnectionResetError):
                # A peer can close its socket just before exiting. Only the receiver waits.
                with suppress(subprocess.TimeoutExpired):
                    self.process.wait(timeout=GRACEFUL_STOP_TIMEOUT)
        finally:
            self._log_summary()

    @property
    def _closing(self):
        return self.closed or self._shutdown_deadline is not None

    @property
    def context(self):
        routes = self._routes
        return routes[0] if routes else None

    def _route(self, cycle):
        return next((route for route in self._routes if route.cycle == cycle), None)

    def _notify_cycle(self, context):
        if self._closing:
            return False
        # Publish both destinations atomically before the child can flush the old tail.
        self._routes = (context, *self._routes[:1])
        cycle = context.cycle
        try:
            self.channel.send(json.dumps(dict(operation="start", cycle=cycle)).encode())
            return True
        except (OSError, TypeError, ValueError) as exc:
            self._routes = ()
            self.logger.warning(
                "NICO start notification failed for cycle %s; continuing: %s", cycle, exc
            )
            return False

    def _cleanup_process(self):
        if self._shutdown_deadline is not None and self.process.poll() is None:
            self.logger.warning(
                "NICO shutdown completion unconfirmed; boundary records may be missing"
            )
        self._terminate()

    def _terminate(self):
        process = self.process
        if process.poll() is not None:
            return
        for stop in (process.terminate, process.kill):
            with suppress(ProcessLookupError):
                stop()
            try:
                process.wait(timeout=1.0)
                return
            except subprocess.TimeoutExpired:
                continue
        self.logger.warning("NICO did not exit after SIGKILL; recovery continues")
