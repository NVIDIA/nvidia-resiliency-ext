# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Node Information Collector (NICO) for NVRx Attribution. No health or decision policy.

The child is also executable as a file, avoiding package/torch imports at startup.
Private datagram IPC bounds buffering and preserves record and cycle boundaries.
"""

import errno
import json
import os
import select
import signal
import socket
import sys
import time
from collections import Counter

if __package__:
    from . import kernel_reader
    from .nico_format import PACKET_BYTES, CycleFormatter, Packet
else:
    # The launcher executes this file directly to avoid importing torch in the child.
    import kernel_reader
    from nico_format import PACKET_BYTES, CycleFormatter, Packet

COLLECTION_GRACE_SECONDS = 3.0


class _Collector:
    def __init__(self, channel, poll_interval, reader=None, parent_pid=None):
        self.channel = channel
        self.poll_interval = poll_interval
        self.reader = reader if reader is not None else kernel_reader.KmsgReader()
        self.formatter = None
        self.stats = Counter()
        self.reader.stats = self.stats
        self._pending = None
        self.parent_pid = parent_pid
        self.shutdown_deadline = None

    def _flush_pending(self):
        """Retry exactly the serialized datagram. Stats carry no lines."""
        if self._pending is None:
            return True
        payload, lines = self._pending
        try:
            self.channel.send(payload)
        except ConnectionRefusedError:
            # The launcher closed its socket after our parent check. No receiver remains.
            raise SystemExit(0) from None
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.ENOBUFS):
                raise
            return False
        if lines:
            self.stats["messages_sent"] += lines
        self._pending = None
        return True

    def _emit_stats(self):
        # Account for unsent data before reusing the slot. Older stats have no lines.
        if self._pending is not None and self._pending.lines:
            self.stats["messages_dropped"] += self._pending.lines
        stats = {
            "cycle": self.formatter.cycle,
            "messages_sent": 0,
            "messages_dropped": 0,
            **self.stats,
        }
        payload = json.dumps(stats, separators=(",", ":")).encode()
        self._pending = Packet(payload, 0)
        return self._flush_pending()

    def poll(self):
        """Send at most one data packet, including retries."""
        if self._pending is not None:
            retrying_data = bool(self._pending.lines)
            if not self._flush_pending() or retrying_data:
                return

        # Let the formatter finish the batch before propagating a terminal read error.
        failure = None

        def records():
            nonlocal failure
            try:
                yield from self.reader.records()
            except kernel_reader.CollectionUnavailable as exc:
                failure = exc

        self._pending = self.formatter.packet(records())
        self._flush_pending()
        if failure is not None:
            raise failure

    def start_cycle(self, cycle):
        first = self.formatter is None
        self.finish_cycle()
        self.formatter = CycleFormatter(cycle)
        self.stats.clear()
        if first:
            self.reader.open()

    def begin_shutdown(self, *_):
        if self.shutdown_deadline is None:
            self.shutdown_deadline = time.monotonic() + COLLECTION_GRACE_SECONDS

    def finish_cycle(self, *, read_final=True):
        if self.formatter is None:
            return
        if read_final:
            self.poll()
            skipped = self.reader.discard_unread()
            if skipped:
                self.stats["boundary_drain_limited"] += 1
                self.stats["messages_dropped"] += skipped
        self._emit_stats()
        self.formatter = None

    def run(self, wakeup_fd=None):
        try:
            self._run(wakeup_fd)
        except kernel_reader.CollectionUnavailable:
            if self.formatter is not None:
                self.stats["collection_unavailable"] += 1
                self.finish_cycle(read_final=False)

    def _run(self, wakeup_fd=None):
        readers = [self.channel] if wakeup_fd is None else [self.channel, wakeup_fd]
        next_poll = time.monotonic() + self.poll_interval
        while True:
            if self.parent_pid is not None and os.getppid() != self.parent_pid:
                return
            now = time.monotonic()
            timeout = max(0, next_poll - now)
            if self.shutdown_deadline is not None:
                remaining = self.shutdown_deadline - now
                if remaining <= 0:
                    self.finish_cycle()
                    return
                timeout = min(timeout, remaining)
            readable, _, _ = select.select(readers, [], [], timeout)
            if wakeup_fd is not None and wakeup_fd in readable:
                os.read(wakeup_fd, 4096)
            if self.channel in readable:
                command = json.loads(self.channel.recv(PACKET_BYTES))
                if command["operation"] == "start":
                    self.start_cycle(command["cycle"])
            elif not readable and time.monotonic() >= next_poll:
                next_poll = time.monotonic() + self.poll_interval
                if self.formatter is not None:
                    self.poll()


def main(source):
    channel = socket.socket(fileno=int(sys.argv[1]))
    channel.setblocking(False)
    try:
        collector = _Collector(
            channel,
            float(sys.argv[2]),
            reader=source,
            parent_pid=int(sys.argv[3]),
        )
        wake_reader, wake_writer = socket.socketpair()
        with wake_reader, wake_writer:
            wake_reader.setblocking(False)
            wake_writer.setblocking(False)
            signal.signal(signal.SIGTERM, collector.begin_shutdown)
            previous_wakeup = signal.set_wakeup_fd(wake_writer.fileno())
            try:
                collector.run(wakeup_fd=wake_reader.fileno())
            finally:
                signal.set_wakeup_fd(previous_wakeup)
                source.close()
    finally:
        channel.close()


if __name__ == "__main__":
    main(kernel_reader.KmsgReader())
