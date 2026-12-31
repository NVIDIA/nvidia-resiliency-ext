# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nonblocking /dev/kmsg reader for NICO. Standard library only."""

import os

_OVERRUN_RETRIES = 3
_SEVERITIES = ("emergency", "alert", "critical", "error", "warning", "notice", "info", "debug")


class CollectionUnavailable(Exception):
    """Terminate collection, never the workload."""


class KmsgReader:
    """The descriptor itself is the cursor. A read consumes a whole record."""

    def __init__(self):
        self.fd = None
        self.last_sequence = None
        self.stats = None  # Bound by the collector before opening the reader.

    def open(self):
        try:
            self.fd = os.open("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK)
        except OSError as exc:
            raise CollectionUnavailable(exc) from exc
        self.skip_to_end()

    def skip_to_end(self):
        try:
            os.lseek(self.fd, 0, os.SEEK_END)
        except OSError as exc:
            self._unavailable(exc)
        self.last_sequence = None

    def _unavailable(self, error):
        self.stats["stream_interrupted"] += 1
        self.close()
        raise CollectionUnavailable(error) from error

    def _decode(self, raw):
        header, separator, body = raw.partition(b";")
        fields = header.split(b",")
        if not separator or len(fields) < 3 or not all(field.isdigit() for field in fields[:3]):
            raise OSError("Invalid /dev/kmsg header")
        level = int(fields[0]) & 7
        sequence = int(fields[1])
        if self.last_sequence is not None and sequence != self.last_sequence + 1:
            self.stats["kernel_sequence_gap"] += 1
        self.last_sequence = sequence
        elapsed = int(fields[2])
        seconds, micros = divmod(elapsed, 1_000_000)
        # Continuation lines contain device metadata, not the message.
        message = body.partition(b"\n")[0].decode("utf-8", errors="replace")
        return (
            elapsed,
            f"[{seconds}.{micros:06d}] [seq={sequence}] [{_SEVERITIES[level]}] {message}",
        )

    def _read(self, *, probe=False):
        for _ in range(1 + _OVERRUN_RETRIES):
            try:
                raw = os.read(self.fd, 65536)
                if not raw:
                    raise OSError("Kernel stream closed")
                return raw
            except BlockingIOError:
                return None
            except BrokenPipeError:
                # EPIPE points at the oldest survivor. Read it before it too is evicted.
                self.stats["kernel_overrun"] += 1
                self.last_sequence = None
                if probe:
                    self.skip_to_end()
                    return None
            except OSError as exc:
                self._unavailable(exc)
        return None

    def records(self):
        """Yield (boot-relative microseconds, kernel text) without reading ahead."""
        while (raw := self._read()) is not None:
            try:
                record = self._decode(raw)
            except OSError as exc:
                self._unavailable(exc)
            yield record

    def discard_unread(self):
        """Probe once at rollover. Only the consumed record is countable."""
        if self._read(probe=True) is None:
            return 0
        self.skip_to_end()
        return 1

    def close(self):
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)
