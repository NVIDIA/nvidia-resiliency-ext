# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit dmesg polling for NICO experiments only. Never a stream fallback."""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

if __name__ == "__main__":
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "src/nvidia_resiliency_ext/attribution")
    )

# Subprocess fixtures run the collector as a script, without importing torch.
if __name__ == "__main__" or "kernel_reader" in sys.modules:
    import kernel_reader
else:
    from nvidia_resiliency_ext.attribution import kernel_reader

SNAPSHOT_BYTES = 1024 * 1024
_TIMESTAMP = re.compile(r"^\[\s*(\d+(?:\.\d+)?)\]")


class KernelSnapshot(NamedTuple):
    lines: list[str]
    output_limited: bool = False


def elapsed_us(line):
    match = _TIMESTAMP.match(line)
    if not match:
        return None
    seconds, _, fraction = match[1].partition(".")
    if len(seconds) > 10:
        return None
    return int(seconds) * 1_000_000 + int(fraction[:6].ljust(6, "0"))


def read_snapshot():
    """Read without clearing the ring or requiring /dev/kmsg; bound RAM and runtime."""
    with tempfile.TemporaryFile() as output:
        result = subprocess.run(
            [
                "dmesg",
                "--syslog",
                "--color=never",
                f"--buffer-size={SNAPSHOT_BYTES}",
            ],
            stdout=output,
            # Permission errors are classified from dmesg's diagnostic text.
            env=dict(os.environ, LC_ALL="C"),
            stderr=subprocess.PIPE,
            timeout=1.0,
            check=False,
        )
        if result.returncode:
            detail = result.stderr.decode(errors="replace")[:512]
            error = f"dmesg exited with status {result.returncode}: {detail}"
            if any(term in detail.lower() for term in ("denied", "operation not permitted")):
                raise PermissionError(error)
            raise OSError(error)
        size = output.tell()
        offset = max(0, size - SNAPSHOT_BYTES)
        output.seek(offset)
        data = output.read(SNAPSHOT_BYTES)
    if offset:
        # The byte window can start inside a record; retain only complete lines.
        _, _, data = data.partition(b"\n")
    return KernelSnapshot(
        data.decode("utf-8", errors="replace").splitlines(), size >= SNAPSHOT_BYTES
    )


class PollingReader:
    """Dev only. Consume a snapshot in batches before taking another one."""

    def __init__(self, snapshot=read_snapshot):
        self.snapshot = snapshot
        self.cursor = SnapshotCursor()
        self.stats = None  # Bound by the collector before opening the reader.
        self.failed = False
        self.output_limited = False

    def _refresh(self, baseline=False):
        try:
            snapshot = self.snapshot()
        except (PermissionError, FileNotFoundError) as exc:
            raise kernel_reader.CollectionUnavailable(exc) from exc
        except (OSError, subprocess.TimeoutExpired):
            self.stats["snapshot_failed"] += 1
            self.failed = True
            return
        if self.failed:
            self.stats["snapshot_access_resumed"] += 1
            self.failed = False
        if snapshot.output_limited and not self.output_limited:
            self.stats["snapshot_output_limited"] += 1
        self.output_limited = snapshot.output_limited
        if baseline:
            self.cursor.baseline(snapshot.lines)
        else:
            _, gap = self.cursor.advance(snapshot.lines, commit=False)
            if gap:
                self.stats[gap] += 1

    def open(self):
        self._refresh(baseline=True)

    def discard_unread(self):
        # Inspect the existing snapshot without spawning another dmesg for the probe.
        pending = len(self.cursor.previous or []) - self.cursor.position
        if pending or self.failed:
            self.cursor = SnapshotCursor()
            if pending:
                self.open()
        return pending

    def records(self):
        if self.cursor.position == len(self.cursor.previous or []):
            self._refresh()
            if self.failed:
                return
        lines = self.cursor.previous or []
        while self.cursor.position < len(lines):
            line = lines[self.cursor.position]
            self.cursor.commit(1)
            timestamp = elapsed_us(line)
            if timestamp is not None:
                yield timestamp, line

    def close(self):
        pass


def snapshot_overlap(previous, current):
    """Longest previous suffix matching a current prefix, in linear time (KMP)."""
    if not previous or not current:
        return 0
    values = current + [None] + previous
    prefix = [0] * len(values)
    for index in range(1, len(values)):
        matched = prefix[index - 1]
        while matched and values[index] != values[matched]:
            matched = prefix[matched - 1]
        if values[index] == values[matched]:
            matched += 1
        prefix[index] = matched
    return prefix[-1]


class SnapshotCursor:
    def __init__(self):
        self.previous = None
        self.position = 0
        self.last_timestamp = -1.0

    def baseline(self, lines):
        self.previous = lines
        self.position = 0
        self.commit(len(lines))

    def commit(self, count):
        for line in self.previous[self.position : self.position + count]:
            match = _TIMESTAMP.match(line)
            if match:
                self.last_timestamp = max(self.last_timestamp, float(match[1]))
        self.position += count

    def advance(self, lines, *, commit=True):
        if self.previous is None:
            self.baseline(lines)
            return [], "baseline_missing"
        lost = False
        if lines != self.previous:
            overlap = snapshot_overlap(self.previous, lines)
            removed = len(self.previous) - overlap
            lost = bool(self.previous) and (not overlap or removed > self.position)
            position = max(0, self.position - removed)
            if lost and not overlap:
                # No cursor anchor survives: skip already-consumed history.
                position = len(lines)
                for index, line in enumerate(lines):
                    match = _TIMESTAMP.match(line)
                    if match and float(match[1]) > self.last_timestamp:
                        position = index
                        break
            self.previous = lines
            self.position = position
        fresh = lines[self.position :]
        if commit:
            self.commit(len(fresh))
        return fresh, "snapshot_overlap_lost" if lost else None


if __name__ == "__main__":
    import nico

    nico.main(PollingReader())
