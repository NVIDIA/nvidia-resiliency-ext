# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Format node evidence and group complete lines into cycle-scoped datagrams."""

import socket
import time
from typing import NamedTuple

PACKET_BYTES = 8192
LINE_BYTES = 2048
BATCH_TARGET = PACKET_BYTES - LINE_BYTES


class Packet(NamedTuple):
    payload: bytes
    lines: int  # Zero for a stats datagram; positive for collector data.


def utc_offset_us():
    """Estimate the UTC epoch of monotonic zero, bracketing the wall-clock read."""
    before = time.monotonic_ns()
    wall = time.time_ns()
    after = time.monotonic_ns()
    return (wall - (before + after) // 2) // 1000


class CycleFormatter:
    def __init__(self, cycle):
        self.cycle = cycle
        self.header = f"cycleid={cycle}\n".encode("ascii")
        self.prefix = f"[{socket.gethostname()}] ".encode("utf-8", errors="replace")
        self.offset_us = utc_offset_us()

    def encode_line(self, elapsed_us, text):
        epoch, micros = divmod(self.offset_us + elapsed_us, 1_000_000)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(epoch))
        text = f"[{stamp}.{micros:06d}Z] {text}"
        raw = self.prefix + text.encode("utf-8")
        if len(raw) + 1 <= LINE_BYTES:
            return raw + b"\n"
        suffix = b" [truncated]\n"
        return raw[: LINE_BYTES - len(suffix)].decode(errors="ignore").encode() + suffix

    def packet(self, records):
        """Stop before consuming another record that might overflow this packet."""
        buffer = bytearray(self.header)
        lines = 0
        for elapsed_us, text in records:
            buffer.extend(self.encode_line(elapsed_us, text))
            lines += 1
            if len(buffer) >= BATCH_TARGET:
                break
        return Packet(bytes(buffer), lines) if lines else None
