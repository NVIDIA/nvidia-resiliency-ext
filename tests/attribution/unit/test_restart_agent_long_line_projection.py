# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matching a line that holds a whole serialized config.

A log line is short, and every pattern in L0 is written for a short line. One
production framework breaks that: it emits its resolved config as a single
9.7MB line, 65% of the file, once per job. Matching that line whole is not
merely large but quadratic in practice - the cheap trigger-term guards that
reject most patterns on a normal line all pass on a line that long, because it
contains nearly every trigger term by coincidence, so the whole battery runs
against megabytes. Measured end to end it took evidence assembly from under a
second to 331s, overran the analysis deadline, and left the model stage no
budget, which the service then reported as an ordinary deterministic verdict.

These tests pin the projection, the threshold that leaves ordinary logs alone,
and the property the whole thing rests on: a failure after the long line is
still found, and found at its own line number.
"""

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.l0.assembly import L0ObservationAccumulator
from nvidia_resiliency_ext.attribution.restart_agent.line_projection import (
    _MATCH_PROJECTION_HEAD,
    _MATCH_PROJECTION_TAIL,
    _MATCH_PROJECTION_THRESHOLD,
)
from nvidia_resiliency_ext.attribution.restart_agent.models import LogLine

# Shaped like the real thing: a key, then thousands of quoted hex ids. The ids
# matter - "ecc" and "dbe" are ordinary hex, and an unbounded pattern reading
# one as hardware is how this was first noticed.
_IDS = ",".join(f"'{i:08x}-05b6-4cc0-bd7c-{i:012x}'" for i in range(60000))
# Named so the assertions below can name a position rather than re-derive it
# from the constant they are meant to be checking.
HEAD_SENTINEL = "dataloader_train"
TAIL_SENTINEL = "last_field_of_the_record"
CONFIG_DUMP = (
    f"* {HEAD_SENTINEL}: " + "{'context_parallel_size': 64, 'ids': [" + _IDS + "], "
    f"'{TAIL_SENTINEL}': true" + "}"
)

NCCL_TIMEOUT = (
    "[rank0]:[E1210 15:11:52.435441105 ProcessGroupNCCL.cpp:818] [Rank 0] "
    "Watchdog caught collective operation timeout: WorkNCCL(SeqNum=16414, "
    "OpType=ALLREDUCE) ran for 600074 milliseconds before timing out."
)


def _observe(lines):
    accumulator = L0ObservationAccumulator()
    for text in lines:
        accumulator.append_text(text)
    return accumulator


def test_the_fixture_is_actually_oversized():
    """A shrunk fixture would pass every test below while guarding nothing."""

    assert len(CONFIG_DUMP) > _MATCH_PROJECTION_THRESHOLD * 100


def test_an_ordinary_line_is_matched_whole():
    """The projection must be invisible to logs that write one event per line.

    A 148,670-line Megatron log has a longest line of 1,950 bytes, so the
    threshold has to sit well clear of anything real.
    """

    accumulator = _observe([NCCL_TIMEOUT])

    assert accumulator.projected_line_count == 0


@pytest.mark.parametrize("length", [1, 1950, _MATCH_PROJECTION_THRESHOLD])
def test_nothing_up_to_the_threshold_is_projected(length):
    accumulator = _observe(["x" * length])

    assert accumulator.projected_line_count == 0


def test_a_config_dump_is_projected():
    accumulator = _observe([CONFIG_DUMP])

    assert accumulator.projected_line_count == 1


def test_both_ends_survive_the_projection():
    """Head and tail carry different things, so neither is sufficient alone.

    The head holds the prefix that says what the line is; the tail holds
    anything appended at the end of a long record. Dropping the tail is what
    moves the high-signal count on the production log.
    """

    accumulator = L0ObservationAccumulator()
    projected = accumulator._match_projection(LogLine(1, CONFIG_DUMP))

    # Named positions, not the constants under test: asserting against
    # ``text[-_MATCH_PROJECTION_TAIL:]`` passes for any tail size, including
    # one byte, so it guards nothing.
    assert HEAD_SENTINEL in projected
    assert TAIL_SENTINEL in projected
    assert len(projected) < len(CONFIG_DUMP)


def test_the_two_ends_cannot_match_as_one_run_of_text():
    """Joining head to tail directly would let a pattern match across the
    join and report a signature that was never in the log."""

    accumulator = L0ObservationAccumulator()
    projected = accumulator._match_projection(LogLine(1, CONFIG_DUMP))

    head_end = CONFIG_DUMP[_MATCH_PROJECTION_HEAD - 20 : _MATCH_PROJECTION_HEAD]
    tail_start = CONFIG_DUMP[-_MATCH_PROJECTION_TAIL:][:20]
    assert head_end + tail_start not in projected


def test_a_failure_after_the_config_dump_is_still_found_at_its_own_line():
    """The point of the whole change: the line that matters is still reached,
    and still numbered as it is in the file."""

    accumulator = _observe(["starting run", CONFIG_DUMP, NCCL_TIMEOUT])

    assert accumulator.projected_line_count == 1
    assert len(accumulator) == 3
    assert accumulator[2].text == NCCL_TIMEOUT
    assert accumulator[2].line == 3


def test_the_stored_line_keeps_its_full_text():
    """Only matching is bounded. Anything that reads the line later - a
    context window, a citation - must still see what the log actually held."""

    accumulator = _observe([CONFIG_DUMP])

    assert accumulator[0].text == CONFIG_DUMP
