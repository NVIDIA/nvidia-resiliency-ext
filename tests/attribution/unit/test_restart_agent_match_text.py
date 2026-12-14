# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``LogLine.match_text``: what a pattern may read, as opposed to what a
reader must be shown.

Every pattern in L0 is written for a line that holds one event, and a log that
serializes a config dict onto one line breaks that: a single 9.7MB line took
evidence assembly from under a second to 331s and one model-view stage to
628s, because the cheap trigger-term guards that reject most patterns on a
normal line all pass on a line that long.

``text`` stays whole, because bounding what is *shown* would change the answer
- a citation, an excerpt, a line resolved back to its content. ``match_text``
is bounded, because bounding what is *matched* did not move a single field of
the L0A selection summary on the log that forced this.

The last test here is the one that matters over time. The others pin today's
behaviour; that one fails when a *new* pattern is added against raw ``.text``,
which is the only way this stays true once nobody remembers the rule.
"""

import pathlib
import re

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.line_projection import (
    _MATCH_PROJECTION_HEAD,
    _MATCH_PROJECTION_MARKER,
    _MATCH_PROJECTION_TAIL,
    _MATCH_PROJECTION_THRESHOLD,
)
from nvidia_resiliency_ext.attribution.restart_agent.models import LogLine

HEAD_SENTINEL = "dataloader_train"
TAIL_SENTINEL = "last_field_of_the_record"
CONFIG_DUMP = (
    f"* {HEAD_SENTINEL}: "
    + "{'ids': ["
    + ",".join(f"'{i:08x}'" for i in range(40000))
    + f"], '{TAIL_SENTINEL}': true"
    + "}"
)


def test_the_fixture_is_actually_oversized():
    assert len(CONFIG_DUMP) > _MATCH_PROJECTION_THRESHOLD * 10


@pytest.mark.parametrize("length", [0, 1, 1950, _MATCH_PROJECTION_THRESHOLD])
def test_a_line_a_log_actually_writes_is_returned_whole(length):
    """Identity, not equality: an ordinary line must cost nothing to bound.

    A 148,670-line Megatron log has a longest line of 1,950 bytes, so no line
    in it is projected.
    """

    item = LogLine(line=1, text="x" * length)

    assert item.match_text is item.text


def test_an_oversized_line_is_bounded_at_both_ends():
    item = LogLine(line=1, text=CONFIG_DUMP)

    assert HEAD_SENTINEL in item.match_text
    assert TAIL_SENTINEL in item.match_text
    assert len(item.match_text) < len(CONFIG_DUMP)


def test_the_two_ends_cannot_match_as_one_run_of_text():
    """Joining head to tail directly would let a pattern match across text
    that is megabytes apart in the log, and report a signature never in it."""

    item = LogLine(line=1, text=CONFIG_DUMP)
    head_end = CONFIG_DUMP[_MATCH_PROJECTION_HEAD - 20 : _MATCH_PROJECTION_HEAD]
    tail_start = CONFIG_DUMP[-_MATCH_PROJECTION_TAIL:][:20]

    assert head_end + tail_start not in item.match_text
    assert _MATCH_PROJECTION_MARKER in item.match_text


def test_the_line_keeps_its_full_text():
    """Only matching is bounded. Everything that reads a line later - a
    context excerpt, a citation, a line number resolved to its content - must
    still see what the log actually held."""

    item = LogLine(line=1, text=CONFIG_DUMP)

    assert item.text == CONFIG_DUMP
    assert len(item.text) > len(item.match_text)


# ---------------------------------------------------------------------------
# The invariant, checked against the source rather than against a fixture
# ---------------------------------------------------------------------------

#: Where patterns are run. A module added here is opted into the rule.
_MATCHING_MODULES = ("l0/assembly.py", "l0/projection.py")

#: ``SOMETHING_RE.search(item.text)`` and friends - a pattern reading a line
#: whole. ``.sub`` is left out: it rewrites text rather than classifying it,
#: and its result is content.
_RAW_PATTERN_READ = re.compile(r"_RE\.(?:search|match|finditer|findall)\(\s*[A-Za-z_]\w*\.text\b")


def _restart_agent_root() -> pathlib.Path:
    from nvidia_resiliency_ext.attribution import restart_agent

    return pathlib.Path(restart_agent.__file__).parent


@pytest.mark.parametrize("relative", _MATCHING_MODULES)
def test_no_pattern_in_a_matching_module_reads_a_line_whole(relative):
    """Fails when a new pattern is added against raw ``.text``.

    This is the only check here that survives the rule being forgotten. A
    fixture-based test can only cover the patterns someone thought to list;
    the next unbounded one will be a pattern nobody added to the list.
    """

    source = (_restart_agent_root() / relative).read_text()
    offenders = [line.strip() for line in source.splitlines() if _RAW_PATTERN_READ.search(line)]

    assert not offenders, (
        f"{relative} runs a pattern against a line's full text; "
        f"use .match_text so one serialized-config line cannot cost minutes: {offenders}"
    )


def test_the_invariant_check_can_actually_fail():
    """A guard that never fires is worse than no guard, and this one reads
    source rather than behaviour, so nothing else would reveal a typo in it."""

    assert _RAW_PATTERN_READ.search("if _TERMINAL_RE.search(item.text):")
    assert _RAW_PATTERN_READ.search("for m in _INLINE_PATH_RE.finditer(line.text)")
    assert not _RAW_PATTERN_READ.search("if _TERMINAL_RE.search(item.match_text):")
    assert not _RAW_PATTERN_READ.search('"quote": item.text,')
