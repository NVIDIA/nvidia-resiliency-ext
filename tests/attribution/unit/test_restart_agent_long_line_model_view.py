# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classifying a context line that holds a whole serialized config.

L0B renders the evidence the model reads. It has always truncated the text it
*renders* to ``PROMPT_CONTEXT_LINE_MAX_CHARS``, but it passed the line whole to
the three classifiers that label it, and to the high-signal check that runs
over every line of every window.

On a log whose framework serializes its resolved config onto one 9.7MB line
that cost 628s, against 1.2s for the whole of L0A. Profiled: 3,610 calls to
``diagnostic_context_kind``, 631s cumulative, 0.175s each. End to end the
analysis took 660s, and a sibling log from the same experiment - larger, but
without a window over the config line - took 0.07s in the same stage.

Timing is not assertable, so these tests pin the property underneath it: what
reaches a classifier is bounded, while what is rendered and what is reported
about the line are unchanged.
"""

from typing import Any

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.l0 import projection
from nvidia_resiliency_ext.attribution.restart_agent.l0.projection import (
    PROMPT_CONTEXT_LINE_MAX_CHARS,
    _is_high_signal_line,
    _window_excerpt_lines,
)
from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import (
    _MATCH_PROJECTION_HEAD,
    _MATCH_PROJECTION_MARKER,
    _MATCH_PROJECTION_TAIL,
    _MATCH_PROJECTION_THRESHOLD,
)

#: Shaped like the real thing, and far enough over the threshold that a
#: shrunk fixture cannot pass these by accident.
CONFIG_DUMP = "* dataloader_train: {'ids': [" + ",".join(f"'{i:08x}'" for i in range(40000)) + "]}"

ORDINARY = "[rank0] Watchdog caught collective operation timeout: WorkNCCL(OpType=ALLREDUCE)"

#: What a projected line can be at most: both ends plus whatever marker sits
#: between them. Stated as a bound rather than an equality so the marker can
#: change without rewriting the tests.
MAX_CLASSIFIED = _MATCH_PROJECTION_HEAD + _MATCH_PROJECTION_TAIL + 256


class _Line:
    def __init__(self, line: int, text: str) -> None:
        self.line = line
        self.text = text


@pytest.fixture
def seen(monkeypatch) -> list[int]:
    """Record the length of every string handed to a classifier."""

    lengths: list[int] = []

    def spy(name: str):
        original = getattr(projection, name)

        def wrapper(text: str, *args: Any, **kwargs: Any):
            lengths.append(len(text))
            return original(text, *args, **kwargs)

        return wrapper

    for name in ("diagnostic_context_kind", "diagnostic_uncertainty_kind"):
        monkeypatch.setattr(projection, name, spy(name))
    return lengths


def test_the_fixture_is_actually_oversized():
    assert len(CONFIG_DUMP) > _MATCH_PROJECTION_THRESHOLD * 10


def test_excerpt_classifiers_never_read_the_line_whole(seen):
    """The regression: three classifiers per line, each on the full text."""

    _window_excerpt_lines([_Line(1, CONFIG_DUMP)], required_lines=(1,))

    assert seen, "no classifier ran; the test is not exercising the path"
    assert max(seen) <= MAX_CLASSIFIED
    assert max(seen) < len(CONFIG_DUMP)


def test_the_high_signal_check_never_reads_the_line_whole(seen):
    """This one runs over every line of every window, so it is reached far
    more often than the per-excerpt classifiers."""

    _is_high_signal_line(_Line(1, CONFIG_DUMP))

    assert seen, "no classifier ran; the test is not exercising the path"
    assert max(seen) <= MAX_CLASSIFIED


def test_an_ordinary_line_still_reaches_a_classifier_intact(seen):
    """The bound must be invisible to every line a log actually writes."""

    _is_high_signal_line(_Line(1, ORDINARY))

    assert seen == [len(ORDINARY)]


def test_the_rendered_excerpt_is_unchanged_by_the_bound():
    """Only classification is bounded. What the model is shown, and what the
    excerpt reports about the line, must be exactly what they were."""

    rows, _ = _window_excerpt_lines([_Line(1, CONFIG_DUMP)], required_lines=(1,))

    assert len(rows) == 1
    row = rows[0]
    assert row["text"].startswith(CONFIG_DUMP[:PROMPT_CONTEXT_LINE_MAX_CHARS])
    # Rendered from the original line, never from the projected copy. Feeding
    # the projection into the renderer would be an easy simplification and a
    # silent change to what the model is shown, because the projection joins
    # two ends of the line that are nowhere near each other in the log.
    assert _MATCH_PROJECTION_MARKER not in row["text"]
    # Reported against the real line, not the projected one: the line truly
    # was longer than the excerpt shows.
    assert row["line_truncated"] is True


def test_an_ordinary_line_is_not_reported_as_truncated():
    rows, _ = _window_excerpt_lines([_Line(1, ORDINARY)], required_lines=(1,))

    assert rows[0]["text"] == ORDINARY
    assert rows[0]["line_truncated"] is False
