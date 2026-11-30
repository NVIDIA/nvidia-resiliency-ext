# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add evidence from files beside the log to the log's own source view.

Some runs end for a reason that is never written to the log being analyzed.
The scheduler records an OOM kill in its own output; the launcher records a
section timeout in its own. The pipeline is handed one file, so it reads the
only thing the log does contain - a teardown traceback, a peer that went away
- and attributes the run to a mechanism that did not fail.

The temptation is to read the sibling file, recognise the case and answer from
there, skipping the pipeline. That builds a second decision path beside the
one that already exists, and the second one has no taxonomy, no grounding, no
attempt history and no retry budget.

So this does the opposite. A probe returns *lines*, not a verdict. They are
appended to the source view and read by L0 exactly like the log's own, and the
answer comes out of L0-L4 the way every other answer does. A category that
already describes the case fires, and the retry policy applies as written.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from nvidia_resiliency_ext.attribution.restart_agent.infrastructure.log_source import (
    AppendedLineStore,
    LogSnapshot,
    LogSource,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SiblingLine:
    """One line read from a file other than the log under analysis."""

    #: Where the line came from, short enough to read in an alert. Relative to
    #: the experiment directory rather than absolute, so it survives a mount
    #: that is spelled differently on the host that reads the alert.
    origin: str
    origin_line: int
    text: str

    def rendered(self) -> str:
        # The origin travels in the text because the line number this gets in
        # the source view is a position in that view and exists in no file.
        return f"[{self.origin}:{self.origin_line}] {self.text}"


@dataclass(frozen=True)
class SiblingEvidence:
    """Lines one probe found, with the heading that introduces them."""

    heading: str
    lines: tuple[SiblingLine, ...]
    #: Lines the probe found but did not return. Reported rather than dropped
    #: silently: a run where 30 nodes were OOM-killed should not read as a run
    #: where 20 were.
    omitted: int = 0

    def rendered(self) -> tuple[str, ...]:
        if not self.lines:
            return ()
        out = [self.heading, *(line.rendered() for line in self.lines)]
        if self.omitted:
            out.append(f"... and {self.omitted} further matching lines not shown")
        return tuple(out)


#: A probe is handed the log being analyzed and returns what it found beside
#: it, or ``None``. Not finding anything must cost nothing, so a probe that
#: raises is treated the same as a probe that found nothing.
Probe = Callable[[str], "SiblingEvidence | None"]


def collect(log_path: str, probes: Sequence[Probe]) -> tuple[str, ...]:
    """Run every probe and return the lines to append, in probe order."""

    collected: list[str] = []
    for probe in probes:
        try:
            found = probe(log_path)
        except Exception:
            # A corroborating source is an improvement on reading nothing, so
            # a broken one must leave the ordinary path exactly as it was.
            logger.warning("sibling evidence probe failed for %s", log_path, exc_info=True)
            continue
        if found is not None:
            collected.extend(found.rendered())
    return tuple(collected)


class SiblingEvidenceSource:
    """A log source whose snapshot carries what the probes found beside it."""

    def __init__(self, base: LogSource, *, probes: Sequence[Probe]) -> None:
        self._base = base
        self._probes = tuple(probes)

    @property
    def path(self) -> str:
        return self._base.path

    def unavailable_reason(self) -> str | None:
        return self._base.unavailable_reason()

    def snapshot(self) -> LogSnapshot:
        base = self._base.snapshot()
        appended = collect(self.path, self._probes)
        if not appended:
            return base
        logger.info("appended %d corroborating lines to %s", len(appended), self.path)
        return LogSnapshot.from_line_store(
            path=base.path,
            line_store=AppendedLineStore(base.line_store, appended),
            # The byte size stays the source's own. It describes the file, and
            # the appended lines are not in it.
            byte_size=base.byte_size,
            source_boundary=base.source_boundary,
            encoding=base.encoding,
            read_mode=base.read_mode,
        )


def sibling_evidence_log_source_factory(
    base_factory: Callable[[str], LogSource],
    probes: Iterable[Probe],
) -> Callable[[str], LogSource]:
    """Wrap a log-source factory so every snapshot carries sibling evidence."""

    resolved = tuple(probes)
    if not resolved:
        return base_factory

    def factory(log_path: str) -> LogSource:
        return SiblingEvidenceSource(base_factory(log_path), probes=resolved)

    return factory
