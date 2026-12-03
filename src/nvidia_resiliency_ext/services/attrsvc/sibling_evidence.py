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

import datetime
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from nvidia_resiliency_ext.attribution.path_utils import path_is_under_allowed_root
from nvidia_resiliency_ext.attribution.restart_agent.infrastructure.log_source import (
    AppendedLineStore,
    LogSnapshot,
    LogSource,
)

logger = logging.getLogger(__name__)


#: ``<name>_<job>_date_<date>_time_<time>_cycle<n>.log``, the launcher's
#: naming for one cycle of one run. Everything a probe needs to know about
#: which run and which attempt it is looking at comes from this name.
_CYCLE_LOG_RE = re.compile(r"^(?P<stem>.+_(?P<job>\d{4,})_date_.+)_cycle(?P<cycle>\d+)\.log$")

#: How far outside a recorded cycle a record can still belong to it. The
#: scheduler writes its kill as the step dies, which is seconds either side of
#: the moment the launcher closes the cycle.
RECORDED_CYCLE_SLACK_SECONDS = 120.0

#: ``cycle_info.<job>.<attempt>.<cycle>``, written by the launcher beside its
#: logs. It carries what this module otherwise has to infer: when the cycle
#: began and ended, as UTC instants rather than a local-time file stamp.
_CYCLE_INFO_RE = re.compile(r"^cycle_info\.(?P<job>\d+)\.(?P<attempt>\d+)\.(?P<cycle>\d+)$")

#: One of these records a handful of fields. Reading a bounded amount means
#: a file that is not what its name says cannot exhaust memory.
MAX_CYCLE_INFO_BYTES = 1024 * 1024


def cycle_job_id(log_path: str) -> str | None:
    """The job this cycle log belongs to, from its name."""

    match = _CYCLE_LOG_RE.match(os.path.basename(log_path))
    return match.group("job") if match is not None else None


def cycle_number(log_path: str) -> int | None:
    """Which attempt of that job this log covers."""

    match = _CYCLE_LOG_RE.match(os.path.basename(log_path))
    return int(match.group("cycle")) if match is not None else None


@dataclass(frozen=True)
class CycleClaim:
    """Which records from a job-wide sibling file belong to this cycle.

    A sibling file covers the whole job, so anything read from one has to be
    placed in a cycle before it can be used: a job that is OOM-killed on cycle
    2 and dies of something else on cycle 3 must not have both cycles called
    host OOM.

    What places it is the span the launcher recorded for the cycle, widened a
    little at each end: the scheduler writes its kill as the step dies, which
    is seconds either side of the moment the launcher opens or closes a cycle.
    The widening stops halfway to the neighbouring cycle, so that two cycles
    ending close together - two ended 43s apart on the run this was corrected
    against - never both claim the same record.
    """

    #: When the launcher recorded this cycle starting and ending, as instants.
    start: float
    end: float
    #: The widened span actually claimed, which is the above plus the margin
    #: that fits between this cycle and its neighbours.
    earliest: float
    latest: float

    def claims(self, when: float) -> bool:
        """Whether a record from a job-wide file belongs to this cycle."""

        if when is None:
            return False
        return self.earliest <= when <= self.latest


#: How far above the log's own directory the experiment can be. A run may
#: file its application logs a level or two inside it.
MAX_EXPERIMENT_DEPTH = 3


def experiment_sibling_dir(log_path: str, *parts: str) -> str:
    """A directory beside the experiment's logs, searched upwards.

    ``logs/`` is not always directly inside the experiment: a run may file
    its logs under ``<experiment>/benchmark/logs`` while the launcher and
    slurm both keep writing to ``<experiment>``. So the search walks up until
    it finds the directory, and falls back to the conventional place - one
    level above ``logs/`` - when it finds none, so that a miss stays a miss
    rather than becoming a walk into an unrelated tree.
    """

    logs_dir = os.path.dirname(os.path.abspath(log_path))
    conventional = os.path.join(os.path.dirname(logs_dir), *parts)
    candidate = logs_dir
    for _ in range(MAX_EXPERIMENT_DEPTH):
        parent = os.path.dirname(candidate)
        if parent == candidate:
            break
        found = os.path.join(parent, *parts)
        if os.path.isdir(found):
            return found
        candidate = parent
    return conventional


def _cycle_info_dir(log_path: str, job_id: str) -> str:
    """Where the launcher records what it did, beside the logs it wrote.

    Searched the same way as the batch output directory, and for the same
    reason: now that nothing is inferred when this is missing, looking in
    only one place would lose every record of a run whose logs sit deeper
    than the experiment.
    """

    return experiment_sibling_dir(log_path, "nvrx", job_id, "cycle_infos")


def _instant(stamp: object) -> float | None:
    """An ISO-8601 instant as an epoch, or ``None``.

    These carry an explicit offset, which is the point of preferring them: a
    stamp read from a file name or a log line does not, and reading one in the
    reader's own timezone is how a container two hours from the cluster
    decided a cycle's evidence belonged to no cycle at all.
    """

    if not isinstance(stamp, str) or not stamp.strip():
        return None
    try:
        parsed = datetime.datetime.fromisoformat(stamp.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def _recorded_spans(
    log_path: str,
    job_id: str,
    *,
    allowed_root: str | None = None,
) -> dict[int, tuple[float, float]]:
    """Every cycle of this job the launcher recorded bounds for.

    A cycle can be recorded more than once, because an attempt that fails
    early is retried under the same cycle number. The longest-running one is
    the attempt that got far enough to produce the evidence being placed.
    """

    directory = _cycle_info_dir(log_path, job_id)
    # A symlinked cycle_infos, or a symlinked record inside it, would
    # otherwise let a permitted log decide the analysis from dates read
    # outside the root the request was confined to.
    if allowed_root and not path_is_under_allowed_root(directory, allowed_root):
        logger.debug("cycle info directory outside the allowed root: %s", directory)
        return {}
    try:
        names = os.listdir(directory)
    except OSError:
        return {}

    spans: dict[int, tuple[float, float]] = {}
    for name in names:
        match = _CYCLE_INFO_RE.match(name)
        if match is None or match.group("job") != job_id:
            continue
        path = os.path.join(directory, name)
        if allowed_root and not path_is_under_allowed_root(path, allowed_root):
            continue
        # A named pipe here reports size zero and then blocks in the read
        # until something writes to it. These run during preparation, so a
        # block holds the analysis for as long as the pipe stays empty.
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.loads(handle.read(MAX_CYCLE_INFO_BYTES))
        except (OSError, ValueError):
            continue
        start = _instant(payload.get("cycle_start_time"))
        end = _instant(payload.get("cycle_end_time"))
        if start is None or end is None or end < start:
            continue
        number = int(match.group("cycle"))
        known = spans.get(number)
        if known is None or (end - start) > (known[1] - known[0]):
            spans[number] = (start, end)
    return spans


def cycle_claim(log_path: str, *, allowed_root: str | None = None) -> CycleClaim | None:
    """The bounds the launcher recorded for this cycle.

    The launcher writes the cycle's start and end beside its logs, so nothing
    here has to be inferred from when a file was last written. Every cycle log
    that has scheduler evidence to find has them: of 1444 cycle logs on one
    cluster, 59 had none, and not one of those 59 had a batch output.
    """

    job_id = cycle_job_id(log_path)
    cycle_id = cycle_number(log_path)
    if job_id is None or cycle_id is None:
        return None
    spans = _recorded_spans(log_path, job_id, allowed_root=allowed_root)
    mine = spans.get(cycle_id)
    if mine is None:
        return None

    start, end = mine
    earliest = start - RECORDED_CYCLE_SLACK_SECONDS
    latest = end + RECORDED_CYCLE_SLACK_SECONDS
    for number, (other_start, other_end) in spans.items():
        if number == cycle_id:
            continue
        # Halfway into the gap, so neither side of a pair of cycles that
        # ended seconds apart reaches a record that belongs to the other.
        if other_end <= start:
            earliest = max(earliest, (other_end + start) / 2)
        if other_start >= end:
            latest = min(latest, (end + other_start) / 2)
    return CycleClaim(start=start, end=end, earliest=earliest, latest=latest)


@dataclass(frozen=True)
class SiblingLine:
    """One line read from a file other than the log under analysis."""

    #: Where the line came from, short enough to read in an alert. Relative to
    #: the experiment directory rather than absolute, so it survives a mount
    #: that is spelled differently on the host that reads the alert.
    origin: str
    #: ``None`` for a statement about the directory rather than a line in one
    #: of its files, such as how many outputs agree with each other.
    origin_line: int | None
    text: str

    def rendered(self) -> str:
        # The origin travels in the text because the line number this gets in
        # the source view is a position in that view and exists in no file.
        if self.origin_line is None:
            return f"[{self.origin}/] {self.text}"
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
