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

#: A record further than this from every cycle of the job belongs to none of
#: them, and guessing is worse than missing it. Only used when the launcher
#: did not record the cycle's own bounds, where the ending has to be inferred
#: from when the log stopped being written and the margin has to cover the
#: distance between the two.
MAX_CYCLE_SPAN_SECONDS = 3600.0

#: How far outside a recorded cycle a record can still belong to it. The
#: scheduler writes its kill as the step dies, which is seconds either side of
#: the moment the launcher closes the cycle, not an hour.
RECORDED_CYCLE_SLACK_SECONDS = 120.0

#: ``cycle_info.<job>.<attempt>.<cycle>``, written by the launcher beside its
#: logs. It carries what this module otherwise has to infer: when the cycle
#: began and ended, as UTC instants rather than a local-time file stamp.
_CYCLE_INFO_RE = re.compile(r"^cycle_info\.(?P<job>\d+)\.(?P<attempt>\d+)\.(?P<cycle>\d+)$")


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

    What places it is the moment each cycle's log stopped being written. A
    record goes to the cycle whose log stopped nearest to it, because the two
    are written by the same ending: the scheduler records the kill as the step
    dies, sometimes a minute or two ahead of the log's last teardown line,
    sometimes seconds behind it. Nearest rather than a window on either side,
    because cycles can end seconds apart - two ended 43s apart on the run this
    was corrected against - and fixed windows around each of them overlap.
    """

    #: When this cycle's log stopped being written, or the end the launcher
    #: recorded for it when there is one.
    end: float
    #: When every cycle of this job stopped, including this one.
    cycle_ends: tuple[float, ...]
    #: When the launcher recorded this cycle starting, when it recorded one.
    #: Present only for ``recorded`` claims.
    start: float | None = None

    @property
    def recorded(self) -> bool:
        """Whether the launcher's own bounds are being used."""

        return self.start is not None

    def claims(self, when: float) -> bool:
        if when is None:
            return False
        if self.start is not None:
            # The bounds are the launcher's own, so membership is a question
            # rather than a guess: inside them, or close enough outside that
            # the scheduler wrote it as the same ending.
            return (
                self.start - RECORDED_CYCLE_SLACK_SECONDS
                <= when
                <= self.end + RECORDED_CYCLE_SLACK_SECONDS
            )
        if abs(when - self.end) > MAX_CYCLE_SPAN_SECONDS:
            return False
        # Ties go to the earlier cycle, so exactly one cycle claims a record.
        nearest = min(self.cycle_ends, key=lambda end: (abs(when - end), end))
        return nearest == self.end


def _cycle_info_dir(log_path: str, job_id: str) -> str:
    """Where the launcher records what it did, beside the logs it wrote."""

    logs_dir = os.path.dirname(os.path.abspath(log_path))
    return os.path.join(os.path.dirname(logs_dir), "nvrx", job_id, "cycle_infos")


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


def recorded_cycle_claim(log_path: str) -> CycleClaim | None:
    """The bounds the launcher recorded for this cycle, when it recorded them.

    Reviewed into existence: the launcher already writes the cycle's start and
    end, so inferring them from when a file was last written was guessing at
    something already known.
    """

    job_id = cycle_job_id(log_path)
    cycle_id = cycle_number(log_path)
    if job_id is None or cycle_id is None:
        return None
    directory = _cycle_info_dir(log_path, job_id)
    try:
        names = os.listdir(directory)
    except OSError:
        return None

    ends: list[float] = []
    mine: tuple[float, float] | None = None
    for name in names:
        match = _CYCLE_INFO_RE.match(name)
        if match is None or match.group("job") != job_id:
            continue
        try:
            with open(os.path.join(directory, name), encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            continue
        start = _instant(payload.get("cycle_start_time"))
        end = _instant(payload.get("cycle_end_time"))
        if end is None:
            continue
        ends.append(end)
        if int(match.group("cycle")) == cycle_id and start is not None:
            # A cycle can be retried, so take the attempt that ran longest
            # rather than whichever file the directory listed first.
            if mine is None or (end - start) > (mine[1] - mine[0]):
                mine = (start, end)
    if mine is None:
        return None
    return CycleClaim(end=mine[1], cycle_ends=tuple(sorted(ends)), start=mine[0])


def cycle_claim(log_path: str) -> CycleClaim | None:
    """What this cycle's log can claim from the files beside it."""

    recorded = recorded_cycle_claim(log_path)
    if recorded is not None:
        return recorded

    try:
        end = os.path.getmtime(log_path)
    except OSError:
        return None

    ends = {end}
    match = _CYCLE_LOG_RE.match(os.path.basename(log_path))
    if match is not None:
        sibling_re = re.compile(rf"^{re.escape(match.group('stem'))}_cycle\d+\.log$")
        directory = os.path.dirname(os.path.abspath(log_path))
        try:
            names = os.listdir(directory)
        except OSError:
            names = []
        for name in names:
            if not sibling_re.match(name):
                continue
            try:
                ends.add(os.path.getmtime(os.path.join(directory, name)))
            except OSError:
                continue
    return CycleClaim(end=end, cycle_ends=tuple(sorted(ends)))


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
