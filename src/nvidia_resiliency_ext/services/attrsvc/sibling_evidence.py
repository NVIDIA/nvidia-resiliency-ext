# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the files written beside a log, each as its own stream.

Some runs end for a reason that is never written to the log being analyzed.
The scheduler records an OOM kill in its own output; the launcher records a
section timeout in its own. The pipeline is handed one file, so it reads the
only thing the log does contain - a teardown traceback, a peer that went away
- and attributes the run to a mechanism that did not fail.

The temptation is to read the sibling file, recognise the case and answer from
there, skipping the pipeline. That builds a second decision path beside the
one that already exists, and the second one has no taxonomy, no grounding, no
attempt history and no retry budget.

So this does the opposite. A probe returns *lines*, not a verdict, and the
registry says what they mean exactly as it does for the log's own lines. The
answer comes out of L0-L4 the way every other answer does: a category that
already describes the case fires, and the retry policy applies as written.

What a probe returns stays its own file's. Each line keeps the number it has
in the file it came from, so a citation can be looked up, and nothing is given
a position in a log it is not in. Two things still have to cross between the
streams, and they are the two this module resolves:

- *which cycle* a record belongs to, since a sibling file covers a whole job
  while the log covers one attempt; and
- *when* it happened relative to the log's own lines, because deciding whether
  the scheduler's kill preceded the application's teardown is a question about
  time, and the two files share a clock even though they share no numbering.

The second is an ordering only. It is never shown and never cited.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Sequence

from nvidia_resiliency_ext.attribution.path_utils import path_is_under_allowed_root
from nvidia_resiliency_ext.attribution.restart_agent.infrastructure.log_source import (
    LogSnapshot,
    LogSource,
)
from nvidia_resiliency_ext.attribution.restart_agent.l0.sibling_stream import SourceLine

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


def _recorded_records(
    log_path: str,
    job_id: str,
    *,
    allowed_root: str | None = None,
) -> dict[int, tuple[float, float, dict]]:
    """Every cycle of this job the launcher recorded, with its own payload.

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

    records: dict[int, tuple[float, float, dict]] = {}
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
        known = records.get(number)
        if known is None or (end - start) > (known[1] - known[0]):
            records[number] = (start, end, payload if isinstance(payload, dict) else {})
    return records


def _recorded_spans(
    log_path: str,
    job_id: str,
    *,
    allowed_root: str | None = None,
) -> dict[int, tuple[float, float]]:
    """The bounds of :func:`_recorded_records`, without the payloads."""

    return {
        number: (start, end)
        for number, (start, end, _) in _recorded_records(
            log_path, job_id, allowed_root=allowed_root
        ).items()
    }


def cycle_end_report(log_path: str, *, allowed_root: str | None = None) -> dict | None:
    """What the launchers reported about how this cycle ended, if anything.

    The launcher states this rather than leaving it to be read back out of
    its own log: an ``end_report`` in the cycle's record, carrying why the
    cycle ended, when a launcher first saw it end, and per-launcher exit
    details. Reading it needs no pattern and places nothing by time - the
    report is inside the record of the cycle it describes.

    ``None`` when the record predates end reports, when no launcher sent one,
    or when there is no record at all. The writer emits ``"end_report": {}``
    whether or not reports arrived, so an absent key means a launcher too old
    to send them and an empty one means none were received; neither can be
    told apart from the other here, and neither is evidence, so both are
    ``None`` and the caller falls back to reading the log.
    """

    job_id = cycle_job_id(log_path)
    cycle_id = cycle_number(log_path)
    if job_id is None or cycle_id is None:
        return None
    record = _recorded_records(log_path, job_id, allowed_root=allowed_root).get(cycle_id)
    if record is None:
        return None
    report = record[2].get("end_report")
    if not isinstance(report, dict) or not report:
        return None
    return report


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


#: The shapes a timestamp takes in these logs. All of them are the node's own
#: local clock, which is the point: measured on a real cycle, the application
#: log, the launcher log and the batch output agree to the second, and the
#: launcher's recorded cycle bounds are the same clock expressed as UTC. So
#: lines from different files can be ordered against each other directly,
#: without converting anything.
_STAMP_RES = (
    # "[2026-10-04 00:18:26]" and "[2026-10-04 00:18:26.253492]" - NCCL and
    # the iteration lines, which is most of what a running cycle writes.
    re.compile(
        r"\[(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})[ T]"
        r"(?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})(?:\.(?P<f>\d+))?\]"
    ),
    # "2026-10-04 00:17:26,899" - the launcher log, which stamps every line.
    re.compile(
        r"(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})[ T]"
        r"(?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})[,.](?P<f>\d+)"
    ),
    # "W1004 00:18:14.096000" - torch's glog, month and day without a year.
    re.compile(
        r"\b[WEIF](?P<mo>\d{2})(?P<d>\d{2}) "
        r"(?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})(?:\.(?P<f>\d+))?"
    ),
    # "[Oct 04 03:02:14.253889" - slurmstepd, month name and no year.
    re.compile(
        r"\[(?P<mon>[A-Z][a-z]{2}) +(?P<d>\d{1,2}) "
        r"(?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})(?:\.(?P<f>\d+))?"
    ),
    # "CANCELLED AT 2026-11-22T17:18:27" - slurm's own marker. It carries
    # neither a bracket nor a fractional part, so none of the shapes above
    # reach it, and on a line that slurmstepd did not also prefix with its
    # own stamp the cancellation had no readable time at all. Unplaced, it
    # sorted after every line in the log, so a stop from outside could not
    # be seen to precede the teardown it caused. Anchored to the marker
    # rather than matching a bare date, which would read any date on the
    # line - a path, a run name - as the moment it was written.
    re.compile(
        r"CANCELLED AT (?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})[ T]"
        r"(?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})"
    ),
)

_MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        start=1,
    )
}

#: How far from a probe point to look for a line that carries a stamp. Roughly
#: a quarter of the lines in a running cycle do, so a miss this wide means the
#: log has none to find rather than that the probe was unlucky.
_STAMP_SEARCH_WINDOW = 400


def local_timestamp(text: str) -> float | None:
    """When a line was written, on whatever clock the writer used.

    The year is deliberately not part of the result. Two of these four shapes
    do not carry one, and every comparison this is used for is within a single
    cycle, so month-and-day is enough to order them and demanding a year would
    throw away the two shapes that lack it.
    """

    for pattern in _STAMP_RES:
        match = pattern.search(text)
        if match is None:
            continue
        groups = match.groupdict()
        month = _MONTH_NAMES.get(groups["mon"]) if groups.get("mon") else int(groups["mo"])
        if not month:
            continue
        try:
            moment = datetime.datetime(
                2001,
                month,
                int(groups["d"]),
                int(groups["h"]),
                int(groups["mi"]),
                int(groups["s"]),
                tzinfo=datetime.timezone.utc,
            ).timestamp()
        except ValueError:
            continue
        fraction = groups.get("f") or ""
        return moment + (int(fraction) / (10 ** len(fraction)) if fraction else 0.0)
    return None


#: Half a year. Two stamps further apart than this, once both are read into
#: the same reference year, are on opposite sides of a New Year rather than
#: six months apart - a cycle does not run that long.
_YEAR_SECONDS = 365 * 86400
_HALF_YEAR_SECONDS = _YEAR_SECONDS // 2


def _aligned(moment: float, reference: float) -> float:
    """``moment`` moved into the same year as ``reference``.

    Two of the four stamp shapes carry no year, so all of them are read into
    one. That reverses a cycle which runs through midnight on 31 December: a
    kill on 1 January reads as eleven months before the lines it followed.
    Pulling each stamp to the nearest side of the reference restores the
    order without needing a year the log never wrote.
    """

    while moment - reference > _HALF_YEAR_SECONDS:
        moment -= _YEAR_SECONDS
    while reference - moment > _HALF_YEAR_SECONDS:
        moment += _YEAR_SECONDS
    return moment


def _first_stamp_from(line_store: Any, index: int, total: int) -> tuple[int, float] | None:
    """The first stamped line at or after ``index``, within the search window."""

    for probe in range(index, min(total, index + _STAMP_SEARCH_WINDOW) + 1):
        text = line_store.line(probe)
        if text is None:
            return None
        moment = local_timestamp(text)
        if moment is not None:
            return probe, moment
    return None


def _stamped_anchors(line_store: Any, total: int, samples: int = 64) -> list[tuple[int, float]]:
    """Evenly spaced lines that carry a timestamp, as (line, moment).

    Sampled rather than scanned because these logs reach hundreds of
    megabytes, and spread across the whole file rather than taken from its
    ends: a cycle opens with an argument dump and closes with teardown
    warnings, and neither carries a clock. Deciding from the ends alone
    concluded that logs with a quarter of their lines stamped had none.
    """

    anchors: list[tuple[int, float]] = []
    step = max(1, total // max(samples, 1))
    for index in range(1, total + 1, step):
        found = _first_stamp_from(line_store, index, total)
        if found is not None and (not anchors or found[0] != anchors[-1][0]):
            anchors.append(found)
    return anchors


def _refine(line_store: Any, when: float, low: int, high: int) -> int:
    """Walk the bracket for the last line at or before ``when``."""

    best = low + 1
    for probe in range(low, high + 1):
        text = line_store.line(probe)
        if text is None:
            break
        moment = local_timestamp(text)
        if moment is None:
            continue
        if _aligned(moment, when) <= when:
            best = probe + 1
        else:
            break
    return best


def order_position(line_store: Any, when: float) -> int | None:
    """Where in the log's own ordering a moment from another file falls.

    Not a place to put anything. Nothing is inserted into the log any more,
    and this line number is never shown: a citation names the file the line
    is really in. This answers only the question that ordering asks - did the
    scheduler record its kill before or after the lines the application was
    still writing - which is a question about time, and the two files only
    share a clock, not a numbering.

    The 1-based line the moment falls before, or ``None``.

    Anchors are sampled across the file, then the bracket they identify is
    searched line by line. Timestamps are not perfectly monotonic - thousands
    of ranks write at once, and 4.3 percent of stamped lines on a measured
    cycle arrive out of order - but never by more than a second, so treating
    them as sorted lands within that second of the right place.

    ``None`` when the log carries no timestamp anywhere, which leaves the
    caller appending at the end as before. A cycle that died in argument
    parsing is the real case for that, and it has no evidence to interleave.
    """

    total = getattr(line_store, "line_count", 0) or 0
    if total <= 0:
        return None
    anchors = _stamped_anchors(line_store, total)
    if not anchors:
        return None

    if when < _aligned(anchors[0][1], when):
        return anchors[0][0]

    low_index, high_index = anchors[0][0], anchors[-1][0]
    for (left, left_moment), (right, _) in zip(anchors, anchors[1:]):
        if _aligned(left_moment, when) <= when:
            low_index, high_index = left, right

    if _aligned(anchors[-1][1], when) <= when:
        # Past the last anchor. Sampling stops short of the end, so the
        # lines after it still have to be read rather than assumed later:
        # a kill between the final anchor and the end of the file belongs
        # before whatever teardown follows it, not after all of it.
        return _refine(line_store, when, anchors[-1][0], total)
    return _refine(line_store, when, low_index, high_index)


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


@dataclass(frozen=True)
class SiblingEvidence:
    """Lines one probe found, with the heading that introduces them."""

    heading: str
    lines: tuple[SiblingLine, ...]
    #: Lines the probe found but did not return. Reported rather than dropped
    #: silently: a run where 30 nodes were OOM-killed should not read as a run
    #: where 20 were.
    omitted: int = 0


#: A probe is handed the log being analyzed and returns what it found beside
#: it, or ``None``. Not finding anything must cost nothing, so a probe that
#: raises is treated the same as a probe that found nothing.
Probe = Callable[[str], "SiblingEvidence | None"]


def collect(log_path: str, probes: Sequence[Probe]) -> tuple[SourceLine, ...]:
    """Run every probe and return what it found, in probe order.

    Each line keeps the file and line number it really has. Nothing here
    renders a line into the log's own text or gives it a position in it: a
    probe reports what another file says, and what that means is decided
    later, by the registry, from the line itself.
    """

    collected: list[SourceLine] = []
    for probe in probes:
        try:
            found = probe(log_path)
        except Exception:
            # A corroborating source is an improvement on reading nothing, so
            # a broken one must leave the ordinary path exactly as it was.
            logger.warning("sibling evidence probe failed for %s", log_path, exc_info=True)
            continue
        if found is None:
            continue
        # What the probe found, said once before its lines. Before the
        # streams were separated this introduced the block spliced into the
        # log, and the separation left it set by every probe and read by
        # nothing: the rows arrived as bare text from an unfamiliar file,
        # with no statement of what kind of thing they are. Carried as a
        # statement about the source rather than a line in it, which is what
        # a source_line of None means.
        if found.heading and found.lines:
            collected.append(
                SourceLine(
                    source=found.lines[0].origin,
                    source_line=None,
                    text=found.heading,
                )
            )
        for line in found.lines:
            collected.append(
                SourceLine(
                    source=line.origin,
                    source_line=line.origin_line,
                    text=line.text,
                )
            )
        if found.omitted:
            # Reported rather than dropped silently: a run where 30 nodes were
            # OOM-killed should not read as a run where 20 were. It is a
            # statement about the file rather than a line in it, which is what
            # a source_line of None means.
            collected.append(
                SourceLine(
                    source=found.lines[-1].origin if found.lines else "",
                    source_line=None,
                    text=f"... and {found.omitted} further matching lines not shown",
                )
            )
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
        found = collect(self.path, self._probes)
        if not found:
            return base

        # Where each record falls in the log's ordering. Resolved here
        # because this is where the log's own lines are, and kept off the
        # record itself: what is cited stays the file it came from.
        #
        # Ordered by the stamp a line carries, never by an absolute instant.
        # order_position compares against anchors read by local_timestamp,
        # whose moments are deliberately year-less - a within-cycle ordering
        # clock. An epoch compares two different scales, and every record then
        # orders past the end of the file.
        #
        # A file's records are ordered together, by the earliest moment any of
        # them carries. One kill is reported twice - slurmstepd counts the
        # oom_kill events, srun names the task - and only the first is
        # stamped. Ordering each line alone leaves the srun line, which names
        # the node and is the root candidate, with no position at all.
        earliest: dict[str, float] = {}
        for line in found:
            moment = local_timestamp(line.text)
            if moment is None:
                continue
            known = earliest.get(line.source)
            if known is None or moment < known:
                earliest[line.source] = moment
        places = {
            source: order_position(base.line_store, moment) for source, moment in earliest.items()
        }
        ordered = tuple(replace(line, order_line=places.get(line.source)) for line in found)
        placed = sum(1 for line in ordered if line.order_line is not None)
        logger.info(
            "read %d corroborating lines from %d file(s) beside %s, %d placed in its ordering",
            len(ordered),
            len({line.source for line in ordered}),
            self.path,
            placed,
        )
        # Carried beside the source, not mixed into it. The log's own lines
        # keep their own numbers and nothing acquires a number that exists in
        # no file, so there is also nothing to place in the log's timeline.
        return LogSnapshot.from_line_store(
            path=base.path,
            line_store=base.line_store,
            byte_size=base.byte_size,
            source_boundary=base.source_boundary,
            encoding=base.encoding,
            read_mode=base.read_mode,
            sibling_lines=ordered,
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
