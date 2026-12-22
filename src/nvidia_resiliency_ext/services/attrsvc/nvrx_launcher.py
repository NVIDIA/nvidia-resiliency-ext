# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the launcher's own log for a section the rank monitor stopped waiting on.

When fault tolerance decides a named section has run too long, it kills the
ranks. The application log records none of that - only the wake, as surviving
ranks notice the killed ones vanish - so analysing it alone yields "cause not
in log", which is honest and useless.

The launcher writes the decision down, per cycle, beside the application log::

    [Cycle 3] Section 'step' has been open for 121.30 seconds. Timeout is 120.00 seconds
    Rank monitor sent SIGCONT then SIGKILL to the rank (PID=...)

The first line carries the cycle, which matters: one launcher log covers every
cycle of a job, and a timeout in cycle 0 says nothing about cycle 3. The second
is not cycle-tagged, so it cannot be attributed on its own.

The two together are what distinguishes a section that was briefly over its
limit from one the monitor acted on, and the distinction is not a formality:
one cycle of one job logged 1005 of the first line and not one of the second.
The ranks were slow and then recovered. So both counts are reported, rather
than a boolean that would have called that cycle a kill.

The same file answers a second question nothing else can. When the launcher
restarts a cycle in place, slurm is never involved - the job runs on - so the
batch output is silent, and the application log holds only the surviving
ranks noticing the store vanish. torchelastic's exit report, written here, is
the only record of which worker died and how; see ``worker_exit_evidence``.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
from typing import NamedTuple, Sequence

from nvidia_resiliency_ext.attribution.path_utils import path_is_under_allowed_root

from .sibling_evidence import (
    SiblingEvidence,
    SiblingLine,
    cycle_end_report,
    cycle_job_id,
    cycle_number,
    experiment_sibling_dir,
)

logger = logging.getLogger(__name__)

_SECTION_TIMEOUT_TEMPLATE = (
    r"\[Cycle {cycle}\] Section '(?P<section>[^']+)' has been open for "
    r"(?P<open_for>[\d.]+) seconds\. Timeout is (?P<timeout>[\d.]+) seconds"
)

#: The monitor names whichever signal it was configured to send -
#: ``rank_termination_signal`` defaults to SIGKILL but SIGUSR1 and others are
#: supported, so matching SIGKILL alone reports no action on a deployment
#: that configured something else.
_KILLED_RE = re.compile(
    r"Rank monitor sent SIGCONT then (?P<signal>SIG\w+) to the rank", re.IGNORECASE
)

#: The launcher's own line prefix, which names the host and the rank that
#: wrote the line: ``[node0001-T15] [workload:13(1) infra:925(0)]``. Without
#: it a count of lines is not a count of ranks - one rank writes one warning
#: per expired section, and writes again on every check.
_REPORTER_RE = re.compile(r"\[(?P<node>[^\]\s]+)\]\s*\[workload:(?P<rank>\d+)")

#: The launcher's own timestamp, ``2026-11-24 13:20:55,132``. The
#: milliseconds are kept: with dumps disabled the monitor stops a rank
#: immediately after warning about it, so a whole second is wide enough to
#: hold both the next cycle's first warning and the stops that follow it.
_WHEN_RE = re.compile(r"^(?P<when>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(?P<ms>\d+)")

#: A kill belongs after the warnings that caused it, never meaningfully
#: before, so the window opens only slightly early and closes late. It has to
#: close late because the monitor captures a timeout dump before it stops the
#: worker, and that capture is configurable.
_KILL_WINDOW_LEAD_SECONDS = 60.0
_KILL_WINDOW_TRAIL_SECONDS = 1800.0

#: Any cycle's section warning, used to find where the next cycle's timeout
#: begins. That bounds this cycle's kills without a flat cutoff: a kill after
#: the next cycle started complaining is the next cycle's.
_ANY_SECTION_RE = re.compile(r"\[Cycle (?P<cycle>\d+)\] Section '[^']+' has been open for")

#: A single warning is one rank briefly over its limit. The monitor firing
#: shows up as thousands of ranks reporting at once, so a handful is
#: deliberately not enough to be worth appending.
_MIN_RANKS_REPORTING = 16

#: Launcher logs run to tens of megabytes. A full scan measured at 0.06s on an
#: 86MB file, so this guards against something pathological rather than being
#: a tuned budget.
_MAX_BYTES = 512 * 1024 * 1024

#: Thousands of ranks report the same section. A couple of examples carry the
#: wording; the counts below carry the scale.
_MAX_EXAMPLES = 3

#: The launcher states how the cycle ended, rather than leaving it to be read
#: back out of its own log. Where a report exists it is the primary source and
#: the log is not consulted: it names the reason, the ranks and the sections
#: outright, and it sits inside the record of the cycle it describes, so none
#: of it has to be placed by time. Reports reach the cycle info files only from
#: launchers new enough to send them, so the log scan below stays as the
#: fallback - for every cycle already on disk, and for every deployment that
#: has not rolled forward yet.
_RANK_MONITOR_END_REASON = "CycleEndReasonWorkerTerminatedByRankMonitor"

#: What a rank monitor was waiting for when it gave up, as the launcher names
#: it. Only ``section`` is a section running past its own limit; the other two
#: are a rank that stopped reporting at all, in or out of a section. The
#: category covers the rank monitor acting either way, so all three are
#: reported and the kind is named rather than collapsed.
_SECTION_TIMEOUT_KIND = "section"

_REPORT_HEADING = (
    "--- how the launchers reported this cycle ending, read from nvrx/ (not part of"
    " this log) ---"
)

_HEADING = "--- the launcher's own log for this cycle, read from nvrx/ (not part of this log) ---"


def launcher_log_dir(log_path: str, job_id: str) -> str:
    """Where the launcher writes for a run whose application log is ``log_path``.

    The experiment directory holds ``logs/`` beside ``nvrx/<job>/logs/``. That
    is a convention rather than a guarantee, so a miss falls through to
    ordinary analysis rather than being treated as an answer.

    Searched upwards, like every other sibling probe: a run may file its logs
    under ``<experiment>/benchmark/logs`` while the launcher keeps writing to
    ``<experiment>/nvrx``, and looking only one level up missed those runs
    entirely.
    """

    return experiment_sibling_dir(log_path, "nvrx", job_id, "logs")


def _kill_scope(window: tuple[float, float] | None) -> str:
    """How the kill count was bounded, said plainly."""

    if window is None:
        return "(not cycle-tagged, and this cycle's warnings carry no usable time)"
    first, last = window.start, window.end
    return (
        "between "
        + datetime.datetime.fromtimestamp(first).isoformat(timespec="seconds")
        + " and "
        + datetime.datetime.fromtimestamp(last).isoformat(timespec="seconds")
        + ", which is the span of this cycle's warnings opened a minute early and"
        " closed either half an hour later or when a later cycle began complaining,"
        " whichever came first (the kill lines carry no cycle of their own, so they"
        " are placed by time and a neighbouring cycle could contribute)"
    )


def _when(line: str) -> float | None:
    """The launcher's own timestamp for a line, or ``None``."""

    match = _WHEN_RE.match(line)
    if match is None:
        return None
    try:
        whole = datetime.datetime.strptime(match.group("when"), "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        return None
    return whole + int(match.group("ms")) / 1000.0


def _kill_window(
    directory: str,
    names: Sequence[str],
    cycle_id: int,
) -> tuple[float, float] | None:
    """When a kill caused by this cycle's timeout could have happened.

    The warnings carry a cycle and the kill lines do not, so the warnings are
    the only thing that can place a kill. The window opens just before the
    first warning, because a kill does not meaningfully precede the complaint
    that caused it, and closes well after the last, because the monitor
    captures a timeout dump before it stops the worker.

    It also closes no later than the moment a *later* cycle starts complaining.
    Without that, a long trailing window on a job that times out repeatedly
    reaches into the next timeout and counts its kills as this one's.
    """

    first = last = next_cycle = None
    for name in names:
        path = os.path.join(directory, name)
        # A named pipe reports a size of zero and opens only when a writer
        # arrives, so a pipe named like a launcher log would hold the
        # analysis worker forever. Only a regular file is readable evidence.
        if not os.path.isfile(path):
            continue
        try:
            if os.path.getsize(path) > _MAX_BYTES:
                continue
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    match = _ANY_SECTION_RE.search(line)
                    if match is None:
                        continue
                    when = _when(line.strip())
                    if when is None:
                        continue
                    if int(match.group("cycle")) == cycle_id:
                        first = when if first is None else min(first, when)
                        last = when if last is None else max(last, when)
                    elif int(match.group("cycle")) > cycle_id:
                        next_cycle = when if next_cycle is None else min(next_cycle, when)
        except OSError:
            continue
    if first is None:
        return None
    end = (last or first) + _KILL_WINDOW_TRAIL_SECONDS
    open_ended = True
    if next_cycle is not None and next_cycle > (last or first) and next_cycle < end:
        # The next cycle has started complaining; its stops are its own, and
        # the boundary excludes the instant it began.
        end, open_ended = next_cycle, False
    return _KillWindow(first - _KILL_WINDOW_LEAD_SECONDS, end, open_ended)


class _KillWindow(NamedTuple):
    """When a stop could have been caused by this cycle's timeout."""

    start: float
    end: float
    #: False when ``end`` is the moment a later cycle began complaining, which
    #: belongs to that cycle rather than this one.
    end_inclusive: bool


def _within(window: "_KillWindow | None", when: float | None) -> bool:
    """Is a kill close enough in time to belong to this cycle's timeout?"""

    if window is None:
        # No window to judge by, so every kill is reported and the tally says
        # they are not cycle-tagged.
        return True
    if when is None:
        return False
    if when < window.start:
        return False
    return when <= window.end if window.end_inclusive else when < window.end


def _reporter(line: str) -> str | None:
    """Which rank wrote this line, from the launcher's own prefix."""

    match = _REPORTER_RE.search(line)
    return f"{match.group('node')}:{match.group('rank')}" if match else None


def section_timeout_evidence(
    log_path: str,
    *,
    allowed_root: str | None = None,
) -> SiblingEvidence | None:
    """Return what the launcher recorded for this cycle, if it recorded a timeout."""

    job_id = cycle_job_id(log_path)
    cycle_id = cycle_number(log_path)
    if job_id is None or cycle_id is None:
        return None

    directory = launcher_log_dir(log_path, job_id)
    if allowed_root and not path_is_under_allowed_root(directory, allowed_root):
        logger.debug("launcher log directory outside the allowed root: %s", directory)
        return None
    try:
        names = sorted(
            name
            for name in os.listdir(directory)
            # The grpc leaf and root logs are transport chatter, not decisions.
            if name.startswith(f"nvrx_{job_id}_") and name.endswith(".log") and "_grpc_" not in name
        )
    except OSError:
        return None
    if not names:
        return None

    pattern = re.compile(_SECTION_TIMEOUT_TEMPLATE.format(cycle=cycle_id))
    readable = [
        name
        for name in names
        if not (
            allowed_root
            and not path_is_under_allowed_root(os.path.join(directory, name), allowed_root)
        )
    ]
    # First pass: when did this cycle's warnings happen? The kill lines are
    # not cycle-tagged, so that window is the only thing that can place them.
    window = _kill_window(directory, readable, cycle_id)

    examples: list[SiblingLine] = []
    kill_examples: list[SiblingLine] = []
    reporters: set[str] = set()
    seen_signals: set[str] = set()
    warnings = 0
    killed = 0
    for name in names:
        path = os.path.join(directory, name)
        # The file lives at nvrx/<job>/logs/<name>; naming it "nvrx/<name>"
        # dropped two components, so a reader given the citation could not
        # find the file it points at.
        relative = os.path.join("nvrx", job_id, "logs", name)
        if not os.path.isfile(path):
            continue
        if allowed_root and not path_is_under_allowed_root(path, allowed_root):
            continue
        try:
            if os.path.getsize(path) > _MAX_BYTES:
                logger.debug("launcher log too large to scan: %s", path)
                continue
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                for number, line in enumerate(handle, start=1):
                    stripped = line.strip()
                    if pattern.search(stripped):
                        warnings += 1
                        # Review on #571: counting a line whose writer cannot
                        # be read as a rank of its own turns one rank checked
                        # sixteen times into sixteen ranks, which is the floor
                        # below. Not observed - 24M prefixes on this cluster
                        # all carry a numeric rank - but the floor is the only
                        # thing separating the monitor firing from a rank
                        # briefly slow, so it must not be satisfiable by one
                        # writer. The line still counts in the tally.
                        writer = _reporter(stripped)
                        if writer is not None:
                            reporters.add(writer)
                        if len(examples) < _MAX_EXAMPLES:
                            examples.append(
                                SiblingLine(
                                    origin=relative,
                                    origin_line=number,
                                    text=stripped,
                                )
                            )
                        continue
                    if _KILLED_RE.search(stripped):
                        if not _within(window, _when(stripped)):
                            continue
                        killed += 1
                        found = _KILLED_RE.search(stripped)
                        if found is not None:
                            seen_signals.add(found.group("signal").upper())
                        if len(kill_examples) < _MAX_EXAMPLES:
                            kill_examples.append(
                                SiblingLine(
                                    origin=relative,
                                    origin_line=number,
                                    text=stripped,
                                )
                            )
        except OSError:
            continue

    if len(reporters) < _MIN_RANKS_REPORTING:
        return None

    signals = ", ".join(sorted(seen_signals))
    lines = [*examples, *kill_examples]
    lines.append(
        SiblingLine(
            origin="nvrx",
            origin_line=None,
            text=(
                f"{len(reporters)} ranks reported the section over its timeout in"
                f" cycle {cycle_id} ({warnings} lines, since a rank writes one per"
                f" expired section and again on every check), and the rank monitor"
                f" recorded {killed} rank-monitor stops ({signals or 'none seen'})"
                f" {_kill_scope(window)}"
            ),
        )
    )
    return SiblingEvidence(
        heading=_HEADING,
        lines=tuple(lines),
        omitted=max(0, warnings + killed - len(examples) - len(kill_examples)),
    )


#: torchelastic's own report of the first worker to die, which names the exit
#: code, the local rank and the binary. It is the only record of an in-job
#: restart's cause: slurm never sees one, so ``slurm_out`` is silent, and the
#: application log holds only the surviving ranks noticing the store vanish.
_EXIT_REPORT_RE = re.compile(
    r"failed \(exitcode: (?P<code>-?\d+)\) local_rank: (?P<local_rank>\d+)"
)

#: The launcher labels the failure of application-log cycle N as ``Cycle: N+1``
#: - the cycle it is about to start. Checked against three cycles of a run.
_FAILURE_EVENT_RE = re.compile(r"Cycle: (?P<cycle>\d+) Event: failure_detected")

#: torchelastic stamps its own lines ``E1104 14:05:33.577000``: month and day,
#: no year. The year comes from the launcher's own fully dated lines in the
#: same file, so both sides of the comparison stay on one clock.
_ELASTIC_WHEN_RE = re.compile(
    r"^[EWIF](?P<month>\d{2})(?P<day>\d{2}) (?P<time>\d{2}:\d{2}:\d{2})\.(?P<frac>\d+)"
)

#: How close to the cycle's failure event an exit report has to be. They are
#: written in the same second; this is slack, not a search.
_EXIT_WINDOW_SECONDS = 120.0

#: What a negative exit code means, because the three that matter here mean
#: very different things. SIGABRT is the process ending itself - a fatal error
#: it already printed - so the reason is usually in the application log. The
#: other two are something outside ending it, and nothing in the log will say
#: why. Calling them all "killed" sent a cycle whose own log held an
#: uncorrectable NVLink error to the off-file category instead.
_SIGNAL_MEANING = {
    "-6": "SIGABRT, the process aborting itself after a fatal error it reported",
    "-9": "SIGKILL, something outside ending it with no warning",
    "-11": "SIGSEGV, the process crashing",
    "-15": "SIGTERM, an orderly stop asked for from outside",
}

_EXIT_HEADING = (
    "--- the launcher's record of the worker that died, read from nvrx/ "
    "(not part of this log) ---"
)


def _elastic_when(line: str, year: int | None) -> float | None:
    """The timestamp on a torchelastic line, dated from the launcher's own."""

    match = _ELASTIC_WHEN_RE.match(line)
    if match is None or year is None:
        return None
    try:
        stamp = datetime.datetime.strptime(
            f"{year}-{match.group('month')}-{match.group('day')} {match.group('time')}",
            "%Y-%m-%d %H:%M:%S",
        ).timestamp()
    except ValueError:
        return None
    return stamp + int(match.group("frac")[:6].ljust(6, "0")) / 1_000_000.0


def worker_exit_evidence(
    log_path: str,
    *,
    allowed_root: str | None = None,
) -> SiblingEvidence | None:
    """What the launcher recorded about the worker whose death ended this cycle.

    A cycle that NVRx restarts in place leaves no trace with slurm at all - the
    job runs on, so no batch output says anything - and the application log
    records only the ranks that noticed the store disappear. The exit code is
    the one thing that names what happened, and it is written here.
    """

    job_id = cycle_job_id(log_path)
    cycle_id = cycle_number(log_path)
    if job_id is None or cycle_id is None:
        return None

    directory = launcher_log_dir(log_path, job_id)
    if allowed_root and not path_is_under_allowed_root(directory, allowed_root):
        logger.debug("launcher log directory outside the allowed root: %s", directory)
        return None
    try:
        names = sorted(
            name
            for name in os.listdir(directory)
            if name.startswith(f"nvrx_{job_id}_") and name.endswith(".log") and "_grpc_" not in name
        )
    except OSError:
        return None

    anchors: list[float] = []
    neighbours: list[float] = []
    reports: list[tuple[float, str, int, str, str]] = []
    for name in names:
        path = os.path.join(directory, name)
        # The file lives at nvrx/<job>/logs/<name>, so a citation naming it
        # "nvrx/<name>" points at nothing a reader can open.
        relative = os.path.join("nvrx", job_id, "logs", name)
        # A named pipe reports a size of zero and blocks in open until a
        # writer arrives, which would hold the analysis worker forever.
        if not os.path.isfile(path):
            continue
        if allowed_root and not path_is_under_allowed_root(path, allowed_root):
            continue
        year: int | None = None
        try:
            if os.path.getsize(path) > _MAX_BYTES:
                logger.debug("launcher log too large to scan: %s", path)
                continue
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                for number, line in enumerate(handle, start=1):
                    stripped = line.strip()
                    dated = _when(stripped)
                    if dated is not None:
                        # Review on #550: the launcher's own year, carried
                        # forward from the most recent dated line rather than
                        # fixed at the first. A log open across New Year would
                        # otherwise date January's year-less torchelastic
                        # stamps to the old year, putting them a year away
                        # from their failure event and dropping them.
                        year = datetime.datetime.fromtimestamp(dated).year
                    event = _FAILURE_EVENT_RE.search(stripped)
                    if event is not None and dated is not None:
                        # Every cycle's failure event, not only this cycle's:
                        # the neighbours are what bound this cycle's window.
                        reported = int(event.group("cycle"))
                        if reported == cycle_id + 1:
                            anchors.append(dated)
                        else:
                            neighbours.append(dated)
                        continue
                    found = _EXIT_REPORT_RE.search(stripped)
                    if found is not None:
                        when = _elastic_when(stripped, year)
                        if when is not None:
                            reports.append((when, relative, number, stripped, found.group("code")))
        except OSError:
            continue

    if not anchors or not reports:
        return None
    first, last = min(anchors), max(anchors)
    start, end = first - _EXIT_WINDOW_SECONDS, last + _EXIT_WINDOW_SECONDS
    # Review on #550: an exit report carries no cycle of its own, so a flat
    # pad around this cycle's failure events reaches into a neighbour that
    # failed inside the pad - and a cycle that dies a minute after this one
    # then contributes its exit codes here, which is how a self-abort and an
    # unrelated outside kill end up reported as one cycle's. The neighbours'
    # own failure events are the boundary: halfway to one, so neither side
    # claims a report the other has a better claim to.
    for when in neighbours:
        if when <= first:
            start = max(start, (when + first) / 2)
        elif when >= last:
            end = min(end, (last + when) / 2)
    mine = [report for report in reports if start <= report[0] <= end]
    if not mine:
        return None

    # Review on #550: one example of each distinct code before any second
    # example of a code already shown. Taking the first few in file order
    # dropped the only -6 when three -9s came first - and the -6 is the one
    # that says the process ended itself, which is the whole distinction
    # this probe exists to make.
    shown: set[str] = set()
    examples: list[tuple[float, str, int, str, str]] = []
    for report in mine:
        if report[4] not in shown:
            shown.add(report[4])
            examples.append(report)
    for report in mine:
        if len(examples) >= _MAX_EXAMPLES:
            break
        if report not in examples:
            examples.append(report)
    lines = [
        SiblingLine(origin=origin, origin_line=number, text=text)
        for _, origin, number, text, _ in examples
    ]

    counts: dict[str, int] = {}
    for *_, code in mine:
        counts[code] = counts.get(code, 0) + 1
    # Review on #550: a tally per code, each phrased so the registry row for
    # that code can match it on its own. One combined sentence only ever
    # matched whichever code sorted first, so a cycle reporting both a -9 and
    # a -6 lost the self-abort confirmation entirely.
    for code in sorted(counts, key=int):
        meaning = _SIGNAL_MEANING.get(code)
        spelled = f" - {meaning}" if meaning else ""
        lines.append(
            SiblingLine(
                origin="nvrx",
                origin_line=None,
                text=(
                    f"in cycle {cycle_id} a worker exited with {code}{spelled}"
                    f" ({counts[code]} report{'s' if counts[code] != 1 else ''})"
                ),
            )
        )
    # Review on #550: the launcher writes the failure before it checks what
    # restart budget is left, so this evidence cannot say the cycle was
    # restarted. On the last cycle of a job that ran out of budget it would
    # be describing a restart that never happened, to whoever is reading the
    # final failure.
    lines.append(
        SiblingLine(
            origin="nvrx",
            origin_line=None,
            text=(
                f"the launcher detected the failure that ended cycle {cycle_id}"
                " and recorded these exits. Whether the cycle was restarted is"
                " not stated here - the launcher writes this before it checks"
                " its remaining budget. Slurm records none of it either way,"
                " because the job itself kept running"
            ),
        )
    )
    return SiblingEvidence(
        heading=_EXIT_HEADING,
        lines=tuple(lines),
        omitted=max(0, len(mine) - len(examples)),
    )


def _exit_details(report: dict) -> list[dict]:
    """The per-rank details a launcher's report carries, as a list.

    They travel as a JSON string inside the record rather than as fields, so
    a report whose details do not parse still counts as a report: the reason
    and the time are fields and are not affected by whatever is in here.
    """

    raw = report.get("exit_details")
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except ValueError:
        return []
    if not isinstance(parsed, list):
        return []
    return [entry for entry in parsed if isinstance(entry, dict)]


def end_report_evidence(
    log_path: str,
    *,
    allowed_root: str | None = None,
) -> SiblingEvidence | None:
    """What the launchers said ended this cycle, when they said a rank monitor did.

    ``None`` when no report reached the cycle's record, which sends the
    caller to the log. ``None`` too when a report says the cycle ended some
    other way: that is an answer, not a gap, and scanning the log for a
    section timeout after the launcher has said what happened would be
    contradicting the primary source rather than falling back to it.
    """

    report = cycle_end_report(log_path, allowed_root=allowed_root)
    if report is None:
        return None
    if report.get("end_reason") != _RANK_MONITOR_END_REASON:
        return None

    lines: list[SiblingLine] = []
    kinds: dict[str, int] = {}
    sections: set[str] = set()
    stopped = 0
    launchers = report.get("launcher_end_reports")
    launchers = launchers if isinstance(launchers, list) else []
    for entry in launchers:
        if not isinstance(entry, dict):
            continue
        if entry.get("end_reason") != _RANK_MONITOR_END_REASON:
            continue
        node = str(entry.get("node_id") or "?")
        for detail in _exit_details(entry):
            if detail.get("end") != "stopped_by_rank_monitor":
                continue
            stopped += 1
            kind = str(detail.get("timeout") or "unspecified")
            kinds[kind] = kinds.get(kind, 0) + 1
            named = detail.get("sections")
            if isinstance(named, list):
                sections.update(str(name) for name in named)
            if len(lines) < _MAX_EXAMPLES:
                where = ", ".join(str(name) for name in named) if named else "none named"
                lines.append(
                    SiblingLine(
                        origin="nvrx/cycle_infos",
                        origin_line=None,
                        text=(
                            f"launcher {node} reported rank {detail.get('rank')}"
                            f" (local {detail.get('local_rank')}, pid"
                            f" {detail.get('pid')}) stopped by its rank monitor on a"
                            f" {kind} timeout, exit code {detail.get('exitcode')},"
                            f" section: {where}"
                        ),
                    )
                )

    detected = report.get("first_detected_timestamp") or "not recorded"
    where_first = report.get("first_detected_nodes") or "not recorded"
    if not stopped:
        # Review on #571: the job-wide reason is not derived from the listed
        # reports. A cycle lists only the earliest MAX_LISTED_END_REPORTS
        # (256) by detection time, and launchers that had already completed
        # detect earlier than the one whose rank monitor acted - so on a
        # large job the detail that explains the cycle is exactly what the
        # limit drops. Returning None here discarded a recorded reason and,
        # because a report exists, stopped the log from being read instead.
        # The reason is still a statement by the launchers; it is reported
        # without details rather than thrown away.
        return SiblingEvidence(
            heading=_REPORT_HEADING,
            lines=(
                SiblingLine(
                    origin="nvrx/cycle_infos",
                    origin_line=None,
                    text=(
                        f"the launchers reported this cycle ending as"
                        f" {_RANK_MONITOR_END_REASON}, first detected at {detected}"
                        f" on {where_first}. No per-rank detail for the stop is in"
                        f" the record: only the earliest reports are listed, and the"
                        f" launcher whose rank monitor acted is not among the"
                        f" {len(launchers)} listed here, so which ranks and which"
                        f" sections is not available"
                    ),
                ),
            ),
            omitted=0,
        )

    kind_tally = ", ".join(f"{count} {kind}" for kind, count in sorted(kinds.items()))
    section_tally = ", ".join(sorted(sections)) if sections else "none named"
    lines.append(
        SiblingLine(
            origin="nvrx/cycle_infos",
            origin_line=None,
            text=(
                f"the launchers reported this cycle ending as"
                f" {_RANK_MONITOR_END_REASON}: {stopped} ranks stopped by a rank"
                f" monitor ({kind_tally}) across the {len(launchers)} listed"
                f" launchers; sections named: {section_tally}; first detected at"
                f" {detected} on {where_first}. Only the earliest reports are"
                f" listed, so these counts are a floor, not the job's total"
            ),
        )
    )
    return SiblingEvidence(
        heading=_REPORT_HEADING,
        lines=tuple(lines),
        omitted=max(0, stopped - (len(lines) - 1)),
    )


def probe(log_path: str, *, allowed_root: str | None = None) -> SiblingEvidence | None:
    """The section-timeout probe, in the shape ``sibling_evidence`` expects.

    The launchers' own report first, the launcher log only when there is
    none. See ``_RANK_MONITOR_END_REASON``.
    """

    reported = end_report_evidence(log_path, allowed_root=allowed_root)
    if reported is not None:
        return reported
    if cycle_end_report(log_path, allowed_root=allowed_root) is not None:
        # A report exists and did not describe a rank-monitor stop. The
        # launcher has already said how the cycle ended, so reading its log
        # for a different answer is not a fallback.
        return None
    return section_timeout_evidence(log_path, allowed_root=allowed_root)
