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
"""

from __future__ import annotations

import datetime
import logging
import os
import re
from typing import NamedTuple, Sequence

from nvidia_resiliency_ext.attribution.path_utils import path_is_under_allowed_root

from .sibling_evidence import SiblingEvidence, SiblingLine, cycle_job_id, cycle_number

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

_HEADING = "--- the launcher's own log for this cycle, read from nvrx/ (not part of this log) ---"


def launcher_log_dir(log_path: str, job_id: str) -> str:
    """Where the launcher writes for a run whose application log is ``log_path``.

    The experiment directory holds ``logs/`` beside ``nvrx/<job>/logs/``. That
    is a convention rather than a guarantee, so a miss falls through to
    ordinary analysis rather than being treated as an answer.
    """

    logs_dir = os.path.dirname(os.path.abspath(log_path))
    experiment = os.path.dirname(logs_dir)
    return os.path.join(experiment, "nvrx", job_id, "logs")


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
                        reporters.add(_reporter(stripped) or f"line-{number}")
                        if len(examples) < _MAX_EXAMPLES:
                            examples.append(
                                SiblingLine(
                                    origin=os.path.join("nvrx", name),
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
                                    origin=os.path.join("nvrx", name),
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
    reports: list[tuple[float, str, int, str, str]] = []
    for name in names:
        path = os.path.join(directory, name)
        if allowed_root and not path_is_under_allowed_root(path, allowed_root):
            continue
        year: int | None = None
        try:
            if os.path.getsize(path) > _MAX_BYTES:
                continue
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                for number, line in enumerate(handle, start=1):
                    stripped = line.strip()
                    dated = _when(stripped)
                    if dated is not None and year is None:
                        year = datetime.datetime.fromtimestamp(dated).year
                    event = _FAILURE_EVENT_RE.search(stripped)
                    if event is not None and dated is not None:
                        if int(event.group("cycle")) == cycle_id + 1:
                            anchors.append(dated)
                        continue
                    found = _EXIT_REPORT_RE.search(stripped)
                    if found is not None:
                        when = _elastic_when(stripped, year)
                        if when is not None:
                            reports.append((when, name, number, stripped, found.group("code")))
        except OSError:
            continue

    if not anchors or not reports:
        return None
    start, end = min(anchors) - _EXIT_WINDOW_SECONDS, max(anchors) + _EXIT_WINDOW_SECONDS
    mine = [r for r in reports if start <= r[0] <= end]
    if not mine:
        return None

    lines = [
        SiblingLine(origin=os.path.join("nvrx", name), origin_line=number, text=text)
        for _, name, number, text, _ in mine[:_MAX_EXAMPLES]
    ]
    codes = sorted({code for *_, code in mine}, key=lambda c: int(c))
    spelled = ", ".join(
        f"{code} ({_SIGNAL_MEANING[code]})" if code in _SIGNAL_MEANING else code for code in codes
    )
    lines.append(
        SiblingLine(
            origin="nvrx",
            origin_line=None,
            text=(
                f"the launcher restarted cycle {cycle_id} after a worker exited"
                f" with {spelled}"
                f" ({len(mine)} report{'s' if len(mine) != 1 else ''})."
                " Slurm records none of this, because the job itself kept running"
            ),
        )
    )
    return SiblingEvidence(
        heading=_EXIT_HEADING,
        lines=tuple(lines),
        omitted=max(0, len(mine) - _MAX_EXAMPLES),
    )


def probe(log_path: str, *, allowed_root: str | None = None) -> SiblingEvidence | None:
    """The section-timeout probe, in the shape ``sibling_evidence`` expects."""

    return section_timeout_evidence(log_path, allowed_root=allowed_root)
