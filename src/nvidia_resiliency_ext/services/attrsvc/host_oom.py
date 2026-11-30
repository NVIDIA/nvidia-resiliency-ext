# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the scheduler's record of a host OOM kill, which the log never gets.

When the Linux OOM killer takes a rank, the application log does not say so.
It cannot: the process is gone before it can write anything. What the log
holds instead is the teardown that follows - interpreter shutdown raising
``TypeError: 'NoneType' object is not callable``, a peer reporting the
connection closed - and analysis attributes the run to one of those.

``slurmstepd`` records the real reason in the batch output beside the log::

     7: [... slurmstepd ...] error: Detected 153 oom_kill events in StepId=....
        Some of the step tasks have been OOM Killed.
    srun: error: node0001-T09: task 7: Out Of Memory

Category 31 already describes host OOM and already names the first of those
markers. It has never been able to fire on these runs, because the marker is
in a file the pipeline was not given.

Attribution to a cycle is the hard part. One batch output covers one attempt,
but the directory holds every attempt the job made, and a job that OOMs on
cycle 2 and dies of something else on cycle 3 must not have both cycles
called host OOM. The record is therefore matched against the window this
cycle's log occupies: after the previous cycle's log stopped being written,
up to when this one did, with a grace period on both ends because slurmstepd
writes its record as the step dies - sometimes a minute before the log's last
teardown line, sometimes a few seconds after.
"""

from __future__ import annotations

import datetime
import logging
import os
import re
from dataclasses import dataclass

from nvidia_resiliency_ext.attribution.path_utils import path_is_under_allowed_root

from .sibling_evidence import SiblingEvidence, SiblingLine

logger = logging.getLogger(__name__)

#: slurmstepd's cgroup-level statement. This is the line category 31 names,
#: and the one the L0 registry already matches as a cause confirmation.
_OOM_KILL_RE = re.compile(r"\bDetected\s+\d+\s+oom_kill events\b", re.IGNORECASE)

#: srun's per-task statement. This one names the node, which is what turns a
#: confirmation into a failure with an affected entity.
_SRUN_OOM_RE = re.compile(r"^srun: error: \S+: task \d+: Out Of Memory\s*$", re.IGNORECASE)

#: The step's own closing marker, which carries a full timestamp. Used to
#: place the record in time; the OOM lines themselves carry either a
#: year-less timestamp or none at all.
_STEP_CLOSED_RE = re.compile(r"CANCELLED AT (?P<iso>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")

#: ``slurm-<job>_<task>.out``, anchored on both sides: a prefix match would
#: let job 70 vote on job 7, and one directory holds every job in the
#: experiment.
_OUTPUT_NAME_RE_TEMPLATE = r"^slurm-{job}(?:_(?P<task>\d+))?\.out$"

#: ``<name>_<job>_date_<date>_time_<time>_cycle<n>.log``, the launcher's
#: naming for one cycle of one run.
_CYCLE_LOG_RE = re.compile(r"^(?P<stem>.+_(?P<job>\d{4,})_date_.+)_cycle(?P<cycle>\d+)\.log$")

#: A record further than this from every cycle of the job belongs to none of
#: them, and guessing is worse than missing it.
_MAX_CYCLE_SPAN_SECONDS = 3600.0

#: Batch outputs for these runs are kilobytes. A larger one is skipped rather
#: than partially scanned, so a reported line number is always a real one.
_MAX_SCAN_BYTES = 16 * 1024 * 1024

#: One line per OOM-killed task, and a large job can lose thirty at once.
#: Enough to show the shape without burying the log that follows it.
_MAX_LINES = 40

_HEADING = (
    "--- the scheduler's own output for this run, read from slurm_out/"
    " (not part of this log) ---"
)


def wrapper_output_dir(log_path: str) -> str:
    """Where slurm writes batch output for a run whose app log is ``log_path``.

    By convention the experiment directory holds ``logs/`` beside
    ``slurm_out/``. That is a convention rather than a guarantee, which is why
    a miss falls through to ordinary analysis rather than being treated as an
    answer.
    """

    logs_dir = os.path.dirname(os.path.abspath(log_path))
    return os.path.join(os.path.dirname(logs_dir), "slurm_out")


@dataclass(frozen=True)
class CycleClaim:
    """Which records from a job-wide sibling file belong to this cycle.

    What places a record is the moment each cycle's log stopped being
    written. A record goes to the cycle whose log stopped nearest to it,
    because the two are written by the same ending: slurmstepd records the
    kill as the step dies, sometimes a minute or two ahead of the log's last
    teardown line, sometimes seconds behind it.

    Nearest rather than a window around each cycle. A window wide enough to
    catch a record on either side overlaps its neighbour whenever two cycles
    end close together - 43 seconds apart on one real run - and then the
    earlier cycle claims a record belonging to the later one. Nearest cannot
    overlap: exactly one cycle is closest, ties going to the earlier.
    """

    #: When this cycle's log stopped being written.
    end: float
    #: When every cycle of this job stopped, including this one.
    cycle_ends: tuple[float, ...]

    def claims(self, when: float | None) -> bool:
        if when is None or abs(when - self.end) > _MAX_CYCLE_SPAN_SECONDS:
            return False
        nearest = min(self.cycle_ends, key=lambda end: (abs(when - end), end))
        return nearest == self.end


def cycle_claim(log_path: str) -> CycleClaim | None:
    """What this cycle's log can claim from the files beside it.

    A sibling file covers the whole job, so anything read from one has to be
    placed in a cycle before it can be used: a job that is OOM-killed on cycle
    2 and dies of something else on cycle 3 must not have both cycles called
    host OOM.
    """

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


def _job_id(log_path: str) -> str | None:
    match = _CYCLE_LOG_RE.match(os.path.basename(log_path))
    return match.group("job") if match is not None else None


def _record_time(text: str, path: str) -> float | None:
    """When the step this output belongs to ended, or ``None``.

    The step's closing marker is preferred over the file's modification time,
    because a copied or restored directory keeps the marker and loses the
    mtime.
    """

    match = _STEP_CLOSED_RE.search(text)
    if match is not None:
        try:
            return datetime.datetime.strptime(match.group("iso"), "%Y-%m-%dT%H:%M:%S").timestamp()
        except ValueError:
            pass
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def _matching_lines(text: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if _OOM_KILL_RE.search(line) or _SRUN_OOM_RE.match(line.strip()):
            found.append((number, line.strip()))
    return found


def host_oom_evidence(
    log_path: str,
    *,
    allowed_root: str | None = None,
) -> SiblingEvidence | None:
    """Return the scheduler's OOM records for this cycle, if it has any.

    ``None`` for every other outcome, including every way of failing to look:
    no such directory, a name that does not carry a job id, unreadable files,
    records that belong to a different cycle. A corroborating source is an
    improvement on reading nothing, so not finding one must cost nothing.
    """

    job_id = _job_id(log_path)
    if job_id is None:
        return None
    claim = cycle_claim(log_path)
    if claim is None:
        return None

    out_dir = wrapper_output_dir(log_path)
    # A symlinked slurm_out, or a symlinked output inside it, would otherwise
    # read files the request was never allowed to reach.
    if allowed_root and not path_is_under_allowed_root(out_dir, allowed_root):
        logger.debug("wrapper directory outside the allowed root: %s", out_dir)
        return None

    name_re = re.compile(_OUTPUT_NAME_RE_TEMPLATE.format(job=re.escape(job_id)))
    try:
        names = sorted(name for name in os.listdir(out_dir) if name_re.match(name))
    except OSError:
        return None

    lines: list[SiblingLine] = []
    omitted = 0
    for name in names:
        path = os.path.join(out_dir, name)
        if allowed_root and not path_is_under_allowed_root(path, allowed_root):
            continue
        # A named pipe in the output directory reports size zero, passes any
        # size check, and then blocks in open or read until something writes
        # to it. This probe runs during preparation, so a block there holds
        # the analysis for as long as the pipe stays empty.
        if not os.path.isfile(path):
            logger.debug("skipping non-regular batch output: %s", path)
            continue
        try:
            with open(path, "r", errors="replace") as handle:
                # Bounded on the read itself rather than on a stat that a
                # pipe, a device, or a file still being written can under-report.
                text = handle.read(_MAX_SCAN_BYTES + 1)
        except OSError:
            continue
        if len(text) > _MAX_SCAN_BYTES:
            logger.debug("skipping oversized batch output: %s", path)
            continue
        matched = _matching_lines(text)
        if not matched:
            continue
        # A record that cannot be placed in time cannot be attributed to a
        # cycle, and attributing it to the wrong one is worse than missing it.
        if not claim.claims(_record_time(text, path)):
            continue
        for number, text_line in matched:
            if len(lines) >= _MAX_LINES:
                omitted += 1
                continue
            lines.append(
                SiblingLine(
                    origin=os.path.join("slurm_out", name),
                    origin_line=number,
                    text=text_line,
                )
            )

    if not lines:
        return None
    return SiblingEvidence(heading=_HEADING, lines=tuple(lines), omitted=omitted)


def probe(log_path: str, *, allowed_root: str | None = None) -> SiblingEvidence | None:
    """The host-OOM probe, in the shape ``sibling_evidence`` expects."""

    return host_oom_evidence(log_path, allowed_root=allowed_root)
