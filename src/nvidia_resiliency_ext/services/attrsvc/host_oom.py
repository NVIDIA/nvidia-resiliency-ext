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
"""

from __future__ import annotations

import logging
import re

from .sibling_evidence import SiblingEvidence, SiblingLine, cycle_claim, cycle_job_id
from .slurm_out import read_batch_outputs

logger = logging.getLogger(__name__)

#: slurmstepd's cgroup-level statement. This is the line category 31 names,
#: and the one the L0 registry already matches as a cause confirmation.
_OOM_KILL_RE = re.compile(r"\bDetected\s+\d+\s+oom_kill events\b", re.IGNORECASE)

#: srun's per-task statement. This one names the node, which is what turns a
#: confirmation into a failure with an affected entity.
_SRUN_OOM_RE = re.compile(r"^srun: error: \S+: task \d+: Out Of Memory\s*$", re.IGNORECASE)

#: One line per OOM-killed task, and a large job can lose thirty at once.
#: Enough to show the shape without burying the log that follows it.
_MAX_LINES = 40

_HEADING = (
    "--- the scheduler's own output for this run, read from slurm_out/"
    " (not part of this log) ---"
)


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

    job_id = cycle_job_id(log_path)
    if job_id is None:
        return None
    claim = cycle_claim(log_path, allowed_root=allowed_root)
    if claim is None:
        return None

    lines: list[SiblingLine] = []
    omitted = 0
    for output in read_batch_outputs(log_path, job_id, allowed_root=allowed_root):
        matched = _matching_lines(output.text)
        if not matched:
            continue
        # The kill's own moment, rather than the file's. slurm closes a batch
        # output with the step cancellation, which reports on the kill instead
        # of being it and can come long after; placing the record by the end
        # of the file would place it that much too late. The file's last write
        # is the fallback for a record carrying no stamp of its own.
        at = output.closed_at
        for _, text_line in matched:
            stamped = output.instant_of(text_line)
            if stamped is not None:
                at = stamped
                break
        # A record that cannot be placed in time cannot be attributed to a
        # cycle, and attributing it to the wrong one is worse than missing it.
        if not claim.claims(at):
            continue
        for number, text_line in matched:
            if len(lines) >= _MAX_LINES:
                omitted += 1
                continue
            lines.append(SiblingLine(origin=output.origin, origin_line=number, text=text_line))

    if not lines:
        return None
    return SiblingEvidence(heading=_HEADING, lines=tuple(lines), omitted=omitted)


def probe(log_path: str, *, allowed_root: str | None = None) -> SiblingEvidence | None:
    """The host-OOM probe, in the shape ``sibling_evidence`` expects."""

    return host_oom_evidence(log_path, allowed_root=allowed_root)
