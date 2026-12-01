# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read slurm's own record of a cancellation the application log cannot show.

An operator cancelling a run writes nothing to the application log. The ranks
stop, and whichever thread was mid-handoff reports its peer gone, so analysis
attributes the run to that surface - a dataloader queue read, a telemetry
socket, a collective. Every one of those is a real mechanism that did not
fail, and no amount of reading the application log distinguishes them,
because the deciding fact was never written to it.

``slurmstepd`` writes it to the batch output instead::

    *** JOB 2200100 ON node0001-T01 CANCELLED AT 2026-11-22T17:18:27 DUE TO SIGNAL Terminated ***
    Cancelling all remaining tasks of 2200100.

Category 1 already describes this and already names that marker; it has
simply never been able to fire, because the marker is in a file the pipeline
was not given.

Two facts decide what the marker means, and neither can be seen from one
line, so both are carried as evidence rather than resolved here:

* **Scope.** A single array task can be cancelled - a cold spare, say -
  without the job stopping. The second line above is slurm's own job-wide
  statement, and the tally of how many of the job's outputs agree is the
  rest. Neither is visible to a reader given one file out of a hundred.
* **Intent.** Task 0 runs an EXIT trap that cancels the rest of the array on
  *every* exit, successful or not. So a marker on a peer proves only that the
  array came down, not why. Task 0's own output carries the ordering that
  does, so its lines are emitted in file order: cancelled before it exited
  means the stop came from outside, exited first means the run ended on its
  own terms and the trap took the peers with it.
"""

from __future__ import annotations

import logging
import re

from .sibling_evidence import SiblingEvidence, SiblingLine, cycle_claim, cycle_job_id
from .slurm_out import batch_output_names, read_batch_outputs

logger = logging.getLogger(__name__)

#: ``*** JOB 123 ON node CANCELLED AT 2026-11-22T17:18:27 DUE TO SIGNAL Terminated ***``
_CANCELLED_RE = re.compile(
    r"\*\*\* (?:JOB|STEP) \S+ ON \S+ CANCELLED AT \S+(?: DUE TO (?P<reason>.+?))? \*\*\*",
    re.IGNORECASE,
)

#: slurm closes a step with the same marker however it ended, so the reason is
#: what separates a run that was stopped from outside from one that stopped on
#: its own. "TASK FAILURE" is a step torn down because a rank died - the fault
#: is in the log and ordinary analysis has it. "NODE FAILURE" is category 2 and
#: a real fault. Appending either as a cancellation marker would argue against
#: the evidence rather than add to it.
_OPERATOR_REASONS = ("signal terminated", "time limit", "preemption", "preempt")

#: slurm's own closing statement that the whole array is going down.
_ALL_TASKS_RE = re.compile(r"Cancelling all remaining tasks of (?:array )?\d+", re.IGNORECASE)

#: Task 0's exit, which is what gives its cancellation marker an ordering.
_TASK0_EXIT_RE = re.compile(r"Task 0 exiting \(rc=-?\d+\)", re.IGNORECASE)

#: A hundred array tasks produce a hundred near-identical markers. Task 0's
#: come first because they carry the ordering; the rest are a sample, and the
#: tally below reports the shape of what is not shown.
_MAX_LINES = 12

_HEADING = "--- slurm's own output for this run, read from slurm_out/ (not part of this log) ---"


def _is_operator_cancellation(line: str) -> bool:
    """Does this marker record a stop from outside the run?"""

    match = _CANCELLED_RE.search(line)
    if match is None:
        return False
    reason = (match.group("reason") or "").strip().lower()
    if not reason:
        # slurm states no reason when scancel sends the default signal.
        return True
    return any(candidate in reason for candidate in _OPERATOR_REASONS)


def _marked_lines(text: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if (
            _is_operator_cancellation(stripped)
            or _ALL_TASKS_RE.search(stripped)
            or _TASK0_EXIT_RE.search(stripped)
        ):
            found.append((number, stripped))
    return found


def cancellation_evidence(
    log_path: str,
    *,
    allowed_root: str | None = None,
) -> SiblingEvidence | None:
    """Return slurm's cancellation markers for this cycle, if it has any.

    ``None`` for every other outcome, including every way of failing to look.
    A corroborating source is an improvement on reading nothing, so not
    finding one must cost nothing.
    """

    job_id = cycle_job_id(log_path)
    if job_id is None:
        return None
    claim = cycle_claim(log_path)
    if claim is None:
        return None

    # Every output that exists counts in the denominator, readable or not.
    # Dropping the ones that failed to open is what invents a majority out of
    # the files that happened to work.
    total = len(batch_output_names(log_path, job_id, allowed_root=allowed_root))
    if not total:
        return None

    task0: list[SiblingLine] = []
    peers: list[SiblingLine] = []
    cancelled = 0
    job_wide = False
    for output in read_batch_outputs(log_path, job_id, allowed_root=allowed_root):
        marked = _marked_lines(output.text)
        if not marked:
            continue
        if not claim.claims(output.closed_at):
            continue
        is_cancelled = any(_is_operator_cancellation(text) for _, text in marked)
        # Task 0's lines are kept whether or not task 0 itself was cancelled.
        # Its exit is the ordering that separates an outside stop from its own
        # exit trap taking the peers down, and dropping the output that holds
        # no cancellation marker drops exactly the case the ordering settles:
        # task 0 exited first, and the peers were cancelled by the trap.
        if not is_cancelled and output.task != "0":
            continue
        if is_cancelled:
            cancelled += 1
        if _ALL_TASKS_RE.search(output.text):
            job_wide = True
        into = task0 if output.task == "0" else peers
        for number, text in marked:
            into.append(SiblingLine(origin=output.origin, origin_line=number, text=text))

    if not cancelled:
        return None

    # Task 0 first: its ordering is the only thing that separates a stop from
    # outside from the array's own exit trap taking the peers down.
    lines = (task0 + peers)[:_MAX_LINES]
    omitted = len(task0) + len(peers) - len(lines)
    scope = (
        "slurm recorded cancelling all remaining tasks of the array"
        if job_wide
        else "slurm recorded no job-wide cancellation"
    )
    lines.append(
        SiblingLine(
            origin="slurm_out",
            origin_line=None,
            text=(
                f"{cancelled} of {total} batch outputs for job {job_id} record a"
                f" cancellation attributed to this cycle; {scope}"
            ),
        )
    )
    return SiblingEvidence(heading=_HEADING, lines=tuple(lines), omitted=omitted)


def probe(log_path: str, *, allowed_root: str | None = None) -> SiblingEvidence | None:
    """The scheduler-cancellation probe, in the shape ``sibling_evidence`` expects."""

    return cancellation_evidence(log_path, allowed_root=allowed_root)
