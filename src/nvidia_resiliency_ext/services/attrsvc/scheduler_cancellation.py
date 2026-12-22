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

A third fact cannot be read from the file at all, and is a stated limit
rather than a guess: *when*. The marker's own wall clock carries no offset,
and nothing in the batch output says which zone slurm wrote it in, so a
marker that carries no stepd stamp is placed at the file's last write and
lost if cleanup outlasted the cycle. See ``cancellation_evidence``.
"""

from __future__ import annotations

import re

from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import SCHEDULER_CANCELLATION_RE

from .sibling_evidence import SiblingEvidence, SiblingLine, cycle_claim, cycle_job_id
from .slurm_out import batch_output_names, read_batch_outputs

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
    """Does this marker record a stop from outside the run?

    The same rule the L0 registry applies to the marker when it lands in the
    application log, rather than a second copy of it here: which lines are
    cancellations is a property of the line, not of the file it was read
    from.
    """

    return SCHEDULER_CANCELLATION_RE.search(line) is not None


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
    claim = cycle_claim(log_path, allowed_root=allowed_root)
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
        # The marker's own moment where the file's clock gives one, the
        # file's last write otherwise. ``instant_of`` is a distance back
        # from the close measured against another stepd stamp in the same
        # file, so it needs no zone and cannot be read in the wrong one.
        #
        # The limit, stated rather than worked around: a marker carrying no
        # stepd stamp is placed at the close, and a batch output keeps being
        # written after the step goes down - cleanup, an epilogue. Where
        # that outlasts the cycle, the cancellation falls outside it and is
        # dropped. The marker does state a wall clock of its own, but with
        # no offset, and the zone it was written in is not knowable from the
        # file; reading it in the service's own zone, or in a configured
        # guess at the cluster's, moves cancellations into neighbouring
        # cycles, which is worse than losing them. Dropping is the safe
        # direction, and closing the gap properly means asking slurm for the
        # time rather than parsing it.
        at = output.closed_at
        for _, text in marked:
            stamped = output.instant_of(text)
            if stamped is not None:
                at = stamped
                break
        if not claim.claims(at):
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
