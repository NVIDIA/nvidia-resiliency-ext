# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the health check that refused a node, which the log never records.

Fault tolerance checks a node before letting it join the rendezvous. When
the check fails it raises rather than starting work, the task exits, and
slurm takes the step down. None of that is in the application log: what the
surviving ranks write is their dataloader workers going away all at once, so
analysis reads a run whose node was rejected as a multiprocessing failure.

The exception is in the batch output beside the log::

    UnhealthyNodeException: Node node0001-T16.cm.cluster_2200100_0 is unhealthy.
    srun: error: node0001-T16: task 13: Exited with exit code 1

The check runs when a node tries to *join* a rendezvous, which is after the
previous cycle has already ended. So a refusal is never what ended the cycle
it is found beside - it is what stopped the restart from starting. On the run
this was built from, the launcher recorded the failure at 01:22:44, opened
the next round a millisecond later, and the node was refused at 01:23:35:
fifty-one seconds after the cycle was already over, and on a different node
from the one the failure was detected on.

That is reported rather than hidden, because a node that fails its check
moments after a cycle died is a lead worth having. But it is reported as what
it is, with the time it happened, so a cycle that ran and then failed is not
attributed to it. Category 2 carries the rule: the refusal is the cause only
when the cycle never got started.

Not every one of these is a node fault, and the one that is not is the most
common by a wide margin. "Received signal N during rendezvous" is the
process being terminated while it waits - a teardown artifact of whatever
actually stopped the run - and reporting it as a failed health check would
blame the node for being killed. "Excluded by scheduler state" is the
scheduler withdrawing a segment, which is not a fault either. Only the
checks that found something wrong with the node are reported.
"""

from __future__ import annotations

import datetime
import logging
import re

from .sibling_evidence import SiblingEvidence, SiblingLine, cycle_claim, cycle_job_id
from .slurm_out import read_batch_outputs

logger = logging.getLogger(__name__)

#: ``UnhealthyNodeException: Node <node> has an unhealthy GPU.``
_UNHEALTHY_RE = re.compile(r"UnhealthyNodeException:\s*(?P<reason>.+?)\s*$")

#: The checks that found a fault. Everything else raising the same exception
#: is a process being stopped or a scheduler decision, not a bad node.
_NODE_FAULT_RE = re.compile(
    r"\bNode\s+\S+\s+(?:is unhealthy|has an unhealthy \w+|has unhealthy [\w ]+"
    # The storage check words its own failure differently, and a node whose
    # configured paths are unreadable is as unusable as one with a bad GPU.
    r"|has invalid or unreadable paths)",
    re.IGNORECASE,
)

#: The task exit that follows, which names the node slurm agrees was the one
#: that went. Kept beside the exception so the two can be read together.
_TASK_EXIT_RE = re.compile(r"srun: error: \S+: task \d+: Exited with exit code \d+")

#: One rejected node is enough to take the step down, and a large array
#: repeats the same message per task.
_MAX_LINES = 12

_HEADING = "--- the launcher's node health check, read from slurm_out/ (not part of this log) ---"


def _marked_lines(text: str) -> tuple[list[tuple[int, str]], int]:
    """Health-check lines worth reporting, and how many were a node fault."""

    found: list[tuple[int, str]] = []
    faults = 0
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        match = _UNHEALTHY_RE.search(stripped)
        if match is not None:
            if not _NODE_FAULT_RE.search(match.group("reason")):
                logger.debug("health check raised without a node fault: %r", match.group("reason"))
                continue
            faults += 1
            found.append((number, stripped))
            continue
        if faults and _TASK_EXIT_RE.search(stripped):
            found.append((number, stripped))
    return found, faults


def node_health_evidence(
    log_path: str,
    *,
    allowed_root: str | None = None,
) -> SiblingEvidence | None:
    """Return the health check that refused a node in this cycle, if one did.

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

    lines: list[SiblingLine] = []
    rejected = 0
    omitted = 0
    when: float | None = None
    for output in read_batch_outputs(log_path, job_id, allowed_root=allowed_root):
        marked, faults = _marked_lines(output.text)
        if not faults:
            continue
        # The refusal's own moment, not the file's. A batch output keeps
        # being written after the task exits - cleanup, an epilogue - so
        # the close moves forward and takes the refusal with it, out of the
        # cycle it belongs to and sometimes into the next one. The close is
        # the fallback for a line carrying no stamp of its own, the same
        # way the host-OOM reader treats its records.
        at = output.closed_at
        for _, text in marked:
            stamped = output.instant_of(text)
            if stamped is not None:
                at = stamped
                break
        if not claim.claims(at):
            continue
        rejected += faults
        if when is None or (at or 0) < when:
            when = at
        for number, text in marked:
            if len(lines) >= _MAX_LINES:
                omitted += 1
                continue
            lines.append(SiblingLine(origin=output.origin, origin_line=number, text=text))

    if not lines:
        return None
    stamp = (
        datetime.datetime.fromtimestamp(when).isoformat(timespec="seconds")
        if when is not None
        else "an unrecorded time"
    )
    lines.append(
        SiblingLine(
            origin="slurm_out",
            origin_line=None,
            text=(
                f"the launcher's health check refused a node {rejected} time(s) at"
                f" {stamp}, while joining the rendezvous that follows this cycle. The"
                " check runs after a cycle has ended, so this is what stopped the"
                " restart, not what ended this cycle. If this cycle completed training"
                " iterations before it failed, the cause of that failure is elsewhere"
                " and this is a later observation that the node was faulty."
            ),
        )
    )
    return SiblingEvidence(heading=_HEADING, lines=tuple(lines), omitted=omitted)


def probe(log_path: str, *, allowed_root: str | None = None) -> SiblingEvidence | None:
    """The node-health probe, in the shape ``sibling_evidence`` expects."""

    return node_health_evidence(log_path, allowed_root=allowed_root)
