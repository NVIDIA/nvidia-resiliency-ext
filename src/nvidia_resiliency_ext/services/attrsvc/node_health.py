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

A refusal is placed in the cycle whose batch output closed nearest to it,
the same way the other probes place what they read. That holds here because
a refused node aborts its task at once: the exit, the task failure and the
step coming down follow within seconds, so the output that carries the
refusal is the output that ended.

Not every one of these is a node fault, and the one that is not is the most
common by a wide margin. "Received signal N during rendezvous" is the
process being terminated while it waits - a teardown artifact of whatever
actually stopped the run - and reporting it as a failed health check would
blame the node for being killed. "Excluded by scheduler state" is the
scheduler withdrawing a segment, which is not a fault either. Only the
checks that found something wrong with the node are reported.
"""

from __future__ import annotations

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
    r"\bNode\s+\S+\s+(?:is unhealthy|has an unhealthy \w+|has unhealthy [\w ]+)",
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
    claim = cycle_claim(log_path)
    if claim is None:
        return None

    lines: list[SiblingLine] = []
    rejected = 0
    omitted = 0
    for output in read_batch_outputs(log_path, job_id, allowed_root=allowed_root):
        marked, faults = _marked_lines(output.text)
        if not faults:
            continue
        if not claim.claims(output.closed_at):
            continue
        rejected += faults
        for number, text in marked:
            if len(lines) >= _MAX_LINES:
                omitted += 1
                continue
            lines.append(SiblingLine(origin=output.origin, origin_line=number, text=text))

    if not lines:
        return None
    lines.append(
        SiblingLine(
            origin="slurm_out",
            origin_line=None,
            text=(
                f"the launcher's health check refused a node {rejected} time(s) in this"
                " cycle; a refused node does not join the rendezvous, so the ranks that"
                " did start lose their peers"
            ),
        )
    )
    return SiblingEvidence(heading=_HEADING, lines=tuple(lines), omitted=omitted)


def probe(log_path: str, *, allowed_root: str | None = None) -> SiblingEvidence | None:
    """The node-health probe, in the shape ``sibling_evidence`` expects."""

    return node_health_evidence(log_path, allowed_root=allowed_root)
