# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reading a file beside the log as its own stream.

Some of what settles a run is never written to its log: the scheduler records
an OOM kill in its own output, the launcher records a section timeout in its
own. Those files have to be read, and the question is what to do with what
they say.

The first answer was to splice their lines into the log's own buffer, so the
rest of L0 would find them without knowing they came from elsewhere. That
works, and it costs something real: every line so added takes a number that is
a position in a buffer and exists in no file, so a citation cannot be looked
up, and placing the lines correctly needs the log's timestamps reconciled with
the other file's.

Here each file stays its own stream. Its lines keep the number they have in
the file they came from, the registry decides what they mean exactly as it
does for the log's own lines, and what joins the two streams is the evidence
rather than the text.

What this deliberately does not do is infer position. ``fault_outcome`` and
``phase`` describe where a line sits in the run's progress, which is a reading
of the log's own ordering; a line from another file has no position in it. So
those are left unset here instead of guessed, and a reader can tell the
difference between "known to be terminal" and "not a question this line can
answer".
"""

from __future__ import annotations

from dataclasses import dataclass

from ..identity import extract_gpu, extract_node, extract_rank, normalized_pattern
from ..models import CausalRole, FailureEvidence, FaultOutcome, RegistryRole
from .registry import match_registry, root_fingerprint, signature_for

#: The catch-all row: any line that looks like an exception.
_GENERIC_OBSERVED_REGISTRY_ID = "observed_exception"


@dataclass(frozen=True)
class SourceLine:
    """One line, and the file it is really in."""

    #: Relative to the experiment directory rather than absolute, so it
    #: survives a mount spelled differently on the host that reads an alert.
    source: str
    #: ``None`` for a statement about a directory rather than a line in one of
    #: its files, such as how many outputs agree with each other.
    source_line: int | None
    text: str
    #: Where this falls in the log's own ordering. Never shown - a citation
    #: names the file this line is really in - and used only so that evidence
    #: from two files can be put in the order it happened.
    order_line: int | None = None


def classify_sibling_lines(lines: tuple[SourceLine, ...]) -> tuple[FailureEvidence, ...]:
    """What the registry makes of lines read from beside the log.

    The registry stays authoritative: a probe finds lines, it does not decide
    what they mean. That is the whole reason this runs the same
    ``match_registry`` the log's own lines go through - a marker the registry
    already knows, in a file the pipeline was not previously given, should
    classify the same way it would have if the run had written it to the log.
    """

    evidence: list[FailureEvidence] = []
    for item in lines:
        rows = match_registry(item.text)
        # A line that the registry recognises specifically is not also a
        # generic one. "UnhealthyNodeException: Node <node> is unhealthy"
        # matches both the health-check row and the catch-all exception row,
        # and the catch-all is a root candidate: a refusal that the specific
        # row deliberately keeps out of the running came back in under the
        # generic name, and a cycle that trained for an hour could still be
        # blamed on the next restart's refusal. Dropping the catch-all when
        # something specific matched is what makes the specific row's own
        # role mean anything.
        if len(rows) > 1:
            rows = tuple(row for row in rows if row.registry_id != _GENERIC_OBSERVED_REGISTRY_ID)
        for row in rows:
            evidence.append(
                FailureEvidence(
                    failure_class=row.registry_id,
                    signature=signature_for(row, item.text),
                    # The same identity a registry row gets when the log
                    # itself carries the line. Without it L3 reports
                    # missing_root_fingerprint and a job being OOM-killed
                    # every cycle never accumulates against its retry budget,
                    # which is the one thing repeated host OOM has to do.
                    root_fingerprint=root_fingerprint(row, item.text),
                    root_fingerprint_source="l0_registry",
                    # Terminal because of what the record is, not where it
                    # sits: the scheduler is reporting that it killed the
                    # process. Leaving this unset reads as "unknown", and
                    # _select_primary_candidate requires a terminal or
                    # unresolved outcome - so an unset one silently
                    # disqualifies the kill from ever being the primary, which
                    # is the whole thing this evidence exists to establish.
                    fault_outcome=FaultOutcome.TERMINAL.value,
                    causal_role=_causal_role(row.role),
                    # No line in the log under analysis: that is the point.
                    line=None,
                    source=item.source,
                    source_line=item.source_line,
                    order_line=item.order_line,
                    quote=item.text,
                    # The entity the line names. srun's per-task record is
                    # the only place the killed node appears at all, which is
                    # most of why reading this file is worth doing.
                    rank=extract_rank(item.text),
                    node=extract_node(item.text),
                    gpu=extract_gpu(item.text),
                    registry_id=row.registry_id,
                    role=row.role,
                    observation_fingerprint=normalized_pattern(item.text),
                    observation_fingerprint_source="sibling_stream",
                )
            )
    return tuple(evidence)


def _causal_role(role: str) -> str:
    if role == RegistryRole.CASCADE_CANDIDATE.value:
        return CausalRole.CASCADE.value
    return CausalRole.UNKNOWN.value
