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

import logging
import os
import re

from nvidia_resiliency_ext.attribution.path_utils import path_is_under_allowed_root

from .sibling_evidence import SiblingEvidence, SiblingLine, cycle_job_id, cycle_number

logger = logging.getLogger(__name__)

_SECTION_TIMEOUT_TEMPLATE = (
    r"\[Cycle {cycle}\] Section '(?P<section>[^']+)' has been open for "
    r"(?P<open_for>[\d.]+) seconds\. Timeout is (?P<timeout>[\d.]+) seconds"
)

_KILLED_RE = re.compile(r"Rank monitor sent SIGCONT then SIGKILL to the rank", re.IGNORECASE)

#: The launcher's own line prefix, which names the host and the rank that
#: wrote the line: ``[node0001-T15] [workload:13(1) infra:925(0)]``. Without
#: it a count of lines is not a count of ranks - one rank writes one warning
#: per expired section, and writes again on every check.
_REPORTER_RE = re.compile(r"\[(?P<node>[^\]\s]+)\]\s*\[workload:(?P<rank>\d+)")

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
    examples: list[SiblingLine] = []
    kill_examples: list[SiblingLine] = []
    reporters: set[str] = set()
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
                        killed += 1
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

    lines = [*examples, *kill_examples]
    lines.append(
        SiblingLine(
            origin="nvrx",
            origin_line=None,
            text=(
                f"{len(reporters)} ranks reported the section over its timeout in"
                f" cycle {cycle_id} ({warnings} lines, since a rank writes one per"
                f" expired section and again on every check), and the rank monitor"
                f" recorded {killed} SIGKILLs (not cycle-tagged, so they may belong"
                " to another cycle of this job)"
            ),
        )
    )
    return SiblingEvidence(
        heading=_HEADING,
        lines=tuple(lines),
        omitted=max(0, warnings + killed - len(examples) - len(kill_examples)),
    )


def probe(log_path: str, *, allowed_root: str | None = None) -> SiblingEvidence | None:
    """The section-timeout probe, in the shape ``sibling_evidence`` expects."""

    return section_timeout_evidence(log_path, allowed_root=allowed_root)
