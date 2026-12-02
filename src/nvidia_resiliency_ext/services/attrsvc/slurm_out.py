# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reaching the batch output slurm writes beside a run's application log.

Two probes read this directory for different markers - the OOM killer's
record, and the scheduler's own cancellation. Reading it poses two problems
that have nothing to do with which marker is being looked for: finding the files that belong to this job rather than to
every other job sharing the directory, and placing what they hold in the
cycle the application log under analysis covers. Both are solved here, once,
so that a probe is only the pattern it looks for.
"""

from __future__ import annotations

import datetime
import logging
import os
import re
from dataclasses import dataclass
from typing import Iterator

from nvidia_resiliency_ext.attribution.path_utils import path_is_under_allowed_root

logger = logging.getLogger(__name__)

#: ``slurm-<job>_<task>.out``, anchored on both sides: a prefix match would
#: let job 70 vote on job 7, and one directory holds every job in the
#: experiment.
_OUTPUT_NAME_RE_TEMPLATE = r"^slurm-{job}(?:_(?P<task>\d+))?\.out$"

#: The step's closing marker carries a full timestamp, which is what places
#: the output in a cycle. The OOM and cancellation markers beside it carry
#: either a year-less timestamp or none at all.
_STEP_CLOSED_RE = re.compile(r"CANCELLED AT (?P<iso>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")

#: Batch outputs for these runs are kilobytes. A larger one is skipped rather
#: than partially scanned, so a reported line number is always a real one.
MAX_SCAN_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class BatchOutput:
    """One attempt's batch output, already read."""

    name: str
    path: str
    task: str | None
    text: str

    @property
    def origin(self) -> str:
        """How the file is named in evidence, relative to the experiment."""

        return os.path.join("slurm_out", self.name)

    @property
    def closed_at(self) -> float | None:
        """When the step this output belongs to ended, or ``None``.

        The step's closing marker is preferred over the file's modification
        time, because a copied or restored directory keeps the marker and
        loses the mtime. The marker carries no UTC offset, though, and slurm
        writes it in the cluster's local time: reading it as the reader's own
        local time puts it hours away from the mtime it is compared against,
        and every line is then refused as belonging to no cycle. That is
        invisible on a host set to the cluster's timezone and total inside a
        container, which runs UTC.

        So the marker is anchored to the file it came from: of the whole-hour
        offsets, the one that places the marker nearest the mtime is the one
        the cluster was writing in. The marker keeps its precision, and the
        result no longer depends on the reader's timezone.
        """

        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            mtime = None

        match = _STEP_CLOSED_RE.search(self.text)
        if match is not None:
            try:
                naive = datetime.datetime.strptime(match.group("iso"), "%Y-%m-%dT%H:%M:%S")
            except ValueError:
                naive = None
            if naive is not None:
                if mtime is not None:
                    as_utc = naive.replace(tzinfo=datetime.timezone.utc).timestamp()
                    # Offsets run to 14 hours either side of UTC, and slurm
                    # closes a step within seconds of its last write, so a gap
                    # that rounds to a whole hour in that range is the
                    # cluster's offset rather than a difference in when.
                    delta = as_utc - mtime
                    offset = round(delta / 3600.0)
                    # A timezone is a whole number of hours and slurm closes a
                    # step within seconds of its last write, so the gap has to
                    # land *on* the hour to be read as an offset. A tree whose
                    # mtimes were rewritten hours away does not, and keeps the
                    # marker rather than having it quietly moved.
                    if abs(offset) <= 14 and abs(delta - offset * 3600.0) <= 120.0:
                        return as_utc - offset * 3600.0
                # The mtime disagrees by more than any timezone - a copied or
                # restored tree keeps the marker and loses the mtime - so the
                # marker still wins, read as this reader's local time because
                # nothing here says what else it could be.
                return naive.timestamp()
        return mtime


#: How far above ``logs/`` to look for ``slurm_out/``. A run may keep its
#: application logs a level or two inside the experiment - ``benchmark/logs``,
#: say - while slurm keeps writing to the experiment root.
MAX_OUTPUT_DIR_DEPTH = 3


def output_dir(log_path: str) -> str:
    """Where slurm writes batch output for a run whose app log is ``log_path``.

    By convention the experiment directory holds ``logs/`` beside
    ``slurm_out/``. That is a convention rather than a guarantee, which is why
    a miss falls through to ordinary analysis rather than being treated as an
    answer.

    The two are not always siblings, though: a run that files its logs under
    ``<experiment>/benchmark/logs`` still has slurm writing to
    ``<experiment>/slurm_out``. Assuming exactly one level between them read a
    cancelled cycle as having no scheduler evidence at all, so the search
    walks up until it finds a ``slurm_out`` that exists, and falls back to the
    conventional place when none does.
    """

    logs_dir = os.path.dirname(os.path.abspath(log_path))
    conventional = os.path.join(os.path.dirname(logs_dir), "slurm_out")
    candidate = logs_dir
    for _ in range(MAX_OUTPUT_DIR_DEPTH):
        parent = os.path.dirname(candidate)
        if parent == candidate:
            break
        found = os.path.join(parent, "slurm_out")
        if os.path.isdir(found):
            return found
        candidate = parent
    return conventional


def batch_output_names(
    log_path: str,
    job_id: str,
    *,
    allowed_root: str | None = None,
) -> tuple[str, ...]:
    """Every batch output belonging to this job, readable or not.

    Unreadable files stay in the list. Dropping them is what turns one
    cancelled spare into a majority of a job that was never cancelled.
    """

    directory = output_dir(log_path)
    # A symlinked slurm_out, or a symlinked output inside it, would otherwise
    # read files the request was never allowed to reach.
    if allowed_root and not path_is_under_allowed_root(directory, allowed_root):
        logger.debug("batch output directory outside the allowed root: %s", directory)
        return ()
    name_re = re.compile(_OUTPUT_NAME_RE_TEMPLATE.format(job=re.escape(job_id)))
    try:
        return tuple(sorted(name for name in os.listdir(directory) if name_re.match(name)))
    except OSError:
        return ()


def read_batch_outputs(
    log_path: str,
    job_id: str,
    *,
    allowed_root: str | None = None,
) -> Iterator[BatchOutput]:
    """Yield the batch outputs that could be read, in name order."""

    directory = output_dir(log_path)
    name_re = re.compile(_OUTPUT_NAME_RE_TEMPLATE.format(job=re.escape(job_id)))
    for name in batch_output_names(log_path, job_id, allowed_root=allowed_root):
        path = os.path.join(directory, name)
        if allowed_root and not path_is_under_allowed_root(path, allowed_root):
            continue
        # A named pipe in the output directory reports size zero, passes any
        # size check, and then blocks in open or read until something writes
        # to it. These probes run during preparation, so a block there holds
        # the analysis for as long as the pipe stays empty.
        if not os.path.isfile(path):
            logger.debug("skipping non-regular batch output: %s", path)
            continue
        try:
            with open(path, "r", errors="replace") as handle:
                # Bounded on the read itself rather than on a stat that a
                # pipe, a device, or a file still being written can
                # under-report.
                text = handle.read(MAX_SCAN_BYTES + 1)
        except OSError:
            continue
        if len(text) > MAX_SCAN_BYTES:
            logger.debug("skipping oversized batch output: %s", path)
            continue
        match = name_re.match(name)
        yield BatchOutput(
            name=name,
            path=path,
            task=match.group("task") if match else None,
            text=text,
        )
