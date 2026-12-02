# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reaching the batch output slurm writes beside a run's application log.

Reading it poses two problems that have nothing to do with which marker is
being looked for: finding the files that belong to this job rather than to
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
        loses the mtime.
        """

        match = _STEP_CLOSED_RE.search(self.text)
        if match is not None:
            try:
                return datetime.datetime.strptime(
                    match.group("iso"), "%Y-%m-%dT%H:%M:%S"
                ).timestamp()
            except ValueError:
                pass
        try:
            return os.path.getmtime(self.path)
        except OSError:
            return None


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
