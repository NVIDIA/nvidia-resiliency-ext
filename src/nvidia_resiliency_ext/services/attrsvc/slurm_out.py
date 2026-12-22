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

from .sibling_evidence import experiment_sibling_dir

logger = logging.getLogger(__name__)

#: ``slurm-<job>_<task>.out``, anchored on both sides: a prefix match would
#: let job 70 vote on job 7, and one directory holds every job in the
#: experiment.
_OUTPUT_NAME_RE_TEMPLATE = r"^slurm-{job}(?:_(?P<task>\d+))?\.out$"


#: slurmstepd stamps its lines ``[Mon DD HH:MM:SS.ffffff <pid> ...``, in the
#: node's own local time, with no year and no offset. Read as an absolute
#: time it is worthless; read against another stamp from the same file it is
#: exact, because both are the same clock.
_STAMP_RE = re.compile(
    r"\[(?P<mon>[A-Z][a-z]{2}) +(?P<day>\d{1,2}) (?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:\.(?P<fraction>\d{1,6}))?"
)

_MONTHS = {
    month: number
    for number, month in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        start=1,
    )
}

#: A gap this far across is a batch output spanning a year boundary, where
#: the year the stamps do not carry would have to be guessed. Such a record
#: is left unplaced rather than placed on a guess.
_MAX_STAMP_GAP_SECONDS = 180 * 86400


def _stamp_seconds(line: str) -> float | None:
    """A stepd stamp as a position on its own clock, in an arbitrary year.

    Only differences between two of these mean anything. The year is fixed
    rather than guessed, so that two stamps from one file stay comparable.
    """

    match = _STAMP_RE.search(line)
    if match is None:
        return None
    month = _MONTHS.get(match.group("mon"))
    if month is None:
        return None
    fraction = match.group("fraction") or ""
    try:
        return datetime.datetime(
            2001,
            month,
            int(match.group("day")),
            int(match.group("hour")),
            int(match.group("minute")),
            int(match.group("second")),
            # Kept rather than truncated, so that the gap between two stamps
            # is the gap and not the gap rounded to a second.
            int(fraction.ljust(6, "0")) if fraction else 0,
            tzinfo=datetime.timezone.utc,
        ).timestamp()
    except ValueError:
        return None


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
        """When this output was last written, or ``None``.

        The modification time, which is the only instant the file carries.
        Every timestamp written inside it is the node's local clock with no
        offset, so reading one as an absolute time read it in the reader's
        own zone instead: inside a container, which runs UTC, that put every
        record hours from the cycle it belonged to. Measured on real outputs
        the stamps sat exactly 7 hours from the mtime, the cluster's offset.

        The cost is a tree whose files were copied without their timestamps.
        There the records fall outside the cycle and are dropped, which is the
        safe direction: no evidence rather than evidence placed in the wrong
        cycle.
        """

        try:
            return os.path.getmtime(self.path)
        except OSError:
            return None

    def instant_of(self, line: str) -> float | None:
        """When one line inside this output was written, or ``None``.

        The record being placed is not the last thing in the file. slurm
        closes a batch output with the step cancellation, which reports on
        the kill rather than being it, and can come long after. Placing an
        OOM record by the file's own ending therefore places it late, by
        however long the step took to be torn down.

        So a line is placed by its own stamp, read as a distance back from
        the end of the file: the gap between this line's stamp and the last
        one in the file, subtracted from the moment the file was last
        written. Both stamps are the same node's local clock, so the gap
        between them is exact without knowing which clock that is - which is
        the whole reason not to read either of them as an absolute time.
        """

        mine = _stamp_seconds(line)
        if mine is None:
            return None
        last = None
        for text in reversed(self.text.splitlines()):
            last = _stamp_seconds(text)
            if last is not None:
                break
        closed = self.closed_at
        if last is None or closed is None:
            return None
        gap = last - mine
        if abs(gap) > _MAX_STAMP_GAP_SECONDS:
            return None
        return closed - gap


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

    return experiment_sibling_dir(log_path, "slurm_out")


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
