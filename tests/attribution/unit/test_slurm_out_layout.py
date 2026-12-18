# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``logs/`` and ``slurm_out/`` are not always siblings.

A run may file its application logs a level or two inside the experiment -
``<experiment>/benchmark/logs`` - while slurm keeps writing to
``<experiment>/slurm_out``. Assuming exactly one level between them reported a
cancelled cycle as having no scheduler evidence at all: 195 batch outputs sat
one directory above where the probe looked, every one of them carrying the
marker that explained the cycle.
"""

from nvidia_resiliency_ext.services.attrsvc.slurm_out import output_dir


def _layout(tmp_path, logs_relative, with_slurm_out_at=None):
    logs = tmp_path / "myexperiment" / logs_relative
    logs.mkdir(parents=True)
    log = logs / "run_7000001_date_26-01-01_time_00-00-00_cycle0.log"
    log.write_text("x\n")
    if with_slurm_out_at is not None:
        (tmp_path / "myexperiment" / with_slurm_out_at).mkdir(parents=True, exist_ok=True)
    return str(log)


def test_logs_beside_slurm_out_is_still_found(tmp_path):
    log = _layout(tmp_path, "logs", with_slurm_out_at="slurm_out")

    assert output_dir(log) == str(tmp_path / "myexperiment" / "slurm_out")


def test_logs_nested_deeper_than_slurm_out_is_found_too(tmp_path):
    """The case that was reported as having no scheduler evidence."""

    log = _layout(tmp_path, "benchmark/logs", with_slurm_out_at="slurm_out")

    assert output_dir(log) == str(tmp_path / "myexperiment" / "slurm_out")


def test_the_nearest_slurm_out_wins(tmp_path):
    """A run with its own batch output keeps it, rather than the root's."""

    log = _layout(tmp_path, "benchmark/logs", with_slurm_out_at="slurm_out")
    (tmp_path / "myexperiment" / "benchmark" / "slurm_out").mkdir(parents=True)

    assert output_dir(log) == str(tmp_path / "myexperiment" / "benchmark" / "slurm_out")


def test_no_slurm_out_anywhere_falls_back_to_the_conventional_place(tmp_path):
    """A miss has to stay a miss, not walk up into an unrelated tree."""

    log = _layout(tmp_path, "benchmark/logs")

    assert output_dir(log) == str(tmp_path / "myexperiment" / "benchmark" / "slurm_out")
