# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Slurm's cancellation markers, read from the batch output beside the log."""

from __future__ import annotations

import datetime
import os

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.infrastructure.log_source import LocalLogSource
from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import MVP_SIGNATURES
from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot
from nvidia_resiliency_ext.services.attrsvc import scheduler_cancellation
from nvidia_resiliency_ext.services.attrsvc.sibling_evidence import (
    sibling_evidence_log_source_factory,
)

JOB = "2200100"
BASE = datetime.datetime(2026, 11, 22, 16, 0, 0).timestamp()
CYCLE = 600.0

#: What the application log holds when a run is cancelled: healthy work, then
#: whichever thread was mid-handoff reporting its peer gone.
APP_LOG = (
    "\n".join(
        [
            "[2026-11-22 16:05:00] iteration      900/  10000 | loss 1.9",
            " 12: [rank12] dataloader worker exited unexpectedly",
            " 12: RuntimeError: DataLoader worker (pid 4242) is killed by signal: Terminated",
        ]
    )
    + "\n"
)


def _iso(at: float) -> str:
    return datetime.datetime.fromtimestamp(at).strftime("%Y-%m-%dT%H:%M:%S")


def _cancelled(at: float, task: int) -> str:
    return (
        f"slurmstepd: *** JOB {JOB} ON node00{task:02d}-T01 CANCELLED AT {_iso(at)}"
        " DUE TO SIGNAL Terminated ***"
    )


def _output(
    *,
    at: float,
    task: int,
    cancelled: bool = True,
    all_tasks: bool = False,
    task0_exit_first: bool | None = None,
) -> str:
    body = ["srun: lua: Checking requeue policy with options:", "  0: training started"]
    if task0_exit_first is True:
        body.append("Task 0 exiting (rc=0)")
    if cancelled:
        body.append(_cancelled(at, task))
    if task0_exit_first is False:
        body.append("Task 0 exiting (rc=15)")
    if all_tasks:
        body.append(f"Cancelling all remaining tasks of {JOB}.")
    # The closing marker is what places the output in a cycle. slurm writes
    # it however the step ended, so an output that was not cancelled closes
    # with the reason a failed step closes with.
    reason = "SIGNAL Terminated" if cancelled else "TASK FAILURE"
    body.append(
        f"slurmstepd: *** STEP {JOB}.0 ON node0001-T01 CANCELLED AT {_iso(at)}"
        f" DUE TO {reason} ***"
    )
    return "\n".join(body) + "\n"


@pytest.fixture
def experiment(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "slurm_out").mkdir()
    return tmp_path, tmp_path / "logs", tmp_path / "slurm_out"


def _cycle_log(logs, cycle: int, *, mtime: float, text: str = APP_LOG) -> str:
    path = logs / f"run_{JOB}_date_26-11-22_time_16-00-00_cycle{cycle}.log"
    path.write_text(text)
    os.utime(path, (mtime, mtime))
    return str(path)


def _batch_output(slurm_out, task: int, *, at: float, **kwargs) -> str:
    path = slurm_out / f"slurm-{JOB}_{task}.out"
    path.write_text(_output(at=at, task=task, **kwargs))
    os.utime(path, (at, at))
    return str(path)


def test_the_markers_and_the_tally_are_both_reported(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    for task in range(4):
        _batch_output(slurm_out, task, at=BASE + CYCLE - 30, all_tasks=(task == 0))

    found = scheduler_cancellation.cancellation_evidence(cycle)
    assert found is not None
    rendered = found.rendered()
    assert any("CANCELLED AT" in line for line in rendered)
    tally = next(line for line in rendered if "batch outputs" in line)
    assert "4 of 4 batch outputs" in tally
    assert "cancelling all remaining tasks" in tally


def test_one_cancelled_spare_is_reported_as_one_of_many(experiment):
    """A cold spare going down is not the job going down, and the tally says so."""

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 0, at=BASE + CYCLE - 30)
    for task in range(1, 8):
        _batch_output(slurm_out, task, at=BASE + CYCLE - 30, cancelled=False)

    found = scheduler_cancellation.cancellation_evidence(cycle)
    assert found is not None
    tally = next(line for line in found.rendered() if "batch outputs" in line)
    assert "1 of 8 batch outputs" in tally
    assert "no job-wide cancellation" in tally


def test_task_zero_comes_first_so_its_ordering_can_be_read(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    # Named so that sorting by file name would put a peer first.
    _batch_output(slurm_out, 1, at=BASE + CYCLE - 30)
    _batch_output(slurm_out, 0, at=BASE + CYCLE - 30, task0_exit_first=False)

    lines = scheduler_cancellation.cancellation_evidence(cycle).lines
    assert lines[0].origin.endswith(f"slurm-{JOB}_0.out")
    task0 = [line for line in lines if line.origin.endswith(f"slurm-{JOB}_0.out")]
    # In file order: cancelled, then exiting. The stop came from outside.
    assert "CANCELLED AT" in task0[0].text
    assert "Task 0 exiting" in task0[1].text


def test_the_trap_ordering_is_preserved_when_task_zero_exited_first(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 0, at=BASE + CYCLE - 30, task0_exit_first=True)

    lines = scheduler_cancellation.cancellation_evidence(cycle).lines
    assert "Task 0 exiting" in lines[0].text
    assert "CANCELLED AT" in lines[1].text


def test_a_cancellation_from_another_cycle_is_not_borrowed(experiment):
    _, logs, slurm_out = experiment
    _cycle_log(logs, 0, mtime=BASE)
    second = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 0, at=BASE - CYCLE)

    assert scheduler_cancellation.cancellation_evidence(second) is None


def test_an_output_with_no_cancellation_contributes_nothing(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    path = slurm_out / f"slurm-{JOB}_0.out"
    path.write_text("  0: training started\nTask 0 exiting (rc=0)\n")
    os.utime(path, (BASE + CYCLE - 30,) * 2)

    assert scheduler_cancellation.cancellation_evidence(cycle) is None


def test_another_jobs_output_does_not_vote(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    other = slurm_out / f"slurm-{JOB}0_3.out"
    other.write_text(_output(at=BASE + CYCLE - 30, task=3))
    os.utime(other, (BASE + CYCLE - 30,) * 2)

    assert scheduler_cancellation.cancellation_evidence(cycle) is None


def test_a_missing_directory_costs_nothing(tmp_path):
    (tmp_path / "logs").mkdir()
    cycle = _cycle_log(tmp_path / "logs", 0, mtime=BASE + CYCLE)

    assert scheduler_cancellation.cancellation_evidence(cycle) is None


def test_an_output_outside_the_allowed_root_is_not_read(experiment):
    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 0, at=BASE + CYCLE - 30)

    assert scheduler_cancellation.cancellation_evidence(cycle, allowed_root=str(base))
    assert scheduler_cancellation.cancellation_evidence(cycle, allowed_root="/nonexistent") is None


def test_a_large_array_is_sampled_and_the_remainder_reported(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    for task in range(40):
        _batch_output(slurm_out, task, at=BASE + CYCLE - 30)

    found = scheduler_cancellation.cancellation_evidence(cycle)
    assert len(found.lines) == scheduler_cancellation._MAX_LINES + 1  # markers plus the tally
    assert found.omitted > 0
    tally = next(line for line in found.rendered() if "batch outputs" in line)
    assert "40 of 40 batch outputs" in tally


def test_l0_reads_the_appended_markers_as_a_scheduler_cancellation(experiment):
    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    for task in range(3):
        _batch_output(slurm_out, task, at=BASE + CYCLE - 30, all_tasks=(task == 0))

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda path: scheduler_cancellation.probe(path, allowed_root=str(base)),),
    )
    bundle = finalize_log_snapshot(factory(cycle).snapshot()).bundle
    matched = {evidence.registry_id for evidence in bundle.registry_matches}

    assert "scheduler_cancellation_marker" in matched

    # On its own the log offers only the dataloader worker that noticed.
    alone = finalize_log_snapshot(LocalLogSource(cycle).snapshot()).bundle
    assert "scheduler_cancellation_marker" not in {e.registry_id for e in alone.registry_matches}


def test_the_registry_matches_the_appended_marker():
    rows = {row.registry_id: row for row in MVP_SIGNATURES}
    marker = f"[slurm_out/slurm-{JOB}_0.out:4] {_cancelled(BASE, 1)}"

    assert rows["scheduler_cancellation_marker"].pattern.search(marker)


def test_a_step_torn_down_by_a_failed_task_is_not_a_cancellation(experiment):
    """slurm closes a failed step with the same marker, for a different reason.

    Appending it would argue against the fault the log already holds.
    """

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    for task in range(3):
        _batch_output(slurm_out, task, at=BASE + CYCLE - 30, cancelled=False)

    assert scheduler_cancellation.cancellation_evidence(cycle) is None


def test_a_node_failure_is_left_to_its_own_category(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    path = slurm_out / f"slurm-{JOB}_0.out"
    path.write_text(
        f"slurmstepd: *** JOB {JOB} ON node0001-T01 CANCELLED AT {_iso(BASE + CYCLE - 30)}"
        " DUE TO NODE FAILURE ***\n"
    )
    os.utime(path, (BASE + CYCLE - 30,) * 2)

    assert scheduler_cancellation.cancellation_evidence(cycle) is None


def test_a_time_limit_is_a_cancellation_this_reports(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    path = slurm_out / f"slurm-{JOB}_0.out"
    path.write_text(
        f"slurmstepd: *** JOB {JOB} ON node0001-T01 CANCELLED AT {_iso(BASE + CYCLE - 30)}"
        " DUE TO TIME LIMIT ***\n"
    )
    os.utime(path, (BASE + CYCLE - 30,) * 2)

    found = scheduler_cancellation.cancellation_evidence(cycle)
    assert found is not None
    assert "TIME LIMIT" in found.lines[0].text


def test_task_zero_exiting_first_is_reported_even_though_it_was_not_cancelled(experiment):
    """The trap case: task 0 ends, its trap cancels the peers.

    Task 0 carries no cancellation marker of its own there, and dropping its
    output would hide the ordering that says the run ended on its own terms.
    """

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    path = slurm_out / f"slurm-{JOB}_0.out"
    path.write_text(
        "  0: training started\n"
        "Task 0 exiting (rc=0)\n"
        f"Cancelling all remaining tasks of {JOB}.\n"
        f"slurmstepd: *** STEP {JOB}.0 ON node0001-T01 CANCELLED AT"
        f" {_iso(BASE + CYCLE - 30)} DUE TO TASK FAILURE ***\n"
    )
    os.utime(path, (BASE + CYCLE - 30,) * 2)
    for task in range(1, 4):
        _batch_output(slurm_out, task, at=BASE + CYCLE - 30)

    found = scheduler_cancellation.cancellation_evidence(cycle)
    assert found is not None
    task0 = [line for line in found.lines if line.origin.endswith(f"slurm-{JOB}_0.out")]
    assert task0, "task 0's output must survive so its ordering can be read"
    assert "Task 0 exiting" in task0[0].text
    assert found.lines[0] is task0[0], "task 0 still comes first"
    # Only the peers were cancelled, and the tally says so.
    tally = next(line for line in found.rendered() if "batch outputs" in line)
    assert "3 of 4 batch outputs" in tally


def test_the_array_wording_is_recognised(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    path = slurm_out / f"slurm-{JOB}_0.out"
    path.write_text(
        _cancelled(BASE + CYCLE - 30, 1) + "\n"
        f"Cancelling all remaining tasks of array {JOB}.\n"
        f"slurmstepd: *** STEP {JOB}.0 ON node0001-T01 CANCELLED AT"
        f" {_iso(BASE + CYCLE - 30)} DUE TO SIGNAL Terminated ***\n"
    )
    os.utime(path, (BASE + CYCLE - 30,) * 2)

    found = scheduler_cancellation.cancellation_evidence(cycle)
    tally = next(line for line in found.rendered() if "batch outputs" in line)
    assert "cancelling all remaining tasks of the array" in tally


def test_category_41_defers_to_the_categories_that_outrank_it():
    """Every cat-41 alert ever sent was re-analysed: 11 of 15 were something else.

    Nine were scheduler cancellations, three were accelerator faults, and two
    were genuine. So the category stays, but only as the last thing to reach
    for, and it names the records that outrank it rather than arguing with
    each category in turn.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l1.categories import category_by_id

    description = category_by_id(41).description

    assert description.startswith("Last resort")
    for outranking in (
        "cancellation marker",
        "oom_kill record",
        "refused as unhealthy",
        "section timeout",
        "rank-monitor kill",
        "worker exit code",
    ):
        assert outranking in description, outranking
    # It yields to the vaguer answer rather than claiming a mechanism it cannot show.
    assert "prefer cat 3" in description

    # The rule that keeps a software fault out of the hardware category lives
    # with the hardware category, which is what it is about.
    hardware = category_by_id(7).description
    assert "A bare c10::AcceleratorError is not enough" in hardware
    assert "cat 30" in hardware
    assert "peer-access failure" in hardware
