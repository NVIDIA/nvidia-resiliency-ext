# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Slurm's cancellation markers, read from the batch output beside the log."""

from __future__ import annotations

import datetime
import json
import os
import time

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.infrastructure.log_source import LocalLogSource
from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import (
    MVP_SIGNATURES,
    match_registry,
)
from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot
from nvidia_resiliency_ext.attribution.restart_agent.models import (
    AttemptFailureFacts,
    AttemptFailureFactsSource,
    FaultOutcome,
    HistoryIdentityKind,
)
from nvidia_resiliency_ext.services.attrsvc import scheduler_cancellation
from nvidia_resiliency_ext.services.attrsvc.sibling_evidence import (
    collect,
    local_timestamp,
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
    """The marker's wall clock, as a cluster running UTC would write it.

    Nothing reads it back as a time - the marker states no offset, so it is
    not placeable - but writing it in a fixed zone keeps these fixtures the
    same text wherever the suite runs.
    """

    return datetime.datetime.fromtimestamp(at, tz=datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S"
    )


def _stamp(at: float) -> str:
    """A stepd line prefix, in the node's own local time and with no offset.

    Read against another stamp from the same file it is exact, which is why
    a stamped line can be placed and a bare one cannot.
    """

    return datetime.datetime.fromtimestamp(at, tz=datetime.timezone.utc).strftime(
        "[%b %d %H:%M:%S.%f 12345]"
    )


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
    """One cycle log, with the bounds the launcher records beside it.

    A cycle is placed by what the launcher wrote in cycle_infos rather than by
    when the file was last written, so a fixture without one describes a run
    that cannot happen and the probe correctly declines to read it.
    """

    path = logs / f"run_{JOB}_date_26-11-22_time_16-00-00_cycle{cycle}.log"
    path.write_text(text)
    os.utime(path, (mtime, mtime))

    infos = logs.parent / "nvrx" / JOB / "cycle_infos"
    infos.mkdir(parents=True, exist_ok=True)
    # A cycle begins when the one before it ended, so cycles written close
    # together abut rather than overlap, the way the launcher records them.
    started = max([mtime - CYCLE, *(end for end in _recorded_ends(infos) if end <= mtime)])
    (infos / f"cycle_info.{JOB}.0.{cycle}").write_text(
        json.dumps(
            {
                "job_id": JOB,
                "cycle_number": cycle,
                "cycle_start_time": _utc(started),
                "cycle_end_time": _utc(mtime),
                "cycle_log_file": str(path),
            }
        )
    )
    return str(path)


def _recorded_ends(infos) -> list[float]:
    return [
        datetime.datetime.strptime(
            json.loads(info.read_text())["cycle_end_time"], "%Y-%m-%dT%H:%M:%S.%f%z"
        ).timestamp()
        for info in infos.iterdir()
    ]


def _utc(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime(epoch))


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
    rendered = [line.text for line in found.lines]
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
    tally = next(line for line in (line.text for line in found.lines) if "batch outputs" in line)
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
    tally = next(line for line in (line.text for line in found.lines) if "batch outputs" in line)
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
    tally = next(line for line in (line.text for line in found.lines) if "batch outputs" in line)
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
    tally = next(line for line in (line.text for line in found.lines) if "batch outputs" in line)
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


# --- identity for a primary that is not in this log -----------------------


def test_a_sourced_primary_can_carry_a_root_identity():
    """Review on #540: a root identity demanded an application-log line.

    A record the scheduler wrote has no line in the log being analyzed and
    never will - that is the whole reason it is cited by file and line inside
    that file. Requiring ``primary_line`` made the identity unsatisfiable for
    every sibling primary, so building the attempt facts raised rather than
    attributing the run. It is reachable from the host-OOM kill alone, which
    is a root candidate with no line of its own.
    """

    facts = AttemptFailureFacts(
        source=AttemptFailureFactsSource.L0_DETERMINISTIC,
        identity_kind=HistoryIdentityKind.ROOT.value,
        root_fingerprint="root-abc",
        root_fingerprint_source="l0_registry",
        fault_outcome=FaultOutcome.TERMINAL.value,
        primary_line=None,
        primary_source="slurm_out/slurm-2200100_0.out",
        primary_source_line=578,
    )

    assert facts.primary_line is None
    assert facts.primary_source_line == 578


def test_a_primary_that_is_nowhere_is_still_refused():
    """Relaxing the rule must not accept a root that cannot be looked up at
    all; a guard that never fires would hide the next missing coordinate."""

    with pytest.raises(ValueError, match="located primary"):
        AttemptFailureFacts(
            source=AttemptFailureFactsSource.L0_DETERMINISTIC,
            identity_kind=HistoryIdentityKind.ROOT.value,
            root_fingerprint="root-abc",
            root_fingerprint_source="l0_registry",
            fault_outcome=FaultOutcome.TERMINAL.value,
            primary_line=None,
        )


# --- what the ordering can read ------------------------------------------


def test_a_bare_cancellation_marker_carries_a_readable_time():
    """Review on #542: ordering decides whether the stop preceded the
    teardown, and a marker with no readable time sorts after every line in
    the log - so a run stopped from outside still reads as ending on whatever
    its ranks reported while going down.

    slurmstepd usually prefixes its own bracketed stamp, which is why this
    went unseen; the marker's own time is the one that is always there.
    """

    bare = (
        "slurmstepd: *** JOB 2200100 ON node0001 CANCELLED AT "
        "2026-11-22T17:18:27 DUE TO SIGNAL Terminated ***"
    )

    assert local_timestamp(bare) is not None


def test_a_date_that_is_not_a_timestamp_is_not_read_as_one():
    """The shape is anchored to the marker rather than matching any date, or
    a run name or path carrying one would be read as the moment of writing."""

    assert local_timestamp("/logs/run_date_2026-11-22T17-18-27/train.log") is None


def test_the_probe_says_what_it_found_before_its_lines(experiment):
    """Review on #540: separating the streams left every probe setting a
    heading that nothing read. Without it the rows are bare text from an
    unfamiliar file, with nothing saying what kind of thing they are."""

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 0, at=BASE + CYCLE - 30, all_tasks=True)

    carried = collect(cycle, (lambda path: scheduler_cancellation.probe(path),))

    assert carried
    assert carried[0].text.startswith("---")
    # It describes the file rather than sitting in it.
    assert carried[0].source_line is None


def test_a_cancellation_whose_cleanup_outlasts_the_cycle_is_dropped(experiment):
    """Review on #542: the stated limit, held in place by a test.

    A batch output keeps growing after the step is cancelled - cleanup, an
    epilogue - so a marker carrying no stepd stamp is placed at the file's
    last write, which can be past the end of the cycle it stopped. The
    marker does state a wall clock, but with no offset and no way to learn
    the zone from the file, and reading it in a guessed zone moves
    cancellations into neighbouring cycles. So this one is dropped rather
    than placed: the cycle loses evidence it had, and no cycle is told it
    was cancelled when it was not.
    """

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    path = slurm_out / f"slurm-{JOB}_0.out"
    path.write_text(
        _output(at=BASE + CYCLE - 30, task=0, all_tasks=True)
        + "srun: cleaning up stray processes\n"
    )
    # Minutes, which is what cleanup actually takes - and still past the
    # end of the cycle, which is all it takes to lose the cancellation.
    late = BASE + CYCLE + 240
    os.utime(path, (late, late))

    assert scheduler_cancellation.cancellation_evidence(cycle) is None


def test_a_stamped_marker_is_placed_by_the_files_own_clock(experiment):
    """What the limit above does not cost: an output whose lines carry
    stepd stamps places its marker by the gap back from the close, which is
    one node's clock measured against itself and so needs no zone at all.
    Cleanup running past the end of the cycle costs nothing there.
    """

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    path = slurm_out / f"slurm-{JOB}_0.out"
    cancelled_at = BASE + CYCLE - 30
    late = BASE + CYCLE + 240
    path.write_text(
        f"{_stamp(cancelled_at)} {_cancelled(cancelled_at, 0)}\n"
        f"Cancelling all remaining tasks of {JOB}.\n"
        f"{_stamp(late)} srun: cleaning up stray processes\n"
    )
    os.utime(path, (late, late))

    found = scheduler_cancellation.cancellation_evidence(cycle)

    assert found is not None
    assert any("CANCELLED AT" in line.text for line in found.lines)


def test_a_step_torn_down_by_a_failed_task_is_not_a_cancellation_to_the_registry():
    """Review on #542: the probe refuses these reasons, but the row is also
    reached directly when the marker is in the application log.

    slurm closes a step with the same marker however it ended. "TASK
    FAILURE" is the teardown that follows something failing - the fault is
    in the log and ordinary analysis has it - and "NODE FAILURE" is
    category 2. Either one matching here reports an outside stop that never
    happened.
    """

    def cancelled_by_registry(line: str) -> bool:
        return "scheduler_cancellation_marker" in {row.registry_id for row in match_registry(line)}

    stopped = (
        f"*** JOB {JOB} ON node0001-T01 CANCELLED AT {_iso(BASE)} DUE TO SIGNAL Terminated ***"
    )
    task_failed = (
        f"*** STEP {JOB}.0 ON node0001-T01 CANCELLED AT {_iso(BASE)} DUE TO TASK FAILURE ***"
    )
    node_failed = (
        f"*** STEP {JOB}.0 ON node0001-T01 CANCELLED AT {_iso(BASE)} DUE TO NODE FAILURE ***"
    )

    assert cancelled_by_registry(stopped)
    assert not cancelled_by_registry(task_failed)
    assert not cancelled_by_registry(node_failed)
    # A marker with no stated reason is still an outside stop: scancel's
    # default signal states none.
    assert cancelled_by_registry(f"*** JOB {JOB} ON node0001-T01 CANCELLED AT {_iso(BASE)} ***")
