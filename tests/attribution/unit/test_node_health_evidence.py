# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The health check that refused a node, read from the batch output."""

from __future__ import annotations

import datetime
import json
import os
import time

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.infrastructure.log_source import LocalLogSource
from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import MVP_SIGNATURES
from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot
from nvidia_resiliency_ext.attribution.restart_agent.l1.categories import category_by_id
from nvidia_resiliency_ext.services.attrsvc import node_health
from nvidia_resiliency_ext.services.attrsvc.sibling_evidence import (
    sibling_evidence_log_source_factory,
)

JOB = "2200100"
BASE = datetime.datetime(2026, 11, 22, 1, 0, 0).timestamp()
CYCLE = 600.0

#: All the application log holds: every rank losing its workers at once.
APP_LOG = (
    "\n".join(
        [
            "[2026-11-22 01:21:54] iteration    56840/  601014 | loss 1.7",
            " 51: Exception in thread QueueThread:",
            " 51: ConnectionResetError: [Errno 104] Connection reset by peer",
            " 39: ConnectionResetError: [Errno 104] Connection reset by peer",
        ]
    )
    + "\n"
)

#: The storage check words its failure differently from the rest.
STORAGE_FAULT = f"Node node0001-T16.cm.cluster_{JOB}_0 has invalid or unreadable paths."

#: Every shape the exception really takes. Only these are node faults.
NODE_FAULTS = (
    f"Node node0001-T16.cm.cluster_{JOB}_0 is unhealthy.",
    f"Node node0001-T16.cm.cluster_{JOB}_0 has an unhealthy GPU.",
    f"Node node0001-T16.cm.cluster_{JOB}_0 has unhealthy NIC link(s).",
    STORAGE_FAULT,
)
NOT_FAULTS = (
    "Received signal 15 during rendezvous",
    "The current Slurm array task segment is excluded by scheduler state.",
)


def _iso(at: float) -> str:
    return datetime.datetime.fromtimestamp(at).strftime("%Y-%m-%dT%H:%M:%S")


def _output(*, at: float, reason: str | None, task_exit: bool = True) -> str:
    body = ["  0: training started"]
    if reason is not None:
        body += [
            " 13:   File \"/usr/local/lib/python3.12/dist-packages/nvidia_resiliency_ext"
            "/fault_tolerance/ft_rendezvous_barrier.py\", line 2680, in _run_health_check",
            " 13:     raise UnhealthyNodeException(failure_message)",
            " 13: nvidia_resiliency_ext.fault_tolerance.launcher.UnhealthyNodeException:"
            f" {reason}",
        ]
        if task_exit:
            body.append("srun: error: node0001-T16: task 13: Exited with exit code 1")
    body.append(
        f"slurmstepd: *** STEP {JOB}.1 ON node0001-T01 CANCELLED AT {_iso(at)}"
        " DUE TO TASK FAILURE ***"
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

    path = logs / f"run_{JOB}_date_26-11-21_time_18-25-40_cycle{cycle}.log"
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
    path.write_text(_output(at=at, **kwargs))
    os.utime(path, (at, at))
    return str(path)


@pytest.mark.parametrize("reason", NODE_FAULTS)
def test_a_refused_node_is_reported(experiment, reason):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 18, at=BASE + CYCLE - 30, reason=reason)

    found = node_health.node_health_evidence(cycle)
    assert found is not None
    assert any("UnhealthyNodeException" in line.text for line in found.lines)
    # The task exit names the node slurm agrees went.
    assert any("task 13: Exited with exit code 1" in line.text for line in found.lines)
    assert "refused a node 1 time(s)" in found.lines[-1].text


@pytest.mark.parametrize("reason", NOT_FAULTS)
def test_the_same_exception_without_a_node_fault_is_not_reported(experiment, reason):
    """ "Received signal N" is by far the most common, and is a teardown artifact."""

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 18, at=BASE + CYCLE - 30, reason=reason)

    assert node_health.node_health_evidence(cycle) is None


def test_a_refusal_in_another_cycle_is_not_borrowed(experiment):
    _, logs, slurm_out = experiment
    _cycle_log(logs, 0, mtime=BASE)
    second = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 18, at=BASE - CYCLE, reason=NODE_FAULTS[0])

    assert node_health.node_health_evidence(second) is None


def test_an_output_with_no_health_failure_contributes_nothing(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 18, at=BASE + CYCLE - 30, reason=None)

    assert node_health.node_health_evidence(cycle) is None


def test_another_jobs_output_does_not_vote(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    other = slurm_out / f"slurm-{JOB}0_3.out"
    other.write_text(_output(at=BASE + CYCLE - 30, reason=NODE_FAULTS[0]))
    os.utime(other, (BASE + CYCLE - 30,) * 2)

    assert node_health.node_health_evidence(cycle) is None


def test_a_missing_directory_costs_nothing(tmp_path):
    (tmp_path / "logs").mkdir()
    cycle = _cycle_log(tmp_path / "logs", 1, mtime=BASE + CYCLE)

    assert node_health.node_health_evidence(cycle) is None


def test_an_output_outside_the_allowed_root_is_not_read(experiment):
    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 18, at=BASE + CYCLE - 30, reason=NODE_FAULTS[0])

    assert node_health.node_health_evidence(cycle, allowed_root=str(base))
    assert node_health.node_health_evidence(cycle, allowed_root="/nonexistent") is None


def test_a_large_array_is_capped_and_the_remainder_reported(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    for task in range(20):
        _batch_output(slurm_out, task, at=BASE + CYCLE - 30, reason=NODE_FAULTS[0])

    found = node_health.node_health_evidence(cycle)
    assert len(found.lines) == node_health._MAX_LINES + 1  # lines plus the tally
    assert found.omitted > 0
    assert "refused a node 20 time(s)" in found.lines[-1].text


def test_l0_reads_the_appended_refusal(experiment):
    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 18, at=BASE + CYCLE - 30, reason=NODE_FAULTS[1])

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda path: node_health.probe(path, allowed_root=str(base)),),
    )
    bundle = finalize_log_snapshot(factory(cycle).snapshot()).bundle

    assert "node_health_check_failed" in {e.registry_id for e in bundle.cause_confirmations}
    alone = finalize_log_snapshot(LocalLogSource(cycle).snapshot()).bundle
    assert "node_health_check_failed" not in {e.registry_id for e in alone.cause_confirmations}


def test_the_registry_row_separates_a_fault_from_a_signal():
    row = {r.registry_id: r for r in MVP_SIGNATURES}["node_health_check_failed"]

    for reason in NODE_FAULTS:
        assert row.pattern.search(f"UnhealthyNodeException: {reason}")
    for reason in NOT_FAULTS:
        assert not row.pattern.search(f"UnhealthyNodeException: {reason}")


def test_category_2_describes_the_refusal_and_what_it_is_not():
    description = category_by_id(2).description

    assert "UnhealthyNodeException" in description
    assert "Received signal N during rendezvous" in description
    assert "read like cat 41 and are not" in description


def test_the_tally_carries_the_time_and_says_what_a_refusal_is_not(experiment):
    """The check runs at the rendezvous after a cycle, never during it.

    On the run this was built from the launcher recorded the failure at
    01:22:44 and the node was refused at 01:23:35 - fifty-one seconds after
    the cycle was already over, on a different node. Reporting the refusal
    without that ordering is how it gets read as the cause.
    """

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 18, at=BASE + CYCLE - 30, reason=NODE_FAULTS[0])

    tally = node_health.node_health_evidence(cycle).lines[-1].text

    assert "while joining the rendezvous that follows this cycle" in tally
    assert "not what ended this cycle" in tally
    assert "the cause of that failure is elsewhere" in tally
    # The time is there so the ordering can be checked rather than assumed.
    assert datetime.datetime.fromtimestamp(BASE + CYCLE - 30).isoformat(timespec="seconds") in tally


def test_category_2_claims_a_refusal_only_for_a_cycle_that_never_started():
    description = category_by_id(2).description

    assert "only when the cycle being analysed never got started" in description
    assert "what blocked the restart, not what ended the cycle" in description


def test_a_refusal_never_becomes_the_cause_of_a_cycle_that_ran(experiment):
    """The decisive test: not the appended text, but what L0 selects.

    A cycle that trained and closed on a peer-connection loss has no root
    candidate of its own. While the refusal was one, it won by default - and
    it had not happened yet when that cycle ended.
    """

    base, logs, slurm_out = experiment
    ran = (
        "\n".join(
            [
                "[2026-11-22 01:10:00] iteration    56800/ 601014 | loss 1.7",
                "[2026-11-22 01:21:54] iteration    56840/ 601014 | loss 1.7",
                " 51: [rank51] NCCL WARN socketProgress: Connection closed by remote peer",
                " 44: [rank44] Connection reset by peer",
            ]
        )
        + "\n"
    )
    _cycle_log(logs, 0, mtime=BASE)
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE, text=ran)
    _batch_output(slurm_out, 18, at=BASE + CYCLE - 30, reason=NODE_FAULTS[0])

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda p: node_health.probe(p, allowed_root=str(base)),),
    )
    bundle = finalize_log_snapshot(factory(cycle).snapshot()).bundle

    primary = bundle.deterministic_primary_candidate
    assert getattr(primary, "registry_id", None) != "node_health_check_failed"
    # Review on #546: checking the id is not enough. The same refusal line
    # also matched the catch-all exception row, which is a root candidate,
    # so the refusal came back as the primary under a generic name. Nothing
    # from another file may be the primary of a cycle that ran.
    assert getattr(primary, "source", None) is None
    # Still reported, so the model can weigh it.
    assert "node_health_check_failed" in {e.registry_id for e in bundle.cause_confirmations}


def test_a_storage_path_refusal_is_reported(experiment):
    """StoragePathHealthCheck words its failure differently and was dropped."""

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 18, at=BASE + CYCLE - 30, reason=STORAGE_FAULT)

    found = node_health.node_health_evidence(cycle)
    assert found is not None
    assert any("invalid or unreadable paths" in line.text for line in found.lines)


def test_a_file_that_keeps_being_written_after_the_refusal(experiment):
    """Review on #546: the refusal was placed by the file's last write.

    A batch output keeps growing after the task exits - cleanup, an
    epilogue - so the close moves forward and takes the refusal with it,
    out of the cycle it belongs to and sometimes into the next one.
    """

    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)

    refused_at = BASE + CYCLE - 30
    cleaned_at = BASE + CYCLE + 240  # past the cycle, which is all it takes

    def stepd(at: float, text: str) -> str:
        shown = datetime.datetime.fromtimestamp(at, tz=datetime.timezone.utc).strftime(
            "%b %d %H:%M:%S"
        )
        return f"  0: [{shown}.000000  4127 slurmstepd  0xffff] {text}"

    path = slurm_out / f"slurm-{JOB}_18.out"
    path.write_text(
        "\n".join(
            [
                stepd(
                    refused_at,
                    "nvidia_resiliency_ext.fault_tolerance.launcher."
                    f"UnhealthyNodeException: {NODE_FAULTS[0]}",
                ),
                stepd(refused_at, "srun: error: node0001-T16: task 13: Exited with exit code 1"),
                stepd(cleaned_at, "srun: cleaning up stray processes"),
            ]
        )
        + "\n"
    )
    os.utime(path, (cleaned_at, cleaned_at))

    found = node_health.node_health_evidence(cycle, allowed_root=str(base))

    assert found is not None
    assert any("UnhealthyNodeException" in line.text for line in found.lines)
