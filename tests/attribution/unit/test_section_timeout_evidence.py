# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The launcher's record of a section the rank monitor stopped waiting on."""

from __future__ import annotations

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.infrastructure.log_source import LocalLogSource
from nvidia_resiliency_ext.attribution.restart_agent.l1.categories import category_by_id
from nvidia_resiliency_ext.services.attrsvc import nvrx_launcher
from nvidia_resiliency_ext.services.attrsvc.sibling_evidence import (
    sibling_evidence_log_source_factory,
)

JOB = "2200100"

#: All the application log holds: surviving ranks noticing the killed ones go.
APP_LOG = (
    "\n".join(
        [
            "[2026-11-22 16:05:00] iteration     1200/  10000 | loss 1.7",
            " 44: [rank44] Watchdog caught collective operation timeout",
            " 44: [rank44] NCCL WARN socketProgress: Connection closed by remote peer",
        ]
    )
    + "\n"
)


def _prefix(rank: int, level: str, ms: int = 440) -> str:
    """The launcher's own line prefix, which names the host and the rank."""

    node = f"node{rank // 8:04d}-T{rank % 8:02d}"
    return (
        f"2026-11-22 16:07:{rank % 60:02d},{ms:03d} [{level}] [{node}]"
        f" [workload:{rank}(0) infra:{900 + rank}(0)] rank_monitor_server.py:639"
    )


def _warning(cycle: int, rank: int) -> str:
    return (
        f"{_prefix(rank, 'WARNING')} [Cycle {cycle}] Section 'step' has been open"
        " for 121.30 seconds. Timeout is 120.00 seconds."
    )


def _kill(rank: int) -> str:
    return (
        f"{_prefix(rank, 'INFO')} Rank monitor sent SIGCONT then SIGKILL to"
        f" the rank (PID={10000 + rank})"
    )


@pytest.fixture
def experiment(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "nvrx" / JOB / "logs").mkdir(parents=True)
    return tmp_path, tmp_path / "logs", tmp_path / "nvrx" / JOB / "logs"


def _cycle_log(logs, cycle: int) -> str:
    path = logs / f"run_{JOB}_date_26-11-22_time_16-00-00_cycle{cycle}.log"
    path.write_text(APP_LOG)
    return str(path)


def _launcher_log(
    nvrx,
    *,
    warnings: dict[int, int],
    kills: int,
    name: str | None = None,
    repeats: int = 1,
    stale_kills: int = 0,
) -> str:
    """``warnings`` maps a cycle to how many distinct ranks reported it.

    ``repeats`` writes each rank's warning more than once, the way a rank
    with several expired sections, or checked several times, really does.
    """

    body = []
    for cycle, count in warnings.items():
        for _ in range(repeats):
            body += [_warning(cycle, rank) for rank in range(count)]
    body += [_kill(rank) for rank in range(kills)]
    # Kills from an earlier cycle of the same job, hours before.
    body += [_kill(rank).replace("16:07:", "12:10:") for rank in range(stale_kills)]
    path = nvrx / (name or f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log")
    path.write_text("\n".join(body) + "\n")
    return str(path)


def test_both_counts_are_reported(experiment):
    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 64}, kills=64)

    found = nvrx_launcher.section_timeout_evidence(cycle)
    assert found is not None
    tally = found.lines[-1].text
    assert "64 ranks reported the section over its timeout in cycle 3" in tally
    assert "recorded 64 rank-monitor stops (SIGKILL)" in tally
    assert any("has been open for" in line.text for line in found.lines)
    assert any("SIGCONT then SIGKILL" in line.text for line in found.lines)


def test_ranks_that_were_slow_and_recovered_are_not_reported_as_a_kill(experiment):
    """One cycle of one real job logged 1005 warnings and no kills at all."""

    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 2)
    _launcher_log(nvrx, warnings={2: 1005}, kills=0)

    found = nvrx_launcher.section_timeout_evidence(cycle)
    assert found is not None
    assert "recorded 0 rank-monitor stops" in found.lines[-1].text
    assert not any("SIGCONT" in line.text for line in found.lines)


def test_a_timeout_in_another_cycle_is_not_borrowed(experiment):
    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={0: 64}, kills=64)

    assert nvrx_launcher.section_timeout_evidence(cycle) is None


def test_a_handful_of_ranks_is_not_the_monitor_firing(experiment):
    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: nvrx_launcher._MIN_RANKS_REPORTING - 1}, kills=64)

    assert nvrx_launcher.section_timeout_evidence(cycle) is None


def test_grpc_transport_logs_are_not_read(experiment):
    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(
        nvrx,
        warnings={3: 64},
        kills=64,
        name=f"nvrx_{JOB}_grpc_leaf_date_26-11-22.log",
    )

    assert nvrx_launcher.section_timeout_evidence(cycle) is None


def test_another_jobs_launcher_log_is_not_read(experiment):
    base, logs, _ = experiment
    cycle = _cycle_log(logs, 3)
    other = base / "nvrx" / f"{JOB}0" / "logs"
    other.mkdir(parents=True)
    _launcher_log(other, warnings={3: 64}, kills=64)

    assert nvrx_launcher.section_timeout_evidence(cycle) is None


def test_a_missing_launcher_directory_costs_nothing(tmp_path):
    (tmp_path / "logs").mkdir()
    cycle = _cycle_log(tmp_path / "logs", 3)

    assert nvrx_launcher.section_timeout_evidence(cycle) is None


def test_a_log_outside_the_allowed_root_is_not_read(experiment):
    base, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 64}, kills=64)

    assert nvrx_launcher.section_timeout_evidence(cycle, allowed_root=str(base))
    assert nvrx_launcher.section_timeout_evidence(cycle, allowed_root="/nonexistent") is None


def test_an_oversized_launcher_log_is_skipped(experiment, monkeypatch):
    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 64}, kills=64)
    monkeypatch.setattr(nvrx_launcher, "_MAX_BYTES", 1)

    assert nvrx_launcher.section_timeout_evidence(cycle) is None


def test_thousands_of_ranks_are_sampled_not_appended(experiment):
    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 2000}, kills=2000)

    found = nvrx_launcher.section_timeout_evidence(cycle)
    # Two samples of each kind, plus the counts.
    assert len(found.lines) == 2 * nvrx_launcher._MAX_EXAMPLES + 1
    assert found.omitted == 4000 - 2 * nvrx_launcher._MAX_EXAMPLES


def test_the_appended_lines_reach_the_source_view(experiment):
    base, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 64}, kills=64)

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda path: nvrx_launcher.probe(path, allowed_root=str(base)),),
    )
    lines = list(factory(cycle).snapshot().lines)

    own = APP_LOG.splitlines()
    assert lines[: len(own)] == own
    appended = lines[len(own) :]
    assert appended[0].startswith("---")
    assert any("has been open for" in line for line in appended)
    assert any(f"[nvrx/nvrx_{JOB}_" in line for line in appended)


def test_the_category_requires_both_markers():
    category = category_by_id(43)

    assert category is not None
    assert category.decision == "RESTART"
    assert "Require both" in category.description


def test_one_rank_writing_many_warnings_does_not_reach_the_floor(experiment):
    """A rank writes one warning per expired section, and again on each check.

    Counting lines let eight ranks with two sections each look like sixteen.
    """

    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 8}, kills=64, repeats=4)

    assert nvrx_launcher.section_timeout_evidence(cycle) is None


def test_the_tally_separates_ranks_from_lines(experiment):
    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 64}, kills=64, repeats=3)

    tally = nvrx_launcher.section_timeout_evidence(cycle).lines[-1].text
    assert "64 ranks reported" in tally
    assert "192 lines" in tally


def test_kills_from_an_earlier_cycle_are_not_counted(experiment):
    """The kill lines carry no cycle, so only time can place them.

    On a job that timed out more than once, the first kills in the file are
    from the first timeout: one real launcher log had this cycle's warnings
    at 13:20 and the kills being shown were from 12:10.
    """

    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 64}, kills=64, stale_kills=500)

    found = nvrx_launcher.section_timeout_evidence(cycle)
    tally = found.lines[-1].text

    assert (
        "recorded 64 rank-monitor stops (SIGKILL)" in tally
    ), "the 500 stale kills must not be counted"
    assert "the span of this cycle's warnings" in tally
    # Every kill shown is from this cycle's window, not the earlier one.
    for line in found.lines:
        if "SIGCONT then SIGKILL" in line.text:
            assert "12:10:" not in line.text


def test_a_configured_signal_other_than_sigkill_is_recognised(experiment):
    """rank_termination_signal defaults to SIGKILL but others are supported.

    Matching SIGKILL alone reports no action on a deployment that configured
    something else, and category 43 requires that action marker.
    """

    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    path = nvrx / f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log"
    body = [_warning(3, rank) for rank in range(64)]
    body += [_kill(rank).replace("SIGKILL", "SIGUSR1") for rank in range(64)]
    path.write_text("\n".join(body) + "\n")

    found = nvrx_launcher.section_timeout_evidence(cycle)
    assert found is not None
    assert "recorded 64 rank-monitor stops (SIGUSR1)" in found.lines[-1].text


def test_a_stop_delayed_past_five_minutes_is_still_counted(experiment):
    """The monitor captures a timeout dump before it stops the worker.

    A flat five-minute cutoff would call a slow capture no stop at all.
    """

    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    path = nvrx / f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log"
    body = [_warning(3, rank) for rank in range(64)]
    # ten minutes after the warnings, still this cycle's timeout
    body += [_kill(rank).replace("16:07:", "16:17:") for rank in range(64)]
    path.write_text("\n".join(body) + "\n")

    assert "recorded 64 rank-monitor stops" in (
        nvrx_launcher.section_timeout_evidence(cycle).lines[-1].text
    )


def test_a_later_cycles_timeout_closes_this_cycles_window(experiment):
    """A long trailing window must not reach into the next timeout."""

    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    path = nvrx / f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log"
    body = [_warning(3, rank) for rank in range(64)]
    # cycle 4 starts complaining, then its own kills follow
    body += [_warning(4, rank).replace("16:07:", "16:12:") for rank in range(64)]
    body += [_kill(rank).replace("16:07:", "16:14:") for rank in range(64)]
    path.write_text("\n".join(body) + "\n")

    tally = nvrx_launcher.section_timeout_evidence(cycle).lines[-1].text
    assert "recorded 0 rank-monitor stops" in tally, "cycle 4's kills are not cycle 3's"


def test_a_stop_in_the_same_second_as_the_next_cycles_warning_is_not_ours(experiment):
    """With dumps disabled the monitor stops a rank right after warning.

    One second is wide enough to hold the next cycle's first warning and the
    stops that follow it, so truncating to the second handed them to us.
    """

    _, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    path = nvrx / f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log"
    body = [_warning(3, rank) for rank in range(64)]
    # cycle 4 warns at .100, and is stopped at .500 of the very same second
    body += [
        _warning(4, rank).replace("16:07:", "16:09:").replace(",440", ",100") for rank in range(64)
    ]
    body += [_kill(rank).replace("16:07:", "16:09:").replace(",440", ",500") for rank in range(64)]
    path.write_text("\n".join(body) + "\n")

    tally = nvrx_launcher.section_timeout_evidence(cycle).lines[-1].text
    assert "recorded 0 rank-monitor stops" in tally


def test_the_appended_evidence_is_a_named_root_candidate(experiment):
    """L0 must recognise this evidence, not read it as unnamed text.

    The three other probes each landed a registry row; this one did not, so a
    cycle whose own log holds nothing but downstream peer-loss was reported
    with no identified primary at all, beside a category L1 was confident
    about. The row is a root candidate for the same reason the scheduler's
    cancellation marker is: when something outside the ranks stops them, the
    application log holds only the teardown that followed.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import (
        MVP_SIGNATURES,
        RegistryRole,
    )

    _, logs, nvrx = experiment
    path = nvrx / f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log"
    body = [_warning(3, rank) for rank in range(64)] + [_kill(rank) for rank in range(64)]
    path.write_text("\n".join(body) + "\n")
    tally = nvrx_launcher.section_timeout_evidence(_cycle_log(logs, 3)).lines[-1].text

    row = next(r for r in MVP_SIGNATURES if r.registry_id == "nvrx_section_timeout_kill")
    assert row.role == RegistryRole.ROOT_CANDIDATE.value
    assert row.pattern.search(tally), "the tally the probe appends must match its own row"
    assert row.pattern.search("Rank monitor sent SIGCONT then SIGKILL to the rank")
    assert not row.pattern.search("[node-a:0] iteration 170580/200000 | loss 1.2")


def test_the_worker_exit_report_is_read_and_placed_in_its_cycle(experiment):
    """An in-job restart leaves its only trace here.

    Slurm never sees one - the job runs on, so the batch output says nothing -
    and the application log holds only the surviving ranks noticing the store
    vanish. The exit code is what names the cause, and the launcher labels the
    failure of application-log cycle N as ``Cycle: N+1``.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import (
        MVP_SIGNATURES,
        RegistryRole,
    )

    _, logs, nvrx = experiment
    path = nvrx / f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log"
    path.write_text(
        "\n".join(
            [
                "2026-11-22 16:07:00,100 [INFO] [node-a] [workload:0(0) infra:1(0)] "
                "profiling.py:96   - Cycle: 4 Event: failure_detected Node: node-a Rank: 1",
                "E1122 16:07:00.120000 1 torch/distributed/elastic/multiprocessing/api.py:1002] "
                "failed (exitcode: -9) local_rank: 0 (pid: 4050528) of binary: numactl",
            ]
        )
        + "\n"
    )

    evidence = nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3))

    assert evidence is not None, "cycle 3's failure is the launcher's 'Cycle: 4'"
    assert "exitcode: -9" in evidence.lines[0].text
    tally = evidence.lines[-1].text
    assert "a worker exited with -9" in tally
    # the code alone is ambiguous; what it means is the useful part
    assert "SIGKILL" in tally and "outside" in tally
    row = next(r for r in MVP_SIGNATURES if r.registry_id == "worker_exited_on_signal")
    assert row.role == RegistryRole.ROOT_CANDIDATE.value
    assert row.pattern.search(evidence.lines[0].text)


def test_another_cycles_worker_exit_is_not_ours(experiment):
    _, logs, nvrx = experiment
    path = nvrx / f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log"
    path.write_text(
        "\n".join(
            [
                "2026-11-22 16:07:00,100 [INFO] [node-a] [workload:0(0) infra:1(0)] "
                "profiling.py:96   - Cycle: 9 Event: failure_detected Node: node-a Rank: 1",
                "E1122 16:07:00.120000 1 torch/distributed/elastic/multiprocessing/api.py:1002] "
                "failed (exitcode: -9) local_rank: 0 (pid: 4050528) of binary: numactl",
            ]
        )
        + "\n"
    )

    assert nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3)) is None


def test_a_self_abort_is_not_reported_as_an_outside_kill(experiment):
    """-6 is the process ending itself, and its reason is in the application log.

    Spelling every negative code as "killed" sent a cycle whose own log held an
    uncorrectable NVLink error to the off-file category three times out of
    three, instead of to the hardware one.
    """

    _, logs, nvrx = experiment
    path = nvrx / f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log"
    path.write_text(
        "\n".join(
            [
                "2026-11-22 16:07:00,100 [INFO] [node-a] [workload:0(0) infra:1(0)] "
                "profiling.py:96   - Cycle: 4 Event: failure_detected Node: node-a Rank: 1",
                "E1122 16:07:00.120000 1 torch/distributed/elastic/multiprocessing/api.py:1002] "
                "failed (exitcode: -6) local_rank: 3 (pid: 24608) of binary: numactl",
            ]
        )
        + "\n"
    )

    tally = nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3)).lines[-1].text

    assert "SIGABRT" in tally
    assert "aborting itself" in tally
    assert "outside" not in tally, "a self-abort must not read as an external kill"


def test_a_self_abort_confirms_a_cause_rather_than_being_one():
    """-6 cannot be the root; the reason it aborted is in the log above it.

    As a root candidate it outranked an uncorrectable NVLink error in the same
    cycle three runs out of three, sending the verdict to the off-file
    category instead of the hardware one.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import (
        MVP_SIGNATURES,
        RegistryRole,
    )

    rows = {row.registry_id: row for row in MVP_SIGNATURES}
    killed, aborted = rows["worker_exited_on_signal"], rows["worker_self_aborted"]

    assert killed.role == RegistryRole.ROOT_CANDIDATE.value
    assert aborted.role == RegistryRole.CAUSE_CONFIRMATION.value

    outside = "failed (exitcode: -9) local_rank: 0 (pid: 1) of binary: numactl"
    self_abort = "failed (exitcode: -6) local_rank: 3 (pid: 2) of binary: numactl"
    assert killed.pattern.search(outside) and not aborted.pattern.search(outside)
    assert aborted.pattern.search(self_abort) and not killed.pattern.search(self_abort)
