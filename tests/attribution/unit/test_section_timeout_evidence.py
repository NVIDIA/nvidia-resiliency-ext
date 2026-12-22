# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The launcher's record of a section the rank monitor stopped waiting on."""

from __future__ import annotations

import json
import os

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.infrastructure.log_source import LocalLogSource
from nvidia_resiliency_ext.attribution.restart_agent.l1.categories import category_by_id
from nvidia_resiliency_ext.services.attrsvc import nvrx_launcher
from nvidia_resiliency_ext.services.attrsvc.sibling_evidence import (
    sibling_evidence_log_source_factory,
)

JOB = "2200100"
#: Assigned after main's 43 (activation-offload budget); ids here are
#: hand-picked, so a stale one collides silently rather than conflicting.
SECTION_TIMEOUT_CATEGORY_ID = 46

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
    snapshot = factory(cycle).snapshot()

    # Nothing was added to the log, so nothing acquired a number that is a
    # position in a buffer and exists in no file.
    assert list(snapshot.lines) == APP_LOG.splitlines()

    found = snapshot.sibling_lines
    assert any("has been open for" in line.text for line in found)
    # The launcher's own file, named relative to the experiment directory.
    # Not every line is a file line: a probe may also state something about
    # the directory, such as how many cycles it covered.
    assert any(line.source.startswith("nvrx/") for line in found)
    # Real positions in the launcher's own file, which a reader can look up.
    assert any(line.source_line is not None for line in found)


def test_the_category_requires_both_markers_of_the_log_but_not_of_the_report():
    """Review on #571: the description is the model's instructions.

    The preferred source emits neither quoted log marker, so a flat "require
    both" told the model to reject the evidence this PR prefers. Each source
    now carries its own rule, and the kinds that are not a slow section say
    so.
    """

    category = category_by_id(SECTION_TIMEOUT_CATEGORY_ID)

    assert category is not None
    assert category.decision == "RESTART"
    # The log scan still needs both markers; the report needs none.
    assert "Here require both" in category.description
    assert "This states the decision rather than showing the log lines" in category.description
    assert "read only when no such report exists" in category.description
    # Heartbeat and out-of-section qualify, but must not be called a section.
    assert "do not\ndescribe one as a section timeout" in category.description.replace(
        " - ", " - "
    ) or "do not describe one as a section timeout" in " ".join(category.description.split())
    assert "The counts are a floor" in category.description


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
    something else, and the section-timeout category requires that action marker.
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


# --- finding the launcher, and naming what it said -----------------------


def test_logs_nested_deeper_than_the_experiment_still_find_the_launcher(tmp_path):
    """Review on #543: a run may file its logs under <experiment>/benchmark/
    logs while the launcher keeps writing to <experiment>/nvrx. Looking only
    one level above logs/ missed those runs entirely, and a run with no
    timeout evidence reads the same as a run that had none to find.
    """

    logs = tmp_path / "benchmark" / "logs"
    logs.mkdir(parents=True)
    nvrx = tmp_path / "nvrx" / JOB / "logs"
    nvrx.mkdir(parents=True)
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 64}, kills=64)

    found = nvrx_launcher.probe(cycle, allowed_root=str(tmp_path))

    assert found is not None
    assert any("has been open for" in line.text for line in found.lines)


def test_a_citation_names_the_file_it_can_be_found_in(experiment):
    """Review on #543: the samples said ``nvrx/<name>`` while the files are
    at ``nvrx/<job>/logs/<name>``, so every citation dropped two directory
    components and pointed at nothing."""

    base, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 64}, kills=64)

    found = nvrx_launcher.probe(cycle, allowed_root=str(base))

    cited = [line for line in found.lines if line.origin_line is not None]
    assert cited
    for line in cited:
        assert line.origin.startswith(f"nvrx/{JOB}/logs/")
        assert (base / line.origin).exists()


def test_a_named_pipe_does_not_hold_the_analysis(experiment):
    """Review on #543: a pipe reports a size of zero and opens only when a
    writer arrives, so one named like a launcher log would hold the worker
    open forever rather than failing. Both scans now skip anything that is
    not a regular file, as the batch-output reader already did."""

    base, logs, nvrx = experiment
    cycle = _cycle_log(logs, 3)
    _launcher_log(nvrx, warnings={3: 64}, kills=64)
    os.mkfifo(nvrx / f"nvrx_{JOB}_pipe.log")

    found = nvrx_launcher.probe(cycle, allowed_root=str(base))

    assert found is not None
    assert any("has been open for" in line.text for line in found.lines)


def _at(offset: int) -> str:
    """mm:ss at ``offset`` seconds past 16:07:00, so an offset may exceed a minute."""

    return f"{7 + offset // 60:02d}:{offset % 60:02d}"


def _failure_event_line(*, cycle: int, offset: int = 0) -> str:
    """The launcher's own failure event, which anchors a cycle's exit reports."""

    return (
        f"2026-11-22 16:{_at(offset)},100 [INFO] [node-a] [workload:0(0) infra:1(0)] "
        f"profiling.py:96   - Cycle: {cycle} Event: failure_detected Node: node-a Rank: 1"
    )


def _exit_report_line(*, cycle: int, code: int, local_rank: int = 0, offset: int = 0) -> str:
    """torchelastic's report, stamped with its own year-less clock."""

    del cycle  # the report carries no cycle; the event before it places it
    return (
        f"E1122 16:{_at(offset)}.120000 1 "
        "torch/distributed/elastic/multiprocessing/api.py:1002] "
        f"failed (exitcode: {code}) local_rank: {local_rank}"
        " (pid: 4050528) of binary: numactl"
    )


def _write_exit_log(nvrx, body) -> None:
    (nvrx / f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log").write_text("\n".join(body) + "\n")


def _exit_report(nvrx, *, cycle: int, code: int, local_rank: int = 0) -> None:
    """The launcher's failure event for a cycle, and torchelastic's report.

    The launcher labels the failure of application-log cycle N as
    ``Cycle: N+1`` - the cycle it is about to start.
    """

    _write_exit_log(
        nvrx,
        [
            _failure_event_line(cycle=cycle),
            _exit_report_line(cycle=cycle, code=code, local_rank=local_rank),
        ],
    )


def test_the_worker_exit_report_is_read_and_placed_in_its_cycle(experiment):
    """An in-job restart leaves its only trace here.

    Slurm never sees one - the job runs on, so the batch output says nothing -
    and the application log holds only the surviving ranks noticing the store
    vanish. The exit code is what names the cause.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import (
        MVP_SIGNATURES,
        RegistryRole,
    )

    _, logs, nvrx = experiment
    _exit_report(nvrx, cycle=4, code=-9)

    evidence = nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3))

    assert evidence is not None, "cycle 3's failure is the launcher's 'Cycle: 4'"
    assert "exitcode: -9" in evidence.lines[0].text
    # One tally per code, each matchable on its own (review on #550).
    tally = next(line.text for line in evidence.lines if "a worker exited with" in line.text)
    assert "a worker exited with -9" in tally
    # The code alone is ambiguous; what it means is the useful part.
    assert "SIGKILL" in tally and "outside" in tally
    row = next(r for r in MVP_SIGNATURES if r.registry_id == "worker_exited_on_signal")
    assert row.role == RegistryRole.ROOT_CANDIDATE.value
    assert row.pattern.search(evidence.lines[0].text)
    assert row.pattern.search(tally), "the tally must match the row on its own"


def test_another_cycles_worker_exit_is_not_ours(experiment):
    _, logs, nvrx = experiment
    _exit_report(nvrx, cycle=9, code=-9)

    assert nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3)) is None


def test_a_self_abort_is_not_reported_as_an_outside_kill(experiment):
    """-6 is the process ending itself, and its reason is in the application log.

    Spelling every negative code as "killed" sent a cycle whose own log held an
    uncorrectable NVLink error to the off-file category three times out of
    three, instead of to the hardware one.
    """

    _, logs, nvrx = experiment
    _exit_report(nvrx, cycle=4, code=-6, local_rank=3)

    evidence = nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3))
    tally = next(line.text for line in evidence.lines if "a worker exited with" in line.text)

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


def test_the_exit_report_is_cited_where_a_reader_can_find_it(experiment):
    """The same citation shape the section-timeout probe uses: the file lives
    at nvrx/<job>/logs/<name>, and naming it "nvrx/<name>" points at nothing."""

    base, logs, nvrx = experiment
    _exit_report(nvrx, cycle=4, code=-9)

    evidence = nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3), allowed_root=str(base))

    cited = [line for line in evidence.lines if line.origin_line is not None]
    assert cited
    for line in cited:
        assert line.origin.startswith(f"nvrx/{JOB}/logs/")
        assert (base / line.origin).exists()


def test_a_named_pipe_does_not_hold_the_exit_scan(experiment):
    """The same hazard the section-timeout scan was fixed for: a pipe reports
    a size of zero and blocks in open until a writer arrives."""

    base, logs, nvrx = experiment
    _exit_report(nvrx, cycle=4, code=-9)
    os.mkfifo(nvrx / f"nvrx_{JOB}_exit_pipe.log")

    evidence = nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3), allowed_root=str(base))

    assert evidence is not None
    assert "exitcode: -9" in evidence.lines[0].text


# --------------------------------------------------------------------------
# The launchers' own end reports, which the launcher log only stands in for.
#
# No deployment writes these yet: the writer landed upstream on 2026-11-27 and
# every cycle info file on the cluster still predates it, so the fixtures are
# built to the proto rather than copied from a run. They are generated the way
# the writer generates them - the per-rank details as a JSON string inside the
# record, not as fields - because that encoding is the part a reader gets
# wrong when it is guessed at.
# --------------------------------------------------------------------------

RANK_MONITOR_END = "CycleEndReasonWorkerTerminatedByRankMonitor"


def _stopped(rank: int, *, kind: str = "section", sections=("step",), exitcode: int = -9):
    entry = {
        "rank": rank,
        "local_rank": rank % 8,
        "pid": 10000 + rank,
        "end": "stopped_by_rank_monitor",
        "exitcode": exitcode,
        "timeout": kind,
    }
    if sections:
        entry["sections"] = list(sections)
    return entry


def _failed(rank: int, *, exitcode: int = -6):
    return {
        "rank": rank,
        "local_rank": rank % 8,
        "pid": 10000 + rank,
        "end": "failed",
        "exitcode": exitcode,
    }


def _cycle_info(
    root,
    cycle: int,
    *,
    end_reason: str | None = RANK_MONITOR_END,
    details=None,
    launchers: int = 1,
    omit_end_report: bool = False,
):
    """A cycle info record, as ``_cycle_info_to_json`` writes one."""

    import json as _json

    directory = root / "nvrx" / JOB / "cycle_infos"
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "job_id": JOB,
        "attempt_index": 0,
        "cycle_number": cycle,
        "generation": "1",
        "cycle_start_time": "2026-11-22T16:00:00Z",
        "cycle_end_time": "2026-11-22T16:10:00Z",
        "cycle_log_file": f"run_{JOB}_date_26-11-22_time_16-00-00_cycle{cycle}.log",
        "active_nodes": "node[0000-0001]",
        "standby_nodes": "",
        "active_ranks": "0-15",
    }
    if not omit_end_report:
        if end_reason is None:
            record["end_report"] = {}
        else:
            record["end_report"] = {
                "end_reason": end_reason,
                "first_detected_timestamp": "2026-11-22T16:09:58.000Z",
                "first_detected_nodes": "node0000",
                "launcher_end_reports": [
                    {
                        "node_id": f"node{index:04d}",
                        "end_reason": end_reason,
                        "detected_timestamp": "2026-11-22T16:09:58.000Z",
                        "exit_details": _json.dumps(
                            details if details is not None else [_stopped(3)]
                        ),
                    }
                    for index in range(launchers)
                ],
            }
    path = directory / f"cycle_info.{JOB}.0.{cycle}"
    path.write_text(_json.dumps(record, indent=2))
    return path


def test_the_launchers_own_report_is_preferred_over_its_log(experiment):
    """The report names the ranks and sections; the log has to be counted."""

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    _launcher_log(nvrx, warnings={0: 40}, kills=40)
    _cycle_info(root, 0, details=[_stopped(3), _stopped(4)])

    evidence = nvrx_launcher.probe(log)

    assert evidence is not None
    assert "how the launchers reported this cycle ending" in evidence.heading
    text = " ".join(line.text for line in evidence.lines)
    assert "2 ranks stopped by a rank monitor (2 section)" in text
    assert "sections named: step" in text
    assert "first detected at 2026-11-22T16:09:58.000Z on node0000" in text
    # The log scan's wording is what it falls back to, and it did not.
    assert "ranks reported the section over its timeout" not in text


def test_a_cycle_the_launchers_ended_another_way_is_not_re_read_from_the_log(experiment):
    """An answer is not a gap.

    The launcher said the cycle ended because a worker failed. Scanning its
    log for a section timeout after that would be contradicting the primary
    source, not falling back to it - and a cycle can carry section warnings
    without the monitor being what ended it.
    """

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    _launcher_log(nvrx, warnings={0: 40}, kills=40)
    _cycle_info(root, 0, end_reason="CycleEndReasonWorkerFailed", details=[_failed(3)])

    assert nvrx_launcher.probe(log) is None


def test_a_launcher_too_old_to_report_falls_back_to_the_log(experiment):
    """Every cycle already on disk, and every deployment not rolled forward."""

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    _launcher_log(nvrx, warnings={0: 40}, kills=40)
    _cycle_info(root, 0, omit_end_report=True)

    evidence = nvrx_launcher.probe(log)

    assert evidence is not None
    text = " ".join(line.text for line in evidence.lines)
    assert "40 ranks reported the section over its timeout" in text


def test_a_record_whose_launchers_sent_no_report_falls_back_to_the_log(experiment):
    """The writer emits an empty end report whether or not any arrived."""

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    _launcher_log(nvrx, warnings={0: 40}, kills=40)
    _cycle_info(root, 0, end_reason=None)

    evidence = nvrx_launcher.probe(log)

    assert evidence is not None
    assert "40 ranks reported the section over its timeout" in " ".join(
        line.text for line in evidence.lines
    )


def test_a_heartbeat_timeout_is_reported_as_one_rather_than_as_a_section(experiment):
    """The rank monitor acting is the category; which timeout fired is not.

    A rank that stopped reporting at all is not a section running long, and
    collapsing the two would let the evidence claim a section was slow when
    the record says nothing of the sort.
    """

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    _cycle_info(root, 0, details=[_stopped(3, kind="heartbeat", sections=())])

    evidence = nvrx_launcher.probe(log)

    assert evidence is not None
    text = " ".join(line.text for line in evidence.lines)
    assert "1 heartbeat" in text
    assert "sections named: none named" in text
    assert "section timeout" not in text


def test_ranks_that_failed_on_their_own_are_not_counted_as_monitor_stops(experiment):
    """Only "stopped_by_rank_monitor" is the monitor acting.

    A cycle the monitor ended also carries the ranks that went down with it,
    and counting those would report the blast radius as the kill count.
    """

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    _cycle_info(root, 0, details=[_stopped(3), _failed(4), _failed(5)])

    evidence = nvrx_launcher.probe(log)

    assert evidence is not None
    assert "1 ranks stopped by a rank monitor" in " ".join(line.text for line in evidence.lines)


def test_a_reason_with_no_details_at_all_is_still_the_launchers_statement(experiment):
    """Superseded by review on #571.

    This asserted that a reason with no stopped rank under it was not
    evidence. The listed reports are capped, so an absent detail does not
    mean an absent stop - and discarding the reason also blocked the log,
    because a report existed. The reason is reported without details.
    """

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    _cycle_info(root, 0, details=[])

    evidence = nvrx_launcher.probe(log)

    assert evidence is not None
    assert "No per-rank detail for the stop is in the record" in " ".join(
        line.text for line in evidence.lines
    )


def test_unparsable_exit_details_do_not_discard_the_report(experiment):
    """The details travel as a JSON string; the reason and time are fields.

    A report whose details do not parse is still a report, so the cycle must
    not fall through to the log scan and answer from a different source.
    """

    import json as _json

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    _launcher_log(nvrx, warnings={0: 40}, kills=40)
    path = _cycle_info(root, 0)
    record = _json.loads(path.read_text())
    record["end_report"]["launcher_end_reports"][0]["exit_details"] = "{not json"
    path.write_text(_json.dumps(record))

    evidence = nvrx_launcher.probe(log)

    assert evidence is not None
    text = " ".join(line.text for line in evidence.lines)
    assert RANK_MONITOR_END in text
    # Not the log scan's wording: a report exists, so the log is not read.
    assert "ranks reported the section over its timeout" not in text


def test_another_cycles_report_is_not_borrowed(experiment):
    """One record per cycle, and the report is inside the cycle's own."""

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 1)
    _cycle_info(root, 0, details=[_stopped(3)])

    assert nvrx_launcher.probe(log) is None


def test_a_report_outside_the_allowed_root_is_not_read(experiment):
    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    _cycle_info(root, 0, details=[_stopped(3)])

    assert nvrx_launcher.probe(log, allowed_root=str(root / "logs")) is None


def test_the_fixtures_are_what_the_writer_would_have_written(experiment):
    """Pin the fixtures to the proto, since no run has produced one yet.

    Everything above is built to a schema rather than copied from a cluster,
    so nothing above would notice the schema moving. This feeds a fixture to
    the launcher's own reader: a field the proto does not have, or an end
    reason spelled wrong, fails here rather than silently reading nothing in
    production. Needs the generated stubs, so it runs where they are built.
    """

    pb = pytest.importorskip("nvidia_resiliency_ext.shared_utils.proto.nvrx_interface_pb2")
    from nvidia_resiliency_ext.fault_tolerance.cycle_info_writer import _cycle_info_from_json

    root, logs, _ = experiment
    _cycle_log(logs, 0)
    path = _cycle_info(
        root, 0, details=[_stopped(3), _stopped(4, kind="out_of_section", sections=()), _failed(5)]
    )

    info = _cycle_info_from_json(path.read_text())

    assert info.end_report.launcher_end_reports
    report = info.end_report.launcher_end_reports[0]
    assert info.end_report.end_reason == report.end_reason
    # The name the reader matches on has to be the name the proto gives it.
    assert pb.EndReason.Name(info.end_report.end_reason) == RANK_MONITOR_END
    # The timeout kinds the reader names are the launcher's own spellings.
    kinds = {entry["timeout"] for entry in json.loads(report.exit_details) if "timeout" in entry}
    assert kinds == {"section", "out_of_section"}


def test_a_recorded_stop_whose_detail_was_dropped_is_still_reported(experiment):
    """Review on #571: the job-wide reason is not built from the listed reports.

    Only the earliest 256 reports are listed, and launchers that completed
    detect earlier than the one whose rank monitor acted - so on a large job
    the detail that explains the cycle is exactly what the limit drops.
    Returning nothing here discarded a reason the launchers did record, and
    blocked the log fallback too, because a report existed.
    """

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    # The listed launcher is one that simply finished; its details name no stop.
    _cycle_info(root, 0, details=[_failed(5)])

    evidence = nvrx_launcher.probe(log)

    assert evidence is not None
    text = " ".join(line.text for line in evidence.lines)
    assert RANK_MONITOR_END in text
    assert "No per-rank detail for the stop is in the record" in text
    assert "first detected at 2026-11-22T16:09:58.000Z on node0000" in text


def test_the_reported_counts_say_they_are_a_floor(experiment):
    """The list is capped, so a total read off it would understate the job."""

    root, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    _cycle_info(root, 0, details=[_stopped(3)])

    evidence = nvrx_launcher.probe(log)

    assert evidence is not None
    assert "these counts are a floor, not the job's total" in " ".join(
        line.text for line in evidence.lines
    )


def test_one_writer_the_prefix_does_not_name_is_not_many_ranks(experiment):
    """Review on #571: the floor is what separates a kill from a slow rank.

    A warning whose writer cannot be read used to be counted as a rank of its
    own, so one rank checked often cleared the sixteen-rank floor by itself.
    Not seen in production - 24M prefixes on this cluster all carry a numeric
    rank - but the floor must not be satisfiable by a single writer.
    """

    _, logs, nvrx = experiment
    log = _cycle_log(logs, 0)
    unreadable = [
        "2026-11-22 16:07:01,440 [WARNING] [node0000-T00]"
        " [workload:?(0) infra:900(0)] rank_monitor_server.py:639"
        " [Cycle 0] Section 'step' has been open for 121.30 seconds."
        " Timeout is 120.00 seconds."
    ] * 40
    (nvrx / f"nvrx_{JOB}_date_26-11-22_time_16-00-00.log").write_text(
        "\n".join(unreadable + [_kill(rank) for rank in range(40)]) + "\n"
    )

    assert nvrx_launcher.probe(log) is None


def test_each_exit_code_gets_a_tally_a_registry_row_can_match(experiment):
    """Review on #550: one sentence only ever matched the first code.

    A cycle whose workers report both a -9 and a -6 used to produce a single
    combined tally. Only the code that sorted first sat directly after "a
    worker exited with", so the other row never matched and the self-abort
    confirmation was lost - the one distinction this probe exists to make.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import MVP_SIGNATURES

    _, logs, nvrx = experiment
    body = [_failure_event_line(cycle=4)]
    body += [_exit_report_line(cycle=4, code=-9, local_rank=r, offset=1) for r in range(3)]
    body.append(_exit_report_line(cycle=4, code=-6, local_rank=7, offset=2))
    _write_exit_log(nvrx, body)

    evidence = nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3))

    assert evidence is not None
    text = " ".join(line.text for line in evidence.lines)
    rows = {r.registry_id: r for r in MVP_SIGNATURES}
    assert rows["worker_exited_on_signal"].pattern.search(text)
    assert rows["worker_self_aborted"].pattern.search(text), "the -6 must stay matchable"
    # And an example line of each code survives the sample, not just a tally.
    shown = [line.text for line in evidence.lines if "exitcode:" in line.text]
    assert any("exitcode: -6" in t for t in shown), "the only -6 must not be sampled away"
    assert any("exitcode: -9" in t for t in shown)


def test_the_evidence_does_not_claim_a_restart_that_may_not_have_happened(experiment):
    """Review on #550: the launcher writes this before checking its budget.

    On the last cycle of a job that ran out of restarts, saying the cycle was
    restarted tells whoever is reading the final failure something untrue.
    """

    _, logs, nvrx = experiment
    _exit_report(nvrx, cycle=4, code=-9)

    evidence = nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3))

    text = " ".join(line.text for line in evidence.lines)
    assert "restarted cycle" not in text
    assert "Whether the cycle was restarted is not stated here" in text


def test_a_neighbouring_cycles_exit_is_not_pulled_into_this_one(experiment):
    """Review on #550: an exit report carries no cycle of its own.

    Two cycles failing a minute apart both fell inside this cycle's padded
    window, so the neighbour's exit code was reported here - mixing an
    unrelated outside kill in with a self-abort. The neighbours' own failure
    events bound the window.
    """

    _, logs, nvrx = experiment
    body = [
        _failure_event_line(cycle=4),
        _exit_report_line(cycle=4, code=-6, local_rank=0, offset=1),
        # The next cycle fails 60s later and its worker is killed from outside.
        _failure_event_line(cycle=5, offset=60),
        _exit_report_line(cycle=5, code=-9, local_rank=0, offset=61),
    ]
    _write_exit_log(nvrx, body)

    evidence = nvrx_launcher.worker_exit_evidence(_cycle_log(logs, 3))

    assert evidence is not None
    text = " ".join(line.text for line in evidence.lines)
    assert "exited with -6" in text
    assert "exited with -9" not in text, "cycle 4's kill is not cycle 3's"
