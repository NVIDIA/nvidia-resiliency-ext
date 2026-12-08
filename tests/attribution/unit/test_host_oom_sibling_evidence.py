# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host OOM read from the scheduler's output beside the application log."""

from __future__ import annotations

import datetime
import json
import math
import os
import time

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.infrastructure.log_source import (
    AppendedLineStore,
    InMemoryLineStore,
    LocalLogSource,
    LogSnapshot,
)
from nvidia_resiliency_ext.attribution.restart_agent.l0 import build_l0_bundle
from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import MVP_SIGNATURES
from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot
from nvidia_resiliency_ext.services.attrsvc import host_oom
from nvidia_resiliency_ext.services.attrsvc import slurm_out as slurm_out_reader
from nvidia_resiliency_ext.services.attrsvc.sibling_evidence import (
    SiblingEvidence,
    SiblingEvidenceSource,
    SiblingLine,
    sibling_evidence_log_source_factory,
)

JOB = "2200100"
STEP = "2200159.0"

#: What the node's clock reads against UTC. Nothing in a batch output says
#: so, which is the point: every stamp inside one is this clock, unlabelled,
#: and the offset measured on real outputs was exactly this.
NODE_CLOCK_OFFSET = -7 * 3600

#: How long after the kill slurmstepd closed the step, on real outputs.
KILL_TO_CLOSE = 0.236


def _stamp(local: float) -> str:
    """How slurmstepd stamps a line: the node's clock, no year, no offset."""

    whole = math.floor(local)
    micros = int(round((local - whole) * 1_000_000))
    return time.strftime(
        f"[%b %d %H:%M:%S.{micros:06d} 293017 slurmstepd   0xfffff7ffaf20]", time.gmtime(whole)
    )


def _oom_kill_line(local: float) -> str:
    return (
        f" 7: {_stamp(local)} error: Detected 153 oom_kill events in"
        f" StepId={STEP}. Some of the step tasks have been OOM Killed."
    )


# Shapes taken from real batch output; every node name and id here is invented.
OOM_KILL_LINE = _oom_kill_line(
    datetime.datetime(2026, 9, 15, 18, 19, 12, 421225, tzinfo=datetime.timezone.utc).timestamp()
)
SRUN_OOM_LINE = "srun: error: node0001-T09: task 7: Out Of Memory"


#: A cycle that ran for ten minutes, so the tests read like real runs rather
#: than bare epoch arithmetic.
BASE = datetime.datetime(2026, 9, 15, 18, 12, 35).timestamp()
CYCLE = 600.0


def _step_closed(local: float) -> str:
    """The line slurm ends a batch output with, stamped on the node's clock."""

    return (
        f" 0: {_stamp(local)} error: *** STEP {STEP} ON node0001-T01 CANCELLED AT"
        f" {time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(local))} DUE TO TASK FAILURE ***"
    )


def _wrapper_output(
    *,
    oom: bool,
    at: float,
    closing_marker: bool = True,
    kill_to_close: float = KILL_TO_CLOSE,
) -> str:
    """One batch output whose last line was written at ``at``.

    ``kill_to_close`` is how long the step took to be torn down after the
    kill, which is the distance between the two stamps inside the file.
    """

    closed = at + NODE_CLOCK_OFFSET
    body = [
        " 0: /usr/local/lib/python3.12/dist-packages/torch/cuda/__init__.py:64: FutureWarning",
        " 2:   import pynvml  # type: ignore[import]",
    ]
    if oom:
        body += [_oom_kill_line(closed - kill_to_close), SRUN_OOM_LINE]
    body.append(f"srun: Terminating StepId={STEP}")
    if closing_marker:
        body.append(_step_closed(closed))
    return "\n".join(body) + "\n"


#: Teardown is all the application log ever holds for one of these cycles.
APP_LOG_TAIL = (
    "\n".join(
        [
            " 213: [rank213] Reducer buckets rebuilt",
            " 2365: Exception ignored in atexit callback",
            " 2365: TypeError: 'NoneType' object is not callable",
        ]
    )
    + "\n"
)


@pytest.fixture
def experiment(tmp_path):
    """logs/ beside slurm_out/, the layout the launcher writes."""

    logs = tmp_path / "logs"
    slurm_out = tmp_path / "slurm_out"
    logs.mkdir()
    slurm_out.mkdir()
    return tmp_path, logs, slurm_out


def _cycle_log(logs, cycle: int, *, mtime: float) -> str:
    """One cycle log, with the bounds the launcher records beside it.

    A cycle is placed by what the launcher wrote in cycle_infos, so a fixture
    without one describes a run that cannot happen: of 1444 cycle logs on one
    cluster, every one that had scheduler evidence had its bounds recorded.
    """

    path = logs / f"run_{JOB}_date_26-09-15_time_18-12-35_cycle{cycle}.log"
    path.write_text(APP_LOG_TAIL)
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


def _batch_output(
    slurm_out,
    task: int,
    *,
    oom: bool,
    at: float,
    closing_marker: bool = True,
    mtime: float | None = None,
    kill_to_close: float = KILL_TO_CLOSE,
) -> str:
    """One batch output for one attempt, ending at ``at``."""

    path = slurm_out / f"slurm-{JOB}_{task}.out"
    path.write_text(
        _wrapper_output(oom=oom, at=at, closing_marker=closing_marker, kill_to_close=kill_to_close)
    )
    stamp = at if mtime is None else mtime
    os.utime(path, (stamp, stamp))
    return str(path)


# --- the line store -------------------------------------------------------


def test_appended_lines_continue_the_source_numbering():
    store = AppendedLineStore(InMemoryLineStore(["first", "second"]), ["extra"])

    assert store.line_count == 3
    assert store.base_line_count == 2
    assert store.appended_line_count == 1
    assert store.line(2) == "second"
    assert store.line(3) == "extra"
    assert store.line(4) is None
    assert [item.text for item in store.log_lines()] == ["first", "second", "extra"]


def test_appended_lines_are_readable_through_a_window_that_spans_the_join():
    store = AppendedLineStore(InMemoryLineStore(["a", "b", "c"]), ["d", "e"])

    spanning = [(item.line, item.text) for item in store.log_lines(start_line=3, end_line=4)]
    assert spanning == [(3, "c"), (4, "d")]
    appended_only = [item.text for item in store.log_lines(start_line=4)]
    assert appended_only == ["d", "e"]
    base_only = [item.text for item in store.log_lines(end_line=2)]
    assert base_only == ["a", "b"]


def test_an_empty_append_leaves_the_source_unchanged():
    store = AppendedLineStore(InMemoryLineStore(["only"]), [])

    assert store.line_count == 1
    assert [item.text for item in store.log_lines()] == ["only"]


# --- attributing a record to a cycle --------------------------------------


def test_the_record_lands_on_the_cycle_whose_log_it_borders(experiment):
    _, logs, slurm_out = experiment
    # Three cycles ten minutes apart; the OOM belongs to the middle one.
    _cycle_log(logs, 0, mtime=BASE)
    middle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    last = _cycle_log(logs, 2, mtime=BASE + 2 * CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)

    found = host_oom.host_oom_evidence(middle)
    assert found is not None
    assert [line.origin for line in found.lines] == [
        os.path.join("slurm_out", f"slurm-{JOB}_58.out")
    ] * 2

    assert host_oom.host_oom_evidence(last) is None
    assert host_oom.host_oom_evidence(_cycle_log(logs, 0, mtime=BASE)) is None


def test_a_record_just_after_the_log_stopped_still_belongs_to_that_cycle(experiment):
    _, logs, slurm_out = experiment
    _cycle_log(logs, 0, mtime=BASE)
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _cycle_log(logs, 2, mtime=BASE + 4 * CYCLE)
    # slurmstepd wrote its record 19 seconds after the log's last line, which
    # is the ordering observed on real runs.
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE + 19)

    assert host_oom.host_oom_evidence(cycle) is not None


def test_a_record_from_an_adjacent_cycle_is_not_borrowed(experiment):
    _, logs, slurm_out = experiment
    _cycle_log(logs, 0, mtime=BASE)
    second = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE - CYCLE)

    assert host_oom.host_oom_evidence(second) is None


def test_another_jobs_batch_output_does_not_vote(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    other = slurm_out / f"slurm-{JOB}0_3.out"
    other.write_text(_wrapper_output(oom=True, at=BASE + CYCLE - 100))
    os.utime(other, (BASE + CYCLE - 100,) * 2)

    assert host_oom.host_oom_evidence(str(cycle)) is None


def test_a_batch_output_without_an_oom_record_contributes_nothing(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 3, oom=False, at=BASE + CYCLE - 100)

    assert host_oom.host_oom_evidence(cycle) is None


def test_a_missing_slurm_out_directory_costs_nothing(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)

    assert host_oom.host_oom_evidence(cycle) is None


def test_a_log_outside_the_allowed_root_is_not_read(experiment):
    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)

    assert host_oom.host_oom_evidence(cycle, allowed_root=str(base)) is not None
    assert host_oom.host_oom_evidence(cycle, allowed_root="/nonexistent") is None


def test_the_launchers_record_is_read_only_inside_the_allowed_root(experiment):
    """The bounds decide which evidence counts, so they are confined too.

    A symlinked cycle_infos would otherwise let a permitted log pick up dates
    from outside the root the request was confined to, and those dates choose
    which records are used.
    """

    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)
    elsewhere = base.parent / "elsewhere"
    (base / "nvrx").rename(elsewhere)
    (base / "nvrx").symlink_to(elsewhere)

    assert host_oom.host_oom_evidence(cycle) is not None
    assert host_oom.host_oom_evidence(cycle, allowed_root=str(base)) is None


def test_a_named_pipe_among_the_launchers_records_is_skipped(experiment):
    """Reading one would block preparation until something wrote to it."""

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)
    os.mkfifo(logs.parent / "nvrx" / JOB / "cycle_infos" / f"cycle_info.{JOB}.0.9")

    assert host_oom.host_oom_evidence(cycle) is not None


def test_many_killed_tasks_are_capped_and_the_remainder_reported(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    for task in range(40):
        _batch_output(slurm_out, task, oom=True, at=BASE + CYCLE - 100)

    found = host_oom.host_oom_evidence(cycle)
    assert found is not None
    assert len(found.lines) == host_oom._MAX_LINES
    assert found.omitted == 40 * 2 - host_oom._MAX_LINES
    assert "40 further matching lines not shown" in found.rendered()[-1]


# --- what L0 then sees ----------------------------------------------------


def test_the_registry_matches_both_appended_markers():
    rows = {row.registry_id: row for row in MVP_SIGNATURES}
    rendered_kill = SiblingLine("slurm_out/x.out", 34, OOM_KILL_LINE.strip()).rendered()
    rendered_srun = SiblingLine("slurm_out/x.out", 35, SRUN_OOM_LINE).rendered()

    assert rows["linux_oom_kill_confirmation"].pattern.search(rendered_kill)
    assert rows["host_oom_task_killed"].pattern.search(rendered_srun)
    # The teardown the log does end with must not match either of them.
    assert not rows["host_oom_task_killed"].pattern.search(
        "TypeError: 'NoneType' object is not callable"
    )


def test_the_snapshot_carries_the_evidence_after_the_logs_own_lines(experiment):
    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda path: host_oom.probe(path, allowed_root=str(base)),),
    )
    snapshot = factory(cycle).snapshot()

    own = APP_LOG_TAIL.splitlines()
    assert list(snapshot.lines)[: len(own)] == own
    appended = list(snapshot.lines)[len(own) :]
    assert appended[0].startswith("---")
    assert any("oom_kill events" in line for line in appended)
    assert any("Out Of Memory" in line for line in appended)
    # Provenance travels in the text, because these line numbers are positions
    # in this view and exist in no file.
    assert all(f"[slurm_out/slurm-{JOB}_58.out:" in line for line in appended[1:])
    # The byte size still describes the file on disk.
    assert snapshot.byte_size == os.path.getsize(cycle)


def test_a_probe_that_raises_leaves_the_source_as_it_was(experiment):
    _, logs, _ = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)

    def broken(log_path: str):
        raise RuntimeError("probe is broken")

    source = SiblingEvidenceSource(LocalLogSource(cycle), probes=(broken,))
    assert list(source.snapshot().lines) == APP_LOG_TAIL.splitlines()


def test_no_probes_returns_the_factory_untouched():
    assert sibling_evidence_log_source_factory(LocalLogSource, ()) is LocalLogSource


def test_a_probe_finding_nothing_leaves_the_source_as_it_was(experiment):
    _, logs, _ = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)

    source = SiblingEvidenceSource(LocalLogSource(cycle), probes=(lambda path: None,))
    snapshot = source.snapshot()
    assert isinstance(snapshot, LogSnapshot)
    assert list(snapshot.lines) == APP_LOG_TAIL.splitlines()


def test_evidence_with_no_lines_renders_nothing():
    assert SiblingEvidence(heading="h", lines=()).rendered() == ()


def test_the_mtime_places_the_record_rather_than_the_marker_inside_it(experiment):
    """The closing marker carries no offset, so it is not what places a record.

    Reading it meant reading a bare local timestamp against cycle bounds that
    are instants; in a container, which runs UTC, that put every record hours
    from the cycle it belonged to. Slurm writes the marker and closes the file
    in the same breath, so the mtime says the same thing and says it as an
    instant.
    """

    _, logs, slurm_out = experiment
    _cycle_log(logs, 0, mtime=BASE)
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(
        slurm_out,
        58,
        oom=True,
        at=BASE + CYCLE - 100,
        closing_marker=False,
        mtime=BASE + CYCLE - 100,
    )

    assert host_oom.host_oom_evidence(cycle) is not None


def test_the_kill_is_placed_by_its_own_stamp_not_by_the_file_ending(experiment):
    """The line that closes a batch output is not the event being placed.

    slurm ends the output with the step cancellation, which reports on the
    kill rather than being it. A step that takes twenty minutes to tear down
    leaves that line twenty minutes late, and placing the record there puts
    it in whichever cycle had started by then - here, the one after the one
    that died.
    """

    _, logs, slurm_out = experiment
    _cycle_log(logs, 0, mtime=BASE)
    killed = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    later = _cycle_log(logs, 2, mtime=BASE + 3 * CYCLE)
    # Killed 100s before its cycle ended, file closed 1200s later, by which
    # time the next cycle is well under way.
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE + 1100, kill_to_close=1200)

    assert host_oom.host_oom_evidence(killed) is not None
    assert host_oom.host_oom_evidence(later) is None


def test_the_distance_back_from_the_file_ending_is_kept_whole(experiment):
    """The stamps carry microseconds, and they are kept.

    The distance between two lines inside one file is exact; the only
    approximation left in placing a record is the flush lag between the
    file's last line and its mtime.
    """

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    path = _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100, kill_to_close=1.75)
    output = next(
        out for out in slurm_out_reader.read_batch_outputs(cycle, JOB) if out.path == path
    )
    kill = next(text for _, text in host_oom._matching_lines(output.text) if "oom_kill" in text)

    assert output.instant_of(kill) == pytest.approx(output.closed_at - 1.75, abs=1e-4)


@pytest.mark.parametrize("reader_zone", ["UTC", "America/Los_Angeles", "Asia/Tokyo"])
def test_the_reader_s_own_timezone_does_not_move_the_record(experiment, reader_zone):
    """The stamps are a clock nothing names, so only gaps between them count.

    Reading one as an absolute time read it in whichever zone the reader
    happened to run in; in a container, which runs UTC, that put every record
    hours from its cycle.
    """

    _, logs, slurm_out = experiment
    _cycle_log(logs, 0, mtime=BASE)
    killed = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE + 1100, kill_to_close=1200)

    before = os.environ.get("TZ")
    os.environ["TZ"] = reader_zone
    time.tzset()
    try:
        assert host_oom.host_oom_evidence(killed) is not None
    finally:
        if before is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = before
        time.tzset()


def test_a_tree_copied_without_its_timestamps_keeps_its_record_unplaced(experiment):
    """What the mtime costs, and the direction the cost falls in.

    A restored or copied directory loses the times its files were written and
    keeps the marker. The record is then dropped rather than attributed to
    whichever cycle the copy happens to land in, which is the safe direction:
    no evidence beats evidence placed in the wrong cycle.
    """

    _, logs, slurm_out = experiment
    _cycle_log(logs, 0, mtime=BASE)
    cycle = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100, mtime=BASE + 10 * CYCLE)

    assert host_oom.host_oom_evidence(cycle) is None


def test_an_oversized_batch_output_is_skipped_rather_than_half_read(experiment, monkeypatch):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)
    monkeypatch.setattr(slurm_out_reader, "MAX_SCAN_BYTES", 1)

    assert host_oom.host_oom_evidence(cycle) is None


def test_a_log_name_without_a_job_id_is_left_alone(tmp_path):
    logs = tmp_path / "logs"
    (tmp_path / "slurm_out").mkdir()
    logs.mkdir()
    path = logs / "run_without_a_job_id.log"
    path.write_text(APP_LOG_TAIL)

    assert host_oom.host_oom_evidence(str(path)) is None


def test_l0_reads_the_appended_lines_as_a_host_oom(experiment):
    """The point of all of it: L0 ends up holding the OOM, not the teardown."""

    from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot

    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda path: host_oom.probe(path, allowed_root=str(base)),),
    )
    bundle = finalize_log_snapshot(factory(cycle).snapshot()).bundle

    matched = {evidence.registry_id for evidence in bundle.registry_matches}
    assert "host_oom_task_killed" in matched
    confirmed = {evidence.registry_id for evidence in bundle.cause_confirmations}
    assert "linux_oom_kill_confirmation" in confirmed

    # Reading the log on its own still finds neither, which is the gap.
    alone = finalize_log_snapshot(LocalLogSource(cycle).snapshot()).bundle
    assert not any(
        evidence.registry_id in {"host_oom_task_killed", "linux_oom_kill_confirmation"}
        for evidence in (*alone.registry_matches, *alone.cause_confirmations)
    )


def test_the_appended_lines_reach_the_model_whole(experiment):
    """A probe already judged these lines relevant; L0B must not re-select them.

    The lines that decide these cases are often the ones no registry row
    matches - a tally across an array, an ordering marker - so leaving them
    to ordinary selection drops exactly the evidence that was worth fetching.
    """

    import json

    from nvidia_resiliency_ext.attribution.restart_agent.l0 import build_l0_model_facing_view
    from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot

    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda path: host_oom.probe(path, allowed_root=str(base)),),
    )
    snapshot = factory(cycle).snapshot()
    assert snapshot.appended_line_count == 3

    finalized = finalize_log_snapshot(snapshot)
    appended = finalized.bundle.sibling_evidence
    assert [item["line"] for item in appended] == [
        snapshot.line_count - 2,
        snapshot.line_count - 1,
        snapshot.line_count,
    ]

    view = build_l0_model_facing_view(finalized.bundle, finalized.decision_evidence)
    shown = json.dumps(view.evidence_bundle)
    for item in appended:
        assert item["text"][:60] in shown

    # Buried at the end of a quarter-million characters these went unread, so
    # the narrative the model is told to read first announces them.
    assert view.failure_narrative["events"][0]["kind"] == "sibling_evidence_appended"
    assert list(view.evidence_bundle)[0] == "sibling_evidence"


def test_a_log_with_no_probe_evidence_reports_none(experiment):
    from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot

    _, logs, _ = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)

    snapshot = LocalLogSource(cycle).snapshot()
    assert snapshot.appended_line_count == 0
    assert finalize_log_snapshot(snapshot).bundle.sibling_evidence == ()


def test_a_record_in_the_next_cycles_grace_period_stays_with_that_cycle(experiment):
    """Two cycles ending close together must not both claim one record.

    Windows wide enough to catch a record on either side overlap when cycles
    end seconds apart, and the earlier one wins by being checked first.
    """

    _, logs, slurm_out = experiment
    _cycle_log(logs, 0, mtime=BASE)
    first = _cycle_log(logs, 1, mtime=BASE + CYCLE)
    # 43 seconds later, the gap measured between two real cycles.
    second = _cycle_log(logs, 2, mtime=BASE + CYCLE + 43)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE + 40)

    assert host_oom.host_oom_evidence(first) is None
    found = host_oom.host_oom_evidence(second)
    assert found is not None


def test_a_named_pipe_is_skipped_rather_than_blocked_on(experiment):
    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)
    os.mkfifo(slurm_out / f"slurm-{JOB}_59.out")

    # Reaches the real output instead of blocking on the pipe.
    found = host_oom.host_oom_evidence(cycle)
    assert found is not None
    assert all(f"{JOB}_59" not in line.origin for line in found.lines)


def test_the_killed_node_reaches_the_failure_evidence(experiment):
    from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot

    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda path: host_oom.probe(path, allowed_root=str(base)),),
    )
    bundle = finalize_log_snapshot(factory(cycle).snapshot()).bundle
    killed = [e for e in bundle.registry_matches if e.registry_id == "host_oom_task_killed"]

    assert killed, "the srun marker should be matched"
    assert killed[0].node == "node0001-T09"


def test_the_sibling_narrative_event_resolves(experiment):
    from nvidia_resiliency_ext.attribution.restart_agent.l0.narrative import (
        build_failure_narrative,
        narrative_references_resolve,
    )
    from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot

    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda path: host_oom.probe(path, allowed_root=str(base)),),
    )
    finalized = finalize_log_snapshot(factory(cycle).snapshot())
    narrative = build_failure_narrative(finalized.bundle, finalized.decision_evidence)

    assert narrative["events"][0]["kind"] == "sibling_evidence_appended"
    assert narrative_references_resolve(finalized.bundle, narrative)


def test_a_replayed_bundle_still_carries_the_appended_lines(experiment, tmp_path):
    """A written bundle is replayed instead of re-reading the log.

    The encoder wrote these and the reader dropped them, so a replay
    analysed without the lines the probe had gone and fetched.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l0.codec import (
        read_l0_bundle,
        write_l0_bundle,
    )
    from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot

    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda path: host_oom.probe(path, allowed_root=str(base)),),
    )
    bundle = finalize_log_snapshot(factory(cycle).snapshot()).bundle
    assert bundle.sibling_evidence

    written = tmp_path / "bundle.json"
    write_l0_bundle(str(written), bundle)
    replayed = read_l0_bundle(str(written), expected_log_path=cycle)

    assert replayed.sibling_evidence == bundle.sibling_evidence


# --- placing the block by its own clock ---------------------------------


def test_the_block_lands_before_the_lines_that_came_after_it(experiment):
    """The ordering objection on #540, answered with the clock both sides use.

    An OOM record written at 03:02 belongs before teardown written at 03:04,
    not after it. Appended at the end it read as the last thing that happened,
    which on a measured cycle was wrong by 109 to 429 seconds.
    """

    _, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    path = logs / "ordered.log"
    path.write_text(
        "\n".join(
            [
                " 0: [2026-09-15 18:10:00] iteration 100/200 | elapsed 1.2",
                " 0: [2026-09-15 18:12:00] iteration 110/200 | elapsed 1.2",
                " 7: [2026-09-15 18:20:00] Exception ignored in atexit callback",
                " 7: [2026-09-15 18:21:00] TypeError: 'NoneType' object is not callable",
            ]
        )
        + "\n"
    )
    base = LocalLogSource(str(path))

    def probe(_log_path, **_kwargs):
        return SiblingEvidence(
            heading="--- the scheduler's own output ---",
            lines=(
                SiblingLine(
                    origin="slurm_out/slurm-1_0.out",
                    origin_line=34,
                    text=" 7: [Sep 15 18:15:00.100000 1 slurmstepd] error: Detected 4 oom_kill events",
                ),
            ),
        )

    source = SiblingEvidenceSource(base, probes=[probe])
    texts = [item.text for item in source.snapshot().line_store.log_lines()]

    record = next(i for i, text in enumerate(texts) if "oom_kill" in text)
    teardown = next(i for i, text in enumerate(texts) if "atexit" in text)
    iteration = next(i for i, text in enumerate(texts) if "18:12:00" in text)
    assert iteration < record < teardown, texts
    assert cycle  # the fixture's own log is untouched


def test_a_log_with_no_clock_keeps_the_block_at_the_end(experiment):
    """Nothing to place it against, so the old behaviour is the right one."""

    _, logs, _ = experiment
    path = logs / "unstamped.log"
    path.write_text(" 0: usage: pretrain.py [-h]\n 0:   [--some-flag SOME_FLAG]\n")

    def probe(_log_path, **_kwargs):
        return SiblingEvidence(
            heading="--- the scheduler's own output ---",
            lines=(
                SiblingLine(
                    origin="slurm_out/slurm-1_0.out",
                    origin_line=34,
                    text=" 7: [Sep 15 18:15:00.100000 1 slurmstepd] error: Detected 4 oom_kill events",
                ),
            ),
        )

    source = SiblingEvidenceSource(LocalLogSource(str(path)), probes=[probe])
    texts = [item.text for item in source.snapshot().line_store.log_lines()]
    assert "oom_kill" in texts[-1], texts


# --- the four findings review raised on the placement -------------------


def _stamped_log(path, count, *, start_hour=1):
    """A log long enough that the anchor sampler actually samples."""

    lines = []
    for i in range(count):
        moment = start_hour * 3600 + i
        h, m, s = moment // 3600, (moment % 3600) // 60, moment % 60
        lines.append(f" 0: [2026-09-15 {h:02d}:{m:02d}:{s:02d}] iteration {i}/{count}")
    path.write_text("\n".join(lines) + "\n")
    return path


def _probe_at(stamp_text, origin_line=34):
    def probe(_log_path, **_kwargs):
        return SiblingEvidence(
            heading="--- the scheduler's own output ---",
            lines=(
                SiblingLine(
                    origin="slurm_out/slurm-1_0.out",
                    origin_line=origin_line,
                    text=f" 7: [{stamp_text} 1 slurmstepd] error: Detected 4 oom_kill events",
                ),
            ),
        )

    return probe


def test_a_kill_after_the_last_sampled_anchor_still_precedes_what_follows(experiment):
    """Review on #552: anchors stop short of the end of the file.

    Sampling 64 points of a 64,000-line log leaves a thousand lines past the
    final anchor. A kill in that stretch was being sent to the very end,
    which is the bug the whole change exists to remove - just moved to the
    last one per cent of the file.
    """

    _, logs, _ = experiment
    path = _stamped_log(logs / "long.log", 4000)
    total = len(path.read_text().splitlines())
    # Anchors are sampled every total/64 lines, so the last one sits near
    # line 3969 of 4000. 02:06:30 is past it and still well short of the end.
    # The half second keeps the assertion off the tie rule: a stamp equal to a
    # line's own is placed after that line, which is its own question.
    source = SiblingEvidenceSource(
        LocalLogSource(str(path)), probes=[_probe_at("Sep 15 02:06:30.500000")]
    )
    store = source.snapshot().line_store

    assert store.insert_at is not None
    assert store.insert_at < total, "a kill before the end must not be sent to the end"
    before = store.line(store.insert_at - 1)
    after = store.line(store.insert_at + store.appended_line_count)
    assert "02:06:30" in before, before
    assert "02:06:31" in after, after


def test_a_kill_after_midnight_does_not_sort_before_the_old_year(experiment):
    """Review on #552: two of the four stamp shapes carry no year."""

    _, logs, _ = experiment
    path = logs / "newyear.log"
    path.write_text(
        "\n".join(
            [
                " 0: [2026-12-31 23:58:00] iteration 10/20",
                " 0: [2026-12-31 23:59:00] iteration 11/20",
                " 7: [2027-01-01 00:05:00] Exception ignored in atexit callback",
            ]
        )
        + "\n"
    )
    source = SiblingEvidenceSource(
        LocalLogSource(str(path)), probes=[_probe_at("Jan 01 00:01:00.000000")]
    )
    texts = [item.text for item in source.snapshot().line_store.log_lines()]

    record = next(i for i, text in enumerate(texts) if "oom_kill" in text)
    old_year = next(i for i, text in enumerate(texts) if "23:59:00" in text)
    new_year = next(i for i, text in enumerate(texts) if "atexit" in text)
    assert old_year < record < new_year, texts


def test_the_bundle_reads_the_block_where_it_was_placed(experiment):
    """Review on #552: taking the last N lines returns teardown instead.

    The finalized bundle must carry the probe's own heading and records, not
    whatever the run happened to write after the moment they describe.
    """

    _, logs, _ = experiment
    path = logs / "placed.log"
    path.write_text(
        "\n".join(
            [
                " 0: [2026-09-15 18:10:00] iteration 100/200",
                " 7: [2026-09-15 18:20:00] Exception ignored in atexit callback",
                " 7: [2026-09-15 18:21:00] TypeError: 'NoneType' object is not callable",
            ]
        )
        + "\n"
    )
    source = SiblingEvidenceSource(
        LocalLogSource(str(path)), probes=[_probe_at("Sep 15 18:15:00.000000")]
    )
    snapshot = source.snapshot()
    store = snapshot.line_store
    first, last = store.appended_span
    # The block is genuinely mid-file, or the rest of this proves nothing.
    assert last < store.line_count

    bundle = build_l0_bundle(str(path), source_log=snapshot)
    texts = [str(item.get("text") or "") for item in (bundle.sibling_evidence or ())]
    assert texts, "the bundle carried no sibling evidence at all"
    assert any("oom_kill" in text for text in texts), texts
    assert not any("atexit" in text for text in texts), texts
    assert not any("NoneType" in text for text in texts), texts


def test_a_saved_bundle_replays_against_the_log_alone(experiment):
    """Review on #540: preparation for a replay reads the log without probes.

    The bundle counts the lines a probe added; preparation does not. The two
    line counts then disagree and the replay is rejected before it starts, on
    a log that never changed. Reading the bundle back is not enough to show
    this - it only appears once the replay is actually finalized.
    """

    _, logs, _ = experiment
    path = logs / "replayed.log"
    path.write_text(
        " 0: [2026-09-15 18:10:00] iteration 100/200\n"
        " 7: [2026-09-15 18:20:00] Exception ignored in atexit callback\n"
    )
    record = " 7: [Sep 15 18:15:00.000000 1 slurmstepd] error: Detected 4 oom_kill events"
    source = SiblingEvidenceSource(
        LocalLogSource(str(path)),
        probes=[
            lambda _p, **_k: SiblingEvidence(
                heading="--- the scheduler's own output ---",
                lines=(SiblingLine(origin="slurm_out/slurm-1_0.out", origin_line=34, text=record),),
            )
        ],
    )
    widened = source.snapshot()
    bundle = build_l0_bundle(str(path), source_log=widened)
    assert bundle.line_count > widened.line_store.base_line_count

    # Replay prepares from the log alone, exactly as the runtime does.
    finalized = finalize_log_snapshot(
        source_log=LocalLogSource(str(path)).snapshot(), l0_bundle=bundle
    )

    assert finalized.source_log.line_count == bundle.line_count
    # The restored view must resolve the bundle's own line numbers, not just
    # add up to the same total: every line number in the bundle is a position
    # in the widened view, so a replay reading the narrow one would resolve
    # them to whatever the run wrote there instead.
    first, last = widened.appended_span
    store = finalized.source_log.line_store
    block = [store.line(n) or "" for n in range(first, last + 1)]
    assert any("oom_kill" in text for text in block), block
    assert not any("atexit" in text for text in block), block
