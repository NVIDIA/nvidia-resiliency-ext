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
    LocalLogSource,
    LogSnapshot,
)
from nvidia_resiliency_ext.attribution.restart_agent.l0 import build_l0_bundle
from nvidia_resiliency_ext.attribution.restart_agent.l0.sibling_stream import (
    SourceLine,
    classify_sibling_lines,
)
from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot
from nvidia_resiliency_ext.services.attrsvc import host_oom
from nvidia_resiliency_ext.services.attrsvc import slurm_out as slurm_out_reader
from nvidia_resiliency_ext.services.attrsvc.sibling_evidence import (
    SiblingEvidence,
    SiblingEvidenceSource,
    SiblingLine,
    collect,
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
    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    for task in range(40):
        _batch_output(slurm_out, task, oom=True, at=BASE + CYCLE - 100)

    found = host_oom.host_oom_evidence(cycle)
    assert found is not None
    assert len(found.lines) == host_oom._MAX_LINES
    assert found.omitted == 40 * 2 - host_oom._MAX_LINES

    # The count has to survive the seam, or a run where 40 tasks were killed
    # reads as a run where _MAX_LINES were. It is a statement about the file
    # rather than a line in it, so it carries no source line.
    carried = collect(cycle, (lambda path: host_oom.probe(path, allowed_root=str(base)),))
    # Two statements about the source rather than lines in it: the heading
    # saying what the probe found, and this count.
    remainder = [line for line in carried if line.source_line is None and "further" in line.text]
    assert len(remainder) == 1
    assert f"{found.omitted} further matching lines not shown" in remainder[0].text


# --- what L0 then sees ----------------------------------------------------


def test_the_registry_classifies_both_markers_without_seeing_the_log():
    """The registry stays authoritative. A probe decides what to read; what
    the line means is decided here, exactly as it is for the log's own lines,
    and without the line having to be inside the log to be read at all."""

    evidence = classify_sibling_lines(
        (
            SourceLine("slurm_out/x.out", 34, OOM_KILL_LINE.strip()),
            SourceLine("slurm_out/x.out", 35, SRUN_OOM_LINE),
            SourceLine("slurm_out/x.out", 36, "TypeError: 'NoneType' object is not callable"),
        )
    )

    by_id = {item.registry_id: item for item in evidence}
    assert "linux_oom_kill_confirmation" in by_id
    assert "host_oom_task_killed" in by_id
    # Real coordinates, and no position in a log these lines are not in.
    assert by_id["host_oom_task_killed"].source == "slurm_out/x.out"
    assert by_id["host_oom_task_killed"].source_line == 35
    assert by_id["host_oom_task_killed"].line is None
    # The teardown the log does end with must not be read as the kill.
    assert "host_oom_task_killed" not in {
        item.registry_id for item in evidence if item.source_line == 36
    }


def test_the_snapshot_carries_the_evidence_beside_the_log_not_inside_it(experiment):
    """The seam. The log's own lines are untouched and keep their own numbers;
    what another file said travels beside them, with the number it has there.
    """

    base, logs, slurm_out = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)
    _batch_output(slurm_out, 58, oom=True, at=BASE + CYCLE - 100)

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda path: host_oom.probe(path, allowed_root=str(base)),),
    )
    snapshot = factory(cycle).snapshot()

    # Nothing was added to the log, so nothing acquired a number that is a
    # position in a buffer and exists in no file.
    assert list(snapshot.lines) == APP_LOG_TAIL.splitlines()

    found = snapshot.sibling_lines
    assert any("oom_kill events" in line.text for line in found)
    assert any("Out Of Memory" in line.text for line in found)
    assert {line.source for line in found} == {f"slurm_out/slurm-{JOB}_58.out"}
    # Real positions in that file, which a reader can look up.
    # The heading describes the source rather than sitting in it; everything
    # it introduces has a real position a reader can look up.
    assert sum(1 for line in found if line.source_line is None) == 1
    assert all(line.source_line is not None for line in found if not line.text.startswith("---"))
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


def test_the_evidence_reaches_the_model_whole_and_says_where_it_came_from(experiment):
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
    assert len(snapshot.sibling_lines) == 3  # the heading, then the two records

    finalized = finalize_log_snapshot(snapshot)
    found = finalized.bundle.sibling_evidence
    # The heading and the two records it introduces, all from one file.
    assert [item["source"] for item in found] == [f"slurm_out/slurm-{JOB}_58.out"] * 3
    assert [isinstance(item["source_line"], int) for item in found] == [False, True, True]
    # No position in the log under analysis is claimed for any of them.
    assert all("line" not in item for item in found)

    view = build_l0_model_facing_view(finalized.bundle, finalized.decision_evidence)
    shown = json.dumps(view.evidence_bundle)
    for item in found:
        assert item["text"][:60] in shown
        assert item["source"] in shown

    # Buried at the end of a quarter-million characters these went unread, so
    # the narrative the model is told to read first announces them.
    assert view.failure_narrative["events"][0]["kind"] == "sibling_evidence_read"
    assert list(view.evidence_bundle)[0] == "sibling_evidence"


def test_a_log_with_no_probe_evidence_reports_none(experiment):
    from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot

    _, logs, _ = experiment
    cycle = _cycle_log(logs, 0, mtime=BASE + CYCLE)

    snapshot = LocalLogSource(cycle).snapshot()
    assert snapshot.sibling_lines == ()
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

    assert narrative["events"][0]["kind"] == "sibling_evidence_read"
    # The event cites no line in this log, because these lines are not in it.
    assert narrative["events"][0].get("line") is None
    assert narrative_references_resolve(finalized.bundle, narrative)


def test_a_replayed_bundle_still_carries_the_sibling_evidence(experiment, tmp_path):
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


def test_a_saved_bundle_replays_against_the_log_alone(experiment):
    """Review on #540: preparation for a replay reads the log without probes.

    When the evidence was carried inside the log, the bundle counted lines
    that preparation did not, the two counts disagreed, and the replay was
    rejected on a log that never changed - which took a restored view to work
    around. Carried beside the log there is nothing to restore: the count the
    bundle holds is the log's own either way.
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
    snapshot = source.snapshot()
    bundle = build_l0_bundle(str(path), source_log=snapshot)

    # The log's own line count, with or without the probe.
    assert bundle.line_count == LocalLogSource(str(path)).snapshot().line_count

    finalized = finalize_log_snapshot(
        source_log=LocalLogSource(str(path)).snapshot(), l0_bundle=bundle
    )
    assert finalized.source_log.line_count == bundle.line_count
    # And the evidence is still there, keyed to the file it is really in.
    assert {item["source"] for item in bundle.sibling_evidence} == {"slurm_out/slurm-1_0.out"}
    # None for the heading, which is about the file rather than in it.
    assert [item["source_line"] for item in bundle.sibling_evidence] == [None, 34]


# --- what a record from another file still has to carry -------------------


def test_a_kill_carries_the_identity_history_matches_on():
    """Review on #563: a sibling primary with no root fingerprint makes L3
    report missing_root_fingerprint, so a job being OOM-killed every cycle
    never accumulates against its retry budget - which is the one thing
    repeated host OOM has to do."""

    evidence = classify_sibling_lines((SourceLine("slurm_out/slurm-1_0.out", 35, SRUN_OOM_LINE),))

    killed = next(item for item in evidence if item.registry_id == "host_oom_task_killed")
    assert killed.root_fingerprint
    assert killed.root_fingerprint_source == "l0_registry"


def test_two_cycles_killed_the_same_way_share_one_identity():
    """The fingerprint has to be stable across cycles, or each kill looks new
    and the budget never exhausts."""

    first = classify_sibling_lines((SourceLine("slurm_out/slurm-1_0.out", 35, SRUN_OOM_LINE),))
    second = classify_sibling_lines((SourceLine("slurm_out/slurm-2_7.out", 412, SRUN_OOM_LINE),))

    assert first[0].root_fingerprint == second[0].root_fingerprint


def test_the_public_payload_says_where_the_evidence_is():
    """A citation that cannot be opened is not a citation. ``line`` is null
    for a record that is not in this log, so the file and the line inside it
    have to travel in the payload a reader actually gets."""

    evidence = classify_sibling_lines((SourceLine("slurm_out/slurm-1_0.out", 35, SRUN_OOM_LINE),))
    payload = evidence[0].to_failure_payload()

    assert payload["source"] == "slurm_out/slurm-1_0.out"
    assert payload["source_line"] == 35
    assert payload["line"] is None
    # An ordering is not a location, and must not read like one.
    assert "order_line" not in payload


def test_a_bundle_written_before_this_change_still_replays(experiment, tmp_path):
    """Review on #563: rows written as line/text carry no source, and a reader
    that indexes one raises before analysis starts.

    Built by writing a real bundle and rewriting only its sibling rows to the
    shape the previous design wrote, which is the case that actually occurs.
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

    written = tmp_path / "legacy.json"
    write_l0_bundle(str(written), bundle)
    payload = json.loads(written.read_text())
    payload["bundle"]["sibling_evidence"] = [
        {"line": 7 + index, "text": row["text"]}
        for index, row in enumerate(payload["bundle"]["sibling_evidence"])
    ]
    written.write_text(json.dumps(payload))

    restored = read_l0_bundle(str(written), expected_log_path=cycle)

    assert [item["text"] for item in restored.sibling_evidence] == [
        row["text"] for row in payload["bundle"]["sibling_evidence"]
    ]
    assert restored.sibling_evidence[0]["line"] == 7
    assert "source" not in restored.sibling_evidence[0]


def test_a_kill_on_the_exceptions_own_line_still_precedes_it(experiment):
    """Review on #563: order_position returns the line a record falls
    *before*, so a kill stamped between the last progress line and the
    terminal exception lands on that exception's line. Comparing with ``<``
    then lets the episode rename the kill to the exception it caused.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l0.streaming import finalize_log_snapshot

    base, logs, slurm_out = experiment
    path = logs / f"run_{JOB}_date_26-09-15_time_18-12-35_cycle0.log"
    # Progress, then the exception, written around the moment the kill
    # carries so that the only line it can be placed before is the
    # exception's own. Derived rather than guessed: the stepd stamp is on the
    # node's clock, which is not the clock the cycle bounds are on.
    kill_at = BASE + CYCLE - 100
    kill_local = kill_at + NODE_CLOCK_OFFSET - KILL_TO_CLOSE

    def _app(moment: float) -> str:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(moment))

    path.write_text(
        f" 0: [{_app(kill_local - 60)}] iteration 100/200"
        " | elapsed time per iteration (ms): 900\n"
        f" 3: [{_app(kill_local + 60)}] RuntimeError: CUDA error:"
        " unspecified launch failure\n"
    )
    os.utime(path, (BASE + CYCLE, BASE + CYCLE))
    infos = logs.parent / "nvrx" / JOB / "cycle_infos"
    infos.mkdir(parents=True, exist_ok=True)
    (infos / f"cycle_info.{JOB}.0.0").write_text(
        json.dumps(
            {
                "job_id": JOB,
                "cycle_number": 0,
                "cycle_start_time": _utc(BASE),
                "cycle_end_time": _utc(BASE + CYCLE),
            }
        )
    )
    _batch_output(slurm_out, 58, oom=True, at=kill_at)

    factory = sibling_evidence_log_source_factory(
        LocalLogSource,
        (lambda p: host_oom.probe(p, allowed_root=str(base)),),
    )
    snapshot = factory(str(path)).snapshot()
    placed = {line.order_line for line in snapshot.sibling_lines}
    assert placed == {2}, f"the fixture must put the kill on the exception's line, got {placed}"

    bundle = finalize_log_snapshot(snapshot).bundle
    primary = bundle.deterministic_primary_candidate

    assert primary is not None
    assert primary.registry_id == "host_oom_task_killed"


def test_a_sibling_confirmation_attaches_to_the_bare_kill_it_explains():
    """Review on #540: a confirmation read from beside the log has no line in
    it, and ``_attach_cause_confirmations`` skipped anything without one.

    Category 31 is recognised by either of two surfaces, and this is the one
    the corpus never exercised: a bare ``Killed`` in the log, corroborated by
    the scheduler's count of oom_kill events, with no ``srun`` root marker.
    An uncorroborated bare kill is deliberately not promoted, so losing the
    confirmation loses the case.

    Exercised directly rather than through a whole run: an episode forms from
    surrounding context this fixture would otherwise have to reproduce, and
    what is under test is which confirmations can reach one.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l0.assembly import (
        _attach_cause_confirmations,
    )
    from nvidia_resiliency_ext.attribution.restart_agent.models import (
        FailureEpisode,
        FailureEvidence,
        LogLine,
    )

    killed = " 3: Killed"
    lines = [LogLine(line=1, text=" 0: iteration 100/200"), LogLine(line=2, text=killed)]
    episode = FailureEpisode(
        episode_id="fe-1",
        start_line=2,
        end_line=2,
        first_exception_line=2,
        status="terminal",
        terminal_exception_line=2,
        terminal_exception_quote=killed,
    )
    confirmation = FailureEvidence(
        failure_class="linux_oom_kill_confirmation",
        signature="Detected 153 oom_kill events",
        root_fingerprint="fp",
        fault_outcome="terminal",
        registry_id="linux_oom_kill_confirmation",
        role="cause_confirmation",
        # The shape that used to be skipped: no line in this log, and a
        # position in its ordering.
        line=None,
        source="slurm_out/slurm-1_0.out",
        source_line=34,
        order_line=2,
    )

    attached = _attach_cause_confirmations(lines, [episode], [confirmation], ())

    assert attached[
        0
    ].cause_confirmations, "the bare kill's episode should carry the confirmation that explains it"
