# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The launcher already records when a cycle began and ended.

Inferring it from when a file was last written was guessing at something
already known, and guessing in the reader's own timezone: a container two
hours from the cluster placed a cycle's evidence in no cycle at all. These
stamps carry an explicit offset, so every reader agrees.
"""

import json
import os
import time

import pytest

from nvidia_resiliency_ext.services.attrsvc.sibling_evidence import (
    RECORDED_CYCLE_SLACK_SECONDS,
    cycle_claim,
)

#: 2026-11-22T01:01:00Z and 2026-11-22T01:18:27Z, an arbitrary real-shaped span.
CYCLE_START = 1795316460.0
CYCLE_END = 1795317507.0


def _run(tmp_path, *, with_cycle_info=True, cycle=1, spans=None, logs_relative="logs"):
    experiment = tmp_path / "myexperiment"
    logs = experiment / logs_relative
    logs.mkdir(parents=True)
    log = logs / f"run_7000001_date_26-11-22_time_01-00-00_cycle{cycle}.log"
    log.write_text("x\n")
    if with_cycle_info:
        infos = experiment / "nvrx" / "7000001" / "cycle_infos"
        infos.mkdir(parents=True)
        for number, (start, end) in (
            spans
            or {
                0: (CYCLE_START - 3600, CYCLE_START - 60),
                1: (CYCLE_START, CYCLE_END),
            }
        ).items():
            (infos / f"cycle_info.7000001.0.{number}").write_text(
                json.dumps(
                    {
                        "job_id": "7000001",
                        "cycle_number": number,
                        "cycle_start_time": time.strftime(
                            "%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime(start)
                        ),
                        "cycle_end_time": time.strftime(
                            "%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime(end)
                        ),
                    }
                )
            )
    return str(log)


@pytest.fixture
def reader_timezone(request):
    before = os.environ.get("TZ")
    os.environ["TZ"] = request.param
    time.tzset()
    yield request.param
    if before is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = before
    time.tzset()


@pytest.mark.parametrize(
    "reader_timezone", ["UTC", "America/Los_Angeles", "Asia/Tokyo"], indirect=True
)
def test_the_recorded_bounds_are_the_same_instant_everywhere(tmp_path, reader_timezone):
    claim = cycle_claim(_run(tmp_path))

    assert claim is not None
    assert claim.start == pytest.approx(CYCLE_START, abs=1.0), reader_timezone
    assert claim.end == pytest.approx(CYCLE_END, abs=1.0), reader_timezone


def test_a_record_inside_the_cycle_is_claimed(tmp_path):
    claim = cycle_claim(_run(tmp_path))

    assert claim.claims(CYCLE_END - 1)
    assert claim.claims(CYCLE_START + 1)


def test_the_scheduler_writing_just_after_the_close_is_still_ours(tmp_path):
    """The kill lands either side of the moment the launcher closes the cycle."""

    claim = cycle_claim(_run(tmp_path))

    assert claim.claims(CYCLE_END + RECORDED_CYCLE_SLACK_SECONDS - 1)
    assert not claim.claims(CYCLE_END + RECORDED_CYCLE_SLACK_SECONDS + 1)


def test_another_cycles_record_is_not_ours(tmp_path):
    """Hours away, which the previous hour-wide margin would have accepted."""

    claim = cycle_claim(_run(tmp_path))

    assert not claim.claims(CYCLE_START - 1800)


def test_without_the_launchers_record_there_is_no_claim(tmp_path):
    """No recorded bounds means no placement, rather than a guessed one.

    Of 1444 cycle logs on one cluster, 59 had no cycle_info - and not one of
    those 59 had a batch output to place, so inferring bounds from file
    timestamps bought nothing and cost a timezone bug.
    """

    assert cycle_claim(_run(tmp_path, with_cycle_info=False)) is None


def test_two_cycles_ending_close_together_split_the_gap(tmp_path):
    """Neither of a pair of adjacent cycles reaches into the other.

    The margin exists for a scheduler record written as the step dies, a few
    seconds either side of the launcher closing the cycle. Two cycles ended
    43s apart on a real run, so a fixed margin on each side would have had
    both of them claiming the same record.
    """

    spans = {
        1: (CYCLE_START, CYCLE_END),
        2: (CYCLE_END + 43, CYCLE_END + 900),
    }
    first = cycle_claim(_run(tmp_path, spans=spans))
    second = cycle_claim(_run(tmp_path / "next", spans=spans, cycle=2))

    assert not first.claims(CYCLE_END + 40)
    assert second.claims(CYCLE_END + 40)
    assert first.claims(CYCLE_END + 1)
    assert not second.claims(CYCLE_END + 1)


def test_the_record_is_found_when_the_logs_sit_deeper_than_it(tmp_path):
    """The layout that already moved slurm_out out of reach, in 507d2bc6.

    A run may file its application logs under ``<experiment>/benchmark/logs``
    while the launcher keeps writing to ``<experiment>``. Looking one level
    up and no further would now lose every such run outright, because there
    is no longer anything to fall back to.
    """

    log = _run(tmp_path, logs_relative="benchmark/logs")

    claim = cycle_claim(log)
    assert claim is not None
    assert claim.start == pytest.approx(CYCLE_START, abs=1.0)
