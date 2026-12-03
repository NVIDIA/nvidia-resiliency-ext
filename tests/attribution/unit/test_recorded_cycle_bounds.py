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
    recorded_cycle_claim,
)

#: 2026-11-22T01:01:00Z and 2026-11-22T01:18:27Z, an arbitrary real-shaped span.
CYCLE_START = 1795316460.0
CYCLE_END = 1795317507.0


def _run(tmp_path, *, with_cycle_info=True, cycle=1):
    experiment = tmp_path / "myexperiment"
    logs = experiment / "logs"
    logs.mkdir(parents=True)
    log = logs / f"run_7000001_date_26-11-22_time_01-00-00_cycle{cycle}.log"
    log.write_text("x\n")
    if with_cycle_info:
        infos = experiment / "nvrx" / "7000001" / "cycle_infos"
        infos.mkdir(parents=True)
        for number, (start, end) in {
            0: (CYCLE_START - 3600, CYCLE_START - 60),
            1: (CYCLE_START, CYCLE_END),
        }.items():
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
    claim = recorded_cycle_claim(_run(tmp_path))

    assert claim is not None
    assert claim.recorded
    assert claim.start == pytest.approx(CYCLE_START, abs=1.0), reader_timezone
    assert claim.end == pytest.approx(CYCLE_END, abs=1.0), reader_timezone


def test_a_record_inside_the_cycle_is_claimed(tmp_path):
    claim = recorded_cycle_claim(_run(tmp_path))

    assert claim.claims(CYCLE_END - 1)
    assert claim.claims(CYCLE_START + 1)


def test_the_scheduler_writing_just_after_the_close_is_still_ours(tmp_path):
    """The kill lands either side of the moment the launcher closes the cycle."""

    claim = recorded_cycle_claim(_run(tmp_path))

    assert claim.claims(CYCLE_END + RECORDED_CYCLE_SLACK_SECONDS - 1)
    assert not claim.claims(CYCLE_END + RECORDED_CYCLE_SLACK_SECONDS + 1)


def test_another_cycles_record_is_not_ours(tmp_path):
    """Hours away, which the previous hour-wide margin would have accepted."""

    claim = recorded_cycle_claim(_run(tmp_path))

    assert not claim.claims(CYCLE_START - 1800)


def test_without_the_launchers_record_it_still_falls_back(tmp_path):
    """Older runs wrote no cycle_infos, and must keep working."""

    log = _run(tmp_path, with_cycle_info=False)

    assert recorded_cycle_claim(log) is None
    fallback = cycle_claim(log)
    assert fallback is not None
    assert not fallback.recorded
    assert fallback.claims(os.path.getmtime(log))
