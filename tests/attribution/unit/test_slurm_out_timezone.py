# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a batch output sits in time must not depend on who is reading it.

The closing marker slurm writes carries no UTC offset. Reading it as the
reader's own local time put it hours from the mtime it is compared against,
so every line was refused as belonging to no cycle. On a host set to the
cluster's timezone that is invisible; in a container, which runs UTC, it
silently removed both scheduler-side probes.
"""

import datetime
import os
import time

import pytest

from nvidia_resiliency_ext.services.attrsvc.slurm_out import BatchOutput

#: An arbitrary instant, and the wall clock a cluster at UTC+9 would write
#: for it. Nothing here is the test host's own timezone.
CLOSED_AT = 1763800707.0
CLUSTER_OFFSET_HOURS = 9


def _output(tmp_path, text):
    path = tmp_path / "slurm-7000001_0.out"
    path.write_text(text)
    os.utime(path, (CLOSED_AT, CLOSED_AT))
    return BatchOutput(name=path.name, path=str(path), task="0", text=text)


def _marker_text():
    stamp = datetime.datetime.fromtimestamp(
        CLOSED_AT, datetime.timezone(datetime.timedelta(hours=CLUSTER_OFFSET_HOURS))
    ).strftime("%Y-%m-%dT%H:%M:%S")
    return f"slurmstepd: error: *** STEP 7000001.0 ON node-a CANCELLED AT {stamp} ***\n"


@pytest.fixture
def reader_timezone(request):
    """Run the body as a reader in ``request.param``, then restore."""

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
def test_the_marker_lands_on_the_same_instant_in_every_timezone(tmp_path, reader_timezone):
    closed = _output(tmp_path, _marker_text()).closed_at

    # Within the second: the marker has second precision, the mtime has more.
    assert closed == pytest.approx(CLOSED_AT, abs=1.0), reader_timezone


@pytest.mark.parametrize("reader_timezone", ["UTC", "Asia/Tokyo"], indirect=True)
def test_an_output_with_no_marker_still_falls_back_to_its_mtime(tmp_path, reader_timezone):
    closed = _output(tmp_path, "srun: error: node-a: task 0: Out Of Memory\n").closed_at

    assert closed == pytest.approx(CLOSED_AT, abs=1.0)


@pytest.mark.parametrize("reader_timezone", ["UTC"], indirect=True)
def test_a_restored_tree_still_lets_its_marker_win(tmp_path, reader_timezone):
    """A copied tree keeps the marker and loses the mtime.

    When the two disagree by more than any timezone, the mtime is the one
    that cannot be trusted, so the marker still decides - read as this
    reader's local time, because nothing in the file says what else it could
    be. Pinned under UTC so the anchoring added for containers cannot quietly
    take this case over.
    """

    far = CLOSED_AT + 86400 * 365
    stamp = datetime.datetime.fromtimestamp(far, datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S"
    )
    text = f"slurmstepd: error: *** STEP 7000001.0 ON node-a CANCELLED AT {stamp} ***\n"

    closed = _output(tmp_path, text).closed_at

    assert closed == pytest.approx(far, abs=1.0)
    assert closed != pytest.approx(CLOSED_AT, abs=1.0)
