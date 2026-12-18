# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cat 45: the host cannot pin memory for the fabric.

Six production alerts across four jobs were all filed as cat 8, IB port flap
with an NCCL watchdog timeout, and restarted. None of them had a port flap:
no link event, no async event, no watchdog line anywhere in the logs. What
they had was a memory-region registration call failing with ENOMEM, between
one and twenty-seven times per cycle, a few minutes into a run that had
logged one iteration.

Cat 8 restarts because a flap clears. This does not clear in place: every
in-job retry failed, and one job spent two more thousand-node allocations
proving it before the retry budget ran out. It does clear on a *new*
allocation - the same configuration later ran to thousands of iterations -
which is what makes stopping the right move rather than a verdict that the
job is broken.

These tests pin the discrimination, because the surfaces are close enough
that the registry is the only thing keeping them apart.
"""

from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import (
    MVP_SIGNATURES,
    match_registry,
)
from nvidia_resiliency_ext.attribution.restart_agent.l1.categories import category_by_id

RDMA_CATEGORY_ID = 45

#: Verbatim apart from the node and process ids, which are invented.
REGISTRATION_FAILED = (
    "node0001-T05:2022960:2049042 [2] misc/ibvwrap.cc:217 (wrap_ibv_reg_mr_iova2) "
    "NCCL WARN Call to ibv_reg_mr_iova2 failed with error Cannot allocate memory"
)

#: The three surfaces this must not be confused with.
PORT_ERROR = "NCCL WARN NET/IB : node0001-T05:1 Got non-fatal async event: port error(4)"
OOM_KILL = "[slurmstepd] error: Detected 153 oom_kill events in StepId=1.0."
CUDA_OOM = "CUDA out of memory. Tried to allocate 2.00 GiB"


def test_the_registration_failure_is_matched():
    assert "rdma_memory_registration_failed" in {
        row.registry_id for row in match_registry(REGISTRATION_FAILED)
    }


def test_it_is_not_confused_with_the_three_surfaces_beside_it():
    """A port flap restarts, an OOM kill is a different mechanism, and a CUDA
    OOM is device memory rather than host memory pinned for the fabric."""

    matched = {row.registry_id for row in match_registry(REGISTRATION_FAILED)}
    assert "nccl_rdma_port_error_event" not in matched

    for other in (PORT_ERROR, OOM_KILL, CUDA_OOM):
        assert "rdma_memory_registration_failed" not in {
            row.registry_id for row in match_registry(other)
        }, other


def test_the_gap_in_the_pattern_is_bounded():
    """An unbounded gap lets any later mention of memory on a long line answer
    for the call. One production log carries a single line of several
    megabytes, where that is not hypothetical."""

    row = next(
        item for item in MVP_SIGNATURES if item.registry_id == "rdma_memory_registration_failed"
    )
    far_apart = "ibv_reg_mr_iova2 called" + (" padding" * 200) + " Cannot allocate memory"

    assert not row.pattern.search(far_apart)


def test_the_category_stops():
    """The whole point. Cat 8 restarts, and restarting is what wasted two
    thousand-node allocations on one of these jobs."""

    category = category_by_id(RDMA_CATEGORY_ID)
    assert category is not None
    assert category.decision == "STOP"


def test_the_category_says_why_it_is_not_the_two_it_resembles():
    description = category_by_id(RDMA_CATEGORY_ID).description

    for other in ("cat 8", "cat 31"):
        assert other in description


def test_the_category_does_not_claim_the_job_is_broken():
    """It stops because an in-job restart reuses the hosts the failure follows,
    not because the configuration cannot work - it demonstrably does once the
    scheduler places it elsewhere. A description that said otherwise would send
    someone to debug a workload that is fine.

    Review on #564: this asserted "allocation", which is the one word that
    cannot carry the point here. The description opens on a memory allocation
    failing, so the same word at the end read as that rather than as where the
    job was placed. "Placement" is the claim being pinned.
    """

    description = category_by_id(RDMA_CATEGORY_ID).description.lower()

    assert "placement" in description
    for overclaim in ("will not recover", "cannot run", "permanently", "never"):
        assert overclaim not in description


def test_a_bare_registration_error_is_not_dropped_before_the_row_is_consulted():
    """Review on #564: ``match_registry`` applies a global trigger-term filter
    before any row is reached, so a row whose only distinctive wording is the
    call name needs that name in the global list too.

    The fixture above carries ``NCCL``, ``failed`` and ``error``, every one of
    which is already a global term - so it passes the filter for reasons that
    have nothing to do with this row, and hides the gap.
    """

    bare = "ibv_reg_mr_iova2: ENOMEM"

    assert "rdma_memory_registration_failed" in {row.registry_id for row in match_registry(bare)}
