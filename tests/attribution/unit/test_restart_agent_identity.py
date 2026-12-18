# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable failure-identity normalization behavior."""

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.identity import (
    fingerprint_for,
    normalize_token,
    normalized_pattern,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    (
        (
            "E207 12:34:56.123 rank=7 cuda:3 RuntimeError: boom",
            "runtimeerror_boom",
        ),
        (
            "rank7:pid42 cuda:3 GPU_9 iteration=15 bucket#2 failure",
            "failure",
        ),
        (
            "node=worker-a17 device 4 retry 2 attempt 3 line 99",
            "",
        ),
        (
            "2026-07-25T12:34:56Z loss=inf at 0xdeadbeef",
            "loss_inf_at",
        ),
        (
            "allocated 16 GiB after 250ms",
            "allocated_after",
        ),
    ),
)
def test_normalize_token_removes_volatile_routing_fields(text, expected):
    assert normalize_token(text) == expected


def test_normalized_pattern_retains_stable_words_and_replaces_free_numbers():
    text = "RuntimeError code 17 on tensor shard 23"

    assert normalized_pattern(text) == "runtimeerror_code_n_on_tensor_shard_n"


def test_the_number_of_oom_kills_is_not_part_of_the_identity():
    """Consecutive cycles of one host OOM report different kill counts.

    Measured on one job: 153, then 155, then 154. Keeping the count makes
    each cycle a new root, so a retry budget that matches on root never
    reaches its ceiling and the restart loop runs forever.
    """

    counts = (153, 155, 154)
    fingerprints = {
        fingerprint_for("linux_oom_kill_confirmation", [f"Detected {n} oom_kill events"])
        for n in counts
    }

    assert fingerprints == {"linux_oom_kill_confirmation:detected_oom_kill_events"}


def test_dropping_the_count_still_separates_host_oom_from_other_failures():
    host_oom = fingerprint_for("linux_oom_kill_confirmation", ["Detected 153 oom_kill events"])
    cuda_oom = fingerprint_for("cuda_oom", ["torch.OutOfMemoryError: CUDA out of memory"])

    assert host_oom != cuda_oom
    assert host_oom is not None and "oom_kill_events" in host_oom
