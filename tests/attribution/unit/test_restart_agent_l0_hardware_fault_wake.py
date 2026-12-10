# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A transport error after a hardware fault is that fault, seen from a peer.

Left as a root candidate it competes with the fault that caused it, and which
of the two gets reported then turns on a model's choice rather than on the
log. One production cycle carrying an uncorrectable NVLink error came back as
an accelerator fault on one run and a lost dataloader worker on the next,
three times each way, with everything else held equal.
"""

from nvidia_resiliency_ext.attribution.restart_agent.l0.assembly import build_l0_bundle
from nvidia_resiliency_ext.attribution.restart_agent.models import CausalRole, RegistryRole

NVLINK_FAULT = (
    "17: [rank17] CUDA error: cudaErrorNvlinkUncorrectable: "
    "uncorrectable NVLink error detected during the execution"
)
CONNECTION_RESET = (
    "42: [rank42]:[W1130 05:47:10.652561084 TCPStore.cpp:125] [c10d] recvValue failed on "
    "SocketImpl(fd=61, addr=[node-a]:46818, remote=[node-b]:35947): "
    "ConnectionResetError: Connection reset by peer"
)


def _write_log(tmp_path, lines):
    path = tmp_path / "cycle0.log"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _progress(iteration):
    return f" 0: [2026-12-01 05:44:12.854383] iteration {iteration}/601014 | loss 1.0"


def _observation_at(bundle, line):
    for observation in bundle.registry_matches:
        if observation.line == line:
            return observation
    return None


def test_a_reset_after_a_hardware_fault_does_not_compete_with_it(tmp_path):
    bundle = build_l0_bundle(_write_log(tmp_path, [_progress(100), NVLINK_FAULT, CONNECTION_RESET]))

    primary = bundle.deterministic_primary_candidate
    assert primary is not None
    assert primary.registry_id == "gpu_hardware_fault"

    reset = _observation_at(bundle, 3)
    assert reset is not None
    assert reset.role == RegistryRole.CASCADE_CANDIDATE.value
    assert reset.causal_role == CausalRole.CASCADE.value


def test_a_reset_with_no_hardware_fault_above_it_stays_a_root(tmp_path):
    """Demotion is about what preceded it, not about the exception class."""

    bundle = build_l0_bundle(_write_log(tmp_path, [_progress(100), CONNECTION_RESET]))

    reset = _observation_at(bundle, 2)
    assert reset is not None
    assert reset.role != RegistryRole.CASCADE_CANDIDATE.value
    assert reset.causal_role != CausalRole.CASCADE.value


def test_a_reset_above_the_fault_is_still_its_wake(tmp_path):
    """Line order is sequence only within one rank.

    Ranks write into one file as they go, so a reset can land well above the
    CUDA error it followed - nine thousand lines above it, in the log this
    came from. The direction is not in doubt either way: a peer closing a
    socket cannot produce an uncorrectable NVLink error, and the reverse is
    routine.
    """

    bundle = build_l0_bundle(_write_log(tmp_path, [_progress(100), CONNECTION_RESET, NVLINK_FAULT]))

    reset = _observation_at(bundle, 2)
    assert reset is not None
    assert reset.causal_role == CausalRole.CASCADE.value


def test_a_lost_dataloader_worker_is_left_alone(tmp_path):
    """EOFError is deliberately not demoted.

    It is what a lost worker looks like as well as what a dead peer looks
    like, so demoting it here would settle category 41 in the registry rather
    than where that question is actually asked.
    """

    eof = "13: [rank13] EOFError: eof occurred in violation of protocol"
    bundle = build_l0_bundle(_write_log(tmp_path, [_progress(100), NVLINK_FAULT, eof]))

    observation = _observation_at(bundle, 3)
    assert observation is not None
    assert observation.causal_role != CausalRole.CASCADE.value


def test_the_bundle_anchors_on_the_fault_not_the_reset(tmp_path):
    """The episode machinery picks the primary last, and wins.

    Demoting the observation alone was not enough: `_select_primary_candidate`
    returned the hardware fault and `_canonicalize_episode_primary` then
    replaced it from a failure episode, whose own causal hint knew only about
    teardown. On the production cycle this came from, the bundle anchored on a
    connection reset nine thousand lines above the CUDA error that caused it.
    """

    bundle = build_l0_bundle(
        _write_log(
            tmp_path,
            [
                _progress(100),
                CONNECTION_RESET,
                "Traceback (most recent call last):",
                CONNECTION_RESET,
                NVLINK_FAULT,
            ],
        )
    )

    primary = bundle.deterministic_primary_candidate
    assert primary is not None, "a demoted reset must not empty the slot"
    assert primary.registry_id == "gpu_hardware_fault"
