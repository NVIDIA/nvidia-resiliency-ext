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


# A progress line in the dialect the parser actually recognises. ``_progress``
# above is not one - it carries no "consumed samples", so nothing above this
# point ever makes a fault ineligible, which is why none of those tests reach
# the restore path.
def _counted_progress(iteration):
    return (
        f"0: [2026-12-01 05:44:12.854383] iteration {iteration}/601014 "
        f"| consumed samples: {iteration * 10} |"
    )


TRACEBACK = "42: Traceback (most recent call last):"
LATER_EXCEPTION = " 8: [rank8] RuntimeError: NCCL communicator was aborted on rank 8"


def test_a_restored_reset_is_not_displaced_by_a_later_exception(tmp_path):
    """Review on #549: the episode hint kept demoting what the registry restored.

    Training progressed after the hardware fault, so the fault can no longer
    be primary and the reset is restored as a root candidate. The episode
    hint knew only that a hardware line existed somewhere and still called
    the reset a cascade, leaving its episode ineligible - so a later,
    unrelated exception from another rank took the slot instead.
    """

    bundle = build_l0_bundle(
        _write_log(
            tmp_path,
            [
                _counted_progress(100),
                NVLINK_FAULT,
                _counted_progress(200),
                TRACEBACK,
                CONNECTION_RESET,
                TRACEBACK,
                LATER_EXCEPTION,
            ],
        )
    )

    primary = bundle.deterministic_primary_candidate
    assert primary is not None, "the restored reset must hold the slot"
    assert primary.line == 5, "the reset, not the later exception from another rank"
    assert primary.registry_id == "observed_exception"

    reset_episode = next(e for e in bundle.failure_episodes if e.terminal_exception_line == 5)
    assert reset_episode.terminal_exception_causal_role_hint != CausalRole.CASCADE.value


def test_the_occurrence_group_agrees_with_the_restored_match(tmp_path):
    """Review on #549: restoring one view left the other contradicting it.

    The groups are built from the observations and the primary from the
    matches, so undoing the demotion in the matches alone handed the model a
    root candidate and, beside it, a group still classified as a cascade.
    """

    bundle = build_l0_bundle(
        _write_log(
            tmp_path,
            [
                _counted_progress(100),
                NVLINK_FAULT,
                _counted_progress(200),
                CONNECTION_RESET,
            ],
        )
    )

    match = _observation_at(bundle, 4)
    assert match is not None
    assert match.causal_role != CausalRole.CASCADE.value

    group = next(
        g
        for g in bundle.occurrence_groups
        if g.first_line == 4 and g.registry_id == "observed_exception"
    )
    assert group.classification != "cascade", "the group must not contradict the match"


def test_a_fault_that_can_still_be_primary_keeps_the_reset_demoted(tmp_path):
    """The guard narrows the restore; it must not disable the demotion.

    With no progress after the fault the fault is still eligible, so the
    reset is its cascade exactly as before.
    """

    bundle = build_l0_bundle(
        _write_log(tmp_path, [_counted_progress(100), NVLINK_FAULT, CONNECTION_RESET])
    )

    primary = bundle.deterministic_primary_candidate
    assert primary is not None
    assert primary.registry_id == "gpu_hardware_fault"

    reset = _observation_at(bundle, 3)
    assert reset is not None
    assert reset.causal_role == CausalRole.CASCADE.value
    group = next(
        g
        for g in bundle.occurrence_groups
        if g.first_line == 3 and g.registry_id == "observed_exception"
    )
    assert group.classification == "cascade"
