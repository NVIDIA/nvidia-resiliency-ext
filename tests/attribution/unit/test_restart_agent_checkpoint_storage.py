# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cat 44: a checkpoint save that fails because the filesystem is full.

A production run saved checkpoint N, then hit '[Errno 122] Disk quota exceeded'
from the async writers 42 lines later. Cat 19 took it as transient async-write
I/O and the job restarted. The three cycles that followed never reached a single
iteration, the whole scheduler job then ended, and the run only continued the
next day under a fresh job id once space had been reclaimed by hand.

The symptom that won the classification was a PyTorch inline_container position
mismatch, which outnumbered the capacity errors two to one. It is the wake of a
truncated write rather than an independent fault, so the category has to claim
precedence over it explicitly or the same misread recurs.

Capacity is a property of the shared filesystem, so no node can be drained to
clear it and a retry writes into the same full target. That is what makes it a
STOP rather than a tight retry budget.
"""

from __future__ import annotations

import re

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.l0 import build_l0_bundle
from nvidia_resiliency_ext.attribution.restart_agent.l0.registry import (
    MVP_SIGNATURES,
    match_registry,
)
from nvidia_resiliency_ext.attribution.restart_agent.l1.categories import category_by_id
from nvidia_resiliency_ext.attribution.restart_agent.l4 import L4PolicyInput, evaluate_policy
from nvidia_resiliency_ext.attribution.restart_agent.models import (
    AssessmentStatus,
    AttemptFailureFacts,
    AttemptFailureFactsSource,
    Decision,
    FailureDomain,
    FailureDomainAssessment,
    FailureEvidence,
    FaultOutcome,
    HistorySummary,
    L1CategoryConfirmedRestartConfig,
    ModelRecoveryAssessment,
    PolicyContextConfig,
    RegistryRole,
    RetryOutlookAssessment,
    RetryOutlookWithoutWorkloadChange,
)

STORAGE_EXHAUSTED_CATEGORY_ID = 44
TRANSIENT_CHECKPOINT_IO_CATEGORY_ID = 19


# ---------------------------------------------------------------------------
# Taxonomy entry
# ---------------------------------------------------------------------------


def test_the_category_stops():
    """Restarting writes into the same full filesystem. The production run spent
    three cycles proving it."""

    category = category_by_id(STORAGE_EXHAUSTED_CATEGORY_ID)
    assert category is not None
    assert category.decision == "STOP"


@pytest.mark.parametrize(
    "token",
    [
        "Errno 122",
        "Disk quota exceeded",
        "Errno 28",
        "No space left on device",
    ],
    ids=["edquot_errno", "edquot_text", "enospc_errno", "enospc_text"],
)
def test_the_category_names_the_capacity_surfaces(token):
    """Both capacity errnos, since a full filesystem and an exceeded quota are
    the same failure to a job and only differ by which limit was hit first.

    These two stay in the description because they are POSIX rather than one
    framework's wording - the same errno under any checkpoint implementation.
    """

    assert token in category_by_id(STORAGE_EXHAUSTED_CATEGORY_ID).description


#: The line as production emits it, prefix and all.
PRODUCTION_TRUNCATED_LINE = (
    "5001: ERROR:nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async:"
    "Local worker 0 encountered an error: [enforce fail at inline_container.cc:672]"
    " . unexpected pos 704 vs 598"
)
PRODUCTION_CAPACITY_LINE = (
    "1533: ERROR:nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async:"
    "Local worker 0 encountered an error: [Errno 122] Disk quota exceeded"
)


def _save_window_log(*, capacity_errors: int, truncated_writes: int) -> str:
    """The shape of the production save window, rebuilt rather than copied.

    Ranks and iteration numbers are invented. What is reproduced is the thing
    that misled the classification: the truncated writes outnumber the
    capacity errors, so whichever surface wins on volume decides the answer.
    """

    writer = "ERROR:nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async"
    lines = [f" {rank}: iteration {143300 + rank}/200000 | elapsed 1.2" for rank in range(40)]
    lines.append(" 0: successfully saved checkpoint from iteration  144100")
    for rank in range(capacity_errors):
        lines.append(
            f" {1500 + rank}: {writer}:Local worker 0 encountered an error: "
            "[Errno 122] Disk quota exceeded"
        )
    for rank in range(truncated_writes):
        lines.append(
            f" {5000 + rank}: {writer}:Local worker 0 encountered an error: "
            "[enforce fail at inline_container.cc:672] . unexpected pos 704 vs 598"
        )
    return "\n".join(lines) + "\n"


def test_l0_confirms_the_capacity_error_under_a_louder_truncated_write(tmp_path):
    """The regression this whole category exists to prevent.

    On the production cycle the truncated writes outnumbered the capacity
    errors 1045 to 475 and pulled the verdict to cat 19 - transient, restart -
    on a run whose filesystem was full. Everything else here asserts text;
    this asserts what L0 actually produces from a log of that shape.
    """

    log = tmp_path / "cycle7.log"
    log.write_text(_save_window_log(capacity_errors=8, truncated_writes=18))
    bundle = build_l0_bundle(str(log))

    confirmations = [getattr(c, "registry_id", None) for c in (bundle.cause_confirmations or [])]
    assert "storage_capacity_exhausted" in confirmations

    matched = {getattr(m, "registry_id", None) for m in (bundle.registry_matches or [])}
    assert "checkpoint_write_truncated" in matched, "the louder surface must still be recognised"
    # Recognised, but never promoted: a cascade cannot confirm a cause.
    assert "checkpoint_write_truncated" not in confirmations

    primary = bundle.deterministic_primary_candidate
    if primary is not None:
        assert getattr(primary, "registry_id", None) != "checkpoint_write_truncated"


def test_l0_does_not_confirm_capacity_when_only_the_truncated_write_is_present(tmp_path):
    """The boundary the other way: without an errno this is cat 19's case.

    A half-written checkpoint with no capacity error behind it is the
    transient fault, and nothing here may claim the filesystem was full.
    """

    log = tmp_path / "cycle7_no_errno.log"
    log.write_text(_save_window_log(capacity_errors=0, truncated_writes=18))
    bundle = build_l0_bundle(str(log))

    confirmations = [getattr(c, "registry_id", None) for c in (bundle.cause_confirmations or [])]
    assert "storage_capacity_exhausted" not in confirmations
    matched = {getattr(m, "registry_id", None) for m in (bundle.registry_matches or [])}
    assert "checkpoint_write_truncated" in matched


@pytest.mark.parametrize(
    ("line", "matches"),
    [
        (PRODUCTION_TRUNCATED_LINE, True),
        ("unexpected pos 123 vs 456", True),
        ("unexpected pos 9223372036854775807 vs 9223372036854775806", True),
        ("unexpected pos foo vs bar", False),
        ("the write finished at an unexpected position", False),
    ],
    ids=["production", "bare", "large_offsets", "non_numeric", "prose"],
)
def test_the_truncated_write_signature_requires_the_two_offsets(line, matches):
    """Review on #511: PyTorch prints two offsets, so require them.

    The bare case is the one that matters for the prefilter. Production lines
    carry an "ERROR:" prefix and reach the pattern on the global term "error"
    whatever else is configured, so a rule can look tested while the bare form
    of the line never gets that far.
    """

    hit = any(r.registry_id == "checkpoint_write_truncated" for r in match_registry(line))
    assert hit is matches


@pytest.mark.parametrize(
    ("line", "matches"),
    [
        (PRODUCTION_CAPACITY_LINE, True),
        ("[errno 28] disk quota exceeded /lustre/checkpoints/mymodel", True),
        ("OSError: [Errno 28] No space left on device: '/lustre/checkpoints/run/iter_01'", True),
        ("torch.save failed: [Errno 122] Disk quota exceeded", True),
        (
            "12: ERROR:telemetry.metrics_writer:failed to flush /tmp/metrics/rank12.jsonl: "
            "[Errno 28] No space left on device",
            False,
        ),
        ("OSError: [Errno 28] No space left on device", False),
    ],
    ids=[
        "writer_names_itself_first",
        "errno_first_then_path",
        "errno_first_quoted_path",
        "save_call_first",
        "unrelated_writer",
        "bare_errno",
    ],
)
def test_the_capacity_signature_reads_either_order(line, matches):
    """Review on #511: the checkpoint can be named before or after the errno.

    The writer may announce itself first, as the async checkpoint logger does
    in production, or the errno may come first with the path trailing it -
    "[Errno 28] No space left on device: '/lustre/checkpoints/run'". Requiring
    one order silently lost the other, which is the shape review pointed at.
    """

    hit = any(r.registry_id == "storage_capacity_exhausted" for r in match_registry(line))
    assert hit is matches


def test_a_capacity_error_from_an_unrelated_writer_is_not_this_category():
    """Review on #511: a metrics file filling up says nothing about the
    checkpoint.

    Asked for in review, and the first answer was wrong. Scoping it in the
    description and asserting that the sentence existed passed the test and
    failed the case: given an unrelated ENOSPC beside a BrokenPipeError on the
    save path, the pipeline still returned this category at confidence 88. The
    signature now requires the errno to sit on a line that says the checkpoint
    was writing, so the discrimination happens before the model sees it.
    """

    unrelated = (
        "12: ERROR:telemetry.metrics_writer:failed to flush /tmp/metrics/rank12.jsonl: "
        "[Errno 28] No space left on device"
    )

    # The checkpoint's own errno confirms; an unrelated writer's does not.
    assert any(
        r.registry_id == "storage_capacity_exhausted"
        for r in match_registry(PRODUCTION_CAPACITY_LINE)
    )
    assert not any(r.registry_id == "storage_capacity_exhausted" for r in match_registry(unrelated))
    # Nor a bare errno with nothing saying what was writing.
    assert not any(
        r.registry_id == "storage_capacity_exhausted"
        for r in match_registry("OSError: [Errno 28] No space left on device")
    )
    # The checkpoint's own transient fault stays cat 19's.
    assert not any(
        r.registry_id == "storage_capacity_exhausted"
        for r in match_registry(
            "3: ERROR:...filesystem_async:Local worker 0 encountered an error: "
            "BrokenPipeError: [Errno 108] Transport endpoint is not connected"
        )
    )


def test_the_writer_internals_live_in_the_registry_not_the_category():
    """Review on #509 applies here too: a category naming one implementation's
    frames cannot fire for another's.

    The precedence is structural rather than written down - capacity is the
    root candidate and the truncated write is a cascade, so the mismatch
    cannot win by being more numerous.
    """

    ids = {r.registry_id: r for r in MVP_SIGNATURES}
    # A confirmation, not a root: the writer raises a generic wrapper error and
    # the errno explains it, which is how cuda_oom_confirmation is modelled for
    # the same shape. It also gives the retry ledger an identity that does not
    # move when the wrapper's wording does.
    assert ids["storage_capacity_exhausted"].role == RegistryRole.CAUSE_CONFIRMATION.value
    assert ids["checkpoint_write_truncated"].role == RegistryRole.CASCADE_CANDIDATE.value

    assert any(
        r.registry_id == "storage_capacity_exhausted"
        for r in match_registry("OSError saving checkpoint: [Errno 122] Disk quota exceeded")
    )
    assert any(
        r.registry_id == "checkpoint_write_truncated"
        for r in match_registry("failed writing file: unexpected pos 123 vs 456")
    )
    # The transient write-side fault cat 19 owns must not be captured.
    assert not any(
        r.registry_id in ("storage_capacity_exhausted", "checkpoint_write_truncated")
        for r in match_registry("BrokenPipeError: [Errno 108] Transport endpoint is not connected")
    )

    description = category_by_id(STORAGE_EXHAUSTED_CATEGORY_ID).description
    for leaked in ("filesystem_async", "inline_container", "unexpected pos"):
        assert leaked not in description, f"{leaked!r} belongs in the registry"


def test_the_category_claims_precedence_over_the_truncated_write():
    """The mismatch outnumbered the capacity errors in production and is what
    pulled the classification to cat 19. Without an explicit claim, the more
    numerous surface wins again.

    Review on #511: asserting that the words appear passes even with the
    precedence instruction deleted, because the mismatch is named elsewhere in
    the description anyway. So assert the rule, and assert it covers both
    shapes production produced - the mismatch arriving first, and the mismatch
    outnumbering the capacity errors.
    """

    description = category_by_id(STORAGE_EXHAUSTED_CATEGORY_ID).description
    assert "truncated write" in description

    rule = next(
        (s for s in re.split(r"(?<=[.;]) ", description) if "prefer this category" in s.lower()),
        "",
    )
    assert rule, "the precedence instruction is gone; the mismatch will win on volume again"
    lowered = rule.lower()
    assert "capacity errno" in lowered, "the rule must key on the capacity errno"
    assert "earlier" in lowered, "the earlier-line case is unguarded"
    assert "more numerous" in lowered, "the more-numerous case is unguarded"


def test_the_category_excludes_its_neighbours():
    description = category_by_id(STORAGE_EXHAUSTED_CATEGORY_ID).description
    for excluded in ("Not cat 19", "Not cat 16", "Not cat 22"):
        assert excluded in description


def test_a_bare_mismatch_without_a_capacity_errno_stays_transient():
    """The boundary must cut both ways, or cat 19 loses cases that are genuinely
    transient and restartable."""

    description = category_by_id(STORAGE_EXHAUSTED_CATEGORY_ID).description
    assert "no capacity errno" in description
    assert "stays there" in description, "the carve-out back to cat 19 is missing"


# ---------------------------------------------------------------------------
# The carve-out on the category it is taken from
# ---------------------------------------------------------------------------


def test_cat_19_now_carves_out_exhausted_storage():
    """Cat 19 already excluded memory exhaustion on the checkpoint path. Storage
    exhaustion is the same shape and had no such exclusion, which is why it
    absorbed this failure."""

    description = category_by_id(TRANSIENT_CHECKPOINT_IO_CATEGORY_ID).description
    assert "cat 44" in description
    assert "does not cover failures whose mechanism is exhausted storage" in description
    # The pre-existing memory carve-out must survive the edit.
    assert "memory exhaustion" in description


# ---------------------------------------------------------------------------
# L4: a STOP label stops on first sight
# ---------------------------------------------------------------------------


def _evaluate(category_id: int):
    primary = FailureEvidence(
        failure_class="os_error",
        signature="[Errno 122] Disk quota exceeded",
        root_fingerprint="observed:oserror:disk_quota_exceeded",
        root_fingerprint_source="observed",
        fault_outcome=FaultOutcome.TERMINAL.value,
        line=129021,
        registry_id="observed",
    )
    return evaluate_policy(
        L4PolicyInput(
            primary=primary,
            current_failure_facts=AttemptFailureFacts(
                source=AttemptFailureFactsSource.L2_GROUNDED,
                root_fingerprint=primary.root_fingerprint,
                root_fingerprint_source="observed",
                fault_outcome=FaultOutcome.TERMINAL.value,
                primary_line=129021,
                classifiers=(),
            ),
            history=HistorySummary(available=True, matching_root_attempts=0),
            model_recovery_assessment=ModelRecoveryAssessment(
                failure_domain=FailureDomainAssessment(
                    value=FailureDomain.WORKLOAD,
                    status=AssessmentStatus.SUPPORTED_BUT_UNCONFIRMED,
                    confidence=85,
                ),
                retry_outlook_without_workload_change=RetryOutlookAssessment(
                    value=RetryOutlookWithoutWorkloadChange.MAY_RECOVER,
                    status=AssessmentStatus.SUPPORTED_BUT_UNCONFIRMED,
                    confidence=61,
                ),
                rationale="checkpoint write path failed",
            ),
            policy_contexts=PolicyContextConfig(
                l1_category_confirmed_restart=L1CategoryConfirmedRestartConfig(
                    enabled=True, allowed_retries=1
                ),
            ),
            l1_category_selection={
                "category_id": category_id,
                "category_confidence": 86,
                "category_rationale": "test",
            },
        )
    ).retry_policy


def test_the_stop_label_forces_zero_retries_on_first_sight():
    """l1_category_confirmed_stop overrides whatever budget the base rule chose."""

    outcome = _evaluate(STORAGE_EXHAUSTED_CATEGORY_ID)

    assert outcome.decision == Decision.STOP.value
    assert outcome.effective_policy.policy_context_id == "l1_category_confirmed_stop"
    assert outcome.effective_policy.allowed_retries == 0


def test_the_old_category_would_have_restarted_instead():
    """What production did: cat 19 is RESTART-labelled, so the base rule's retry
    budget survived and the job went round again."""

    outcome = _evaluate(TRANSIENT_CHECKPOINT_IO_CATEGORY_ID)

    assert outcome.decision == Decision.RESTART.value
    assert outcome.effective_policy.allowed_retries != 0
