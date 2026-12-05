# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restart a confirmed host OOM once, then stop, whatever L1 selected."""

from __future__ import annotations

import pytest

from nvidia_resiliency_ext.attribution.restart_agent.l4 import L4PolicyInput, evaluate_policy
from nvidia_resiliency_ext.attribution.restart_agent.l4.policy import HOST_OOM_CONFIRMATION_ID
from nvidia_resiliency_ext.attribution.restart_agent.models import (
    HOST_OOM_CONFIRMATION_RETRY_CONTEXT_ID,
    AttemptFailureFacts,
    AttemptFailureFactsSource,
    Decision,
    FailureEvidence,
    FaultOutcome,
    HistoryMatchScope,
    HistoryProgressComparison,
    HistoryProgressRelation,
    HistorySummary,
    HostOomConfirmationRetryConfig,
    PolicyContextConfig,
)

#: The three roots one job actually produced across three cycles of the same
#: host OOM. The selection wanders; the confirmation does not.
WANDERING_ROOTS = (
    ("linux_oom_kill_confirmation:detected_oom_kill_events", "linux_oom_kill_confirmation"),
    ("observed:ncclremoteerror:ncclremoteerror_a_call_failed", "observed_exception"),
    ("observed:observed_failure:traceback_most_recent_call_last", "observed_exception"),
)


def _facts(root: str, source: str, *, confirmed: bool = True) -> AttemptFailureFacts:
    return AttemptFailureFacts(
        source=AttemptFailureFactsSource.L0_DETERMINISTIC,
        root_fingerprint=root,
        root_fingerprint_source=source,
        fault_outcome=FaultOutcome.TERMINAL.value,
        primary_line=100,
        cause_confirmations=(HOST_OOM_CONFIRMATION_ID,) if confirmed else (),
    )


def _primary(root: str, source: str) -> FailureEvidence:
    return FailureEvidence(
        failure_class=source,
        signature="Detected oom_kill events",
        root_fingerprint=root,
        root_fingerprint_source=source,
        fault_outcome=FaultOutcome.TERMINAL.value,
        line=100,
    )


def _history(*prior_confirmations: tuple[str, ...], advanced: bool = False) -> HistorySummary:
    """Prior attempts of this job, oldest first."""

    comparisons = tuple(
        HistoryProgressComparison(
            prior_cycle_id=index,
            relation=(
                HistoryProgressRelation.ADVANCED.value
                if advanced
                else HistoryProgressRelation.SAME.value
            ),
            prior_fault_outcome=FaultOutcome.TERMINAL.value,
            prior_cause_confirmations=confirmations,
        )
        for index, confirmations in enumerate(prior_confirmations)
    )
    return HistorySummary(
        available=True,
        availability_reason="history_available",
        job_history_available=True,
        job_history_availability_reason="history_available",
        same_job_attempts=len(comparisons),
        job_comparisons=comparisons,
        job_progress_advanced=advanced,
    )


def _policy(history: HistorySummary, *, confirmed: bool = True, root_index: int = 0, **contexts):
    root, source = WANDERING_ROOTS[root_index]
    return evaluate_policy(
        L4PolicyInput(
            primary=_primary(root, source),
            current_failure_facts=_facts(root, source, confirmed=confirmed),
            history=history,
            policy_contexts=PolicyContextConfig(**contexts) if contexts else PolicyContextConfig(),
        )
    ).retry_policy


def test_a_first_host_oom_is_restarted():
    policy = _policy(_history())

    assert policy.decision == Decision.RESTART.value
    assert policy.effective_policy.policy_context_id == HOST_OOM_CONFIRMATION_RETRY_CONTEXT_ID
    assert policy.effective_policy.history_match_scope == HistoryMatchScope.HOST_OOM_SAME_JOB.value
    assert policy.selected_policy_ledger.matching_prior_attempts == 0
    assert policy.selected_policy_ledger.exhausted is False


def test_a_second_host_oom_in_the_same_job_stops():
    policy = _policy(_history((HOST_OOM_CONFIRMATION_ID,)))

    assert policy.decision == Decision.STOP.value
    assert policy.selected_policy_ledger.matching_prior_attempts == 1
    assert policy.selected_policy_ledger.exhausted is True


@pytest.mark.parametrize("root_index", range(len(WANDERING_ROOTS)))
def test_the_budget_closes_whatever_was_selected_as_the_cause(root_index):
    """Across three real cycles the primary was the OOM, then NCCL, then a traceback.

    A root-scoped ledger counted zero prior attempts every time.
    """

    policy = _policy(_history((HOST_OOM_CONFIRMATION_ID,)), root_index=root_index)

    assert policy.decision == Decision.STOP.value
    assert policy.selected_policy_ledger.matching_prior_attempts == 1


def test_progress_between_attempts_does_not_reopen_the_budget():
    """The ledger once read ten iterations then twenty as an advance.

    Both attempts had restarted from the beginning, and host memory
    exhaustion is deterministic for the same job and configuration anyway.
    """

    policy = _policy(_history((HOST_OOM_CONFIRMATION_ID,), advanced=True))

    assert policy.decision == Decision.STOP.value
    assert policy.selected_policy_ledger.exhausted is True


def test_an_unrelated_failure_between_two_host_ooms_gives_the_restart_back():
    policy = _policy(_history((HOST_OOM_CONFIRMATION_ID,), ()))

    assert policy.decision == Decision.RESTART.value
    assert policy.selected_policy_ledger.matching_prior_attempts == 0


def test_only_the_run_of_host_ooms_ending_at_this_attempt_counts():
    policy = _policy(_history((HOST_OOM_CONFIRMATION_ID,), (), (HOST_OOM_CONFIRMATION_ID,)))

    assert policy.decision == Decision.STOP.value
    assert policy.selected_policy_ledger.matching_prior_attempts == 1


def test_a_log_without_the_confirmation_is_left_to_the_ordinary_rules():
    policy = _policy(_history(), confirmed=False)

    assert policy.effective_policy.policy_context_id != HOST_OOM_CONFIRMATION_RETRY_CONTEXT_ID


def test_without_job_history_the_ledger_declines_rather_than_guesses():
    policy = _policy(HistorySummary(available=True, job_history_available=False))

    assert policy.selected_policy_ledger.applicable is False
    assert policy.selected_policy_ledger.inapplicable_reason == "job_history_unavailable"
    assert policy.decision == Decision.RESTART.value


def test_the_budget_is_configurable():
    history = _history((HOST_OOM_CONFIRMATION_ID,))

    two = _policy(
        history,
        host_oom_confirmation_retry=HostOomConfirmationRetryConfig(allowed_retries=2),
    )
    assert two.decision == Decision.RESTART.value

    none_at_all = _policy(
        history,
        host_oom_confirmation_retry=HostOomConfirmationRetryConfig(allowed_retries=0),
    )
    assert none_at_all.decision == Decision.STOP.value


def test_the_context_can_be_turned_off():
    policy = _policy(
        _history((HOST_OOM_CONFIRMATION_ID,)),
        host_oom_confirmation_retry=HostOomConfirmationRetryConfig(enabled=False),
    )

    assert policy.effective_policy.policy_context_id != HOST_OOM_CONFIRMATION_RETRY_CONTEXT_ID


def test_a_recovered_oom_does_not_spend_the_budget():
    """The kernel took a rank and the run kept going; nothing ended here."""

    policy = evaluate_policy(
        L4PolicyInput(
            primary=_primary(*WANDERING_ROOTS[1]),
            current_failure_facts=AttemptFailureFacts(
                source=AttemptFailureFactsSource.L0_DETERMINISTIC,
                root_fingerprint=WANDERING_ROOTS[1][0],
                root_fingerprint_source=WANDERING_ROOTS[1][1],
                # The attempt did not end on a fault.
                fault_outcome=None,
                primary_line=100,
                cause_confirmations=(HOST_OOM_CONFIRMATION_ID,),
            ),
            history=_history((HOST_OOM_CONFIRMATION_ID,)),
        )
    ).retry_policy

    assert policy.effective_policy.policy_context_id != HOST_OOM_CONFIRMATION_RETRY_CONTEXT_ID


def test_a_confirmation_the_run_progressed_past_is_not_confirmed(tmp_path):
    """L0 must not report a cause the log shows the run recovered from."""

    from nvidia_resiliency_ext.attribution.restart_agent.l0 import build_l0_bundle

    log = tmp_path / "job.log"
    log.write_text(
        "\n".join(
            [
                "0: [2026-02-16 11:35:00] iteration 41/100 | consumed samples: 1024 |",
                "7: Killed",
                (
                    "7: slurmstepd: error: Detected 1 oom_kill events in StepId=1.0. "
                    "Some of the step tasks have been OOM Killed."
                ),
                "0: [2026-02-16 11:36:00] iteration 42/100 | consumed samples: 2048 |",
            ]
        ),
        encoding="utf-8",
    )

    bundle = build_l0_bundle(str(log))

    assert any(e.registry_id == HOST_OOM_CONFIRMATION_ID for e in bundle.cause_confirmations)
    assert HOST_OOM_CONFIRMATION_ID not in bundle.confirmed_cause_registry_ids


def test_a_confirmation_among_many_survives_the_model_sample(tmp_path):
    """cause_confirmations keeps the first two and the last, for the prompt.

    A host-OOM record between other confirmations falls out of that sample,
    and a budget reading the sample would never see it.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l0 import build_l0_bundle

    cuda = "0: [rank0] NCCL WARN Cuda failure 2 'out of memory'"
    log = tmp_path / "job.log"
    log.write_text(
        "\n".join(
            [
                cuda,
                cuda,
                (
                    "7: slurmstepd: error: Detected 3 oom_kill events in StepId=1.0. "
                    "Some of the step tasks have been OOM Killed."
                ),
                cuda,
                cuda,
            ]
        ),
        encoding="utf-8",
    )

    bundle = build_l0_bundle(str(log))
    sampled = {e.registry_id for e in bundle.cause_confirmations}

    assert HOST_OOM_CONFIRMATION_ID not in sampled, "the sample drops it, as expected"
    assert HOST_OOM_CONFIRMATION_ID in bundle.confirmed_cause_registry_ids


def test_a_budget_larger_than_the_retained_history_is_rejected():
    from nvidia_resiliency_ext.attribution.restart_agent.config import parse_restart_agent_config

    base = {
        "schema_version": "restart_agent_config.v1",
        "config_id": "host-oom-budget",
        "config_version": 1,
        "enrichment": {"enabled": False},
        "runtime": {"history": {"max_attempts_per_job": 10}},
    }
    with pytest.raises(ValueError, match="can never be reached"):
        parse_restart_agent_config(
            {**base, "policy_contexts": {"host_oom_confirmation_retry": {"allowed_retries": 11}}},
            environ={},
        )


def test_a_replayed_bundle_still_knows_the_oom_was_confirmed(tmp_path):
    """Replay reads a written bundle instead of the log.

    The encoder saved the confirmed set and the reader dropped it, so a
    replayed attempt looked like one where the kernel had killed nothing
    and a repeating host OOM would restart instead of stopping.
    """

    from nvidia_resiliency_ext.attribution.restart_agent.l0 import build_l0_bundle
    from nvidia_resiliency_ext.attribution.restart_agent.l0.codec import (
        read_l0_bundle,
        write_l0_bundle,
    )

    log = tmp_path / "job.log"
    log.write_text(
        "\n".join(
            [
                "0: [2026-02-16 11:35:00] iteration 41/100 | consumed samples: 1024 |",
                "7: Killed",
                (
                    "7: slurmstepd: error: Detected 3 oom_kill events in StepId=1.0. "
                    "Some of the step tasks have been OOM Killed."
                ),
            ]
        ),
        encoding="utf-8",
    )
    bundle = build_l0_bundle(str(log))
    assert HOST_OOM_CONFIRMATION_ID in bundle.confirmed_cause_registry_ids

    written = tmp_path / "bundle.json"
    write_l0_bundle(str(written), bundle)
    replayed = read_l0_bundle(str(written), expected_log_path=str(log))

    assert replayed.confirmed_cause_registry_ids == bundle.confirmed_cause_registry_ids
