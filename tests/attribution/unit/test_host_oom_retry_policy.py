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
