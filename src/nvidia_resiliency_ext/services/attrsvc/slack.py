# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Slack notifications for completed attribution analyses.

Notifying here rather than in a client covers both deployment shapes with one
implementation: as a service (``nvrx-smonsvc`` + ``nvrx-attrsvc``) and inline
(NVRx + ``nvrx-attrsvc``), which has no monitor to hook. Both submit through the
same ``POST /logs`` and both carry the job identity, so the alert is identical.

It also makes one analysis produce exactly one alert regardless of how many
clients fetch the result — in service mode every array task of a job fetches the
same completed analysis.

Credentials use unprefixed environment variables, matching the existing attrsvc
settings:

``SLACK_BOT_TOKEN`` / ``SLACK_BOT_TOKEN_FILE``
    Bot token, resolved by
    :func:`~nvidia_resiliency_ext.attribution.api_keys.load_slack_bot_token`.
``SLACK_CHANNEL``
    Target channel ID or name, e.g. ``#trng-alerts``.
``NVRX_ATTRSVC_SLACK_NOTIFY_ACTIONS``
    Comma- or space-separated recommendation actions that trigger a message.
    Defaults to ``STOP`` so only terminal failures page.
``NVRX_ATTRSVC_SLACK_EMAIL_DOMAIN``
    Domain used to turn a job owner into an email address for an ``@`` mention,
    e.g. ``example.com``. Unset means no mention is attempted; the owner is
    still named in the job line either way.

``slack-sdk`` is a regular dependency. Without a token and channel the notifier
reports itself disabled and attribution behaves exactly as before; the import is
still guarded so a stripped install degrades rather than fails.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from nvidia_resiliency_ext.attribution.api_keys import load_slack_bot_token
from nvidia_resiliency_ext.attribution.orchestration.client_response import AttrSvcResult
from nvidia_resiliency_ext.attribution.orchestration.types import (
    RECOMMENDATION_ACTIONS,
    RECOMMENDATION_STOP,
    RawAnalysisResultItem,
    normalize_recommendation_action,
)
from nvidia_resiliency_ext.attribution.postprocessing.slack import (
    HAS_SLACK,
    SlackApiError,
    WebClient,
)
from nvidia_resiliency_ext.attribution.restart_agent.l1.categories import category_by_id

from .nvrx_launcher import launcher_log_dir
from .sibling_evidence import cycle_job_id
from .slurm_out import output_dir as slurm_out_dir

logger = logging.getLogger(__name__)

#: Only terminal failures page by default; restarts are routine and noisy.
DEFAULT_NOTIFY_ACTIONS = (RECOMMENDATION_STOP,)

NOTIFY_ACTIONS_ENV = "NVRX_ATTRSVC_SLACK_NOTIFY_ACTIONS"
EMAIL_DOMAIN_ENV = "NVRX_ATTRSVC_SLACK_EMAIL_DOMAIN"
CHANNEL_ENV = "SLACK_CHANNEL"

# Key of the attribution result list inside the inner backend result payload.
_RESULT_ITEMS_KEY = "result"


@dataclass
class SlackStats:
    """Cumulative notification counters, surfaced on the monitor ``/stats`` endpoint."""

    attempts: int = 0
    sent: int = 0
    failed: int = 0
    skipped_action: int = 0
    #: Per-channel delivery failures when an alert fans out to several channels.
    #: ``failed`` stays per-alert, so without this a fan-out that reached one
    #: channel and not another would look like a clean delivery.
    channel_failures: int = 0

    def as_dict(self) -> dict:
        return {
            "attempts": self.attempts,
            "sent": self.sent,
            "failed": self.failed,
            "skipped_action": self.skipped_action,
            "channel_failures": self.channel_failures,
        }


@dataclass(frozen=True)
class SlackConfig:
    """Resolved Slack settings for the monitor."""

    token: str = ""
    #: Every channel an alert fans out to, in configured order. The first is
    #: the one a single-channel deployment has always used, so order is kept
    #: rather than sorted: it decides which channel roots the thread first.
    channels: tuple[str, ...] = ()
    notify_actions: frozenset[str] = field(
        default_factory=lambda: frozenset(DEFAULT_NOTIFY_ACTIONS)
    )
    #: Empty means do not guess an address for the job owner.
    email_domain: str = ""
    #: Which cluster produced the analysis; shown so alerts from several are distinguishable.
    cluster: str = ""

    @property
    def channel(self) -> str:
        """The first configured channel, or empty when none is set.

        Kept so single-channel callers and existing config assertions read the
        same as before a deployment could name more than one.
        """
        return self.channels[0] if self.channels else ""

    @property
    def configured(self) -> bool:
        """Whether a token and at least one channel are both available."""
        return bool(self.token and self.channels)

    @classmethod
    def from_env(cls) -> "SlackConfig":
        """Build from environment variables, ignoring unusable values with a warning."""
        return cls(
            token=load_slack_bot_token(),
            channels=parse_channels(os.environ.get(CHANNEL_ENV)),
            notify_actions=parse_notify_actions(os.environ.get(NOTIFY_ACTIONS_ENV)),
            email_domain=(os.environ.get(EMAIL_DOMAIN_ENV) or "").strip().lstrip("@"),
        )

    @classmethod
    def from_settings(cls, settings: Any) -> "SlackConfig":
        """Build from attrsvc ``Settings``, falling back to the key-file lookup.

        ``SLACK_BOT_TOKEN`` and ``SLACK_CHANNEL`` are existing attrsvc settings;
        an empty token defers to ``SLACK_BOT_TOKEN_FILE`` and the default paths.
        """
        token = str(getattr(settings, "SLACK_BOT_TOKEN", "") or "").strip()
        # A token file named only in .env would otherwise be ignored: the loader
        # reads the process environment and the default paths, not Settings. Set
        # it for the loader rather than reading it here, so one code path still
        # owns how a token file is found and validated.
        token_file = str(getattr(settings, "SLACK_BOT_TOKEN_FILE", "") or "").strip()
        if not token and token_file and not os.environ.get("SLACK_BOT_TOKEN_FILE"):
            os.environ["SLACK_BOT_TOKEN_FILE"] = token_file
        # Read through ``settings`` rather than ``os.environ`` so a value set in
        # ``.env`` is honored; falling back to the environment keeps a bare
        # Settings stand-in (and the older call sites) working.
        notify_raw = str(getattr(settings, "SLACK_NOTIFY_ACTIONS", "") or "").strip()
        domain_raw = str(getattr(settings, "SLACK_EMAIL_DOMAIN", "") or "").strip()
        return cls(
            token=token or load_slack_bot_token(),
            channels=parse_channels(str(getattr(settings, "SLACK_CHANNEL", "") or "")),
            notify_actions=parse_notify_actions(notify_raw or os.environ.get(NOTIFY_ACTIONS_ENV)),
            cluster=str(getattr(settings, "CLUSTER_NAME", "") or "").strip(),
            email_domain=(domain_raw or os.environ.get(EMAIL_DOMAIN_ENV) or "").strip().lstrip("@"),
        )


def escape_identity(value: Any) -> str:
    """Render caller-supplied text so it cannot become Slack markup.

    Job ID, run name and owner all arrive on the wire from ``POST /logs`` and
    are placed inside a code span. A backtick closes that span, after which
    ``<!channel>`` or ``<@U...>`` is rendered as a real mention - so an alert
    could page everyone in the channel regardless of whether mentions are
    configured. Angle brackets and ampersands carry Slack's control syntax and
    are escaped; backticks are dropped, since no identity legitimately has one.
    """
    text = str(value or "")
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace("`", "")


def parse_channels(raw: Optional[str]) -> tuple[str, ...]:
    """Parse ``SLACK_CHANNEL`` into the channels an alert fans out to.

    Comma- or space-separated, matching ``parse_notify_actions``. Order is
    preserved and repeats are dropped, so naming one channel twice does not
    post the same alert to it twice.
    """
    if not raw or not raw.strip():
        return ()
    seen: list[str] = []
    for token in raw.replace(",", " ").split():
        candidate = token.strip()
        if candidate and candidate not in seen:
            seen.append(candidate)
    return tuple(seen)


def parse_notify_actions(raw: Optional[str]) -> frozenset[str]:
    """Parse the configured action list, falling back to the default on empty input.

    Unrecognized entries are dropped with a warning rather than normalized to
    ``UNKNOWN``, which would otherwise silently page on every unattributed job.
    """
    if not raw or not raw.strip():
        return frozenset(DEFAULT_NOTIFY_ACTIONS)

    actions: set[str] = set()
    for token in raw.replace(",", " ").split():
        candidate = token.strip().upper().replace(" ", "_")
        if candidate in RECOMMENDATION_ACTIONS:
            actions.add(candidate)
        else:
            logger.warning(
                f"Ignoring unrecognized {NOTIFY_ACTIONS_ENV} entry {token!r}; "
                f"valid actions: {', '.join(RECOMMENDATION_ACTIONS)}"
            )

    if not actions:
        logger.warning(
            f"{NOTIFY_ACTIONS_ENV} contained no valid actions; "
            f"defaulting to {', '.join(DEFAULT_NOTIFY_ACTIONS)}"
        )
        return frozenset(DEFAULT_NOTIFY_ACTIONS)
    return frozenset(actions)


def latest_result_item(result: AttrSvcResult) -> Optional[RawAnalysisResultItem]:
    """Return the most recent parsable attribution item, or ``None``.

    Single-file responses carry one item per workload cycle; the last one is the
    cycle that produced the terminal recommendation.
    """
    payload = result.result
    items = payload.get(_RESULT_ITEMS_KEY) if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return None
    for value in reversed(items):
        try:
            return RawAnalysisResultItem.from_payload(value)
        except (TypeError, ValueError):
            continue
    return None


#: Restart Agent results are identified by their response schema version.
_RESTART_AGENT_SCHEMA_PREFIX = "restart_agent_response."


#: Only this status means the log itself established the cause; the others leave
#: the agent's alternatives worth showing.
CONFIRMED_STATUS = "established_by_current_log"


@dataclass(frozen=True)
class AttributionFields:
    """Display fields shared by both backends' result shapes."""

    headline: str = ""
    explanation: str = ""
    evidence: str = ""
    status: str = ""
    plausible_causes: tuple[str, ...] = ()
    missing_evidence: tuple[str, ...] = ()

    @property
    def show_alternatives(self) -> bool:
        """Whether the agent's hypotheses add information beyond the headline."""
        return bool(self.status) and self.status != CONFIRMED_STATUS


def _failure_label(failure: Any) -> str:
    """Render one Restart Agent failure record as ``class: signature``."""
    if not isinstance(failure, Mapping):
        return ""
    failure_class = str(failure.get("failure_class") or "").strip()
    signature = str(failure.get("signature") or "").strip().rstrip(":").strip()
    if failure_class and signature:
        return f"{failure_class}: {signature}"
    return failure_class or signature


def _string_list(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return ()
    return tuple(str(v).strip() for v in value if str(v).strip())


def _evidence_line(failure: Any, origin: Optional[tuple] = None) -> str:
    """Locate the failure: class, line, rank, phase, and its role in the cascade.

    This is what makes an alert actionable - it says where to look in the log and
    whether that line initiated the failure or merely followed one.
    """
    if not isinstance(failure, Mapping):
        return ""
    failure_class = str(failure.get("failure_class") or "").strip()
    if not failure_class:
        return ""

    where = []
    if origin is not None:
        # The merged-view number is past the end of the log named above, so
        # cite the file the line was actually written in.
        where.append(f"{origin[0]}:{origin[1]}")
    elif failure.get("line") is not None:
        where.append(f"line {failure['line']}")
    for key, label in (("rank", "rank"), ("node", "node"), ("gpu", "gpu")):
        if failure.get(key) is not None:
            where.append(f"{label} {failure[key]}")
    if failure.get("phase"):
        where.append(f"phase {failure['phase']}")

    qualifiers = [
        str(failure[key]).strip()
        for key in ("fault_outcome", "causal_role")
        if str(failure.get(key) or "").strip() and str(failure.get(key)).strip() != "unknown"
    ]

    text = f"`{failure_class}`"
    if where:
        text += " at " + ", ".join(where)
    if qualifiers:
        text += f" ({', '.join(qualifiers)})"
    return text


#: Values that carry no information and are better omitted than rendered.
_EMPTY_CLAIMS = ("", "unknown", "none")


#: What each L4 retry ledger actually counts. Without this an exhausted budget
#: reads as same-root exhaustion even when a job-history guard was what fired.
_LEDGER_COUNTS = {
    "general_root_ceiling": "attempts sharing this root cause",
    "selected_policy_ledger": "attempts matching this rule's scope",
    "job_no_progress_guard": "attempts with no progress for this job",
    "job_unknown_progress_guard": "attempts with unverifiable progress for this job",
}
#: Guards that fire on job history alone, with no root-cause match required.
_ROOT_INDEPENDENT_LEDGERS = frozenset({"job_no_progress_guard", "job_unknown_progress_guard"})

_GENERAL_ROOT_CEILING = "general_root_ceiling"
_SELECTED_POLICY_LEDGER = "selected_policy_ledger"


@dataclass(frozen=True)
class ExhaustedLedger:
    """A retry budget that ran out, and what it was counting when it did."""

    ledger_id: str
    attempts: Optional[int] = None
    allowed_retries: Optional[int] = None

    def as_line(self) -> str:
        line = f"budget stop: `{self.ledger_id}`"
        counted = _LEDGER_COUNTS.get(self.ledger_id)
        if self.attempts is not None and counted:
            line += f" — {self.attempts} {counted}"
            if self.allowed_retries is not None:
                line += f", budget {self.allowed_retries}"
        elif self.allowed_retries is not None:
            line += f" — budget {self.allowed_retries}"
        if self.ledger_id in _ROOT_INDEPENDENT_LEDGERS:
            line += " (counted regardless of root cause)"
        return line


@dataclass(frozen=True)
class DecisionRationale:
    """Why L4 landed on this action, in the order a reader should weigh it."""

    rule: str = ""
    base_rule: str = ""
    allowed_retries: Optional[int] = None
    #: Whether the rule's *own* ledger ran out, not whether anything did.
    budget_exhausted: bool = False
    #: Budgets that ran out other than the rule's own, named so a job-history
    #: guard is not misread as same-root exhaustion.
    other_exhausted: tuple[ExhaustedLedger, ...] = ()
    #: 0 is L1's sanctioned "no listed category matches"; None means it did not run.
    category_id: Optional[int] = None
    category_name: str = ""
    category_decision: str = ""
    category_confidence: Optional[int] = None
    retry_outlook: str = ""
    retry_outlook_status: str = ""
    retry_outlook_confidence: Optional[int] = None
    failure_domain: str = ""
    failure_domain_confidence: Optional[int] = None

    @property
    def empty(self) -> bool:
        return not (self.rule or self.category_id is not None or self.retry_outlook)

    def headline(self, action: str = "") -> str:
        """One line naming what actually drove the decision.

        Ordered by what overrode what: a budget that ran out beats the category,
        because L4 stops on an exhausted ledger whatever L1 concluded - the live
        case being a guard forcing STOP over a category that said RESTART.

        ``action`` is the decision actually taken. When the category called for
        something else, a policy rule overrode it, and crediting the category
        would print a reason that contradicts the decision beside it - a STOP
        category named as the reason for a RESTART. The category is still
        reported in the detail as the model's assessment.
        """
        if self.other_exhausted:
            ledger = self.other_exhausted[0]
            counted = _LEDGER_COUNTS.get(ledger.ledger_id, "matching attempts")
            if ledger.attempts is not None and ledger.allowed_retries is not None:
                return (
                    f"`{ledger.ledger_id}` exhausted — "
                    f"{ledger.attempts} of {ledger.allowed_retries} {counted}"
                )
            return f"`{ledger.ledger_id}` exhausted"
        if self.budget_exhausted and self.rule:
            budget = "" if self.allowed_retries is None else f" ({self.allowed_retries})"
            return f"`{self.rule}` budget exhausted{budget}"
        decided = normalize_recommendation_action(action) if action else ""
        category_was_followed = not (
            decided and self.category_decision and self.category_decision != decided
        )
        if self.category_id and category_was_followed:
            name = f" — {self.category_name}" if self.category_name else ""
            return f"category {self.category_id}{name}"
        if self.category_id == 0 and category_was_followed:
            return "no listed category matched"
        if self.rule:
            overridden = ""
            if self.category_id and not category_was_followed:
                overridden = f" (over category {self.category_id} `{self.category_decision}`)"
            return f"policy `{self.rule}`{overridden}"
        if self.category_id:
            name = f" — {self.category_name}" if self.category_name else ""
            return f"category {self.category_id}{name}"
        return ""

    def as_lines(self) -> list[str]:
        """Bullet lines, most decision-relevant first, omitting empty claims."""
        lines = []
        if self.rule:
            rule = f"rule `{self.rule}`"
            # A policy context outranks the base rule; name what it displaced.
            if self.base_rule and self.base_rule != self.rule:
                rule += f" (overrides `{self.base_rule}`)"
            if self.allowed_retries is not None:
                rule += f" — budget {self.allowed_retries}"
                rule += ", exhausted" if self.budget_exhausted else ", not exhausted"
            lines.append(rule)
        lines.extend(ledger.as_line() for ledger in self.other_exhausted)
        if self.category_id == 0:
            # Distinct from an absent selection: the model considered the
            # taxonomy and reported that none of it applies.
            lines.append("category: none of the listed categories matched")
        elif self.category_id:
            cat = f"category {self.category_id}"
            if self.category_name:
                cat += f" _{self.category_name}_"
            if self.category_decision:
                cat += f" → {self.category_decision}"
            if self.category_confidence is not None:
                cat += f" (confidence {self.category_confidence})"
            lines.append(cat)
        if self.retry_outlook:
            outlook = f"retry outlook: {self.retry_outlook}"
            qual = [q for q in (self.retry_outlook_status,) if q and q not in _EMPTY_CLAIMS]
            if self.retry_outlook_confidence is not None:
                qual.append(f"confidence {self.retry_outlook_confidence}")
            if qual:
                outlook += f" ({', '.join(qual)})"
            lines.append(outlook)
        if self.failure_domain:
            domain = f"failure domain: {self.failure_domain}"
            if self.failure_domain_confidence is not None:
                domain += f" (confidence {self.failure_domain_confidence})"
            lines.append(domain)
        return lines


def _claim(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in _EMPTY_CLAIMS else text


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _exhaustion(policy: Mapping[str, Any]) -> tuple[bool, tuple[ExhaustedLedger, ...]]:
    """Split L4's exhausted budgets into the rule's own and everything else.

    ``retry_budget_exhausted`` is true when *any* ledger runs out, so reporting
    it beside the rule's budget claims same-root exhaustion that may not have
    happened. ``exhausted_by`` names the ledgers that actually fired; fall back
    to the aggregate flag only for payloads that predate it.

    A ledger counts as the rule's own only when its budget is also the one the
    message will print. When the selected policy is skipped, the general
    ceiling governs but carries its own, different allowed_retries - calling
    that "the rule's budget, exhausted" would attach the stop to a number the
    rule never hit, which is the same misreading this split exists to prevent.
    """
    exhausted_by = policy.get("exhausted_by")
    if not isinstance(exhausted_by, (list, tuple)):
        return bool(policy.get("retry_budget_exhausted")), ()

    selected = policy.get(_SELECTED_POLICY_LEDGER)
    rule_ledger_id = (
        _SELECTED_POLICY_LEDGER
        if isinstance(selected, Mapping) and selected.get("applicable")
        else _GENERAL_ROOT_CEILING
    )
    effective = policy.get("effective_policy")
    effective = effective if isinstance(effective, Mapping) else {}
    shown_budget = _int_or_none(effective.get("allowed_retries"))
    own = policy.get(rule_ledger_id)
    own_budget = _int_or_none(own.get("allowed_retries")) if isinstance(own, Mapping) else None
    if own_budget is not None and shown_budget is not None and own_budget != shown_budget:
        rule_ledger_id = ""  # report it as a separate ceiling, with its own numbers

    rule_exhausted = False
    others = []
    for ledger_id in (str(entry) for entry in exhausted_by):
        if ledger_id == rule_ledger_id:
            rule_exhausted = True
            continue
        detail = policy.get(ledger_id)
        detail = detail if isinstance(detail, Mapping) else {}
        others.append(
            ExhaustedLedger(
                ledger_id=ledger_id,
                attempts=_int_or_none(detail.get("matching_prior_attempts")),
                allowed_retries=_int_or_none(detail.get("allowed_retries")),
            )
        )
    return rule_exhausted, tuple(others)


def decision_rationale(payload: Any) -> DecisionRationale:
    """Extract the decision audit trail from a ``restart_agent_response.v1`` payload.

    ``failure_domain`` and ``retry_outlook`` are the model's abstract policy
    claims and are materially less accurate than the category pick, so they are
    reported with their confidence and dropped when unknown.
    """
    if not isinstance(payload, Mapping):
        return DecisionRationale()
    policy = payload.get("retry_policy")
    policy = policy if isinstance(policy, Mapping) else {}

    effective = policy.get("effective_policy")
    effective = effective if isinstance(effective, Mapping) else {}
    context = policy.get("applied_policy_context")
    context_id = ""
    if isinstance(context, Mapping):
        context_id = _claim(context.get("policy_context_id"))
    elif isinstance(context, str):
        context_id = _claim(context)

    base_rule = _claim(policy.get("base_rule"))
    rule = context_id or _claim(effective.get("rule")) or base_rule
    rule_exhausted, other_exhausted = _exhaustion(policy)

    category_id, category_name, category_decision = None, "", ""
    confidence = None
    assessment = payload.get("l1_assessment")
    if isinstance(assessment, Mapping):
        selection = assessment.get("category_selection")
        if isinstance(selection, Mapping):
            category_id = _int_or_none(selection.get("category_id"))
            confidence = _int_or_none(selection.get("category_confidence"))
            if category_id:
                definition = category_by_id(category_id)
                if definition is not None:
                    category_name = definition.name
                    category_decision = definition.decision

    return DecisionRationale(
        rule=rule,
        base_rule=base_rule,
        allowed_retries=_int_or_none(effective.get("allowed_retries")),
        budget_exhausted=rule_exhausted,
        other_exhausted=other_exhausted,
        category_id=category_id,
        category_name=category_name,
        category_decision=category_decision,
        category_confidence=confidence,
        retry_outlook=_claim(policy.get("retry_outlook_without_workload_change")),
        retry_outlook_status=_claim(policy.get("retry_outlook_status")),
        retry_outlook_confidence=_int_or_none(policy.get("retry_outlook_confidence")),
        failure_domain=_claim(policy.get("failure_domain")),
        failure_domain_confidence=_int_or_none(policy.get("failure_domain_confidence")),
    )


def restart_agent_fields(payload: Any) -> Optional[AttributionFields]:
    """Extract display fields from a ``restart_agent_response.v1`` payload.

    The headline is the model's narrative root cause rather than the typed
    failure record: ``failure_class`` plus a raw log snippet says what matched,
    not what went wrong. The typed record is kept as the evidence line, which is
    where its line/rank/phase actually help. Returns ``None`` for any other
    payload shape.
    """
    if not isinstance(payload, Mapping):
        return None
    schema = str(payload.get("schema_version") or "")
    if not schema.startswith(_RESTART_AGENT_SCHEMA_PREFIX):
        return None

    primary = payload.get("primary_failure")
    assessment = payload.get("l1_assessment")
    root_cause = {}
    if isinstance(assessment, Mapping):
        candidate = assessment.get("root_cause_assessment")
        if isinstance(candidate, Mapping):
            root_cause = candidate

    # Fall back to the typed record when the model produced no narrative, which
    # happens on deterministic-only results.
    headline = str(root_cause.get("summary") or "").strip() or _failure_label(primary)

    explanation = str(payload.get("justification") or "").strip()
    basis = str(payload.get("decision_basis") or "").strip()
    # The justification usually already names the basis; only append when it does not.
    if basis and basis not in explanation:
        explanation = f"{explanation} (decision basis: {basis})" if explanation else basis

    return AttributionFields(
        headline=headline,
        explanation=explanation,
        evidence=_evidence_line(primary, appended_origin(payload, (primary or {}).get("line"))),
        status=str(root_cause.get("status") or "").strip(),
        plausible_causes=_string_list(root_cause.get("plausible_causes")),
        missing_evidence=_string_list(root_cause.get("missing_evidence")),
    )


def _format_issues(primary: Sequence[str], secondary: Sequence[str]) -> str:
    """LogSage's issue wording, kept so legacy alerts read as they always did."""
    return f"Primary issues: [{', '.join(primary)}], Secondary issues: [{', '.join(secondary)}]"


def attribution_fields(result: AttrSvcResult) -> Optional[AttributionFields]:
    """Display fields for either backend, preferring a LogSage item when present."""
    item = latest_result_item(result)
    if item is not None:
        # LogSage wrote its issue lists as prose; keep that wording verbatim.
        issues = _format_issues(item.primary_issues, item.secondary_issues)
        return AttributionFields(
            headline=issues,
            explanation=item.auto_resume_explanation,
        )
    return restart_agent_fields(result.result)


@dataclass(frozen=True)
class AnalysisIdentity:
    """Who the analysis belongs to, as supplied on ``POST /logs``."""

    job_id: str = ""
    user: str = ""
    run_name: str = ""
    #: Restart attempt within the job. None when the logs carry no cycle numbers.
    cycle_id: Optional[int] = None

    @property
    def label(self) -> str:
        job_id = self.job_id or "unknown"
        label = f"{job_id} ({self.run_name})" if self.run_name else job_id
        return f"{label} cycle {self.cycle_id}" if self.cycle_id is not None else label

    def as_line(self) -> str:
        """The job line: id, name and cycle as separate labelled fields.

        Cycle is omitted rather than shown empty: logs without cycle numbers
        come from runs that never restarted in place, where "cycle" is noise.
        """
        parts = [f"*Job ID:* `{escape_identity(self.job_id) or 'unknown'}`"]
        if self.run_name:
            parts.append(f"*Job Name:* `{escape_identity(self.run_name)}`")
        if self.cycle_id is not None:
            parts.append(f"*Cycle:* {self.cycle_id}")
        # Named as plain text, independently of whether an @-mention is
        # configured: who launched a job is useful to every reader, while
        # tagging is a decision about who gets interrupted.
        owner = (self.user or "").strip()
        if owner and owner.lower() not in ("unknown", "none"):
            parts.append(f"*Owner:* `{escape_identity(owner)}`")
        return " | ".join(parts)


def run_name_from_log_path(log_path: str, job_id: str = "") -> str:
    """Recover the run name from an application log filename.

    Logs are named ``<run>_<jobid>_date_...``, so the run name is the prefix
    before the job ID. attrsvc never sees the SLURM job name, and this keeps the
    alert self-describing in both deployment modes. Returns ``""`` when the
    filename does not follow that convention.
    """
    if not log_path:
        return ""
    stem = os.path.basename(log_path)
    base = str(job_id).split("_", 1)[0].split("+", 1)[0].strip()
    if not base:
        return ""
    marker = f"_{base}_"
    index = stem.find(marker)
    return stem[:index] if index > 0 else ""


#: How much of the log to quote around the reported failure line.
EXCERPT_LINES = 3
#: Long lines are usually a serialized payload; keep the alert readable.
EXCERPT_MAX_CHARS = 220


#: Lines the probes append carry where they came from, as ``[origin:line]``.
#: Without resolving it an alert cites a line number past the end of the log it
#: names, and a reader who opens that log finds nothing there.
_APPENDED_ORIGIN_RE = re.compile(r"^\[(?P<origin>[^\]\s]+?):(?P<line>\d+)\]")


def appended_origin(payload: Any, line_number: Any) -> Optional[tuple]:
    """Where an appended evidence line was actually written, or ``None``.

    The merged view numbers appended lines past the end of the application
    log, so the number alone sends a reader to a line that does not exist.
    The origin is carried in the line's own text, which is what the model
    quotes back, so it is read from there rather than threaded through L0.
    """

    line_number = _int_or_none(line_number)
    if not isinstance(payload, Mapping) or line_number is None:
        return None
    assessment = payload.get("l1_assessment")
    items = assessment.get("evidence") if isinstance(assessment, Mapping) else None
    for item in items or ():
        if not isinstance(item, Mapping) or _int_or_none(item.get("line")) != line_number:
            continue
        match = _APPENDED_ORIGIN_RE.match(str(item.get("quote") or ""))
        if match:
            return match.group("origin"), int(match.group("line"))
    return None


def resolve_origin_path(log_path: str, origin: str) -> str:
    """The file an ``origin`` names, or ``""`` when it cannot be placed.

    Only the launcher tree is resolvable: the scheduler's own output is read
    from ``slurm_out`` beside the log, and the nvrx logs sit under the job.
    """

    if not log_path or not origin:
        return ""
    name = os.path.basename(origin)
    head = origin.split("/", 1)[0]
    if head == "nvrx":
        job_id = cycle_job_id(log_path)
        if not job_id:
            return ""
        return os.path.join(launcher_log_dir(log_path, job_id), name)
    if head == "slurm_out":
        return os.path.join(slurm_out_dir(log_path), name)
    return ""


def log_excerpt(log_path: str, line_number: Any, count: int = EXCERPT_LINES) -> list:
    """Return ``count`` lines starting at ``line_number`` (1-based), or ``[]``.

    The decision cites a line number but not the text at it, which is the first
    thing a reader wants. Streams rather than reads the file: these logs run to
    tens of megabytes.
    """
    start = _int_or_none(line_number)
    if not log_path or start is None or start < 1:
        return []
    picked = []
    try:
        with open(log_path, "r", errors="replace") as handle:
            for number, text in enumerate(handle, start=1):
                if number < start:
                    continue
                if number >= start + count:
                    break
                text = text.rstrip("\n")
                if len(text) > EXCERPT_MAX_CHARS:
                    text = text[:EXCERPT_MAX_CHARS] + " …"
                picked.append(f"{number}: {text}")
    except OSError:
        return []
    return picked


def primary_failure_line(result: AttrSvcResult) -> Any:
    """Line number of the primary failure, when the payload reports one."""
    payload = result.result
    if not isinstance(payload, Mapping):
        return None
    primary = payload.get("primary_failure")
    return primary.get("line") if isinstance(primary, Mapping) else None


def format_summary(
    identity: AnalysisIdentity,
    result: AttrSvcResult,
    cluster: str = "",
) -> str:
    """The channel-level line: decision, job, log path.

    Deliberately short. A channel of full attributions is unreadable, so the
    detail goes to a thread reply and the channel keeps one scannable line per
    job.
    """
    header = f"*NVRx attribution:* `{result.recommendation.action}`"
    if cluster:
        header += f" on *{cluster}*"
    if result.recommendation.source:
        header += f" _(source: {result.recommendation.source})_"

    lines = [header, identity.as_line()]
    headline = decision_rationale(result.result).headline(result.recommendation.action)
    if headline:
        lines.append(f"*Why {result.recommendation.action}:* {headline}")
    lines.append(f"*Log path:*\n```{result.log_path or ''}```")
    return "\n".join(lines)


def _clock(iso: Any) -> str:
    """The wall-clock time out of an ISO-8601 stamp, for a one-glance read.

    The date is dropped: an alert is read beside the job it is about, where the
    day is never in question and a full stamp only crowds the line.
    """
    text = str(iso or "")
    return text[11:19] if len(text) >= 19 else ""


def _compact_duration(seconds: Any) -> str:
    """Size up a span: ``42.1s``, ``3m20s``, ``3h0m``."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return ""
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m{int(seconds % 60)}s"
    return f"{int(seconds // 3600)}h{int((seconds % 3600) // 60)}m"


def format_timing(timing: Optional[Mapping[str, Any]]) -> str:
    """How long the verdict took, as the thread reply's closing block.

    Kept out of the channel line, which is deliberately one scannable line per
    alert. The cycle start and the analysis start are separate bullets because
    only the second one begins any analysis: collapsing them would present the
    training cycle's own length as though it were how long a verdict took.
    """
    if not isinstance(timing, Mapping):
        return ""
    l4_s = timing.get("analysis_to_l4_answer_s")
    bullets: list[str] = []

    cycle_at = _clock(timing.get("cycle_started_at"))
    if cycle_at:
        bullets.append(f"  • cycle started     `{cycle_at}`")
    started_at = _clock(timing.get("analysis_started_at"))
    if started_at:
        into = _compact_duration(timing.get("cycle_to_analysis_s"))
        suffix = f"  _({into} into the cycle)_" if into else ""
        bullets.append(f"  • analysis started  `{started_at}`{suffix}")
    for label, at_key, delta_key in (
        ("L0 answer       ", "l0_answer_at", "analysis_to_l0_answer_s"),
        ("L4 answer       ", "l4_answer_at", "analysis_to_l4_answer_s"),
    ):
        at = _clock(timing.get(at_key))
        if not at:
            continue
        delta = _compact_duration(timing.get(delta_key))
        suffix = f"  _(+{delta})_" if delta else ""
        bullets.append(f"  • {label}  `{at}`{suffix}")

    llm_s = timing.get("llm_api_wall_clock_s")
    llm = _compact_duration(llm_s)
    if llm:
        line = f"  • LLM API           `{llm}`"
        if isinstance(l4_s, (int, float)) and not isinstance(l4_s, bool) and l4_s > 0:
            line += f" of `{_compact_duration(l4_s)}`  _({llm_s / l4_s * 100:.0f}%)_"
        bullets.append(line)

    if not bullets:
        return ""
    return "*Analysis timing:*\n" + "\n".join(bullets)


def format_details(
    identity: AnalysisIdentity,
    result: AttrSvcResult,
    timing: Optional[Mapping[str, Any]] = None,
) -> str:
    """The thread reply: why this decision, and the evidence behind it."""
    fields = attribution_fields(result) or AttributionFields()

    # A Restart Agent justification is both the recommendation reason and the
    # terminal-issue text; print it once rather than twice. Concatenating the two
    # is wrong when they differ, so surface the reason as its own line instead.
    reason = result.recommendation.reason.strip()
    explanation = fields.explanation or reason

    sections = []
    if reason and reason not in fields.explanation:
        sections.append(f"*Reason:* {reason}")
    if fields.headline:
        sections.append(f"*Failed due to:*\n```{fields.headline}```")
    if explanation:
        sections.append(f"*Terminal issue:*\n```{explanation}```")

    rationale = decision_rationale(result.result)
    if not rationale.empty:
        bullets = "\n".join(f"  • {line}" for line in rationale.as_lines())
        sections.append(f"*Why {result.recommendation.action}:*\n{bullets}")
    if fields.evidence:
        sections.append(f"*Evidence:* {fields.evidence}")
    # An appended line is quoted from the file it was written in, not from the
    # application log, whose last line the merged number is already past.
    line_number = primary_failure_line(result)
    origin = appended_origin(result.result, line_number)
    excerpt_path = result.log_path or ""
    excerpt_label = "*Log at the failure:*"
    if origin is not None:
        resolved = resolve_origin_path(excerpt_path, origin[0])
        if resolved:
            excerpt_path, line_number = resolved, origin[1]
            # Name the file in full: it is not the log the alert opened with,
            # and the point of the quote is that it can be opened.
            excerpt_label = f"*Log at the failure* _(from_ `{resolved}`_)_:"
    excerpt = log_excerpt(excerpt_path, line_number)
    if excerpt:
        quoted = "\n".join(excerpt)
        sections.append(f"{excerpt_label}\n```{quoted}```")
    if fields.show_alternatives:
        if fields.plausible_causes:
            causes = "\n".join(f"  • {c}" for c in fields.plausible_causes)
            sections.append(f"*Plausible causes* _({fields.status})_:\n{causes}")
        if fields.missing_evidence:
            missing = "\n".join(f"  • {m}" for m in fields.missing_evidence)
            sections.append(f"*Missing evidence:*\n{missing}")
    # Last: how long it took is context for the verdict, never ahead of it.
    elapsed = format_timing(timing)
    if elapsed:
        sections.append(elapsed)
    return "\n".join(sections)


class SlackNotifier:
    """Posts attribution results to a Slack channel.

    A notifier is always constructed; it simply reports ``enabled == False``
    when ``slack-sdk`` is missing or no token/channel is configured, so callers
    never need to branch on whether Slack is set up.
    """

    def __init__(self, config: Optional[SlackConfig] = None):
        self.config = SlackConfig.from_env() if config is None else config
        self.stats = SlackStats()
        self._client: Any = None

    @property
    def enabled(self) -> bool:
        """Whether notifications can actually be delivered."""
        return HAS_SLACK and self.config.configured

    def describe(self) -> str:
        """One-line status suitable for a startup log."""
        if not HAS_SLACK:
            return "disabled (slack-sdk not installed)"
        if not self.config.token:
            return "disabled (no bot token; set SLACK_BOT_TOKEN or SLACK_BOT_TOKEN_FILE)"
        if not self.config.channels:
            return f"disabled (no channel; set {CHANNEL_ENV})"
        actions = ", ".join(sorted(self.config.notify_actions))
        channels = ", ".join(self.config.channels)
        label = "channel" if len(self.config.channels) == 1 else "channels"
        return f"enabled ({label}: {channels}, actions: {actions})"

    def _mention(self, user: str) -> str:
        """Resolve ``user`` to an ``@`` mention, or "" when that is not possible.

        A job owner is a local account name, not an address. Turning one into an
        email needs a site-specific domain, so no mention is attempted unless one
        is configured — this library runs outside NVIDIA too.
        """
        if not user or not self.config.email_domain:
            return ""
        email = f"{user}@{self.config.email_domain}"
        try:
            result = self._web_client().users_lookupByEmail(email=email)
        except SlackApiError as e:
            logger.debug("Slack user lookup failed for %s: %s", email, e)
            return ""
        user_id = (result.get("user") or {}).get("id") if hasattr(result, "get") else None
        return f"\n<@{user_id}>" if user_id else ""

    def should_notify(self, action: str) -> bool:
        """Whether a recommendation action is in the configured notify set."""
        return normalize_recommendation_action(action) in self.config.notify_actions

    def notify(
        self,
        identity: AnalysisIdentity,
        result: AttrSvcResult,
        timing: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Send a notification for ``result`` if it is configured to page.

        Returns ``True`` only when a message was delivered.
        """
        if not self.enabled:
            return False
        if not self.should_notify(result.recommendation.action):
            self.stats.skipped_action += 1
            return False

        summary = format_summary(identity, result, self.config.cluster)
        summary += self._mention(identity.user)

        details = format_details(identity, result, timing)

        # One top-level message per cycle per channel. Each failure is its own
        # event and stands on its own in the channel; the detail hangs off it so
        # the channel view stays one scannable line per alert.
        #
        # Each channel is posted independently rather than sharing a thread: a
        # thread timestamp belongs to the channel that produced it, so replying
        # into a second channel with the first one's ``ts`` would either fail or
        # attach the detail to an unrelated message.
        #
        # Every failure here is caught, not just ``SlackApiError``. A connection
        # timeout is not an API error, and letting one escape would cost every
        # channel after it an alert the others received - the whole point of
        # fanning out is that the channels do not share a fate.
        self.stats.attempts += 1
        delivered = 0
        for channel in self.config.channels:
            try:
                posted = self._web_client().chat_postMessage(channel=channel, text=summary)
            except Exception as e:
                self.stats.channel_failures += 1
                logger.error(
                    f"[{identity.job_id}] Slack notification to {channel} failed: "
                    f"{type(e).__name__}: {e}"
                )
                continue
            delivered += 1
            logger.info(f"[{identity.job_id}] Slack notification sent to {channel}")

            thread_ts = posted.get("ts") if hasattr(posted, "get") else None
            if details and thread_ts:
                # The alert is already delivered; a failed thread reply costs
                # detail, not the notification, so it must not be a failure.
                try:
                    self._web_client().chat_postMessage(
                        channel=channel, thread_ts=thread_ts, text=details
                    )
                except Exception as e:
                    logger.warning(
                        f"[{identity.job_id}] Slack detail reply to {channel} failed: "
                        f"{type(e).__name__}: {e}"
                    )

        if not delivered:
            self.stats.failed += 1
            return False
        self.stats.sent += 1
        return True

    def _web_client(self) -> Any:
        if self._client is None:
            self._client = WebClient(token=self.config.token)
        return self._client
