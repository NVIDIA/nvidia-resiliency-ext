# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-process attrsvc backend for the Restart Agent runtime."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import stat
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from queue import SimpleQueue
from threading import Event, Lock, RLock, Thread
from typing import Any, Callable, Hashable, Mapping

from nvidia_resiliency_ext.attribution.coalescing import (
    CacheResult,
    InflightResult,
    SubmittedResult,
)
from nvidia_resiliency_ext.attribution.orchestration.client_response import parse_attrsvc_response
from nvidia_resiliency_ext.attribution.orchestration.config import (
    RESP_RECOMMENDATION,
    RESP_RESULT,
    RESP_STATUS,
    ErrorCode,
)
from nvidia_resiliency_ext.attribution.orchestration.log_path_metadata import (
    CYCLE_NUM_PATTERN,
    extract_job_metadata,
)
from nvidia_resiliency_ext.attribution.orchestration.progressive import (
    ANALYSIS_INTENT_PROGRESSIVE,
    ANALYSIS_INTENT_TERMINAL,
    normalize_analysis_intent,
)
from nvidia_resiliency_ext.attribution.orchestration.types import (
    RECOMMENDATION_RESTART,
    RECOMMENDATION_STOP,
    RECOMMENDATION_UNKNOWN,
    LogAnalysisCycleResult,
    LogAnalyzerError,
    LogAnalyzerFilePreview,
    LogAnalyzerSubmitResult,
)
from nvidia_resiliency_ext.attribution.orchestration.utils import validate_log_path
from nvidia_resiliency_ext.attribution.path_utils import path_is_under_allowed_root
from nvidia_resiliency_ext.attribution.restart_agent import (
    AnalysisResult,
    DecisionCandidate,
    ModelAnalysisResult,
    ProgressiveL0Accumulator,
    ProgressiveSourceUnavailable,
    RestartAgentConfig,
    RestartAgentRequest,
    RestartAgentRuntime,
)

from .restart_agent_logging import RestartAgentLogContext, RestartAgentOperationalLogger
from .slack import AnalysisIdentity, SlackNotifier, run_name_from_log_path

logger = logging.getLogger(__name__)

#: Cache layout version. A mismatch is ignored rather than guessed at.
_CACHE_SCHEMA = "restart_agent_cache.v1"

# Two vocabularies, deliberately separate. The internal one records how an
# attempt executed; the public one is the request lifecycle a client sees, and
# is the set ``_ATTRSVC_LIFECYCLE_STATUSES`` validates against on the far side.
# They are not interchangeable even where the strings coincide: an analysis
# that failed is a request that completed.
_STATUS_REGISTERED = "registered"
_STATUS_ANALYZING = "analyzing"
_STATUS_COMPLETED = "completed"
_STATUS_FAILED = "failed"

_PUBLIC_PENDING = "pending"
_PUBLIC_IN_FLIGHT = "in_flight"
_PUBLIC_COMPLETED = "completed"
_ELIGIBLE_NVRX_USES = frozenset({"eligible", "eligible_degraded"})


@dataclass(frozen=True)
class LogConvergencePolicy:
    """Bounded wait for log-funnel writes visible after terminal notification."""

    minimum_wait_seconds: float = 10.0
    quiet_seconds: float = 5.0
    max_wait_seconds: float = 40.0
    poll_seconds: float = 0.25


@dataclass(frozen=True)
class _DrainOutcome:
    converged: bool
    max_wait_expired: bool
    wall_clock_s: float = 0.0
    poll_count: int = 0
    growth_count: int = 0
    completion_reason: str = "unknown"
    minimum_wait_seconds: float = 0.0
    quiet_seconds: float = 0.0
    max_wait_seconds: float = 0.0

    @property
    def include_incomplete_tail(self) -> bool:
        return self.converged or not self.max_wait_expired

    def to_payload(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "max_wait_expired": self.max_wait_expired,
            "wall_clock_s": round(self.wall_clock_s, 6),
            "poll_count": self.poll_count,
            "growth_count": self.growth_count,
            "completion_reason": self.completion_reason,
            "minimum_wait_seconds": self.minimum_wait_seconds,
            "quiet_seconds": self.quiet_seconds,
            "max_wait_seconds": self.max_wait_seconds,
        }


@dataclass(frozen=True)
class ProgressiveAnalysisPolicy:
    """Service-owned scheduling and bounded-state policy."""

    enabled: bool = False
    pre_end_poll_seconds: float = 180.0
    active_idle_seconds: float = 900.0
    max_active_states: int = 64
    max_completed_results: int = 3000

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be boolean")
        for name in ("pre_end_poll_seconds", "active_idle_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero")
        for name in ("max_active_states", "max_completed_results"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 1:
                raise ValueError(f"{name} must be greater than zero")
        if self.active_idle_seconds < self.pre_end_poll_seconds:
            raise ValueError("active_idle_seconds must be at least pre_end_poll_seconds")


@dataclass
class _AttemptExecution:
    key: Hashable
    log_path: str
    user: str
    job_id: str | None
    cycle_id: int | None
    status: str = _STATUS_REGISTERED
    registered_at: float = field(default_factory=time.monotonic)
    terminal_at: float | None = None
    completed_at: float | None = None
    # Wall-clock epochs beside the monotonic marks. Durations have to come from
    # a clock that cannot jump, but "when did this cycle start" is only legible
    # against one a reader can compare with a job's own timestamps.
    registered_epoch: float = field(default_factory=time.time)
    terminal_epoch: float | None = None
    future: Future[None] | None = None
    best_result: AnalysisResult | None = None
    best_source: str = ""
    candidate_result: AnalysisResult | None = None
    candidate_source: str = ""
    final_result: AnalysisResult | None = None
    error: str | None = None
    deterministic_ready_count: int = 0
    route_complete_count: int = 0
    terminal_drain_wall_clock_s: float | None = None
    terminal_l0a_ready_wall_clock_s: float | None = None
    deterministic_ready_wall_clock_s: float | None = None
    first_route_ready_wall_clock_s: float | None = None
    analysis_completed_wall_clock_s: float | None = None
    # Time inside the model API itself, summed across calls. Carried back from
    # the route trace so the share of the verdict spent waiting on the LLM is
    # readable without parsing a trace.
    l1_model_call_wall_clock_s: float | None = None
    # How many routes contributed to the sum above. Routes run
    # concurrently, so the sum is only the time the verdict waited when
    # exactly one contributed; see format_timing.
    l1_model_call_routes: int = 0
    accumulator: ProgressiveL0Accumulator | None = None
    precompute_future: Future[bool] | None = None
    next_poll_at: float | None = None
    progressive_phase: str = "not_started"
    progressive_error: str | None = None
    progressive_evicted: bool = False
    # Size/mtime of the log as it was when this result was produced. Captured
    # at completion rather than at save time: the newest cycle log keeps being
    # appended to, and pairing an old verdict with the file's later identity
    # would make a stale result look byte-for-byte current on restore.
    source_identity: dict[str, Any] = field(default_factory=dict)


def _mapping_get_float(source: Any, key: str) -> float | None:
    """Read one float out of a trace section, tolerating a missing section.

    Trace shape is owned by the pipeline, not by this backend, so a section it
    stops emitting must leave the timing report thinner rather than raise in
    the middle of recording a completed verdict.
    """
    if not isinstance(source, Mapping):
        return None
    value = source.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _model_call_wall_clock_s(trace: Mapping[str, Any]) -> float | None:
    """Total time inside the model API for one route completion.

    The trace records it twice, once in its timing summary and once on the L1
    layer. Either is read, because which sections a trace carries depends on
    how it was built, and a verdict that reports no model time at all reads as
    though the route never called out.
    """
    direct = _mapping_get_float(trace.get("timing"), "l1_model_call_wall_clock_s")
    if direct is not None:
        return direct
    layers = trace.get("layers")
    if not isinstance(layers, Mapping):
        return None
    return _mapping_get_float(layers.get("L1"), "model_call_wall_clock_s")


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Nearest-rank percentile over an already-sorted, non-empty list.

    Nearest-rank rather than interpolation: these samples are counted in the
    tens, where an interpolated p95 reports a duration no attempt actually took.

    The rank is ``ceil(fraction * n)``, taken from ``math`` rather than spelled
    as ``round(x + 0.5)``. The two disagree exactly when ``fraction * n`` is a
    whole number, because Python rounds a half to even: at 20 samples a p95
    wants rank 19, and ``round(19.5)`` gives 20, reporting the slowest attempt
    as though it were typical.
    """
    rank = math.ceil(fraction * len(sorted_values))
    index = min(len(sorted_values) - 1, max(0, rank - 1))
    return float(sorted_values[index])


def _epoch_iso(epoch: float | None) -> str | None:
    """Render an epoch as local ISO-8601, or ``None`` when it never happened."""
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


def _offset_iso(epoch: float | None, offset_s: float | None) -> str | None:
    """Absolute time of an event recorded as an offset from ``epoch``."""
    if epoch is None or offset_s is None:
        return None
    return _epoch_iso(epoch + offset_s)


def _entry_timing(entry: _AttemptExecution) -> dict[str, Any]:
    """One attempt's lifecycle, as absolute marks and the spans between them.

    Two requests arrive per cycle and only the second one analyzes. Reporting
    a single "request to verdict" figure would therefore mean the cycle's own
    length - hours - rather than how long a verdict took, so the registration
    and the analysis start are reported as separate marks.

    Marks are read defensively. This also feeds the Slack alert, which is best
    effort and wrapped in a broad ``except``: raising on an attempt that is
    missing one would drop the whole alert rather than send it without its
    timing, which is strictly the worse outcome.
    """

    def mark(name: str) -> Any:
        return getattr(entry, name, None)

    terminal_epoch = mark("terminal_epoch")
    l0_s = mark("deterministic_ready_wall_clock_s")
    analysis_to_l4_s = mark("analysis_completed_wall_clock_s")
    terminal_at = mark("terminal_at")
    registered_at = mark("registered_at")
    return {
        "job_id": mark("job_id"),
        "cycle_id": mark("cycle_id"),
        # When each thing happened.
        "cycle_started_at": _epoch_iso(mark("registered_epoch")),
        "analysis_started_at": _epoch_iso(terminal_epoch),
        "l0_answer_at": _offset_iso(terminal_epoch, l0_s),
        "l4_answer_at": _offset_iso(terminal_epoch, analysis_to_l4_s),
        # How long each span took.
        "cycle_to_analysis_s": (
            round(terminal_at - registered_at, 3)
            if terminal_at is not None and registered_at is not None
            else None
        ),
        "analysis_to_l0_answer_s": l0_s,
        "analysis_to_l4_answer_s": analysis_to_l4_s,
        "llm_api_wall_clock_s": mark("l1_model_call_wall_clock_s"),
        "llm_api_call_routes": mark("l1_model_call_routes"),
        # Stage detail inside the analysis.
        "drain_wall_clock_s": mark("terminal_drain_wall_clock_s"),
        "l0a_ready_wall_clock_s": mark("terminal_l0a_ready_wall_clock_s"),
        "deterministic_ready_wall_clock_s": l0_s,
        "first_route_ready_wall_clock_s": mark("first_route_ready_wall_clock_s"),
        "analysis_completed_wall_clock_s": analysis_to_l4_s,
    }


def _slack_status(notifier: SlackNotifier) -> dict[str, Any]:
    """Where alerts go, and whether any have landed.

    ``channels`` is a list even when one channel is configured. A deployment
    can name more than one, and a reader comparing this against what they set
    should not have to tell a single value apart from a list of one.
    """
    config = notifier.config
    # Read the plural form when it exists and fall back to the single channel.
    # Both shapes are in flight across open branches, and a status endpoint is
    # the wrong place to raise over which one it got.
    channels = getattr(config, "channels", None)
    if not channels:
        single = getattr(config, "channel", "") or ""
        channels = (single,) if single else ()
    return {
        "enabled": notifier.enabled,
        "channels": list(channels),
        "notify_actions": sorted(config.notify_actions),
        "token": "present" if config.token else "missing",
        "counters": notifier.stats.as_dict(),
    }


def _enriched_source(result: ModelAnalysisResult) -> str:
    """Name the route and the model that answered.

    The route id is whatever the deployment called the route, so it says
    nothing about which model ran unless someone happened to name it after
    one. A route built from the environment is always called "nvrx-default",
    which left no way to tell what produced a verdict without host access.
    """
    label = f"l1_enriched:{result.route_id}"
    if result.model and result.model != result.route_id:
        label += f" ({result.model})"
    return label


class RestartAgentServiceBackend:
    """Adapt attrsvc's progressive HTTP lifecycle to one RestartAgentRuntime."""

    DEFAULT_MAX_CONCURRENT_ATTEMPTS = 4

    def __init__(
        self,
        *,
        allowed_root: str,
        runtime: RestartAgentRuntime,
        config: RestartAgentConfig,
        convergence: LogConvergencePolicy = LogConvergencePolicy(),
        progressive: ProgressiveAnalysisPolicy = ProgressiveAnalysisPolicy(),
        executor: ThreadPoolExecutor | None = None,
        precompute_executor: ThreadPoolExecutor | None = None,
        accumulator_factory: Callable[[str], ProgressiveL0Accumulator] = (ProgressiveL0Accumulator),
        slack_notifier: SlackNotifier | None = None,
        cache_file: str = "",
        reads_beyond_log: bool = False,
    ) -> None:
        self._cache_file = (cache_file or "").strip()
        self._allowed_root = os.path.realpath(allowed_root)
        self._runtime = runtime
        self._config = config
        self._operational_log = RestartAgentOperationalLogger(logger)
        self._convergence = convergence
        self._progressive = progressive
        self._accumulator_factory = accumulator_factory
        self._reads_beyond_log = reads_beyond_log
        # Always present; reports itself disabled when Slack is not configured.
        self._slack_notifier = SlackNotifier() if slack_notifier is None else slack_notifier
        self._max_completed_results = progressive.max_completed_results
        self._lock = RLock()
        self._entries: dict[Hashable, _AttemptExecution] = {}
        self._path_index: dict[str, Hashable] = {}
        self._executor = executor or ThreadPoolExecutor(
            max_workers=self.DEFAULT_MAX_CONCURRENT_ATTEMPTS,
            thread_name_prefix="nvrx-restart-agent",
        )
        self._owns_executor = executor is None
        self._precompute_executor = precompute_executor or ThreadPoolExecutor(
            max_workers=min(2, progressive.max_active_states),
            thread_name_prefix="nvrx-restart-agent-l0",
        )
        self._owns_precompute_executor = precompute_executor is None
        # Slack delivery runs here, off the analysis workers: a slow Slack call
        # must not hold an analysis future open, because GET /logs awaits it.
        self._notify_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="nvrx-restart-agent-notify"
        )
        # Writes are serialized end to end. The analysis workers are threads in
        # one process, so a pid-qualified temp name is shared, not private.
        self._save_lock = Lock()
        self._scheduler_wakeup = Event()
        self._scheduler = Thread(
            target=self._schedule_progressive,
            name="nvrx-restart-agent-progressive",
            daemon=True,
        )
        self._shutdown = False
        self._eviction_count = 0
        self._execution_errors = 0
        self._progressive_eviction_count = 0
        self._progressive_precompute_errors = 0
        self._scheduler.start()

    def shutdown(self) -> None:
        self._save_cache(self._cache_file)
        with self._lock:
            self._shutdown = True
        self._scheduler_wakeup.set()
        self._scheduler.join(timeout=1.0)
        if self._owns_executor:
            self._executor.shutdown(wait=False, cancel_futures=True)
        if self._owns_precompute_executor:
            self._precompute_executor.shutdown(wait=False, cancel_futures=True)
        # Drained, not cancelled: a queued alert is the whole point of the
        # notification, and shutdown already wrote the cache above.
        self._notify_executor.shutdown(wait=True)
        close_runtime = getattr(self._runtime, "close", None)
        if close_runtime is not None:
            close_runtime()

    async def shutdown_async(self) -> None:
        self.shutdown()

    async def start(self, loop: asyncio.AbstractEventLoop | None = None) -> dict[str, Any]:
        del loop
        return {"cache_entries_loaded": self._load_cache(self._cache_file), "backend": "lib"}

    async def save_cache(self, cache_file: str | None = None) -> bool:
        return self._save_cache(cache_file if cache_file is not None else self._cache_file)

    async def load_cache(self, cache_file: str | None = None) -> int:
        return self._load_cache(cache_file if cache_file is not None else self._cache_file)

    def _file_identity(self, log_path: str) -> dict[str, Any]:
        try:
            stat = os.stat(log_path)
        except OSError:
            return {}
        return {"mtime": stat.st_mtime, "size": stat.st_size}

    def _save_cache(self, cache_file: str) -> bool:
        """Persist completed analyses and attempt history to ``cache_file``.

        Both halves matter on restart: without the analyses every complete
        cycle of every running job is re-analyzed, and without the attempt
        records L3 evaluates each of those as a first attempt.
        """
        path = (cache_file or "").strip()
        if not path:
            return False
        # Held across snapshot, write and replace. Concurrent savers would
        # otherwise interleave in one temp file and publish a truncated one.
        with self._save_lock:
            with self._lock:
                entries = [
                    {
                        "log_path": entry.log_path,
                        "user": entry.user,
                        "job_id": entry.job_id,
                        "cycle_id": entry.cycle_id,
                        "source": entry.best_source,
                        "result": (entry.final_result or entry.best_result).to_payload(),
                        **entry.source_identity,
                    }
                    for entry in self._entries.values()
                    if entry.status == _STATUS_COMPLETED
                    and (entry.final_result or entry.best_result) is not None
                    and entry.source_identity
                ]
            try:
                records = [
                    record.to_payload() for record in self._runtime.attempt_record_control.records()
                ]
            except Exception:  # history disabled, or a runtime without the control seam
                records = []
            payload = {
                "schema": _CACHE_SCHEMA,
                "saved_at": time.time(),
                "config_fingerprint": self._config.config_fingerprint,
                "entries": entries,
                "attempt_records": records,
            }
            tmp = f"{path}.tmp.{os.getpid()}"
            try:
                with open(tmp, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle)
                os.replace(tmp, path)
            except OSError as exc:
                logger.warning("Could not write attribution cache %s: %s", path, exc)
                with suppress(OSError):
                    os.unlink(tmp)
                return False
        return True

    def _load_cache(self, cache_file: str) -> int:
        path = (cache_file or "").strip()
        if not path or not os.path.exists(path):
            return 0
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError) as exc:
            logger.warning("Could not read attribution cache %s: %s", path, exc)
            return 0
        if not isinstance(payload, Mapping) or payload.get("schema") != _CACHE_SCHEMA:
            logger.warning("Ignoring attribution cache %s: unrecognized schema", path)
            return 0
        # A cached decision is only valid under the policy that produced it.
        # Restoring across a budget or policy change would keep handing back
        # the old advice, because a completed entry is never re-analyzed.
        saved_fingerprint = str(payload.get("config_fingerprint") or "")
        if saved_fingerprint != self._config.config_fingerprint:
            logger.info(
                "Ignoring cached analyses in %s: restart-agent config changed "
                "(cache %s, current %s); attempt history is still restored",
                path,
                saved_fingerprint or "unset",
                self._config.config_fingerprint,
            )
            records = payload.get("attempt_records")
            if isinstance(records, list) and records:
                try:
                    self._runtime.attempt_record_control.seed(records, mode="replace")
                except Exception as exc:
                    logger.warning("Could not restore attempt history: %s", exc)
            return 0

        # Seed history first: it is useful even for entries whose log has moved
        # on and whose cached analysis is therefore dropped below.
        records = payload.get("attempt_records")
        if isinstance(records, list) and records:
            try:
                self._runtime.attempt_record_control.seed(records, mode="replace")
            except Exception as exc:
                logger.warning("Could not restore attempt history: %s", exc)

        loaded = 0
        for item in payload.get("entries") or []:
            if self._restore_entry(item):
                loaded += 1
        return loaded

    def _restore_entry(self, item: Any) -> bool:
        """Rebuild one completed analysis, if its log is byte-for-byte unchanged.

        Validation is unconditional rather than honoring CACHE_GRACE_PERIOD_SECONDS:
        that window exists to skip stat() on a hot in-process cache, and a
        restart invalidates any such freshness assumption. It also matters
        here - the newest cycle log is still being appended to, and serving a
        stale verdict for it would attribute a failure from minutes ago.
        """
        if not isinstance(item, Mapping):
            return False
        log_path = str(item.get("log_path") or "")
        result_payload = item.get("result")
        if not log_path or not isinstance(result_payload, Mapping):
            return False
        identity = self._file_identity(log_path)
        if not identity:
            return False  # log is gone
        if identity.get("size") != item.get("size") or identity.get("mtime") != item.get("mtime"):
            return False  # grew or was rewritten since it was analyzed
        try:
            result = AnalysisResult(**dict(result_payload))
        except TypeError:
            return False
        job_id = item.get("job_id")
        cycle_id = item.get("cycle_id")
        key: Hashable = (
            (job_id, cycle_id) if job_id is not None and cycle_id is not None else log_path
        )
        entry = _AttemptExecution(
            key=key,
            log_path=log_path,
            user=str(item.get("user") or "unknown"),
            job_id=None if job_id is None else str(job_id),
            cycle_id=None if cycle_id is None else int(cycle_id),
            status=_STATUS_COMPLETED,
            best_result=result,
            final_result=result,
            best_source=str(item.get("source") or ""),
            progressive_phase="completed",
            completed_at=time.monotonic(),
            source_identity=dict(identity),
        )
        with self._lock:
            if key in self._entries or log_path in self._path_index:
                return False
            self._entries[key] = entry
            self._path_index[log_path] = key
        return True

    async def check_mcp_health(self, timeout_seconds: float = 5.0) -> tuple[str, str]:
        del timeout_seconds
        return "unused", "Restart Agent runs directly in attrsvc"

    def validate_path(
        self,
        user_path: str,
        *,
        require_regular_file: bool = True,
        reject_empty: bool = False,
    ) -> str | LogAnalyzerError:
        if os.path.exists(user_path):
            return validate_log_path(
                user_path,
                self._allowed_root,
                require_regular_file=require_regular_file,
                reject_empty=reject_empty,
            )
        return self._validate_expected_path(user_path)

    async def submit_log(
        self,
        log_path: str,
        user: str = "unknown",
        job_id: str | None = None,
        cycle_id: int | None = None,
        analysis_intent: str | None = None,
    ) -> LogAnalyzerSubmitResult | LogAnalyzerError:
        try:
            intent = normalize_analysis_intent(analysis_intent)
        except ValueError as exc:
            return LogAnalyzerError(ErrorCode.INVALID_PARAMETER, str(exc))

        normalized = self.validate_path(log_path, require_regular_file=False, reject_empty=False)
        if isinstance(normalized, LogAnalyzerError):
            return normalized
        if cycle_id is not None and (isinstance(cycle_id, bool) or not isinstance(cycle_id, int)):
            return LogAnalyzerError(ErrorCode.INVALID_PARAMETER, "cycle_id must be an integer")
        identity = self._identity(normalized, job_id, cycle_id)
        with self._lock:
            if self._shutdown:
                return LogAnalyzerError(
                    ErrorCode.INTERNAL_ERROR, "Restart Agent backend is shut down"
                )
            entry_or_error = self._register(
                normalized,
                user,
                *identity,
                explicit_job_id=job_id,
                explicit_cycle_id=cycle_id,
            )
            if isinstance(entry_or_error, LogAnalyzerError):
                return entry_or_error
            entry = entry_or_error
            self._emit_operational(
                self._operational_log.info,
                "restart_agent.request.accepted",
                self._log_context(entry),
                analysis_intent=intent,
                status=entry.status,
            )
            if intent == ANALYSIS_INTENT_TERMINAL:
                self._start_terminal(entry)
            elif intent == ANALYSIS_INTENT_PROGRESSIVE:
                self._start_progressive(entry)
            else:
                # track_only has the same registration semantics in the direct backend.
                pass

        return LogAnalyzerSubmitResult(submitted=True, normalized_path=normalized)

    async def analyze_log(
        self,
        log_path: str,
        file: str | None = None,
        wl_restart: int | None = None,
        wait: bool = True,
    ) -> LogAnalysisCycleResult | LogAnalyzerError:
        if file is not None or wl_restart is not None:
            return LogAnalyzerError(
                ErrorCode.INVALID_PARAMETER,
                "file and wl_restart are not supported by the Restart Agent backend",
            )
        normalized = self._normalize_lookup_path(log_path)
        if isinstance(normalized, LogAnalyzerError):
            return normalized
        with self._lock:
            key = self._path_index.get(normalized)
            entry = self._entries.get(key) if key is not None else None
            future = entry.future if entry is not None else None
        if entry is None:
            return LogAnalyzerError(ErrorCode.NOT_FOUND, "attempt has not been submitted")
        if wait and future is not None and not future.done():
            try:
                await asyncio.shield(asyncio.wrap_future(future))
            except asyncio.CancelledError:
                raise
            except Exception:
                # _execute_terminal records the service-visible failure state.
                pass
        return self._public_result(entry)

    def read_file_preview(
        self, log_path: str, max_bytes: int = 4096
    ) -> LogAnalyzerFilePreview | LogAnalyzerError:
        validated = validate_log_path(
            log_path,
            self._allowed_root,
            require_regular_file=True,
            reject_empty=False,
        )
        if isinstance(validated, LogAnalyzerError):
            return validated
        try:
            with open(validated, "r", encoding="utf-8", errors="ignore") as handle:
                return LogAnalyzerFilePreview(content=handle.read(max_bytes), path=validated)
        except OSError as exc:
            return LogAnalyzerError(ErrorCode.INTERNAL_ERROR, f"file read error: {exc}")

    async def get_stats(self) -> dict[str, Any]:
        with self._lock:
            counts = self._status_counts()
            deterministic_count = sum(
                entry.deterministic_ready_count for entry in self._entries.values()
            )
            route_count = sum(entry.route_complete_count for entry in self._entries.values())
            execution_errors = self._execution_errors
            eviction_count = self._eviction_count
            progressive_evictions = self._progressive_eviction_count
            progressive_errors = self._progressive_precompute_errors
            progressive_states = self._progressive_state_counts()
            terminal_entries = tuple(
                entry for entry in self._entries.values() if entry.terminal_at is not None
            )
            accumulators = tuple(
                entry.accumulator
                for entry in self._entries.values()
                if entry.accumulator is not None
            )
        accumulator_states = [accumulator.state() for accumulator in accumulators]
        history_records = self._runtime.attempt_record_control.records()
        return {
            "backend": "lib",
            "restart_agent": {
                "config": self._config.metadata(),
                "attempts": counts,
                "deterministic_ready": deterministic_count,
                "route_complete": route_count,
                "execution_errors": execution_errors,
                "registry_evictions": eviction_count,
                "history_record_count": len(history_records),
                "terminal_timing": self._latest_terminal_timing(terminal_entries),
                "terminal_timing_summary": self._terminal_timing_summary(terminal_entries),
                "progressive": {
                    "policy": {
                        "pre_end_poll_seconds": self._progressive.pre_end_poll_seconds,
                        "enabled": self._progressive.enabled,
                        "active_idle_seconds": self._progressive.active_idle_seconds,
                        "max_active_states": self._progressive.max_active_states,
                        "max_completed_results": self._progressive.max_completed_results,
                    },
                    "states": progressive_states,
                    "active_state_count": len(accumulator_states),
                    "state_evictions": progressive_evictions,
                    "precompute_errors": progressive_errors,
                    "poll_count": sum(state.poll_count for state in accumulator_states),
                    "growth_count": sum(state.growth_count for state in accumulator_states),
                    "l0a_build_count": sum(state.l0a_build_count for state in accumulator_states),
                    "bytes_ingested": sum(state.bytes_ingested for state in accumulator_states),
                    "bytes_reread": sum(state.bytes_reread for state in accumulator_states),
                },
                # SlackStats counted every attempt and nothing ever read them
                # back, so a notification that silently stopped landing looked
                # identical to a quiet period.
                "slack": _slack_status(self._slack_notifier),
            },
        }

    async def get_cache(self) -> CacheResult:
        return {"count": 0, "entries": []}

    async def get_inflight(self) -> InflightResult:
        with self._lock:
            paths = [
                entry.log_path
                for entry in self._entries.values()
                if entry.status == _STATUS_ANALYZING
            ]
        return {"count": len(paths), "paths": sorted(paths)}

    async def get_submitted(self) -> SubmittedResult:
        now = time.monotonic()
        with self._lock:
            entries = [
                {
                    "path": entry.log_path,
                    "age_seconds": max(0.0, now - entry.registered_at),
                    "status": entry.status,
                }
                for entry in self._entries.values()
            ]
        return {"count": len(entries), "entries": sorted(entries, key=lambda item: item["path"])}

    def get_all_jobs(self) -> dict[str, Any]:
        jobs: dict[str, list[dict[str, Any]]] = {}
        with self._lock:
            for entry in self._entries.values():
                jobs.setdefault(entry.job_id or "unknown", []).append(
                    {
                        "cycle_id": entry.cycle_id,
                        "log_path": entry.log_path,
                        "status": entry.status,
                        "progressive_phase": entry.progressive_phase,
                    }
                )
        return {
            job_id: sorted(
                records, key=lambda item: (-1 if item["cycle_id"] is None else item["cycle_id"])
            )
            for job_id, records in sorted(jobs.items())
        }

    async def status(self) -> dict[str, Any]:
        with self._lock:
            counts = self._status_counts()
            shutdown = self._shutdown
        return {
            "status": "fail" if shutdown else "ok",
            "backend": "lib",
            "issues": (["Restart Agent backend is shut down"] if shutdown else []),
            "restart_agent": {
                "config_id": self._config.config_id,
                "config_version": self._config.config_version,
                "config_fingerprint": self._config.config_fingerprint,
                "attempts": counts,
                # Which model answers is otherwise invisible from outside the
                # host: a route built from the environment is always called
                # "nvrx-default", and no message or endpoint named the model.
                "model_routes": [
                    {
                        "route_id": spec.route_id,
                        "model": spec.model,
                        "endpoint": spec.endpoint,
                    }
                    for spec in self._config.model_route_specs
                ],
            },
            # Where alerts go is set per deployment and was only ever written to
            # the startup log, so confirming a channel change meant finding that
            # log on the host. Reporting it here makes it answerable by request.
            "slack": _slack_status(self._slack_notifier),
        }

    def _register(
        self,
        normalized_path: str,
        user: str,
        job_id: str | None,
        cycle_id: int | None,
        *,
        explicit_job_id: str | None,
        explicit_cycle_id: int | None,
    ) -> _AttemptExecution | LogAnalyzerError:
        path_key = self._path_index.get(normalized_path)
        if path_key is not None:
            existing = self._entries.get(path_key)
            if existing is None:
                self._path_index.pop(normalized_path, None)
            else:
                if (explicit_job_id or "").strip() and existing.job_id != job_id:
                    return LogAnalyzerError(
                        ErrorCode.INVALID_PARAMETER,
                        "log path is already registered with different job_id",
                    )
                if explicit_cycle_id is not None and existing.cycle_id != cycle_id:
                    return LogAnalyzerError(
                        ErrorCode.INVALID_PARAMETER,
                        "log path is already registered with different cycle_id",
                    )
                if user and existing.user == "unknown":
                    existing.user = user
                return existing

        key: Hashable = (
            (job_id, cycle_id) if job_id is not None and cycle_id is not None else normalized_path
        )
        existing = self._entries.get(key)
        if existing is not None:
            if existing.log_path != normalized_path:
                return LogAnalyzerError(
                    ErrorCode.INVALID_PARAMETER,
                    "job_id and cycle_id already identify a different log path",
                )
            if user and existing.user == "unknown":
                existing.user = user
            return existing
        if not self._make_room():
            return LogAnalyzerError(
                ErrorCode.JOB_LIMIT_REACHED,
                "Restart Agent attempt registry has no evictable entry",
            )
        entry = _AttemptExecution(
            key=key,
            log_path=normalized_path,
            user=user or "unknown",
            job_id=job_id,
            cycle_id=cycle_id,
        )
        self._entries[key] = entry
        self._path_index[normalized_path] = key
        return entry

    def _start_progressive(self, entry: _AttemptExecution) -> None:
        if entry.status in {_STATUS_ANALYZING, _STATUS_COMPLETED}:
            return
        if not self._progressive.enabled:
            entry.progressive_phase = "disabled"
            self._emit_operational(
                self._operational_log.info,
                "restart_agent.progressive.registered",
                self._log_context(entry),
                status="disabled",
                pre_end_poll_seconds=self._progressive.pre_end_poll_seconds,
                active_idle_seconds=self._progressive.active_idle_seconds,
            )
            return
        self._ensure_accumulator(entry)
        if entry.accumulator is not None:
            entry.progressive_phase = "scheduled"
            entry.next_poll_at = time.monotonic()
            self._scheduler_wakeup.set()
            self._emit_operational(
                self._operational_log.info,
                "restart_agent.progressive.registered",
                self._log_context(entry),
                status="scheduled",
                pre_end_poll_seconds=self._progressive.pre_end_poll_seconds,
                active_idle_seconds=self._progressive.active_idle_seconds,
            )
        else:
            self._emit_operational(
                self._operational_log.warning,
                "restart_agent.progressive.registered",
                self._log_context(entry),
                status=entry.progressive_phase,
                pre_end_poll_seconds=self._progressive.pre_end_poll_seconds,
                active_idle_seconds=self._progressive.active_idle_seconds,
            )

    def _start_terminal(self, entry: _AttemptExecution) -> None:
        if entry.status in {_STATUS_ANALYZING, _STATUS_COMPLETED}:
            return
        # An accumulator here means the analysis is handed a finalized L0A and
        # never opens a log source, which silently discards a source factory
        # that was installed to read more than the log - the evidence written
        # beside it. Correctness of what is read outranks reusing the bytes
        # already accumulated, so the widened source wins and the pipeline
        # reads the log itself.
        if not self._reads_beyond_log:
            self._ensure_accumulator(entry, allow_eviction=False)
        entry.status = _STATUS_ANALYZING
        entry.progressive_phase = "finalizing"
        entry.terminal_at = time.monotonic()
        entry.terminal_epoch = time.time()
        entry.error = None
        entry.next_poll_at = None
        self._scheduler_wakeup.set()
        self._emit_operational(
            self._operational_log.info,
            "restart_agent.terminal.started",
            self._log_context(entry),
            progressive_phase=entry.progressive_phase,
        )
        entry.future = self._executor.submit(self._execute_terminal, entry.key)

    def _execute_terminal(self, key: Hashable) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            log_context = self._log_context(entry)
            request = RestartAgentRequest(
                log_path=entry.log_path,
                job_id=entry.job_id,
                cycle_id=entry.cycle_id,
            )
            accumulator = entry.accumulator
        try:
            drain = self._wait_for_log_convergence(request.log_path, accumulator)
            drain_fields = {
                "converged": drain.converged,
                "completion_reason": drain.completion_reason,
                "wall_clock_s": drain.wall_clock_s,
                "poll_count": drain.poll_count,
                "growth_count": drain.growth_count,
                "incomplete_tail_included": drain.include_incomplete_tail,
            }
            if drain.max_wait_expired:
                self._emit_operational(
                    self._operational_log.warning,
                    "restart_agent.terminal.drain_completed",
                    log_context,
                    **drain_fields,
                )
            else:
                self._emit_operational(
                    self._operational_log.info,
                    "restart_agent.terminal.drain_completed",
                    log_context,
                    **drain_fields,
                )

            progressive_metrics: Mapping[str, Any] = {}

            def l0_ready(artifacts: Any) -> None:
                self._emit_operational(
                    self._operational_log.l0_completed,
                    log_context,
                    artifacts,
                    progressive_metrics=progressive_metrics,
                )

            def deterministic_ready(candidate: DecisionCandidate) -> None:
                terminal_to_ready_s = None
                with self._lock:
                    current = self._entries.get(key)
                    if current is None:
                        return
                    current.best_result = candidate.result
                    current.best_source = candidate.candidate_kind
                    current.candidate_result = candidate.result
                    current.candidate_source = candidate.candidate_kind
                    current.deterministic_ready_count += 1
                    if current.terminal_at is not None:
                        terminal_to_ready_s = time.monotonic() - current.terminal_at
                        current.deterministic_ready_wall_clock_s = terminal_to_ready_s
                self._emit_operational(
                    self._operational_log.deterministic_candidate_ready,
                    log_context,
                    candidate,
                    terminal_to_ready_s=terminal_to_ready_s,
                )

            def route_complete(result: ModelAnalysisResult, trace: Mapping[str, Any]) -> None:
                terminal_to_ready_s = None
                candidate_kind = result.selected_candidate_kind
                with self._lock:
                    current = self._entries.get(key)
                    if current is None:
                        return
                    current.best_result = result.analysis_result
                    current.best_source = (
                        _enriched_source(result)
                        if candidate_kind == "l1_enriched"
                        else candidate_kind
                    )
                    current.candidate_result = result.analysis_result
                    current.candidate_source = current.best_source
                    current.route_complete_count += 1
                    model_call_s = _model_call_wall_clock_s(trace)
                    if model_call_s is not None:
                        # Sum rather than overwrite, so the figure covers every
                        # model call the verdict involved. Count the
                        # contributors too: multi_route runs routes
                        # concurrently, so with more than one the sum overlaps
                        # itself and is no longer elapsed waiting time.
                        current.l1_model_call_wall_clock_s = (
                            current.l1_model_call_wall_clock_s or 0.0
                        ) + model_call_s
                        current.l1_model_call_routes += 1
                    if (
                        current.first_route_ready_wall_clock_s is None
                        and current.terminal_at is not None
                    ):
                        terminal_to_ready_s = time.monotonic() - current.terminal_at
                        current.first_route_ready_wall_clock_s = terminal_to_ready_s
                    elif current.terminal_at is not None:
                        terminal_to_ready_s = time.monotonic() - current.terminal_at
                self._emit_operational(
                    self._operational_log.route_completed,
                    log_context,
                    result,
                    trace,
                    terminal_to_ready_s=terminal_to_ready_s,
                )

            finalized_l0a = None
            if accumulator is not None:
                try:
                    finalized_l0a = accumulator.finalize(
                        include_incomplete_tail=drain.include_incomplete_tail,
                    )
                    terminal_to_l0a_ready_s = (
                        time.monotonic() - entry.terminal_at
                        if entry.terminal_at is not None
                        else None
                    )
                    finalized_l0a = replace(
                        finalized_l0a,
                        progressive_metrics={
                            **dict(finalized_l0a.progressive_metrics),
                            "terminal_drain": drain.to_payload(),
                            "terminal_to_l0a_ready_wall_clock_s": (
                                round(terminal_to_l0a_ready_s, 6)
                                if terminal_to_l0a_ready_s is not None
                                else None
                            ),
                        },
                    )
                    progressive_metrics = dict(finalized_l0a.progressive_metrics)
                    with self._lock:
                        current = self._entries.get(key)
                        if current is not None:
                            current.terminal_drain_wall_clock_s = drain.wall_clock_s
                            current.terminal_l0a_ready_wall_clock_s = terminal_to_l0a_ready_s
                except ProgressiveSourceUnavailable:
                    finalized_l0a = None
                finally:
                    with self._lock:
                        current = self._entries.get(key)
                        if current is not None and current.accumulator is accumulator:
                            current.accumulator = None
                            current.precompute_future = None
                            current.next_poll_at = None
                    accumulator = None
            # Identity of the source as the analyzer is about to read it. The
            # stat after the run is not enough on its own: a log that grew
            # while the analysis was in flight would be recorded with its
            # later identity beside a verdict drawn from the earlier bytes.
            identity_before = self._file_identity(request.log_path)
            if finalized_l0a is not None and hasattr(self._runtime, "analyze_prepared"):
                run = self._runtime.analyze_prepared(
                    request,
                    finalized_l0a,
                    on_deterministic_ready=deterministic_ready,
                    on_route_complete=route_complete,
                    on_l0_ready=l0_ready,
                    retain_detailed_artifacts=False,
                )
            else:
                run = self._runtime.analyze(
                    request,
                    on_deterministic_ready=deterministic_ready,
                    on_route_complete=route_complete,
                    on_l0_ready=l0_ready,
                    retain_detailed_artifacts=False,
                )
            model_results = tuple(getattr(run.result, "model_results", ()))
            final = model_results[0].analysis_result if model_results else run.result
            if not isinstance(final, AnalysisResult):
                raise TypeError("Restart Agent service run did not produce AnalysisResult")
            # Cache the verdict only when the source did not move under it.
            # An empty identity keeps the entry out of the cache, so a restart
            # re-analyzes rather than serving a result for bytes that changed.
            identity_after = self._file_identity(request.log_path)
            analyzed_identity = identity_after if identity_after == identity_before else {}
            if not analyzed_identity:
                logger.debug("Not caching %s: the log changed during analysis", request.log_path)
            with self._lock:
                current = self._entries.get(key)
                if current is not None:
                    current.source_identity = analyzed_identity
                    current.final_result = final
                    current.best_result = final
                    if not current.best_source:
                        current.best_source = "deterministic"
                    current.status = _STATUS_COMPLETED
                    current.progressive_phase = "completed"
                    current.completed_at = time.monotonic()
                    if current.terminal_at is not None:
                        current.analysis_completed_wall_clock_s = (
                            current.completed_at - current.terminal_at
                        )
                    current.future = None
                    completed_source = current.best_source
                    completed_total_s = current.analysis_completed_wall_clock_s
                    completed_route_count = current.route_complete_count
                    completed_timing = _entry_timing(current)
                    self._trim_completed_results()
                else:
                    completed_source = "unknown"
                    completed_total_s = None
                    completed_route_count = 0
                    completed_timing = {}
            self._emit_operational(
                self._operational_log.info,
                "restart_agent.analysis.completed",
                log_context,
                status="completed",
                decision=final.decision,
                decision_basis=final.decision_basis,
                source=completed_source,
                terminal_total_s=completed_total_s,
                route_count=completed_route_count,
                # The same per-attempt record /stats and the Slack summary
                # read, so one definition of how long a verdict took serves
                # all three rather than each deriving its own.
                cycle_to_analysis_s=completed_timing.get("cycle_to_analysis_s"),
                storage_sync_s=completed_timing.get("drain_wall_clock_s"),
                analysis_to_l0_answer_s=completed_timing.get("analysis_to_l0_answer_s"),
                analysis_to_l4_answer_s=completed_timing.get("analysis_to_l4_answer_s"),
                llm_api_wall_clock_s=completed_timing.get("llm_api_wall_clock_s"),
            )
            # Persist before alerting: durability must not depend on whether a
            # notification could be scheduled.
            self._save_cache(self._cache_file)
            self._schedule_notification(key)
        except Exception as exc:
            with self._lock:
                self._execution_errors += 1
                current = self._entries.get(key)
                if current is not None:
                    current.error = f"{type(exc).__name__}: {exc}"
                    current.completed_at = time.monotonic()
                    current.status = (
                        _STATUS_COMPLETED if current.best_result is not None else _STATUS_FAILED
                    )
                    current.progressive_phase = current.status
                    current.accumulator = None
                    current.precompute_future = None
                    current.next_poll_at = None
                    current.future = None
                    self._trim_completed_results()
            self._emit_operational(
                self._operational_log.error,
                "restart_agent.analysis.failed",
                log_context,
                error_classification=type(exc).__name__,
            )

    def _schedule_notification(self, key: Hashable) -> None:
        """Hand a completed analysis to the notification pool.

        The entry is passed by reference rather than by key: a later completion
        can evict it from the table through ``_trim_completed_results`` while
        the alert is still queued, and a key lookup would then find nothing and
        drop the notification silently.
        """
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            return
        try:
            self._notify_executor.submit(self._notify_slack, entry)
        except RuntimeError:
            # Shutting down. The result is already persisted; the alert is
            # best effort and must not surface as an analysis failure.
            logger.debug("Slack notification not scheduled for %s: shutting down", entry.log_path)

    def _notify_slack(self, entry: "_AttemptExecution") -> None:
        """Alert on a completed terminal analysis, never failing the analysis.

        Runs off the public result so the message matches exactly what a client
        would read back from ``GET /logs``.
        """
        if entry is None or not self._slack_notifier.enabled:
            return
        with self._lock:
            job_id = entry.job_id or ""
            user = entry.user or ""
            log_path = entry.log_path
            cycle_id = entry.cycle_id
            timing = _entry_timing(entry)
        try:
            public = self._public_result(entry)
            parsed = parse_attrsvc_response(
                {
                    RESP_RESULT: public.result,
                    RESP_STATUS: public.status,
                    RESP_RECOMMENDATION: public.recommendation,
                },
                log_path=log_path,
            )
            identity = AnalysisIdentity(
                job_id=job_id,
                user=user,
                run_name=run_name_from_log_path(log_path, job_id),
                cycle_id=cycle_id,
            )
            self._slack_notifier.notify(identity, parsed, timing)
        except Exception as exc:  # alerting is best effort
            logger.warning(
                "Slack notification failed for %s: %s: %s", log_path, type(exc).__name__, exc
            )

    def _public_result(self, entry: _AttemptExecution) -> LogAnalysisCycleResult:
        with self._lock:
            result = entry.final_result or entry.best_result
            candidate_result = entry.candidate_result
            status = entry.status
            source = entry.best_source
            candidate_source = entry.candidate_source
            error = entry.error
            cycle_id = entry.cycle_id
        # Internal status on the left, public status on the right. Every value
        # is from the public vocabulary, so this reads as the translation it is
        # rather than a mix of the two.
        public_status = {
            _STATUS_REGISTERED: _PUBLIC_PENDING,
            _STATUS_ANALYZING: _PUBLIC_IN_FLIGHT,
            _STATUS_COMPLETED: _PUBLIC_COMPLETED,
            # A terminal analysis failure is a completed request; the execution
            # outcome stays "failed" in the payload, for diagnostics and metrics.
            _STATUS_FAILED: _PUBLIC_COMPLETED,
        }[status]
        if status == _STATUS_FAILED:
            payload = {"analysis_outcome": _STATUS_FAILED}
            if error:
                payload["error"] = error
            recommendation = {
                "action": RECOMMENDATION_UNKNOWN,
                "reason": "analysis_failed",
                "source": "restart_agent",
            }
        else:
            payload = (
                result.to_payload() if result is not None else ({"error": error} if error else {})
            )
            recommendation = self._recommendation(result, source)
        return LogAnalysisCycleResult(
            result=payload,
            status=public_status,
            wl_restart=cycle_id or 0,
            recommendation=recommendation,
            candidate_recommendation=self._recommendation(candidate_result, candidate_source),
        )

    @staticmethod
    def _recommendation(result: AnalysisResult | None, source: str) -> dict[str, str]:
        if result is None:
            return {"action": RECOMMENDATION_UNKNOWN, "reason": "", "source": source}
        nvrx_use = str(result.result_provenance.get("nvrx_use") or "")
        action = result.decision if nvrx_use in _ELIGIBLE_NVRX_USES else RECOMMENDATION_UNKNOWN
        if action not in {RECOMMENDATION_STOP, RECOMMENDATION_RESTART}:
            action = RECOMMENDATION_UNKNOWN
        return {
            "action": action,
            "reason": result.justification,
            "source": source or "restart_agent",
        }

    @staticmethod
    def _log_context(entry: _AttemptExecution) -> RestartAgentLogContext:
        return RestartAgentLogContext(
            job_id=entry.job_id,
            cycle_id=entry.cycle_id,
            log_path=entry.log_path,
        )

    @staticmethod
    def _emit_operational(callback: Callable[..., None], *args: Any, **kwargs: Any) -> None:
        """Keep log-handler or projection failures outside the decision path."""

        try:
            callback(*args, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive logging boundary
            try:
                logger.warning(
                    "event=restart_agent.observability.failed error_classification=%s",
                    type(exc).__name__,
                )
            except Exception:  # pragma: no cover - last-resort handler isolation
                return

    def _identity(
        self,
        path: str,
        explicit_job_id: str | None,
        explicit_cycle_id: int | None,
    ) -> tuple[str | None, int | None]:
        metadata = extract_job_metadata(path, warn_on_missing_job_id=False)
        job_id = (explicit_job_id or "").strip() or metadata.job_id or None
        if explicit_cycle_id is not None:
            cycle_id = explicit_cycle_id
        else:
            match = CYCLE_NUM_PATTERN.search(path)
            cycle_id = int(match.group(1)) if match else None
        return job_id, cycle_id

    def _validate_expected_path(self, user_path: str) -> str | LogAnalyzerError:
        if not os.path.isabs(user_path):
            return LogAnalyzerError(ErrorCode.INVALID_PATH, "path must be absolute")
        real = os.path.realpath(user_path)
        if not path_is_under_allowed_root(real, self._allowed_root):
            return LogAnalyzerError(
                ErrorCode.OUTSIDE_ROOT,
                "access outside allowed root is not permitted",
            )
        parent = os.path.dirname(real)
        try:
            parent_stat = os.stat(parent)
        except FileNotFoundError:
            return LogAnalyzerError(ErrorCode.NOT_FOUND, "path parent not found")
        except PermissionError:
            return LogAnalyzerError(ErrorCode.NOT_READABLE, "path parent is not readable")
        if not stat.S_ISDIR(parent_stat.st_mode):
            return LogAnalyzerError(ErrorCode.INVALID_PATH, "path parent is not a directory")
        if not os.access(parent, os.R_OK | os.X_OK):
            return LogAnalyzerError(ErrorCode.NOT_READABLE, "path parent is not accessible")
        return real

    def _normalize_lookup_path(self, path: str) -> str | LogAnalyzerError:
        if not os.path.isabs(path):
            return LogAnalyzerError(ErrorCode.INVALID_PATH, "path must be absolute")
        normalized = os.path.realpath(path)
        if not path_is_under_allowed_root(normalized, self._allowed_root):
            return LogAnalyzerError(
                ErrorCode.OUTSIDE_ROOT,
                "access outside allowed root is not permitted",
            )
        return normalized

    def _wait_for_log_convergence(
        self,
        path: str,
        accumulator: ProgressiveL0Accumulator | None,
    ) -> _DrainOutcome:
        policy = self._convergence
        if policy.max_wait_seconds <= 0:
            return _DrainOutcome(
                converged=True,
                max_wait_expired=False,
                completion_reason="disabled",
                minimum_wait_seconds=policy.minimum_wait_seconds,
                quiet_seconds=policy.quiet_seconds,
                max_wait_seconds=policy.max_wait_seconds,
            )
        reader_ready = Event()
        stop_observer = Event()
        notifications: SimpleQueue[str] = SimpleQueue()
        outcomes: list[_DrainOutcome] = []

        def observe() -> None:
            try:
                outcome = self._observe_log_convergence(
                    path,
                    reader_ready=reader_ready,
                    notifications=notifications,
                    stop_observer=stop_observer,
                )
                if outcome is not None:
                    outcomes.append(outcome)
            finally:
                notifications.put("done")

        observer = Thread(
            target=observe,
            name="nvrx-restart-agent-log-drain",
            daemon=True,
        )
        observer.start()
        try:
            if accumulator is not None:
                accumulator.refresh(precompute=False)
        except Exception:
            stop_observer.set()
            reader_ready.set()
            observer.join()
            raise
        reader_ready.set()
        try:
            while True:
                notification = notifications.get()
                if notification == "growth":
                    if accumulator is not None:
                        accumulator.refresh(precompute=False)
                    continue
                if notification == "quiet_candidate":
                    if accumulator is not None:
                        accumulator.refresh(precompute=True)
                    continue
                if notification == "done":
                    break
            observer.join()
            if accumulator is not None:
                accumulator.refresh(precompute=False)
        except Exception:
            stop_observer.set()
            reader_ready.set()
            observer.join()
            raise
        if not outcomes:
            raise RuntimeError("terminal log-drain observer stopped without an outcome")
        return outcomes[0]

    def _observe_log_convergence(
        self,
        path: str,
        *,
        reader_ready: Event,
        notifications: SimpleQueue[str],
        stop_observer: Event,
    ) -> _DrainOutcome | None:
        policy = self._convergence
        started = time.monotonic()
        quiet_eligible_at = started + policy.minimum_wait_seconds
        unchanged_since: float | None = None
        previous: tuple[int, int] | None = None
        precompute_notified_for: tuple[int, int] | None = None
        poll_count = 0
        growth_count = 0
        while True:
            now = time.monotonic()
            poll_count += 1
            try:
                current_stat = os.stat(path)
                current = (current_stat.st_size, current_stat.st_mtime_ns)
            except OSError:
                current = None
            if current is not None and current == previous:
                if unchanged_since is None:
                    unchanged_since = now
                if reader_ready.is_set() and precompute_notified_for != current:
                    notifications.put("quiet_candidate")
                    precompute_notified_for = current
            else:
                if previous is not None and current is not None:
                    growth_count += 1
                    notifications.put("growth")
                previous = current
                precompute_notified_for = None
                unchanged_since = now if current is not None else None
            if (
                current is not None
                and unchanged_since is not None
                and now >= quiet_eligible_at
                and now - max(unchanged_since, quiet_eligible_at) >= policy.quiet_seconds
                and reader_ready.is_set()
            ):
                return _DrainOutcome(
                    converged=True,
                    max_wait_expired=False,
                    wall_clock_s=now - started,
                    poll_count=poll_count,
                    growth_count=growth_count,
                    completion_reason="quiet_after_minimum_wait",
                    minimum_wait_seconds=policy.minimum_wait_seconds,
                    quiet_seconds=policy.quiet_seconds,
                    max_wait_seconds=policy.max_wait_seconds,
                )
            if now - started >= policy.max_wait_seconds:
                return _DrainOutcome(
                    converged=False,
                    max_wait_expired=True,
                    wall_clock_s=now - started,
                    poll_count=poll_count,
                    growth_count=growth_count,
                    completion_reason="max_wait_expired",
                    minimum_wait_seconds=policy.minimum_wait_seconds,
                    quiet_seconds=policy.quiet_seconds,
                    max_wait_seconds=policy.max_wait_seconds,
                )
            remaining = policy.max_wait_seconds - (time.monotonic() - started)
            if remaining <= 0:
                return _DrainOutcome(
                    converged=False,
                    max_wait_expired=True,
                    wall_clock_s=time.monotonic() - started,
                    poll_count=poll_count,
                    growth_count=growth_count,
                    completion_reason="max_wait_expired",
                    minimum_wait_seconds=policy.minimum_wait_seconds,
                    quiet_seconds=policy.quiet_seconds,
                    max_wait_seconds=policy.max_wait_seconds,
                )
            if stop_observer.wait(min(max(policy.poll_seconds, 0.01), remaining)):
                return None

    @classmethod
    def _latest_terminal_timing(cls, entries: tuple[_AttemptExecution, ...]) -> dict[str, Any]:
        if not entries:
            return {}
        latest = max(entries, key=lambda entry: entry.terminal_at or 0.0)
        return _entry_timing(latest)

    @classmethod
    def _terminal_timing_summary(cls, entries: tuple[_AttemptExecution, ...]) -> dict[str, Any]:
        """Distribution across retained attempts, so one outlier cannot stand in.

        Entries are evicted as the registry fills, so this describes what the
        service still holds rather than everything it has ever analyzed.
        """
        fields = (
            "analysis_to_l0_answer_s",
            "analysis_to_l4_answer_s",
            "llm_api_wall_clock_s",
            "cycle_to_analysis_s",
        )
        rows = [_entry_timing(entry) for entry in entries]
        summary: dict[str, Any] = {"sampled_attempts": len(rows)}
        for name in fields:
            values = sorted(
                value
                for value in (row.get(name) for row in rows)
                if isinstance(value, (int, float))
            )
            if not values:
                summary[name] = None
                continue
            summary[name] = {
                "count": len(values),
                "p50": round(_percentile(values, 0.50), 3),
                "p95": round(_percentile(values, 0.95), 3),
                "max": round(values[-1], 3),
            }
        return summary

    def _ensure_accumulator(
        self,
        entry: _AttemptExecution,
        *,
        allow_eviction: bool = True,
    ) -> None:
        if entry.accumulator is not None:
            return
        active = [
            candidate
            for candidate in self._entries.values()
            if candidate.accumulator is not None and candidate.status == _STATUS_REGISTERED
        ]
        if allow_eviction and len(active) >= self._progressive.max_active_states:
            evictable = [
                candidate
                for candidate in active
                if candidate.precompute_future is None or candidate.precompute_future.done()
            ]
            if not evictable:
                entry.progressive_phase = "precompute_skipped_capacity"
                entry.progressive_evicted = True
                return
            victim = min(
                evictable,
                key=lambda candidate: (
                    (
                        candidate.accumulator.state().last_growth_monotonic
                        if candidate.accumulator is not None
                        else None
                    )
                    or candidate.registered_at
                ),
            )
            victim.accumulator = None
            victim.precompute_future = None
            victim.next_poll_at = None
            victim.progressive_phase = "evicted"
            victim.progressive_evicted = True
            self._progressive_eviction_count += 1
        entry.accumulator = self._accumulator_factory(entry.log_path)
        entry.progressive_evicted = False

    def _schedule_progressive(self) -> None:
        """Schedule due pre-end reads from one service coordinator thread."""

        while True:
            self._scheduler_wakeup.clear()
            now = time.monotonic()
            next_due: float | None = None
            with self._lock:
                if self._shutdown:
                    return
                for entry in self._entries.values():
                    if (
                        entry.status != _STATUS_REGISTERED
                        or entry.accumulator is None
                        or entry.next_poll_at is None
                    ):
                        continue
                    if entry.precompute_future is not None and not entry.precompute_future.done():
                        continue
                    if entry.next_poll_at <= now:
                        entry.progressive_phase = "precomputing"
                        entry.precompute_future = self._precompute_executor.submit(
                            self._execute_precompute,
                            entry.key,
                            entry.accumulator,
                        )
                        continue
                    next_due = (
                        entry.next_poll_at
                        if next_due is None
                        else min(next_due, entry.next_poll_at)
                    )
            timeout = (
                self._progressive.pre_end_poll_seconds
                if next_due is None
                else max(0.01, next_due - time.monotonic())
            )
            self._scheduler_wakeup.wait(timeout=timeout)

    def _execute_precompute(
        self,
        key: Hashable,
        accumulator: ProgressiveL0Accumulator,
    ) -> bool:
        started = time.monotonic()
        changed = False
        error: str | None = None
        try:
            changed = accumulator.refresh()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        now = time.monotonic()
        log_context: RestartAgentLogContext | None = None
        phase = "unknown"
        state = accumulator.state()
        with self._lock:
            current = self._entries.get(key)
            if current is None or current.accumulator is not accumulator:
                return changed
            current.progressive_error = error
            if current.status != _STATUS_REGISTERED:
                return changed
            current.next_poll_at = now + self._progressive.pre_end_poll_seconds
            state = accumulator.state()
            last_activity = state.last_growth_monotonic or current.registered_at
            current.progressive_phase = (
                "idle"
                if now - last_activity >= self._progressive.active_idle_seconds
                else "scheduled"
            )
            if error is not None:
                self._progressive_precompute_errors += 1
                current.progressive_phase = "precompute_error"
            log_context = self._log_context(current)
            phase = current.progressive_phase
        if log_context is not None:
            fields = {
                "changed": changed,
                "wall_clock_s": time.monotonic() - started,
                "phase": phase,
                "bytes_ingested": state.bytes_ingested,
                "source_ingest_s": state.source_ingest_wall_clock_s,
                "l0a_reduction_s": state.l0a_reduction_wall_clock_s,
                "l0a_build_count": state.l0a_build_count,
                "poll_count": state.poll_count,
                "growth_count": state.growth_count,
            }
            if error is None:
                self._emit_operational(
                    self._operational_log.debug,
                    "restart_agent.progressive.refresh.completed",
                    log_context,
                    **fields,
                )
            else:
                self._emit_operational(
                    self._operational_log.warning,
                    "restart_agent.progressive.refresh.failed",
                    log_context,
                    **fields,
                    error_classification=error.split(":", 1)[0],
                )
        self._scheduler_wakeup.set()
        return changed

    def _make_room(self) -> bool:
        self._trim_completed_results(reserve=1)
        return True

    def _trim_completed_results(self, *, reserve: int = 0) -> None:
        limit = max(0, self._max_completed_results - reserve)
        completed = [
            entry
            for entry in self._entries.values()
            if entry.status in {_STATUS_COMPLETED, _STATUS_FAILED}
        ]
        while len(completed) > limit:
            victim = min(
                completed,
                key=lambda item: item.completed_at or item.registered_at,
            )
            completed.remove(victim)
            self._entries.pop(victim.key, None)
            self._path_index.pop(victim.log_path, None)
            self._eviction_count += 1

    def _status_counts(self) -> dict[str, int]:
        counts = {
            _STATUS_REGISTERED: 0,
            _STATUS_ANALYZING: 0,
            _STATUS_COMPLETED: 0,
            _STATUS_FAILED: 0,
        }
        for entry in self._entries.values():
            counts[entry.status] += 1
        return counts

    def _progressive_state_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self._entries.values():
            counts[entry.progressive_phase] = counts.get(entry.progressive_phase, 0) + 1
        return counts
