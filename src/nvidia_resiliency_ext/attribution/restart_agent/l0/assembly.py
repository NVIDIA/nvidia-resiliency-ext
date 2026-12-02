# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic evidence assembly for one interleaved training log."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right, insort
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence, overload

from ..identity import (
    build_affected_entity,
    canonical_observed_fingerprint,
    extract_failure_iteration,
    extract_gpu,
    extract_node,
    extract_rank,
    fingerprint_for,
    normalized_pattern,
    path_hints,
)
from ..infrastructure.log_source import (
    DecodedLine,
    IndexedFileLineStore,
    InMemoryLineStore,
    LogSnapshot,
)
from ..models import (
    AffectedEntityKind,
    ArtifactComparisonLevel,
    ArtifactObservationKind,
    AssessmentStatus,
    CandidateAnchor,
    CascadeEvidence,
    CausalRole,
    ContextWindow,
    CoverageStatus,
    DistributedFailureIncident,
    DistributedIncidentKind,
    FailureEpisode,
    FailureEvidence,
    FaultOutcome,
    JobMetadata,
    L0Bundle,
    LaterProgressAfterFaultObservation,
    LogLine,
    NormalizedOccurrenceGroup,
    OperationArtifactComparisonEvidence,
    PostFaultSummary,
    ProgressFacts,
    ProgressMarker,
    RegistryRole,
    RetryLifecycle,
    RetryLifecycleState,
    RunProgressSummary,
)
from .registry import (
    NcclRdmaPortLifecycleMatch,
    SignatureRegistryRow,
    diagnostic_context_kind,
    diagnostic_uncertainty_kind,
    match_registry,
    parse_nccl_rdma_port_lifecycle_event,
    root_fingerprint,
    signature_for,
)
from .retry_lifecycle import classify_retry_lifecycle, retry_lifecycle_blocks_primary
from .sibling_stream import SourceLine, classify_sibling_lines

_MEGATRON_ITERATION_RE = re.compile(
    r"^\s*(?:(?P<rank_prefix>\d+):\s*)?"
    r"\[(?P<timestamp>[^\]]+)\]\s+iteration\s+"
    r"(?P<iteration>\d+)\s*/\s*(?P<total_iterations>\d+)\s*\|\s*"
    r"consumed samples:\s*(?P<consumed_samples>\d+)\s*\|",
    re.I,
)
_CHECKPOINT_STEP_RE = re.compile(r"\bcheckpoint\b.*?\b(?:step|iter(?:ation)?)[=:\s#/]+(\d+)", re.I)
_CHECKPOINT_RE = re.compile(r"\bcheckpoint\b.*\b(?:saved|complete|completed|success|wrote)\b", re.I)
_CHECKPOINT_SAVED_ITERATION_RE = re.compile(
    r"\bsuccessfully saved checkpoint from iteration\s+(?P<iteration>\d+)\b"
    r"|\bsaved checkpoint from iteration\s+(?P<iteration_alt>\d+)\b",
    re.I,
)
_CHECKPOINT_SAVE_START_RE = re.compile(
    r"\bsaving checkpoint at iteration\s+(?P<iteration>\d+)\s+to\s+" r"(?P<artifact_path>\S+)",
    re.I,
)
_CHECKPOINT_LOADED_RE = re.compile(r"\bsuccessfully loaded checkpoint\b", re.I)
_CHECKPOINT_LOAD_COMPLETE_RE = re.compile(
    r"\bsuccessfully loaded checkpoint(?:\s+from\s+(?P<artifact_path>\S+))?.*?"
    r"\bat iteration\s+(?P<iteration>\d+)\b",
    re.I,
)
_CHECKPOINT_LOAD_START_RE = re.compile(
    r"\bloading\s+(?:a\s+)?(?:distributed\s+)?checkpoint\b"
    r"(?:\s+from\s+(?P<artifact_path>\S+))?.*?"
    r"\bat iteration\s+(?P<iteration>\d+)\b",
    re.I,
)
_DATALOADER_READ_EVENT_RE = re.compile(
    r"\b(?:dataloader|data loader|dataset reader)\b.*?"
    r"(?P<outcome>successfully\s+(?:read|loaded|opened)|finished\s+reading|"
    r"read\s+complete|reading|loading|opening|failed\s+(?:to\s+)?(?:read|load|open)|"
    r"error\s+(?:while\s+)?(?:reading|loading|opening))\b.*?"
    r"\b(?:file|shard|object|path)\b\s*(?:=|:|from)?\s*['\"]?"
    r"(?P<physical_unit>/[^'\"\s,\]\)]+)",
    re.I,
)
_CHECKPOINT_METADATA_LOADED_RE = re.compile(
    r"\b(?:checkpoint|sharded_state_dict)\s+metadata\s+loaded\b",
    re.I,
)
_CHECKPOINT_RESHARD_RE = re.compile(r"\bjob sharding has changed\b", re.I)
_OPTIMIZER_SETUP_RE = re.compile(r"\bsetting up optimizer\b", re.I)
_CUDA_GRAPH_BUILT_RE = re.compile(r"\bbuilt cuda graph(?:\(s\))?\b", re.I)
_RECOVERY_RE = re.compile(
    r"\b(?:retry succeeded|recovered|continuing|skipping|quarantine|resumed|successfully retried)\b",
    re.I,
)
_TERMINAL_RE = re.compile(
    r"\b(?:fatal|failed|aborted|terminated|exiting|uncaught|raise|runtimeerror|traceback)\b",
    re.I,
)
_PHASE_CHECKPOINT_RE = re.compile(r"\bcheckpoint\b", re.I)
_TRAINING_ITERATIONS_TOTAL_RE = re.compile(r"\bsetting training iterations to (?P<total>\d+)\b")
_TRAINING_START_RE = re.compile(r"\[before the start of training step\] datetime:", re.I)
_RERUN_ITERATION_RESET_RE = re.compile(
    r"\bOverwriting rerun_state_machine\.current_iteration from -?\d+ to -?\d+",
    re.I,
)
_RANK_GPU_MAPPING_WARNING_RE = re.compile(
    r"Guessing device ID based on global rank\. This can cause a hang if rank to GPU "
    r"mapping is heterogeneous",
    re.I,
)
_NCCL_VERSION_RE = re.compile(r"\bNCCL version (?P<version>\S+)")
_WORLD_SIZE_RE = re.compile(r"\bworld_size\b\s*(?:[.=:\-\s]+)\s*(?P<world_size>\d+)\b", re.I)
_HIGH_SIGNAL_RE = re.compile(
    r"\b(?:CRITICAL|FATAL|ERROR|Traceback|RuntimeError|AssertionError|AcceleratorError)\b"
    r"|(?:raising|raised)\s+.*\b(?:gpu|accelerator|device)\b.*\berror\b"
    r"|\b(?:assert(?:ion)? failed|out of bounds|bounds failure|timeout)\b",
    re.I,
)
_STRUCTURED_LOG_PREFIX_RE = re.compile(
    r"^\s*(?:\d+:\s*)?(?:\[[^\]]+\]\s*)?"
    r"(?P<severity>DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|FATAL):"
    r"(?P<logger>[A-Za-z_][A-Za-z0-9_.-]*):(?P<message>.*)$",
    re.I,
)
_FAILURE_ANNOUNCEMENT_RE = re.compile(
    r"\b(?:raising|raised|injecting|injected|simulating|simulated)\b.*"
    r"\b(?:error|failure|fault)\b",
    re.I,
)
_SPECIFIC_FAILURE_CUE_RE = re.compile(
    r"\b(?:unexpected|mismatch|permission denied|access denied|no such file|not found|"
    r"address already in use|connection reset|connection refused|unreachable|"
    r"out of bounds|out of memory|bus error|checksum|corrupt(?:ion|ed)?|"
    r"invalid|assert(?:ion)?|"
    r"failed to|failure|timed out|timeout|errno)\b",
    re.I,
)
# A traceback's last line is the exception class name, followed by ": message"
# only when the exception carries arguments. ``raise EOFError`` ends the
# traceback with a bare ``EOFError``, so a colon cannot be required or the
# summary is invisible and the episode falls back to its traceback header,
# publishing an identity that names no exception at all.
#
# ``Exception`` is spelled out as its own alternative: the qualified form needs
# at least one character before the suffix, which a bare ``raise Exception``
# does not have. Bare ``Error`` is deliberately not accepted, because plenty of
# non-Python output opens a line with "Error:".
_EXCEPTION_CLASS = r"(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)|Exception)"

# Aggregated logs prefix each line with "<rank>: " and/or "[rank<N>]: ", each
# followed by exactly one space. Consuming only that one space is what separates
# a summary from the source frame above it: a frame carries its own indentation,
# so requiring the class name immediately after the prefix accepts
# ``180: [rank180]: EOFError`` while rejecting ``180: [rank180]:     EOFError``.
#
# Padding is allowed only where the multiplexer puts it. It right-aligns the
# rank to the width of the largest one, so rank 9 of 100 arrives as "  9: ".
# That padding sits before the digits, never after the colon, which is why it
# can be accepted without also accepting the indentation of a bare-name frame.
_RANK_PREFIX = r"(?:[ ]*\d+:[ ])?(?:\[rank\d+\]:[ ])?"

# The second alternative is anchored to the start of the line and must reach end
# of line, so it accepts the summary ``9: EOFError`` while rejecting both the
# ``9:     raise EOFError`` frame above it and a bare-name frame such as the
# ``    MissingError`` that an undefined name prints before its NameError.
_EXCEPTION_SUMMARY_RE = re.compile(
    rf"(?<![A-Za-z0-9_.]){_EXCEPTION_CLASS}:" rf"|^{_RANK_PREFIX}{_EXCEPTION_CLASS}\s*$",
)
_WATCHDOG_EXCEPTION_RE = re.compile(
    r"\bwatchdog thread terminated with exception:\s*"
    r"(?P<message>.*\b(?:CUDA|NCCL|c10)\s+error:.*)$",
    re.I,
)
_CUDA_RUNTIME_STATUS_RE = re.compile(r"\bcudaError[A-Za-z0-9_]*:", re.I)
_TRACEBACK_RE = re.compile(r"\bTraceback \(most recent call last\):", re.I)
_TERMINAL_OPERATION_TIMEOUT_RE = re.compile(
    r"\b(?:watchdog\s+)?(?:caught\s+)?(?:collective\s+)?operation\s+timeout\b"
    r"|\boperation\b.*\btimed out\b",
    re.I,
)
_TIMED_OPERATION_SIGNATURE_RE = re.compile(
    r"\b(?:watchdog\s+caught\s+)?collective\s+operation\s+timeout:?\s*"
    r"(?P<operation>Work[A-Za-z0-9_]+\([^)]*\))",
    re.I,
)
_TIMED_OPERATION_FIELD_RE = re.compile(
    r"\b(?P<name>SeqNum|OpType)=(?P<value>[A-Za-z0-9_.-]+)\b",
    re.I,
)
_TIME_OF_DAY_RE = re.compile(
    r"(?<!\d)(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})" r"(?:\.(?P<fraction>\d+))?",
)
_TIMEOUT_MS_RE = re.compile(r"\bTimeout\(ms\)=(?P<milliseconds>\d+)\b", re.I)
_PROCESS_GROUP_TYPE_RE = re.compile(
    r"\bPG\s+GUID\s+\d+\((?P<group_type>[^)]+)\)",
    re.I,
)
_EXCEPTION_CHAIN_RE = re.compile(
    r"The above exception was the direct cause of the following exception"
    r"|During handling of the above exception, another exception occurred",
    re.I,
)
_TEARDOWN_RE = re.compile(
    r"\b(?:destroy_process_group|program exit|before program exit|exiting)\b",
    re.I,
)
_BARE_PROCESS_KILLED_RE = re.compile(r"^\s*(?:\d+:\s*)?Killed\s*$", re.I)
#: A collective that failed without saying why. NCCL reports the CUDA error it
#: could not handle on separate lines, so this surface names the operation and
#: not the cause - the same shape as a bare "Killed", which says a process died
#: and leaves the oom_kill record to explain it.
_UNHANDLED_CUDA_ERROR_RE = re.compile(r"\bunhandled cuda error\b|\bncclUnhandledCudaError\b", re.I)
_PROCESS_TERMINATION_RE = re.compile(
    r"\b(?:Producer process has been terminated|process has been terminated|terminated)\b"
    r"|Fatal Python error:\s*(?:Aborted|Segmentation fault)\b",
    re.I,
)
_CONCRETE_TERMINATION_RE = re.compile(
    r"\b(?:segmentation fault|segfault|illegal instruction|core dumped)\b",
    re.I,
)
_SCHEDULER_CANCEL_RE = re.compile(
    r"\b(?:CANCELLED AT|STEP\b.*\bCANCELLED|slurmstepd\b.*\bCANCELLED)\b",
    re.I,
)
_CLEANUP_FRAME_RE = re.compile(
    r"\b(?:_run_finalizers|finalizer|_cleanup|cleanup|shutdown|atexit|"
    r"destroy_process_group|sem_unlink)\b",
    re.I,
)
_IDENTITY_REASON_TERMINAL = "terminal_exception"
_IDENTITY_REASON_TIMEOUT_PRECURSOR = "observed_precursor_aligned_with_terminal_timeout"
_IDENTITY_REASON_NEARBY_PRECURSOR = "nearby_high_signal_error_precedes_failure_episode"
_IDENTITY_REASON_CAUSE_CONFIRMATION = "explicit_cause_confirmation"
_IDENTITY_REASON_RDMA_PORT_LIFECYCLE = "nccl_rdma_port_error_lifecycle"
_GENERIC_OBSERVED_REGISTRY_ID = "observed_exception"

#: Rows that name a fault the hardware itself reported. A rank cannot keep
#: talking to a GPU or a link that is gone, so the transport errors that
#: follow one of these are its wake rather than a second, separate cause.
_HARDWARE_FAULT_REGISTRY_IDS = frozenset({"gpu_hardware_fault", "peer_gpu_memory_access_failure"})

#: Deliberately narrow: a reset or broken pipe is what a dead peer looks like
#: from the other end. EOFError is left out - it is what a lost dataloader
#: worker also looks like, and demoting it would decide category 41 here
#: instead of where that question belongs.
_TRANSPORT_WAKE_EXCEPTION_RE = re.compile(
    r"\b(?:ConnectionResetError|BrokenPipeError|ConnectionAbortedError)\b", re.I
)
_PRIMARY_ELIGIBLE_OUTCOMES = frozenset({FaultOutcome.TERMINAL.value, FaultOutcome.UNRESOLVED.value})
_ITERATION_VALUE_RE = re.compile(r"\biteration\s+(?P<iteration>\d+)\b", re.I)
_CONFIG_PATH_RE = re.compile(
    r"^\s*(?:\d+:\s*)?(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s+\.{2,}\s+" r"(?P<path>/\S+)"
)
_INLINE_PATH_RE = re.compile(
    r"\b(?P<key>[A-Za-z_][A-Za-z0-9_]*)=(?P<quote>['\"]?)" r"(?P<path>/[^\s'\"(),]+)(?P=quote)"
)
_PERMISSION_DENIED_PATH_RE = re.compile(
    r"\b(?:PermissionError\b.*\bpermission denied|permission denied)\b.*?"
    r"(?P<quote>['\"])(?P<path>/[^'\"]+)(?P=quote)",
    re.I,
)
_MISSING_PATH_SIGNAL_RE = re.compile(r"\b(?:FileNotFoundError|No such file or directory)\b", re.I)
_QUOTED_ABSOLUTE_PATH_RE = re.compile(r"(?P<quote>['\"])(?P<path>/[^'\"]+)(?P=quote)")
_USER_NAMESPACE_RE = re.compile(r"/users/(?P<namespace>[^/]+)/", re.I)
_READ_PATH_KEYS = {
    "data_path",
    "load",
    "per_split_data_args_path",
    "pretrained_checkpoint",
    "tokenizer_model",
}
_WRITE_PATH_KEYS = {
    "data_cache_path",
    "log_dir",
    "output_dir",
    "save",
    "tensorboard_dir",
}
_CACHE_PATH_KEYS = {"cache_dir", "hf_home", "path_to_cache"}
CONTEXT_WINDOW_BEFORE_LINES = 40
CONTEXT_WINDOW_AFTER_LINES = 140
MAX_CONTEXT_WINDOW_SEEDS = 8
MAX_CONTEXT_HIGH_SIGNAL_SEEDS = 3
CONTEXT_WINDOW_SELECTION_RULE = "episode_cause_signal_registry"
MAX_CANDIDATE_ANCHORS = 16
MAX_HIGH_SIGNAL_ANCHORS = 8
MAX_FAILURE_EPISODES = 3
HIGH_SIGNAL_CLUSTER_GAP_LINES = 25
NEARBY_EPISODE_PRECURSOR_LINES = 8
REGISTRY_MATCH_HEAD_PER_PATTERN = 5
REGISTRY_MATCH_TAIL_PER_PATTERN = 2
DISTRIBUTED_TIMEOUT_WAVE_SECONDS = 5.0
MAX_DISTRIBUTED_TIMEOUT_WAVE_SECONDS = 60.0
MAX_DISTRIBUTED_INCIDENT_SAMPLE_LINES = 12
MAX_DISTRIBUTED_INCIDENT_RANK_SAMPLES = 16
MAX_PATH_ACCESS_FACTS = 40
MAX_RECENT_TEARDOWN_CONTEXT_LINES = 49
MAX_REDUCTION_TEXT_CACHE_LINES = 4096
UNRANKED_TRACEBACK_SCAN_LINES = 120

_TERMINAL_TRIGGER_TERMS = (
    "fatal",
    "failed",
    "aborted",
    "terminated",
    "exiting",
    "uncaught",
    "raise",
    "runtimeerror",
    "traceback",
)
_HIGH_SIGNAL_TRIGGER_TERMS = (
    "critical",
    "fatal",
    "error",
    "traceback",
    "assert",
    "out of bounds",
    "bounds failure",
    "timeout",
    "killed",
)
_DIAGNOSTIC_SEED_TRIGGER_TERMS = (
    "cuda",
    "stacktrace",
    "might",
    "may ",
    "could",
    "possible",
    "please try",
    "training iteration",
    "training step",
    "rerun_state_machine",
    "device id",
    "nccl version",
    "world_size",
)
_RECOVERY_TRIGGER_TERMS = (
    "retry",
    "recover",
    "continu",
    "skip",
    "quarantine",
    "resum",
)
_FAILURE_ITERATION_TRIGGER_TERMS = ("error", "exception", "timeout")
_CLEANUP_FRAME_TRIGGER_TERMS = (
    "_run_finalizers",
    "finalizer",
    "_cleanup",
    "cleanup",
    "shutdown",
    "atexit",
    "destroy_process_group",
    "sem_unlink",
)


@dataclass(frozen=True)
class _OccurrenceSeed:
    detector_id: str
    normalized_shape: str
    line: int
    classification: str
    registry_id: str | None = None
    rank: str | None = None
    node: str | None = None
    gpu: str | None = None


@dataclass(frozen=True)
class _RdmaPortLifecycleEvent:
    line: int
    quote: str
    event_type: str
    device: str
    port: str
    event_code: int
    source_dialect: str
    rank: str | None
    node: str | None

    @property
    def entity_key(self) -> tuple[str | None, str, str]:
        return (self.node, self.device, self.port)

    @property
    def entity_label(self) -> str:
        port = f"{self.device}:{self.port}"
        return f"{self.node}/{port}" if self.node else port


@dataclass
class _RdmaPortLifecycle:
    fault_events: list[_RdmaPortLifecycleEvent]
    recovery_attempt_events: list[_RdmaPortLifecycleEvent]
    recovery_confirmation_events: list[_RdmaPortLifecycleEvent]

    @classmethod
    def start(cls, event: _RdmaPortLifecycleEvent) -> _RdmaPortLifecycle:
        return cls(
            fault_events=[event],
            recovery_attempt_events=[],
            recovery_confirmation_events=[],
        )

    @property
    def entity_key(self) -> tuple[str | None, str, str]:
        return self.fault_events[0].entity_key


@dataclass(frozen=True)
class _TimedOperationEvent:
    line: int
    text: str
    timestamp_seconds: float | None
    timestamp_text: str | None
    configured_timeout_seconds: float | None
    sequence_number: str
    operation_type: str
    rank: str | None


@dataclass
class _DistributedTimeoutWave:
    events: list[_TimedOperationEvent]
    timestamp_seconds: list[float]
    first_configured_timeout_seconds: float | None
    minimum_configured_timeout_seconds: float | None

    @classmethod
    def start(cls, event: _TimedOperationEvent) -> _DistributedTimeoutWave:
        timestamps = [event.timestamp_seconds] if event.timestamp_seconds is not None else []
        return cls(
            events=[event],
            timestamp_seconds=timestamps,
            first_configured_timeout_seconds=event.configured_timeout_seconds,
            minimum_configured_timeout_seconds=event.configured_timeout_seconds,
        )

    @property
    def previous_line(self) -> int:
        return self.events[-1].line

    def append(self, event: _TimedOperationEvent) -> None:
        self.events.append(event)
        if event.timestamp_seconds is not None:
            insort(self.timestamp_seconds, event.timestamp_seconds)
        if event.configured_timeout_seconds is not None:
            current_minimum = self.minimum_configured_timeout_seconds
            self.minimum_configured_timeout_seconds = (
                event.configured_timeout_seconds
                if current_minimum is None
                else min(current_minimum, event.configured_timeout_seconds)
            )


@dataclass(frozen=True)
class _RegistryObservation:
    """Cheap registry match retained before full evidence enrichment."""

    row: SignatureRegistryRow
    line: int
    quote: str
    signature: str
    normalized_shape: str
    fault_outcome: str
    causal_role: str
    rank: str | None
    phase: str | None
    node: str | None
    gpu: str | None
    teardown_exception: bool
    downstream_of_hardware_fault: bool
    retry_lifecycle: RetryLifecycle | None

    @property
    def registry_id(self) -> str:
        return self.row.registry_id

    @property
    def role(self) -> str:
        if self.teardown_exception or self.downstream_of_hardware_fault:
            return RegistryRole.CASCADE_CANDIDATE.value
        return self.row.role

    @property
    def failure_class(self) -> str:
        return self.row.registry_id


@dataclass(frozen=True)
class _RecentTraceContext:
    rank: str | None
    cleanup_frame: bool
    traceback_start: bool


@dataclass
class _ReductionTextView:
    """Temporary source text shared by one L0 reduction."""

    source_text_by_line: dict[int, str]


@dataclass(frozen=True)
class _DetectedEvidence:
    path_access_facts: tuple[Mapping[str, object], ...]
    path_namespace_summary: Mapping[str, object]
    progress: ProgressFacts
    registry_observations: tuple[_RegistryObservation, ...]
    cause_confirmation_count: int
    cause_confirmations: tuple[FailureEvidence, ...]
    high_signal_lines: tuple[int, ...]
    occurrence_groups: tuple[NormalizedOccurrenceGroup, ...]
    distributed_failure_incidents: tuple[DistributedFailureIncident, ...]
    registry_matches: tuple[FailureEvidence, ...]
    dropped_registry_matches: int
    primary: FailureEvidence | None
    preliminary_failure_episodes: tuple[FailureEpisode, ...]
    prompt_high_signal_lines: tuple[int, ...]


@dataclass(frozen=True)
class _ContextualEvidence:
    primary: FailureEvidence | None
    selected_observed_failure: FailureEvidence | None
    context_windows: tuple[ContextWindow, ...]
    context_window_selection: Mapping[str, object]
    failure_episodes: tuple[FailureEpisode, ...]
    cascades: tuple[CascadeEvidence, ...]
    post_fault_summaries: tuple[PostFaultSummary, ...]
    candidate_anchors: tuple[CandidateAnchor, ...]
    later_progress_after_fault_observations: tuple[LaterProgressAfterFaultObservation, ...]
    job_metadata: JobMetadata
    run_progress_summary: RunProgressSummary
    operation_artifact_comparisons: tuple[OperationArtifactComparisonEvidence, ...]


@dataclass(frozen=True)
class _ContextWindowSelection:
    windows: tuple[ContextWindow, ...]
    eligible_seed_count: int
    selected_seed_count: int
    omitted_seed_count: int
    limit: int
    rule: str = CONTEXT_WINDOW_SELECTION_RULE

    @property
    def cap_hit(self) -> bool:
        return self.omitted_seed_count > 0

    def to_payload(self) -> dict[str, int | bool]:
        return {
            "rule": self.rule,
            "eligible_seed_count": self.eligible_seed_count,
            "selected_seed_count": self.selected_seed_count,
            "omitted_seed_count": self.omitted_seed_count,
            "limit": self.limit,
            "cap_hit": self.cap_hit,
        }


class L0ObservationAccumulator(Sequence[LogLine]):
    """Append-only log observations reused by progressive L0A reductions."""

    def __init__(
        self,
        *,
        line_store: InMemoryLineStore | IndexedFileLineStore | LogSnapshot | None = None,
    ) -> None:
        self._line_store = line_store or InMemoryLineStore()
        self._observed_count = 0
        self.path_candidate_lines: list[LogLine] = []
        self.progress_candidate_lines: list[LogLine] = []
        self.rdma_port_lifecycle_events: list[_RdmaPortLifecycleEvent] = []
        self.terminal_lines: list[int] = []
        self.registry_rows_by_line: dict[int, tuple[SignatureRegistryRow, ...]] = {}
        self.teardown_exception_lines: set[int] = set()
        self.hardware_fault_lines: set[int] = set()
        self.diagnostic_occurrence_seeds: list[_OccurrenceSeed] = []
        self.high_signal_lines: list[int] = []
        self.episode_event_lines: dict[str, list[int]] = {
            "teardown": [],
            "process_termination": [],
            "scheduler_cancel": [],
        }
        self.timed_operation_events: list[_TimedOperationEvent] = []
        self.traceback_start_lines: list[LogLine] = []
        self.exception_summary_lines: list[LogLine] = []
        self.checkpoint_save_lines: list[LogLine] = []
        self.checkpoint_load_lines: list[LogLine] = []
        self.dataloader_lines: list[LogLine] = []
        self.explicit_world_size: int | None = None
        self.explicit_world_size_line: int | None = None
        self.observed_ranks: set[int] = set()
        self.observed_nodes: set[str] = set()
        self._recent_trace_context: deque[_RecentTraceContext] = deque(
            maxlen=MAX_RECENT_TEARDOWN_CONTEXT_LINES
        )
        self._reduction_text_cache: OrderedDict[int, str] = OrderedDict()
        self._reduction_text_view: _ReductionTextView | None = None

    def __len__(self) -> int:
        return self._line_store.line_count

    @overload
    def __getitem__(self, index: int) -> LogLine: ...

    @overload
    def __getitem__(self, index: slice) -> list[LogLine]: ...

    def __getitem__(self, index: int | slice) -> LogLine | list[LogLine]:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return [self[item] for item in range(start, stop, step)]
        normalized = index + len(self) if index < 0 else index
        if normalized < 0 or normalized >= len(self):
            raise IndexError("L0 observation index out of range")
        text = self._line_store.line(normalized + 1)
        if text is None:
            raise IndexError("L0 observation index is not available")
        return LogLine(line=normalized + 1, text=text)

    def __iter__(self) -> Iterator[LogLine]:
        return self._line_store.log_lines()

    def append_text(self, text: str) -> LogLine:
        if not isinstance(self._line_store, InMemoryLineStore):
            raise TypeError("append_text requires an in-memory observation store")
        item = LogLine(line=self._observed_count + 1, text=text)
        self._line_store.append(text)
        self._observe(item)
        self._observed_count += 1
        return item

    def append(self, item: LogLine) -> None:
        if not isinstance(self._line_store, InMemoryLineStore):
            raise TypeError("append requires an in-memory observation store")
        expected_line = self._observed_count + 1
        if item.line != expected_line:
            raise ValueError(f"L0 observation line must be {expected_line}, got {item.line}")
        self._line_store.append(item.text)
        self._observe(item)
        self._observed_count += 1

    def append_record(self, record: DecodedLine) -> LogLine:
        if not isinstance(self._line_store, IndexedFileLineStore):
            raise TypeError("append_record requires an indexed-file observation store")
        item = LogLine(line=self._observed_count + 1, text=record.text)
        self._line_store.append_record(record)
        self._observe(item)
        self._observed_count += 1
        return item

    def observe_existing(self, item: LogLine) -> None:
        """Classify a line already owned by an immutable source snapshot."""

        expected_line = self._observed_count + 1
        if item.line != expected_line:
            raise ValueError(f"L0 observation line must be {expected_line}, got {item.line}")
        self._observe(item)
        self._observed_count += 1

    def snapshot_lines(self) -> tuple[str, ...]:
        return tuple(item.text for item in self)

    def text_map(self, line_numbers: Iterable[int]) -> dict[int, str]:
        """Read selected source text through one reduction-scoped source view."""

        requested = tuple(
            line_no for line_no in dict.fromkeys(line_numbers) if 1 <= line_no <= len(self)
        )
        result: dict[int, str] = {}
        missing: list[int] = []
        for line_no in requested:
            if line_no in self._reduction_text_cache:
                self._reduction_text_cache.move_to_end(line_no)
                result[line_no] = self._reduction_text_cache[line_no]
            else:
                missing.append(line_no)

        source_view = self._reduction_text_view
        for line_no in missing:
            text = source_view.source_text_by_line.get(line_no) if source_view else None
            if text is None:
                text = self._line_store.line(line_no)
            if text is not None:
                if source_view is not None:
                    source_view.source_text_by_line[line_no] = text
                self._reduction_text_cache[line_no] = text
                self._reduction_text_cache.move_to_end(line_no)
                while len(self._reduction_text_cache) > MAX_REDUCTION_TEXT_CACHE_LINES:
                    self._reduction_text_cache.popitem(last=False)
                result[line_no] = text

        return {line_no: result[line_no] for line_no in requested if line_no in result}

    def _begin_reduction(self) -> None:
        if self._reduction_text_view is not None:
            raise RuntimeError("L0 reduction text view is already active")
        self._reduction_text_cache.clear()
        self._reduction_text_view = _ReductionTextView(source_text_by_line={})

    def _end_reduction(self) -> None:
        self._reduction_text_cache.clear()
        self._reduction_text_view = None

    def _observe(self, item: LogLine) -> None:
        text = item.text
        lowered = text.lower()
        signal_text = _structured_log_signal_text(text)
        signal_lowered = lowered if signal_text is text else signal_text.lower()
        rank = _fast_numeric_rank(text, lowered)
        rank_text = str(rank) if rank is not None else None
        if "/" in text and (
            _PERMISSION_DENIED_PATH_RE.search(text)
            or (_MISSING_PATH_SIGNAL_RE.search(text) and _QUOTED_ABSOLUTE_PATH_RE.search(text))
            or _CONFIG_PATH_RE.search(text)
            or _INLINE_PATH_RE.search(text)
        ):
            self.path_candidate_lines.append(item)

        if _line_may_change_progress(text, lowered=signal_lowered):
            self.progress_candidate_lines.append(item)

        rdma_port_event = _rdma_port_lifecycle_event(item)
        if rdma_port_event is not None:
            self.rdma_port_lifecycle_events.append(rdma_port_event)

        if _contains_any(lowered, _TERMINAL_TRIGGER_TERMS) and _TERMINAL_RE.search(text):
            retry_lifecycle = classify_retry_lifecycle(text)
            if not retry_lifecycle_blocks_primary(retry_lifecycle):
                self.terminal_lines.append(item.line)

        diagnostic_kind = (
            diagnostic_context_kind(text) if "cuda" in lowered or "stacktrace" in lowered else None
        )
        if diagnostic_kind is None:
            rows = tuple(
                match_registry(
                    text,
                    diagnostic_checked=True,
                    lowered=signal_lowered,
                )
            )
            if rows:
                self.registry_rows_by_line[item.line] = rows
                if any(row.registry_id in _HARDWARE_FAULT_REGISTRY_IDS for row in rows):
                    self.hardware_fault_lines.add(item.line)
            if _contains_any(signal_lowered, _HIGH_SIGNAL_TRIGGER_TERMS) and (
                _HIGH_SIGNAL_RE.search(signal_text) or _BARE_PROCESS_KILLED_RE.search(text)
            ):
                self.high_signal_lines.append(item.line)

        if _line_may_have_diagnostic_seed(lowered):
            self.diagnostic_occurrence_seeds.extend(
                _diagnostic_seeds_for_line(
                    item,
                    diagnostic_kind=diagnostic_kind,
                )
            )

        if (
            "destroy_process_group" in lowered or "program exit" in lowered or "exiting" in lowered
        ) and _TEARDOWN_RE.search(text):
            self.episode_event_lines["teardown"].append(item.line)
        if ("terminated" in lowered or "fatal python error" in lowered or "killed" in lowered) and (
            _PROCESS_TERMINATION_RE.search(text) or _BARE_PROCESS_KILLED_RE.search(text)
        ):
            self.episode_event_lines["process_termination"].append(item.line)
        if ("cancelled" in lowered or "slurmstepd" in lowered) and _SCHEDULER_CANCEL_RE.search(
            text
        ):
            self.episode_event_lines["scheduler_cancel"].append(item.line)

        if "timeout" in lowered or "timed out" in lowered:
            timed_operation = _timed_operation_event(item)
            if timed_operation is not None:
                self.timed_operation_events.append(timed_operation)
        exception_summary = bool(
            (
                "error" in signal_lowered
                or "exception" in signal_lowered
                or "assertion" in signal_lowered
            )
            and _EXCEPTION_SUMMARY_RE.search(text)
        )
        if "traceback" in lowered and _TRACEBACK_RE.search(text):
            self.traceback_start_lines.append(item)
        if exception_summary:
            self.exception_summary_lines.append(item)
            if _preclassified_exception_context_is_teardown(
                rank_text,
                reversed(self._recent_trace_context),
            ):
                self.teardown_exception_lines.add(item.line)
        if (
            "checkpoint" in lowered
            and "saving" in lowered
            and _CHECKPOINT_SAVE_START_RE.search(text)
        ):
            self.checkpoint_save_lines.append(item)
        if "checkpoint" in lowered and (
            _CHECKPOINT_LOAD_START_RE.search(text) or _CHECKPOINT_LOAD_COMPLETE_RE.search(text)
        ):
            self.checkpoint_load_lines.append(item)
        if (
            "dataloader" in lowered or "data loader" in lowered or "dataset reader" in lowered
        ) and _DATALOADER_READ_EVENT_RE.search(text):
            self.dataloader_lines.append(item)

        if self.explicit_world_size is None and "world_size" in lowered:
            world_size_match = _WORLD_SIZE_RE.search(text)
            if world_size_match:
                self.explicit_world_size = int(world_size_match.group("world_size"))
                self.explicit_world_size_line = item.line
        if rank is not None:
            self.observed_ranks.add(rank)
        node = extract_node(text) if "node" in lowered else None
        if node:
            self.observed_nodes.add(node)
        self._recent_trace_context.append(
            _RecentTraceContext(
                rank=rank_text,
                cleanup_frame=(
                    _contains_any(lowered, _CLEANUP_FRAME_TRIGGER_TERMS)
                    and bool(_CLEANUP_FRAME_RE.search(text))
                ),
                traceback_start=("traceback" in lowered and bool(_TRACEBACK_RE.search(text))),
            )
        )


def _fast_numeric_rank(text: str, lowered: str) -> int | None:
    stripped = text.lstrip()
    prefix, separator, remainder = stripped.partition(":")
    if separator and prefix.isdigit() and remainder.startswith((" ", "\t")):
        return int(prefix)
    if "rank" not in lowered:
        return None
    return _numeric_field(extract_rank(text))


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    for term in terms:
        if term in text:
            return True
    return False


def build_l0_bundle(
    log_path: str | Path,
    *,
    source_log: LogSnapshot | None = None,
) -> L0Bundle:
    """Build current-log evidence without job history or policy context."""

    log_path = str(log_path)
    path = Path(log_path)
    if source_log is not None and source_log.path != log_path:
        raise ValueError("source log snapshot path does not match log_path")
    snapshot = source_log or LogSnapshot.read(path)
    observations = L0ObservationAccumulator(line_store=snapshot)
    for item in snapshot.log_lines():
        observations.observe_existing(item)
    return build_l0_bundle_from_observations(
        log_path,
        byte_size=snapshot.byte_size,
        observations=observations,
        sibling_lines=getattr(snapshot, "sibling_lines", ()),
    )


def build_l0_bundle_from_observations(
    log_path: str | Path,
    *,
    byte_size: int,
    observations: L0ObservationAccumulator,
    sibling_lines: tuple[SourceLine, ...] = (),
) -> L0Bundle:
    """Reduce append-only observations without rescanning the raw log."""

    observations._begin_reduction()
    try:
        sibling_evidence = classify_sibling_lines(sibling_lines)
        detected = _detect_evidence(observations, sibling_evidence)
        contextual = _contextualize_evidence(observations, detected)
        bundle = _assemble_bundle(
            str(log_path),
            byte_size,
            observations,
            detected,
            contextual,
        )
        return _with_sibling_evidence(bundle, sibling_lines)
    finally:
        observations._end_reduction()


def _with_sibling_evidence(bundle: L0Bundle, sibling_lines: tuple[SourceLine, ...]) -> L0Bundle:
    """Record what was read beside the log, for the model and for a replay.

    The evidence itself joined the collections during detection, where it
    could still compete. This only writes down what each line was and where it
    really came from.
    """

    return replace(bundle, sibling_evidence=_sibling_evidence(sibling_lines))


def _sibling_evidence(
    sibling_lines: tuple[SourceLine, ...],
) -> tuple[Mapping[str, Any], ...]:
    """What a probe read beside the log, and what the registry made of it.

    Each row keeps the file and the line number it really has, so a citation
    can be looked up. The classification is the registry's, exactly as it is
    for the log's own lines; a probe decides what to read, never what it
    means.
    """

    if not sibling_lines:
        return ()
    classified = {
        (evidence.source, evidence.source_line): evidence
        for evidence in classify_sibling_lines(sibling_lines)
    }
    rows: list[Mapping[str, Any]] = []
    for line in sibling_lines:
        evidence = classified.get((line.source, line.source_line))
        row: dict[str, Any] = {
            "source": line.source,
            "source_line": line.source_line,
            "text": line.text,
        }
        if evidence is not None:
            row["registry_id"] = evidence.registry_id
            row["role"] = evidence.role
        rows.append(row)
    return tuple(rows)


def _detect_evidence(
    lines: Sequence[LogLine],
    sibling_evidence: tuple[FailureEvidence, ...] = (),
) -> _DetectedEvidence:
    path_access_facts, path_namespace_summary = _collect_path_access_facts(lines)
    progress, deterministic_occurrence_seeds = _collect_progress(lines)
    terminal_lines = (
        tuple(lines.terminal_lines)
        if isinstance(lines, L0ObservationAccumulator)
        else tuple(
            item.line
            for item in lines
            if _TERMINAL_RE.search(item.text)
            and not retry_lifecycle_blocks_primary(classify_retry_lifecycle(item.text))
        )
    )
    episode_event_lines = _episode_event_lines(lines)
    registry_observations = tuple(_collect_registry_observations(lines, progress, terminal_lines))
    retained_observations, dropped_registry_matches = _compact_registry_observations(
        registry_observations
    )
    registry_matches = tuple(
        _enrich_registry_observation(lines, observation) for observation in retained_observations
    )
    cause_confirmation_observations = tuple(
        observation
        for observation in registry_observations
        if observation.role == RegistryRole.CAUSE_CONFIRMATION.value
    )
    cause_confirmations = tuple(
        _enrich_registry_observation(lines, observation)
        for observation in _sample_registry_observations(cause_confirmation_observations)
    )
    # Where the two streams meet, and it has to be here rather than on the
    # finished bundle: everything below selects from these, and evidence
    # merged afterwards is evidence that never competed. A scheduler's record
    # of the kill joins the log's own matches, and a confirmation is filed as
    # a match as well, exactly as one read from the log would be.
    if sibling_evidence:
        registry_matches = (*registry_matches, *sibling_evidence)
        cause_confirmations = (
            *cause_confirmations,
            *(
                item
                for item in sibling_evidence
                if item.role == RegistryRole.CAUSE_CONFIRMATION.value
            ),
        )
    diagnostic_occurrence_seeds = _collect_diagnostic_occurrence_seeds(lines)
    rdma_port_lifecycle_events = _collect_rdma_port_lifecycle_events(lines)
    rdma_port_lifecycle_seeds = _rdma_port_lifecycle_occurrence_seeds(rdma_port_lifecycle_events)
    high_signal_lines = _collect_high_signal_lines(lines)
    # Review on #549: decided once, above everything that reads either view.
    # The demotion is undone in the matches, the occurrence groups and the
    # episode hint together, so none of them describes the reset differently
    # from the others.
    hardware_fault_can_be_primary = _hardware_fault_can_be_primary(registry_matches)
    registry_observations = _restore_wake_observations(
        registry_observations, hardware_fault_can_be_primary=hardware_fault_can_be_primary
    )
    occurrence_groups = tuple(
        _build_occurrence_groups(
            registry_observations,
            (
                *deterministic_occurrence_seeds,
                *diagnostic_occurrence_seeds,
                *rdma_port_lifecycle_seeds,
            ),
        )
    )
    distributed_failure_incidents = tuple(
        _build_distributed_failure_incidents(lines, progress, registry_observations)
    )
    registry_matches = list(_restore_wake_without_a_fault_to_blame(registry_matches))
    primary = _select_primary_candidate(registry_matches)
    preliminary_failure_episodes = tuple(
        _build_failure_episodes(
            lines,
            high_signal_lines,
            registry_matches,
            progress,
            context_windows=(),
            event_lines=episode_event_lines,
            cause_confirmations=cause_confirmations,
            distributed_failure_incidents=distributed_failure_incidents,
        )
    )
    secondary_episode_lines = _secondary_episode_high_signal_lines(
        lines,
        preliminary_failure_episodes,
    )
    prompt_high_signal_lines = tuple(
        line_no for line_no in high_signal_lines if line_no not in secondary_episode_lines
    )
    return _DetectedEvidence(
        path_access_facts=path_access_facts,
        path_namespace_summary=path_namespace_summary,
        progress=progress,
        registry_observations=registry_observations,
        cause_confirmation_count=len(cause_confirmation_observations),
        cause_confirmations=cause_confirmations,
        high_signal_lines=high_signal_lines,
        occurrence_groups=occurrence_groups,
        distributed_failure_incidents=distributed_failure_incidents,
        registry_matches=tuple(registry_matches),
        dropped_registry_matches=dropped_registry_matches,
        primary=primary,
        preliminary_failure_episodes=preliminary_failure_episodes,
        prompt_high_signal_lines=prompt_high_signal_lines,
    )


def _contextualize_evidence(
    lines: Sequence[LogLine],
    detected: _DetectedEvidence,
) -> _ContextualEvidence:
    episode_event_lines = _episode_event_lines(lines)
    context_window_selection = _build_context_windows(
        lines,
        detected.occurrence_groups,
        detected.registry_matches,
        detected.prompt_high_signal_lines,
        failure_episode_lines=_failure_episode_seed_lines(detected.preliminary_failure_episodes),
        cause_confirmation_lines=tuple(
            match.line for match in detected.cause_confirmations if match.line is not None
        ),
    )
    context_windows = context_window_selection.windows
    failure_episodes = tuple(
        _build_failure_episodes(
            lines,
            detected.high_signal_lines,
            detected.registry_matches,
            detected.progress,
            context_windows=context_windows,
            event_lines=episode_event_lines,
            cause_confirmations=detected.cause_confirmations,
            distributed_failure_incidents=detected.distributed_failure_incidents,
        )
    )
    primary = _canonicalize_episode_primary(
        detected.primary,
        (*detected.registry_matches, *detected.cause_confirmations),
        failure_episodes,
        lines,
        detected.progress,
    )
    primary = _apply_distributed_incident_identity(
        primary,
        detected.distributed_failure_incidents,
    )
    cascades = tuple(
        build_cascades_for_primary(
            _materialize_cascade_matches(
                lines,
                detected.registry_observations,
                primary,
                detected.distributed_failure_incidents,
            ),
            primary,
            detected.distributed_failure_incidents,
        )
    )
    post_fault_summaries = tuple(
        _build_post_fault_summaries(
            lines,
            detected.prompt_high_signal_lines,
            failure_episodes,
        )
    )
    candidate_anchors = tuple(
        _build_candidate_anchors(
            lines,
            detected.prompt_high_signal_lines,
            detected.registry_matches,
            primary,
            detected.progress,
            context_windows,
            failure_episodes,
            detected.cause_confirmations,
        )
    )
    later_progress = tuple(
        _build_later_progress_after_fault_observations(
            lines,
            detected.registry_observations,
            detected.progress,
            failure_episodes,
        )
    )
    job_metadata = _collect_job_metadata(lines)
    run_progress_summary = _build_run_progress_summary(
        detected.progress,
        failure_episodes,
        detected.distributed_failure_incidents,
        primary,
    )
    operation_artifact_comparisons = tuple(
        _build_operation_artifact_comparisons(
            lines,
            detected.progress,
            primary,
            detected.distributed_failure_incidents,
        )
    )
    primary = _attach_operation_artifact_entity(primary, operation_artifact_comparisons)
    primary = _attach_failed_path_entity(primary, detected.path_access_facts)
    selected_observed_failure = _select_observed_failure(
        detected.registry_matches,
        primary=primary,
        last_progress_line=detected.progress.last_progress_line,
    )
    return _ContextualEvidence(
        primary=primary,
        selected_observed_failure=selected_observed_failure,
        context_windows=context_windows,
        context_window_selection=context_window_selection.to_payload(),
        failure_episodes=failure_episodes,
        cascades=cascades,
        post_fault_summaries=post_fault_summaries,
        candidate_anchors=candidate_anchors,
        later_progress_after_fault_observations=later_progress,
        job_metadata=job_metadata,
        run_progress_summary=run_progress_summary,
        operation_artifact_comparisons=operation_artifact_comparisons,
    )


def _attach_operation_artifact_entity(
    primary: FailureEvidence | None,
    comparisons: Sequence[OperationArtifactComparisonEvidence],
) -> FailureEvidence | None:
    """Attach one unambiguous failing operation artifact to the L0 primary."""

    if primary is None or primary.affected_entity is not None or primary.line is None:
        return primary
    matching = [
        item
        for item in comparisons
        if item.failure_line == primary.line
        and (item.physical_unit_id is not None or item.logical_artifact_id is not None)
    ]
    identities = {
        identity
        for item in matching
        if (identity := _operation_artifact_identity(item)) is not None
    }
    if len(identities) != 1:
        return primary
    identity = identities.pop()
    evidence_lines = [
        line
        for item in matching
        for line in (item.failure_line, item.current_start_line)
        if line is not None
    ]
    return replace(
        primary,
        affected_entity=build_affected_entity(
            AffectedEntityKind.ARTIFACT,
            identity,
            evidence_line=min(evidence_lines) if evidence_lines else primary.line,
        ),
    )


def _operation_artifact_identity(
    comparison: OperationArtifactComparisonEvidence,
) -> str | None:
    logical = comparison.logical_artifact_id
    physical = comparison.physical_unit_id
    identity = logical or physical
    if identity is None:
        return None
    if logical is not None and physical is not None:
        identity = f"{identity}#physical_unit={physical}"
    if comparison.data_region is not None:
        identity = f"{identity}#data_region={comparison.data_region}"
    return identity


def _attach_failed_path_entity(
    primary: FailureEvidence | None,
    path_access_facts: Sequence[Mapping[str, object]],
) -> FailureEvidence | None:
    """Attach one explicit path failed by the already-selected primary."""

    if primary is None or primary.affected_entity is not None or primary.line is None:
        return primary
    identities = set(_explicit_failed_paths(primary.quote or primary.signature))
    identities.update(
        {
            str(item["path"])
            for item in path_access_facts
            if item.get("line") == primary.line
            and item.get("role") == "failed_access"
            and item.get("path")
        }
    )
    if len(identities) != 1:
        return primary
    return replace(
        primary,
        affected_entity=build_affected_entity(
            AffectedEntityKind.ARTIFACT,
            identities.pop(),
            evidence_line=primary.line,
        ),
    )


def _explicit_failed_paths(text: str) -> tuple[str, ...]:
    if not (_MISSING_PATH_SIGNAL_RE.search(text) or _PERMISSION_DENIED_PATH_RE.search(text)):
        return ()
    return tuple(match.group("path") for match in _QUOTED_ABSOLUTE_PATH_RE.finditer(text))


def _assemble_bundle(
    log_path: str,
    byte_size: int,
    lines: Sequence[LogLine],
    detected: _DetectedEvidence,
    contextual: _ContextualEvidence,
) -> L0Bundle:
    _validate_l0a_selection_accounting(contextual)
    coverage = dict(
        _coverage(
            path_hint_count=len(path_hints(log_path)),
            path_access_fact_count=len(detected.path_access_facts),
            occurrence_group_count=len(detected.occurrence_groups),
            context_count=len(contextual.context_windows),
            candidate_anchor_count=len(contextual.candidate_anchors),
            failure_episode_count=len(contextual.failure_episodes),
            distributed_incident_count=len(detected.distributed_failure_incidents),
            progress=detected.progress,
            job_metadata=contextual.job_metadata,
            primary=contextual.primary,
            cascade_count=len(contextual.cascades),
        )
    )
    coverage["operation_artifact_comparisons"] = (
        "found" if contextual.operation_artifact_comparisons else "not_found"
    )
    return L0Bundle(
        log_path=log_path,
        byte_size=byte_size,
        line_count=len(lines),
        path_hints=tuple(path_hints(log_path)),
        path_access_facts=detected.path_access_facts,
        path_namespace_summary=detected.path_namespace_summary,
        occurrence_groups=detected.occurrence_groups,
        context_windows=contextual.context_windows,
        candidate_anchors=contextual.candidate_anchors,
        registry_matches=detected.registry_matches,
        deterministic_primary_candidate=contextual.primary,
        selected_observed_failure=contextual.selected_observed_failure,
        cascades=contextual.cascades,
        cause_confirmations=detected.cause_confirmations,
        failure_episodes=contextual.failure_episodes,
        distributed_failure_incidents=detected.distributed_failure_incidents,
        post_fault_summaries=contextual.post_fault_summaries,
        progress=detected.progress,
        run_progress_summary=contextual.run_progress_summary,
        operation_artifact_comparisons=contextual.operation_artifact_comparisons,
        later_progress_after_fault_observations=(
            contextual.later_progress_after_fault_observations
        ),
        job_metadata=contextual.job_metadata,
        evidence_coverage=coverage,
        selection_summary=_selection_summary(lines, detected, contextual),
        anomalies={"line_numbering": _line_numbering_anomaly()},
    )


def _selection_summary(
    lines: Sequence[LogLine],
    detected: _DetectedEvidence,
    contextual: _ContextualEvidence,
) -> Mapping[str, object]:
    run = contextual.run_progress_summary
    operations = contextual.operation_artifact_comparisons
    later_progress = contextual.later_progress_after_fault_observations
    caps_hit: list[str] = []
    if detected.dropped_registry_matches:
        caps_hit.append("registry_matches_per_pattern")
    if contextual.context_window_selection["cap_hit"]:
        caps_hit.append("context_window_seeds")
    return {
        "raw_lines": len(lines),
        "candidate_lines_after_filters": len(detected.registry_observations),
        "retained_registry_matches": len(detected.registry_matches),
        "dropped_duplicate_registry_matches": detected.dropped_registry_matches,
        "candidate_anchors": len(contextual.candidate_anchors),
        "failure_episodes": len(contextual.failure_episodes),
        "distributed_failure_incidents": len(detected.distributed_failure_incidents),
        "high_signal_lines": len(detected.high_signal_lines),
        "occurrence_groups": len(detected.occurrence_groups),
        "world_size_source": contextual.job_metadata.world_size_source,
        "observed_rank_count": contextual.job_metadata.observed_rank_count,
        "progress_marker_count": run.progress_marker_count,
        "checkpoint_marker_count": run.checkpoint_marker_count,
        "setup_marker_count": run.setup_marker_count,
        "latest_observed_failure_iteration": run.latest_observed_failure_iteration,
        "observed_iterations_after_checkpoint_load": run.observed_iterations_after_checkpoint_load,
        "operation_artifact_comparison_count": len(operations),
        "exact_physical_unit_comparison_count": sum(
            1
            for item in operations
            if item.comparison_level == ArtifactComparisonLevel.EXACT_PHYSICAL_UNIT.value
        ),
        "later_progress_after_fault_observation_count": len(later_progress),
        "later_progress_after_fault_event_count": sum(item.event_count for item in later_progress),
        "cause_confirmation_count": detected.cause_confirmation_count,
        "primary_episode_id": _primary_episode_id(contextual),
        "primary_episode_selection_basis": _primary_episode_selection_basis(contextual),
        "primary_selection_basis": _primary_selection_basis(detected, contextual),
        "primary_selection_line": (
            contextual.primary.line if contextual.primary is not None else None
        ),
        "selected_observation_line": (
            contextual.selected_observed_failure.line
            if contextual.selected_observed_failure is not None
            else None
        ),
        "selected_observation_basis": (
            "unique_terminal_observation_after_last_progress"
            if contextual.selected_observed_failure is not None
            else "not_available"
        ),
        "path_access_fact_count": len(detected.path_access_facts),
        "path_namespace_mismatch_observed": bool(
            detected.path_namespace_summary.get("failed_vs_configured_write_mismatch")
        ),
        "dropped_noise_lines": 0,
        "sampled_candidate_lines": sum(
            max(0, group.count - len(group.sample_lines)) for group in detected.occurrence_groups
        ),
        "context_window_selection": dict(contextual.context_window_selection),
        "caps_hit": caps_hit,
        "primary_after_context_available": _has_after_context(contextual.primary, lines),
        "cited_error_only_evidence": False,
    }


def _validate_l0a_selection_accounting(contextual: _ContextualEvidence) -> None:
    accounting = contextual.context_window_selection
    if accounting.get("rule") != CONTEXT_WINDOW_SELECTION_RULE:
        raise ValueError("L0A context-window selection rule is missing or unsupported")
    eligible = int(accounting["eligible_seed_count"])
    selected = int(accounting["selected_seed_count"])
    omitted = int(accounting["omitted_seed_count"])
    limit = int(accounting["limit"])
    if eligible != selected + omitted:
        raise ValueError("L0A context-window selection accounting does not reconcile")
    if selected != len(contextual.context_windows):
        raise ValueError("L0A context-window selected count does not match emitted windows")
    if selected > limit:
        raise ValueError("L0A context-window selection exceeds its declared limit")
    if bool(accounting["cap_hit"]) != (omitted > 0):
        raise ValueError("L0A context-window cap status does not match omitted count")


def _line_numbering_anomaly() -> Mapping[str, str]:
    return {
        "scheme": "linux_physical_lines",
        "line_field": (
            "1-based physical line split on LF; a preceding CR is removed for "
            "CRLF, while bare CR remains line content"
        ),
        "shell_tool_note": (
            "Line numbers align with Linux tools that count LF-delimited "
            "records. Rank prefixes may also look like '<rank>:'."
        ),
    }


def _primary_selection_basis(
    detected: _DetectedEvidence,
    contextual: _ContextualEvidence,
) -> str:
    primary = contextual.primary
    if primary is None:
        return "not_available"
    if any(confirmation.line == primary.line for confirmation in detected.cause_confirmations):
        return "explicit_cause_confirmation"
    if detected.primary is not None and detected.primary.line == primary.line:
        if any(
            episode.identity_anchor_line == primary.line
            or episode.terminal_exception_line == primary.line
            for episode in contextual.failure_episodes
        ):
            return "registry_root_confirmed_by_failure_episode"
        return "registry_root_candidate"
    if any(
        episode.identity_anchor_line == primary.line
        or episode.terminal_exception_line == primary.line
        for episode in contextual.failure_episodes
    ):
        return "failure_episode_identity"
    return "contextual_observed_failure"


def _primary_episode_id(contextual: _ContextualEvidence) -> str | None:
    primary = contextual.primary
    if primary is None or primary.line is None:
        return None
    for episode in _ordered_primary_episodes(contextual.failure_episodes):
        if primary.line in _episode_evidence_lines(episode):
            return episode.episode_id
    return None


def _primary_episode_selection_basis(contextual: _ContextualEvidence) -> str:
    if _primary_episode_id(contextual) is not None:
        return "earliest_eligible_initiating_episode"
    if contextual.primary is not None:
        return "eligible_registry_root_without_episode"
    return "not_available"


def _collect_path_access_facts(
    lines: Sequence[LogLine],
) -> tuple[tuple[Mapping[str, object], ...], Mapping[str, object]]:
    facts: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()

    def add_fact(
        item: LogLine,
        *,
        path: str,
        role: str,
        access_intent: str,
        source: str,
    ) -> None:
        normalized_path = path.rstrip(":;].")
        key = (role, normalized_path)
        if key in seen or len(facts) >= MAX_PATH_ACCESS_FACTS:
            return
        seen.add(key)
        namespace_match = _USER_NAMESPACE_RE.search(normalized_path)
        facts.append(
            {
                "line": item.line,
                "path": normalized_path,
                "role": role,
                "access_intent": access_intent,
                "source": source,
                "user_namespace": (namespace_match.group("namespace") if namespace_match else None),
            }
        )

    source_lines = (
        lines.path_candidate_lines if isinstance(lines, L0ObservationAccumulator) else lines
    )
    for item in source_lines:
        permission_match = _PERMISSION_DENIED_PATH_RE.search(item.text)
        if permission_match is not None:
            failed_path = permission_match.group("path")
            add_fact(
                item,
                path=failed_path,
                role="failed_access",
                access_intent=(
                    "write_or_create" if failed_path.lower().endswith(".lock") else "unknown"
                ),
                source="permission_denied_exception",
            )

        if _MISSING_PATH_SIGNAL_RE.search(item.text):
            for path_match in _QUOTED_ABSOLUTE_PATH_RE.finditer(item.text):
                add_fact(
                    item,
                    path=path_match.group("path"),
                    role="failed_access",
                    access_intent="unknown",
                    source="missing_path_exception",
                )

        config_match = _CONFIG_PATH_RE.search(item.text)
        if config_match is not None:
            role, access_intent = _configured_path_role(config_match.group("key"))
            if role is not None:
                add_fact(
                    item,
                    path=config_match.group("path"),
                    role=role,
                    access_intent=access_intent,
                    source=f"config:{config_match.group('key').lower()}",
                )

        for inline_match in _INLINE_PATH_RE.finditer(item.text):
            role, access_intent = _configured_path_role(inline_match.group("key"))
            if role is None:
                continue
            add_fact(
                item,
                path=inline_match.group("path"),
                role=role,
                access_intent=access_intent,
                source=f"inline_config:{inline_match.group('key').lower()}",
            )

    namespaces_by_role: dict[str, list[str]] = {}
    for fact in facts:
        namespace = fact.get("user_namespace")
        if not namespace:
            continue
        role = str(fact["role"])
        namespaces_by_role.setdefault(role, [])
        if namespace not in namespaces_by_role[role]:
            namespaces_by_role[role].append(str(namespace))
    for namespaces in namespaces_by_role.values():
        namespaces.sort()

    failed_namespaces = set(namespaces_by_role.get("failed_access", []))
    configured_write_namespaces = set(namespaces_by_role.get("configured_write", []))
    configured_write_namespaces.update(namespaces_by_role.get("configured_cache_write", []))
    all_namespaces = sorted(
        {namespace for namespaces in namespaces_by_role.values() for namespace in namespaces}
    )
    summary: dict[str, object] = {
        "namespaces_by_role": namespaces_by_role,
        "all_user_namespaces": all_namespaces,
        "cross_namespace_paths_observed": len(all_namespaces) > 1,
        "failed_vs_configured_write_mismatch": bool(
            failed_namespaces
            and configured_write_namespaces
            and failed_namespaces.isdisjoint(configured_write_namespaces)
        ),
        "effective_user": None,
        "ownership_verified": False,
        "interpretation": (
            "Path namespaces are deterministic string evidence only; they do not prove "
            "the effective process user, file owner, mode, or ACL."
        ),
    }
    return tuple(facts), summary


def _configured_path_role(key: str) -> tuple[str | None, str]:
    normalized = key.lower()
    if normalized in _READ_PATH_KEYS:
        return "configured_read", "read"
    if normalized in _WRITE_PATH_KEYS:
        return "configured_write", "write"
    if normalized in _CACHE_PATH_KEYS:
        return "configured_cache_write", "write_or_create"
    return None, "unknown"


def _collect_progress(
    lines: Iterable[LogLine],
) -> tuple[ProgressFacts, tuple[_OccurrenceSeed, ...]]:
    progress_lines: list[int] = []
    checkpoint_lines: list[int] = []
    setup_lines: list[int] = []
    recovery_lines: list[int] = []
    progress_markers: list[ProgressMarker] = []
    checkpoint_markers: list[ProgressMarker] = []
    setup_markers: list[ProgressMarker] = []
    occurrence_seeds: list[_OccurrenceSeed] = []
    seen_setup_markers: set[tuple[str, int | str | None]] = set()
    highest_completed_step: int | None = None
    last_progress_line: int | None = None
    last_checkpoint_step: int | None = None
    last_checkpoint_line: int | None = None
    latest_observed_failure_iteration: int | None = None
    latest_observed_failure_iteration_line: int | None = None
    training_progress_dialect_recognized = False
    checkpoint_progress_dialect_recognized = False

    source_lines = (
        lines.progress_candidate_lines if isinstance(lines, L0ObservationAccumulator) else lines
    )
    for item in source_lines:
        training_progress_dialect_recognized = bool(
            training_progress_dialect_recognized
            or _MEGATRON_ITERATION_RE.search(item.text)
            or _TRAINING_ITERATIONS_TOTAL_RE.search(item.text)
            or _TRAINING_START_RE.search(item.text)
            or _RERUN_ITERATION_RESET_RE.search(item.text)
        )
        checkpoint_progress_dialect_recognized = bool(
            checkpoint_progress_dialect_recognized
            or _checkpoint_progress_dialect_recognized(item.text)
        )
        failure_iteration = _observed_failure_iteration(item.text)
        if failure_iteration is not None:
            latest_observed_failure_iteration = failure_iteration
            latest_observed_failure_iteration_line = item.line

        iteration_marker = _iteration_progress_marker(item, len(progress_markers) + 1)
        if iteration_marker is not None:
            progress_lines.append(item.line)
            progress_markers.append(iteration_marker)
            highest_completed_step = max(highest_completed_step or 0, int(iteration_marker.value))
            last_progress_line = item.line
            occurrence_seeds.append(
                _progress_occurrence_seed(
                    item,
                    detector_id="megatron_iteration_summary.v1",
                    normalized_shape="megatron iteration summary",
                    classification="progress",
                )
            )

        checkpoint_marker = _checkpoint_progress_marker(item, len(checkpoint_markers) + 1)
        if checkpoint_marker is not None:
            checkpoint_lines.append(item.line)
            checkpoint_markers.append(checkpoint_marker)
            checkpoint_step = int(checkpoint_marker.value)
            last_checkpoint_line = item.line
            last_checkpoint_step = max(last_checkpoint_step or 0, checkpoint_step)
            occurrence_seeds.append(
                _progress_occurrence_seed(
                    item,
                    detector_id="checkpoint_complete.v1",
                    normalized_shape="checkpoint completion",
                    classification="checkpoint",
                )
            )

        setup_detection = _setup_progress_marker(item, len(setup_markers) + 1)
        if setup_detection is not None:
            setup_marker, marker_key, pattern_id, normalized = setup_detection
            if marker_key not in seen_setup_markers:
                seen_setup_markers.add(marker_key)
                setup_lines.append(item.line)
                setup_markers.append(setup_marker)
            occurrence_seeds.append(
                _progress_occurrence_seed(
                    item,
                    detector_id=pattern_id,
                    normalized_shape=normalized,
                    classification="setup_progress",
                )
            )

        if _RECOVERY_RE.search(item.text):
            recovery_lines.append(item.line)
            occurrence_seeds.append(
                _progress_occurrence_seed(
                    item,
                    detector_id="recovery_marker.v1",
                    normalized_shape="recovery marker",
                    classification="recovery",
                )
            )

    return (
        ProgressFacts(
            highest_completed_step=highest_completed_step,
            last_progress_line=last_progress_line,
            last_checkpoint_step=last_checkpoint_step,
            last_checkpoint_line=last_checkpoint_line,
            latest_observed_failure_iteration=latest_observed_failure_iteration,
            latest_observed_failure_iteration_line=latest_observed_failure_iteration_line,
            progress_lines=tuple(progress_lines),
            checkpoint_lines=tuple(checkpoint_lines),
            setup_lines=tuple(setup_lines),
            recovery_lines=tuple(recovery_lines),
            progress_markers=tuple(progress_markers),
            checkpoint_markers=tuple(checkpoint_markers),
            setup_markers=tuple(setup_markers),
            training_progress_dialect_recognized=training_progress_dialect_recognized,
            checkpoint_progress_dialect_recognized=checkpoint_progress_dialect_recognized,
        ),
        tuple(occurrence_seeds),
    )


def _line_may_change_progress(text: str, *, lowered: str | None = None) -> bool:
    lowered = lowered if lowered is not None else text.lower()
    if "iteration" in lowered and (
        _MEGATRON_ITERATION_RE.search(text)
        or _TRAINING_ITERATIONS_TOTAL_RE.search(text)
        or _RERUN_ITERATION_RESET_RE.search(text)
        or _CHECKPOINT_SAVED_ITERATION_RE.search(text)
    ):
        return True
    if "training step" in lowered and _TRAINING_START_RE.search(text):
        return True
    if "checkpoint" in lowered and _checkpoint_progress_dialect_recognized(text):
        return True
    if "optimizer" in lowered and _OPTIMIZER_SETUP_RE.search(text):
        return True
    if "cuda graph" in lowered and _CUDA_GRAPH_BUILT_RE.search(text):
        return True
    if _contains_any(lowered, _RECOVERY_TRIGGER_TERMS) and _RECOVERY_RE.search(text):
        return True
    return bool(
        _contains_any(lowered, _FAILURE_ITERATION_TRIGGER_TERMS)
        and _observed_failure_iteration(text) is not None
    )


def _iteration_progress_marker(item: LogLine, marker_number: int) -> ProgressMarker | None:
    match = _MEGATRON_ITERATION_RE.search(item.text)
    if match is None:
        return None
    return ProgressMarker(
        marker_id=f"pm-{marker_number}",
        marker_type="iteration",
        value=int(match.group("iteration")),
        state="completed",
        line=item.line,
        quote=item.text,
        timestamp=match.group("timestamp"),
        rank=extract_rank(item.text),
        node=extract_node(item.text),
        gpu=extract_gpu(item.text),
        pattern_id="megatron_iteration_summary.v1",
        secondary_value={
            "total_iterations": int(match.group("total_iterations")),
            "consumed_samples": int(match.group("consumed_samples")),
        },
    )


def _checkpoint_progress_marker(item: LogLine, marker_number: int) -> ProgressMarker | None:
    step = _checkpoint_step(item.text)
    if step is None:
        return None
    return ProgressMarker(
        marker_id=f"ckpt-{marker_number}",
        marker_type="checkpoint",
        value=step,
        state="completed",
        line=item.line,
        quote=item.text,
        rank=extract_rank(item.text),
        node=extract_node(item.text),
        gpu=extract_gpu(item.text),
        pattern_id="checkpoint_complete.v1",
    )


def _setup_progress_marker(
    item: LogLine,
    marker_number: int,
) -> tuple[ProgressMarker, tuple[str, int | str | None], str, str] | None:
    detected = _setup_marker(item.text)
    if detected is None:
        return None
    marker_type, value, state, pattern_id, normalized = detected
    marker = ProgressMarker(
        marker_id=f"setup-{marker_number}",
        marker_type=marker_type,
        value=value,
        state=state,
        line=item.line,
        quote=item.text,
        rank=extract_rank(item.text),
        node=extract_node(item.text),
        gpu=extract_gpu(item.text),
        pattern_id=pattern_id,
    )
    return marker, (marker_type, value), pattern_id, normalized


def _progress_occurrence_seed(
    item: LogLine,
    *,
    detector_id: str,
    normalized_shape: str,
    classification: str,
) -> _OccurrenceSeed:
    return _OccurrenceSeed(
        detector_id=detector_id,
        normalized_shape=normalized_shape,
        line=item.line,
        classification=classification,
        rank=extract_rank(item.text),
        node=extract_node(item.text),
        gpu=extract_gpu(item.text),
    )


def _checkpoint_step(text: str) -> int | None:
    saved_iteration = _CHECKPOINT_SAVED_ITERATION_RE.search(text)
    if saved_iteration:
        value = saved_iteration.group("iteration") or saved_iteration.group("iteration_alt")
        return int(value)
    if not _CHECKPOINT_RE.search(text):
        return None
    explicit_step = _CHECKPOINT_STEP_RE.search(text)
    if explicit_step:
        return int(explicit_step.group(1))
    return None


def _checkpoint_progress_dialect_recognized(text: str) -> bool:
    return any(
        pattern.search(text)
        for pattern in (
            _CHECKPOINT_RE,
            _CHECKPOINT_SAVE_START_RE,
            _CHECKPOINT_LOADED_RE,
            _CHECKPOINT_LOAD_COMPLETE_RE,
            _CHECKPOINT_LOAD_START_RE,
            _CHECKPOINT_METADATA_LOADED_RE,
            _CHECKPOINT_RESHARD_RE,
        )
    )


def _setup_marker(
    text: str,
) -> tuple[str, int | str | None, str, str, str] | None:
    if _CHECKPOINT_LOADED_RE.search(text):
        iteration = _ITERATION_VALUE_RE.search(text)
        return (
            "checkpoint_load",
            int(iteration.group("iteration")) if iteration else None,
            "completed",
            "checkpoint_load_complete.v1",
            "checkpoint load completed",
        )
    checkpoint_start = _CHECKPOINT_LOAD_START_RE.search(text)
    if checkpoint_start:
        return (
            "checkpoint_load_start",
            int(checkpoint_start.group("iteration")),
            "started",
            "checkpoint_load_start.v1",
            "checkpoint load started",
        )
    if _CHECKPOINT_RESHARD_RE.search(text):
        return (
            "checkpoint_reshard",
            None,
            "observed",
            "checkpoint_reshard.v1",
            "checkpoint sharding change observed",
        )
    if _CHECKPOINT_METADATA_LOADED_RE.search(text):
        return (
            "checkpoint_metadata_load",
            None,
            "completed",
            "checkpoint_metadata_load_complete.v1",
            "checkpoint metadata load completed",
        )
    if _OPTIMIZER_SETUP_RE.search(text):
        return (
            "optimizer_setup",
            None,
            "started",
            "optimizer_setup_start.v1",
            "optimizer setup started",
        )
    if _CUDA_GRAPH_BUILT_RE.search(text):
        return (
            "cuda_graph_build",
            None,
            "completed",
            "cuda_graph_build_complete.v1",
            "cuda graph build completed",
        )
    return None


def _collect_registry_observations(
    lines: Sequence[LogLine],
    progress: ProgressFacts,
    terminal_lines: Sequence[int],
) -> list[_RegistryObservation]:
    result: list[_RegistryObservation] = []
    source_lines = (
        (lines[line_no - 1] for line_no in lines.registry_rows_by_line)
        if isinstance(lines, L0ObservationAccumulator)
        else iter(lines)
    )
    for item in source_lines:
        if (
            not isinstance(lines, L0ObservationAccumulator)
            and diagnostic_context_kind(item.text) is not None
        ):
            continue
        rows = (
            list(lines.registry_rows_by_line[item.line])
            if isinstance(lines, L0ObservationAccumulator)
            else match_registry(item.text, diagnostic_checked=True)
        )
        if not rows:
            continue
        teardown_exception = bool(
            any(row.registry_id == "observed_exception" for row in rows)
            and _exception_is_teardown(lines, item.line)
        )
        if teardown_exception:
            rows = [row for row in rows if row.registry_id == "observed_exception"]
        downstream_of_hardware_fault = bool(
            not teardown_exception
            and any(row.registry_id == _GENERIC_OBSERVED_REGISTRY_ID for row in rows)
            and _TRANSPORT_WAKE_EXCEPTION_RE.search(item.text)
            and _exception_shares_cycle_with_hardware_fault(lines, item.line)
        )
        rank = extract_rank(item.text)
        node = extract_node(item.text)
        gpu = extract_gpu(item.text)
        retry_lifecycle = classify_retry_lifecycle(item.text)
        outcome = _candidate_outcome(
            item.line,
            item.text,
            progress,
            terminal_lines,
            retry_lifecycle=retry_lifecycle,
        )
        phase = (
            "teardown" if teardown_exception else _phase_for_line(item.line, item.text, progress)
        )
        normalized_shape = normalized_pattern(item.text)
        for row in rows:
            signature = signature_for(row, item.text)
            result.append(
                _RegistryObservation(
                    row=row,
                    line=item.line,
                    quote=item.text,
                    signature=signature,
                    normalized_shape=normalized_shape,
                    fault_outcome=outcome,
                    causal_role=(
                        CausalRole.TEARDOWN.value
                        if teardown_exception
                        else (
                            CausalRole.CASCADE.value
                            if row.role == RegistryRole.CASCADE_CANDIDATE.value
                            or downstream_of_hardware_fault
                            else CausalRole.UNKNOWN.value
                        )
                    ),
                    rank=rank,
                    phase=phase,
                    node=node,
                    gpu=gpu,
                    teardown_exception=teardown_exception,
                    downstream_of_hardware_fault=downstream_of_hardware_fault,
                    retry_lifecycle=retry_lifecycle,
                )
            )
    return result


def _rdma_port_lifecycle_event(item: LogLine) -> _RdmaPortLifecycleEvent | None:
    parsed: NcclRdmaPortLifecycleMatch | None = parse_nccl_rdma_port_lifecycle_event(item.text)
    if parsed is None:
        return None
    return _RdmaPortLifecycleEvent(
        line=item.line,
        quote=item.text,
        event_type=parsed.event_type,
        device=parsed.device,
        port=parsed.port,
        event_code=parsed.event_code,
        source_dialect=parsed.source_dialect,
        rank=extract_rank(item.text),
        node=parsed.node or extract_node(item.text),
    )


def _collect_rdma_port_lifecycle_events(
    lines: Sequence[LogLine],
) -> tuple[_RdmaPortLifecycleEvent, ...]:
    if isinstance(lines, L0ObservationAccumulator):
        return tuple(lines.rdma_port_lifecycle_events)
    return tuple(event for item in lines if (event := _rdma_port_lifecycle_event(item)) is not None)


def _rdma_port_lifecycle_occurrence_seeds(
    events: Sequence[_RdmaPortLifecycleEvent],
) -> tuple[_OccurrenceSeed, ...]:
    detector_by_event = {
        "client_reregistration": (
            "nccl_rdma_client_reregistration_event.v1",
            "rdma port client reregistration",
            "recovery_attempt",
        ),
        "port_active": (
            "nccl_rdma_port_active_event.v1",
            "rdma port active",
            "recovery_confirmation",
        ),
    }
    seeds: list[_OccurrenceSeed] = []
    for event in events:
        detector = detector_by_event.get(event.event_type)
        if detector is None:
            continue
        detector_id, normalized_shape, classification = detector
        seeds.append(
            _OccurrenceSeed(
                detector_id=detector_id,
                normalized_shape=normalized_shape,
                line=event.line,
                classification=classification,
                registry_id=detector_id,
                rank=event.rank,
                node=event.node,
            )
        )
    return tuple(seeds)


def _enrich_registry_observation(
    lines: Sequence[LogLine],
    observation: _RegistryObservation,
) -> FailureEvidence:
    observed_fingerprint, fingerprint_source = _registry_observation_fingerprint(
        lines,
        observation,
    )
    return FailureEvidence(
        failure_class=observation.failure_class,
        signature=observation.signature,
        root_fingerprint=observed_fingerprint,
        fault_outcome=observation.fault_outcome,
        causal_role=observation.causal_role,
        line=observation.line,
        quote=observation.quote,
        rank=observation.rank,
        phase=observation.phase,
        node=observation.node,
        gpu=observation.gpu,
        failure_iteration=extract_failure_iteration(observation.quote),
        registry_id=observation.registry_id,
        role=observation.role,
        root_fingerprint_source=fingerprint_source,
        retry_lifecycle=observation.retry_lifecycle,
    )


def _registry_observation_fingerprint(
    lines: Sequence[LogLine],
    observation: _RegistryObservation,
) -> tuple[str | None, str]:
    stable_fingerprint = _stable_registry_observation_fingerprint(observation)
    if stable_fingerprint is not None:
        return stable_fingerprint

    context_start = max(0, observation.line - 16)
    return (
        canonical_observed_fingerprint(
            observation.quote,
            tuple(line.text for line in lines[context_start : observation.line - 1]),
        ),
        "observed_exception",
    )


def _stable_registry_observation_fingerprint(
    observation: _RegistryObservation,
) -> tuple[str | None, str] | None:
    if observation.teardown_exception:
        return (
            fingerprint_for("teardown_cleanup", [observation.signature]),
            "l0_teardown_structure",
        )
    if observation.registry_id != "observed_exception":
        return root_fingerprint(observation.row, observation.quote), "l0_registry"
    return None


def _compact_registry_observations(
    observations: Sequence[_RegistryObservation],
) -> tuple[list[_RegistryObservation], int]:
    groups: OrderedDict[tuple[str, str], list[_RegistryObservation]] = OrderedDict()
    for observation in observations:
        key = (observation.registry_id, observation.normalized_shape)
        groups.setdefault(key, []).append(observation)

    retained: list[_RegistryObservation] = []
    for group in groups.values():
        if len(group) <= REGISTRY_MATCH_HEAD_PER_PATTERN + REGISTRY_MATCH_TAIL_PER_PATTERN:
            retained.extend(group)
            continue
        retained.extend(group[:REGISTRY_MATCH_HEAD_PER_PATTERN])
        retained.extend(group[-REGISTRY_MATCH_TAIL_PER_PATTERN:])
    retained.sort(key=lambda observation: observation.line)
    return retained, len(observations) - len(retained)


def _sample_registry_observations(
    observations: Sequence[_RegistryObservation],
) -> tuple[_RegistryObservation, ...]:
    if len(observations) <= 3:
        return tuple(observations)
    return (*observations[:2], observations[-1])


def _collect_diagnostic_occurrence_seeds(
    lines: Iterable[LogLine],
) -> tuple[_OccurrenceSeed, ...]:
    if isinstance(lines, L0ObservationAccumulator):
        return tuple(lines.diagnostic_occurrence_seeds)

    seeds: list[_OccurrenceSeed] = []
    for item in lines:
        seeds.extend(_diagnostic_seeds_for_line(item))
    return tuple(seeds)


def _line_may_have_diagnostic_seed(lowered: str) -> bool:
    return _contains_any(lowered, _DIAGNOSTIC_SEED_TRIGGER_TERMS)


def _diagnostic_seeds_for_line(
    item: LogLine,
    *,
    diagnostic_kind: str | None = None,
) -> tuple[_OccurrenceSeed, ...]:
    text = item.text
    seeds: list[_OccurrenceSeed] = []
    if diagnostic_kind is None:
        diagnostic_kind = diagnostic_context_kind(text)
    if diagnostic_kind is not None:
        seeds.append(
            _diagnostic_seed(
                item,
                detector_id=f"{diagnostic_kind}.v1",
                normalized_shape=diagnostic_kind,
                classification="diagnostic_context",
            )
        )
    uncertainty_kind = diagnostic_uncertainty_kind(text)
    if uncertainty_kind is not None:
        seeds.append(
            _diagnostic_seed(
                item,
                detector_id=f"{uncertainty_kind}.v1",
                normalized_shape=uncertainty_kind,
                classification="diagnostic_hypothesis",
            )
        )
    for pattern, detector_id, shape, classification in (
        (
            _TRAINING_ITERATIONS_TOTAL_RE,
            "megatron_training_iterations_total.v1",
            "setting training iterations",
            "lifecycle",
        ),
        (
            _TRAINING_START_RE,
            "megatron_training_start_datetime.v1",
            "before start of training step datetime",
            "lifecycle",
        ),
        (
            _RERUN_ITERATION_RESET_RE,
            "megatron_rerun_iteration_reset.v1",
            "rerun current iteration reset",
            "lifecycle",
        ),
        (
            _RANK_GPU_MAPPING_WARNING_RE,
            "rank_gpu_mapping_warning.v1",
            "guessing device id based on global rank",
            "diagnostic",
        ),
        (
            _NCCL_VERSION_RE,
            "nccl_version.v1",
            "nccl version",
            "diagnostic",
        ),
        (
            _WORLD_SIZE_RE,
            "world_size_config.v1",
            "world size config",
            "job_metadata",
        ),
    ):
        if pattern.search(text):
            seeds.append(
                _diagnostic_seed(
                    item,
                    detector_id=detector_id,
                    normalized_shape=shape,
                    classification=classification,
                )
            )
    return tuple(seeds)


def _collect_high_signal_lines(lines: Iterable[LogLine]) -> tuple[int, ...]:
    if isinstance(lines, L0ObservationAccumulator):
        return tuple(lines.high_signal_lines)

    result: list[int] = []
    for item in lines:
        if diagnostic_context_kind(item.text) is not None:
            continue
        signal_text = _structured_log_signal_text(item.text)
        if _HIGH_SIGNAL_RE.search(signal_text) or _BARE_PROCESS_KILLED_RE.search(item.text):
            result.append(item.line)
    return tuple(result)


def _structured_log_signal_text(text: str) -> str:
    """Exclude logger names from severity and message signal matching."""

    match = _STRUCTURED_LOG_PREFIX_RE.match(text)
    if match is None:
        return text
    severity = match.group("severity").upper()
    message = match.group("message")
    if severity in {"ERROR", "CRITICAL", "FATAL"}:
        return f"{severity}: {message}"
    return message


def _select_high_signal_lines(
    lines: Sequence[LogLine],
    high_signal_lines: Sequence[int],
    *,
    limit: int,
) -> tuple[int, ...]:
    if not high_signal_lines or limit <= 0:
        return ()

    text_by_line = _line_text_map(lines, high_signal_lines)
    selected: list[int] = []

    def add(line_no: int | None) -> None:
        if line_no is None or line_no not in text_by_line:
            return
        if line_no in selected:
            return
        if any(abs(line_no - existing) <= HIGH_SIGNAL_CLUSTER_GAP_LINES for existing in selected):
            return
        selected.append(line_no)

    add(high_signal_lines[0])

    terminal_ranked = sorted(
        high_signal_lines,
        key=lambda line_no: (
            -_high_signal_priority(text_by_line.get(line_no, "")),
            -line_no,
        ),
    )
    for line_no in terminal_ranked:
        if len(selected) >= limit - 1:
            break
        add(line_no)

    for line_no in reversed(high_signal_lines):
        if len(selected) >= limit:
            break
        add(line_no)

    if len(selected) < limit:
        for line_no in high_signal_lines:
            if len(selected) >= limit:
                break
            if line_no not in selected:
                selected.append(line_no)

    return tuple(sorted(selected[:limit]))


def _high_signal_priority(text: str) -> int:
    lowered = text.lower()
    if "traceback" in lowered:
        return 100
    if _BARE_PROCESS_KILLED_RE.search(text):
        return 98
    if "runtimeerror" in lowered or "exception" in lowered:
        return 95
    if "fatal" in lowered or "critical" in lowered:
        return 90
    if "assert" in lowered or "out of bounds" in lowered or "bounds failure" in lowered:
        return 85
    if "error" in lowered:
        return 70
    if "timeout" in lowered:
        return 60
    return 10


def _diagnostic_seed(
    item: LogLine,
    *,
    detector_id: str,
    normalized_shape: str,
    classification: str,
) -> _OccurrenceSeed:
    return _OccurrenceSeed(
        detector_id=detector_id,
        normalized_shape=normalized_shape,
        line=item.line,
        classification=classification,
        rank=extract_rank(item.text),
        node=extract_node(item.text),
        gpu=extract_gpu(item.text),
    )


def _candidate_outcome(
    line_no: int,
    text: str,
    progress: ProgressFacts,
    terminal_lines: Sequence[int],
    *,
    retry_lifecycle: RetryLifecycle | None = None,
) -> str:
    if _has_later(progress.progress_lines, line_no) or _has_later(
        progress.checkpoint_lines, line_no
    ):
        return FaultOutcome.PROGRESSED_AFTER.value
    if _has_later(progress.recovery_lines, line_no):
        return FaultOutcome.RECOVERED.value
    if retry_lifecycle is not None:
        if retry_lifecycle.state == RetryLifecycleState.SUCCEEDED:
            return FaultOutcome.RECOVERED.value
        if retry_lifecycle.state == RetryLifecycleState.PENDING:
            return FaultOutcome.RETRY_PENDING.value
    if _TERMINAL_RE.search(text) or _has_later(terminal_lines, line_no):
        return FaultOutcome.TERMINAL.value
    if terminal_lines and line_no >= max(1, terminal_lines[-1] - 80):
        return FaultOutcome.TERMINAL.value
    return FaultOutcome.UNRESOLVED.value


def _has_later(line_numbers: Sequence[int], line_no: int) -> bool:
    return bisect_right(line_numbers, line_no) < len(line_numbers)


def _observed_failure_iteration(text: str) -> int | None:
    if not (
        _EXCEPTION_SUMMARY_RE.search(text)
        or _WATCHDOG_EXCEPTION_RE.search(text)
        or _CUDA_RUNTIME_STATUS_RE.search(text)
        or _TERMINAL_OPERATION_TIMEOUT_RE.search(text)
    ):
        return None
    return extract_failure_iteration(text)


def _exception_shares_cycle_with_hardware_fault(lines: Sequence[LogLine], line_no: int) -> bool:
    """Whether a fault the hardware reported was already logged above ``line_no``.

    A rank cannot keep talking to a GPU or a link that has gone away, so a
    reset in the same cycle is the same failure seen from the other end. Left
    as a root candidate it competes with the fault that caused it, and which
    of the two is reported then turns on a model's choice rather than on the
    log: the same cycle came back as an accelerator fault on one run and a
    lost dataloader worker on the next.

    Anywhere in the cycle, not only above the reset. Ranks write into one file
    as they go, so line order is sequence only within a rank - in the log this
    was found on, the resets sit nine thousand lines above the CUDA error they
    followed. The direction is not in doubt either way: a peer closing a
    socket cannot produce an uncorrectable NVLink error, and the reverse is
    routine.
    """

    if isinstance(lines, L0ObservationAccumulator):
        return bool(lines.hardware_fault_lines)
    if line_no < 1 or line_no > len(lines):
        return False
    for other in lines:
        rows = match_registry(other.text)
        if any(row.registry_id in _HARDWARE_FAULT_REGISTRY_IDS for row in rows):
            return True
    return False


def _exception_is_teardown(lines: Sequence[LogLine], line_no: int) -> bool:
    if isinstance(lines, L0ObservationAccumulator):
        return line_no in lines.teardown_exception_lines
    if line_no < 1 or line_no > len(lines):
        return False
    terminal = lines[line_no - 1]
    return _exception_context_is_teardown(
        terminal,
        reversed(lines[max(0, line_no - 50) : line_no - 1]),
    )


def _exception_context_is_teardown(
    terminal: LogLine,
    prior_lines: Iterable[LogLine],
) -> bool:
    if not _EXCEPTION_SUMMARY_RE.search(terminal.text):
        return False
    preferred_rank = extract_rank(terminal.text)
    cleanup_frame_found = False
    for item in prior_lines:
        item_rank = extract_rank(item.text)
        if preferred_rank is not None and item_rank not in {None, preferred_rank}:
            continue
        cleanup_frame_found = cleanup_frame_found or bool(_CLEANUP_FRAME_RE.search(item.text))
        if _TRACEBACK_RE.search(item.text):
            return cleanup_frame_found
    return False


def _preclassified_exception_context_is_teardown(
    preferred_rank: str | None,
    prior_context: Iterable[_RecentTraceContext],
) -> bool:
    cleanup_frame_found = False
    for context in prior_context:
        if preferred_rank is not None and context.rank not in {None, preferred_rank}:
            continue
        cleanup_frame_found = cleanup_frame_found or context.cleanup_frame
        if context.traceback_start:
            return cleanup_frame_found
    return False


def _phase_for_line(line_no: int, text: str, progress: ProgressFacts) -> str | None:
    if _PHASE_CHECKPOINT_RE.search(text):
        return "checkpoint"
    failure_iteration = _observed_failure_iteration(text)
    if failure_iteration is not None:
        checkpoint_load = next(
            (
                marker
                for marker in reversed(progress.setup_markers)
                if marker.line <= line_no
                and marker.marker_type in {"checkpoint_load", "checkpoint_load_start"}
                and isinstance(marker.value, int)
            ),
            None,
        )
        if checkpoint_load is not None and failure_iteration >= int(checkpoint_load.value):
            return (
                "first_iter"
                if failure_iteration - int(checkpoint_load.value) <= 1
                else "steady_mid"
            )
        return "first_iter" if failure_iteration <= 1 else "steady_mid"
    if progress.last_progress_line is None or line_no < progress.progress_lines[0]:
        return "setup"
    if line_no <= progress.progress_lines[0]:
        return "first_iter"
    return "steady_mid"


def _build_occurrence_groups(
    observations: Sequence[_RegistryObservation],
    occurrence_seeds: Sequence[_OccurrenceSeed],
) -> list[NormalizedOccurrenceGroup]:
    groups: OrderedDict[tuple[str | None, str], list[_RegistryObservation | _OccurrenceSeed]] = (
        OrderedDict()
    )
    for seed in occurrence_seeds:
        groups.setdefault((seed.registry_id, seed.normalized_shape), []).append(seed)
    for observation in observations:
        pattern_identity = observation.normalized_shape
        if observation.causal_role in {CausalRole.CASCADE.value, CausalRole.TEARDOWN.value}:
            stable_fingerprint = _stable_registry_observation_fingerprint(observation)
            if (
                stable_fingerprint is not None
                and stable_fingerprint[0]
                and stable_fingerprint[1].startswith("l0_")
            ):
                fingerprint, _ = stable_fingerprint
                pattern_identity = f"stable:{fingerprint}"
        key = (observation.registry_id, pattern_identity)
        groups.setdefault(key, []).append(observation)

    result: list[NormalizedOccurrenceGroup] = []
    for index, ((registry_id, _), group_matches) in enumerate(groups.items(), start=1):
        first = group_matches[0]
        first_line = first.line or 0
        pattern = first.normalized_shape
        result.append(
            NormalizedOccurrenceGroup(
                occurrence_group_id=f"og-{index}",
                normalized_shape=pattern,
                first_line=first_line,
                count=len(group_matches),
                sample_lines=tuple(
                    match.line for match in group_matches[:5] if match.line is not None
                ),
                rank_spread=tuple(sorted({match.rank for match in group_matches if match.rank})),
                unattributed_occurrence_count=sum(1 for match in group_matches if not match.rank),
                node_spread=tuple(sorted({match.node for match in group_matches if match.node})),
                gpu_spread=tuple(sorted({match.gpu for match in group_matches if match.gpu})),
                registry_id=registry_id,
                classification=_classification_for(first),
                classification_source="deterministic",
            )
        )
    return result


def _classification_for(match: _RegistryObservation | _OccurrenceSeed) -> str:
    if isinstance(match, _OccurrenceSeed):
        return match.classification
    if match.role == RegistryRole.CAUSE_CONFIRMATION.value:
        return "cause_confirmation"
    if match.causal_role in {CausalRole.CASCADE.value, CausalRole.TEARDOWN.value}:
        return "cascade"
    return "error"


def _hardware_fault_can_be_primary(matches: Sequence[FailureEvidence]) -> bool:
    return any(
        match.registry_id in _HARDWARE_FAULT_REGISTRY_IDS
        and match.causal_role not in {CausalRole.CASCADE.value, CausalRole.TEARDOWN.value}
        and match.fault_outcome in _PRIMARY_ELIGIBLE_OUTCOMES
        and not retry_lifecycle_blocks_primary(match.retry_lifecycle)
        for match in matches
    )


def _is_demoted_transport_wake(registry_id: str, causal_role: str, signature: str | None) -> bool:
    """The reset this demotion moves, in the one shape both views share."""

    return (
        registry_id == _GENERIC_OBSERVED_REGISTRY_ID
        and causal_role == CausalRole.CASCADE.value
        and bool(_TRANSPORT_WAKE_EXCEPTION_RE.search(signature or ""))
    )


def _restore_wake_observations(
    observations: Sequence["_RegistryObservation"],
    *,
    hardware_fault_can_be_primary: bool,
) -> tuple["_RegistryObservation", ...]:
    """The same undemotion, applied to the view the occurrence groups are built from.

    Review on #549: restoring only ``registry_matches`` left the groups still
    calling the reset a cascade, so the model was handed a root candidate and
    a group contradicting it. The two are built from different collections,
    so the decision has to reach both.
    """

    if hardware_fault_can_be_primary:
        return tuple(observations)
    return tuple(
        (
            replace(observation, causal_role=CausalRole.UNKNOWN.value)
            if _is_demoted_transport_wake(
                observation.registry_id, observation.causal_role, observation.signature
            )
            else observation
        )
        for observation in observations
    )


def _restore_wake_without_a_fault_to_blame(
    matches: Sequence[FailureEvidence],
) -> tuple[FailureEvidence, ...]:
    """Undo the cascade demotion when the fault cannot take the vacated slot.

    A reset is only a cascade *of* something. Where the hardware fault is not
    itself eligible to be the root - it fell outside the window, or carries no
    terminal outcome - demoting the reset leaves the cycle with no root at all,
    and "insufficient evidence to identify a primary failure" is a worse answer
    than naming the surface that was actually seen. Measured: on two cycles of
    one production job the demotion alone emptied the slot.
    """

    if _hardware_fault_can_be_primary(matches):
        return tuple(matches)
    return tuple(
        (
            replace(
                match,
                role=RegistryRole.ROOT_CANDIDATE.value,
                causal_role=CausalRole.UNKNOWN.value,
            )
            if _is_demoted_transport_wake(match.registry_id, match.causal_role, match.signature)
            else match
        )
        for match in matches
    )


def _select_primary_candidate(
    matches: Sequence[FailureEvidence],
) -> FailureEvidence | None:
    eligible_roots = [
        match
        for match in matches
        if match.role in {RegistryRole.ROOT_CANDIDATE.value, RegistryRole.EITHER.value}
        and match.causal_role not in {CausalRole.CASCADE.value, CausalRole.TEARDOWN.value}
        and match.fault_outcome in _PRIMARY_ELIGIBLE_OUTCOMES
        and not retry_lifecycle_blocks_primary(match.retry_lifecycle)
    ]
    return min(eligible_roots, key=_failure_evidence_order_key, default=None)


def _select_observed_failure(
    matches: Sequence[FailureEvidence],
    *,
    primary: FailureEvidence | None,
    last_progress_line: int | None,
) -> FailureEvidence | None:
    """Select one visible terminal surface without promoting it to a root."""

    if primary is not None:
        return None
    eligible = tuple(
        match
        for match in matches
        if match.registry_id == "terminal_transport_failure_surface"
        and match.fault_outcome in _PRIMARY_ELIGIBLE_OUTCOMES
        and match.line is not None
        and (last_progress_line is None or match.line > last_progress_line)
        and not retry_lifecycle_blocks_primary(match.retry_lifecycle)
    )
    identities = {
        match.root_fingerprint or f"{match.failure_class}:{normalized_pattern(match.signature)}"
        for match in eligible
    }
    if len(identities) != 1:
        return None
    selected = min(eligible, key=_failure_evidence_order_key)
    return replace(
        selected,
        root_fingerprint=None,
        root_fingerprint_source=None,
        affected_entity=None,
        observation_fingerprint=identities.pop(),
        observation_fingerprint_source="l0_registry_observation",
    )


def _failure_evidence_order_key(
    match: FailureEvidence,
) -> tuple[bool, int, bool, str, str, str, str]:
    """Return a stable source-order key for otherwise equivalent evidence."""

    # A line in this log orders by that line; evidence from another file
    # orders by where its own clock puts it. Only evidence that can be placed
    # by neither sorts last.
    placed = match.line if match.line is not None else match.order_line
    return (
        placed is None,
        placed if placed is not None else 0,
        match.registry_id == _GENERIC_OBSERVED_REGISTRY_ID,
        match.registry_id or "",
        match.failure_class,
        match.signature,
        match.root_fingerprint or "",
    )


def _episode_is_primary_eligible(episode: FailureEpisode) -> bool:
    if episode.status not in _PRIMARY_ELIGIBLE_OUTCOMES:
        return False
    if episode.terminal_exception_causal_role_hint not in {
        CausalRole.CASCADE.value,
        CausalRole.TEARDOWN.value,
    }:
        return True
    return bool(
        episode.identity_anchor_line is not None
        and episode.identity_anchor_line != episode.terminal_exception_line
    )


def _episode_evidence_lines(episode: FailureEpisode) -> frozenset[int]:
    return frozenset(
        line_no
        for line_no in (
            *episode.lifecycle_fault_lines,
            *episode.recovery_attempt_lines,
            *episode.recovery_confirmation_lines,
            *episode.precursor_lines,
            *episode.exception_chain_lines,
            episode.terminal_exception_line,
            episode.identity_anchor_line,
            *(item.line for item in episode.cause_confirmations),
        )
        if line_no is not None
    )


def _primary_episode_order_key(episode: FailureEpisode) -> tuple[int, int, int, str]:
    """Order eligible episodes by their initiating identity in source order."""

    identity_line = (
        episode.identity_anchor_line
        or episode.terminal_exception_line
        or episode.first_exception_line
    )
    terminal_line = episode.terminal_exception_line or episode.end_line
    return (identity_line, episode.start_line, terminal_line, episode.episode_id)


def _ordered_primary_episodes(
    episodes: Sequence[FailureEpisode],
) -> tuple[FailureEpisode, ...]:
    return tuple(
        sorted(
            (episode for episode in episodes if _episode_is_primary_eligible(episode)),
            key=_primary_episode_order_key,
        )
    )


def _identity_match_for_episode(
    matches: Sequence[FailureEvidence],
    episode: FailureEpisode,
    identity_line: int,
) -> FailureEvidence | None:
    candidates = [
        match
        for match in matches
        if match.line == identity_line
        and not retry_lifecycle_blocks_primary(match.retry_lifecycle)
        and match.role
        in {
            RegistryRole.ROOT_CANDIDATE.value,
            RegistryRole.EITHER.value,
            RegistryRole.CAUSE_CONFIRMATION.value,
        }
    ]
    if not candidates:
        return None

    preferred_role = (
        RegistryRole.CAUSE_CONFIRMATION.value
        if episode.identity_anchor_reason == _IDENTITY_REASON_CAUSE_CONFIRMATION
        else RegistryRole.ROOT_CANDIDATE.value
    )
    return min(
        candidates,
        key=lambda match: (
            (
                0
                if match.role == preferred_role
                else 1 if match.role == RegistryRole.EITHER.value else 2
            ),
            *_failure_evidence_order_key(match),
        ),
    )


def _canonicalize_episode_primary(
    primary: FailureEvidence | None,
    matches: Sequence[FailureEvidence],
    episodes: Sequence[FailureEpisode],
    lines: Sequence[LogLine],
    progress: ProgressFacts,
) -> FailureEvidence | None:
    # Where a primary read from beside this log falls in its ordering, for
    # the comparison below. ``None`` for the log's own evidence, which an
    # episode may still rename: consolidating an earlier line of an episode
    # into that episode's identity is what this is for.
    sourced_order = (
        primary.order_line
        if primary is not None and primary.line is None and primary.source is not None
        else None
    )
    for episode in _ordered_primary_episodes(episodes):
        terminal_line = episode.terminal_exception_line
        identity_line = episode.identity_anchor_line or terminal_line
        if terminal_line is None:
            continue
        # An episode names what the run ended with, and may rename the log's
        # own earlier lines into that identity. It must not rename a record
        # from another file that precedes it: the scheduler's kill comes
        # before the teardown the log then wrote, and is its cause. Taking
        # the episode's terminal exception there would report the consequence
        # and drop the cause, which is the case this evidence settles.
        # <=, not <: order_position returns the line a record falls
        # *before*, so a kill that lands on the exception's own line
        # still precedes it.
        if sourced_order is not None and sourced_order <= terminal_line:
            continue
        if (
            _BARE_PROCESS_KILLED_RE.search(episode.terminal_exception_quote or "")
            and not episode.cause_confirmations
        ):
            continue
        assert identity_line is not None
        identity_text = lines[identity_line - 1].text if 1 <= identity_line <= len(lines) else ""
        if retry_lifecycle_blocks_primary(classify_retry_lifecycle(identity_text)):
            continue
        identity_match = _identity_match_for_episode(matches, episode, identity_line)
        if identity_match is not None:
            return replace(
                identity_match,
                fault_outcome=episode.status,
                causal_role=CausalRole.INITIATING.value,
                failure_iteration=(
                    identity_match.failure_iteration or episode.terminal_exception_iteration
                ),
                role=RegistryRole.ROOT_CANDIDATE.value,
            )
        if not 1 <= identity_line <= len(lines):
            continue
        terminal_match = next(
            (match for match in matches if match.line == terminal_line),
            None,
        )
        context_start = max(0, identity_line - 17)
        return FailureEvidence(
            failure_class="observed_failure",
            signature=identity_text.strip(),
            root_fingerprint=canonical_observed_fingerprint(
                identity_text,
                tuple(item.text for item in lines[context_start : identity_line - 1]),
            ),
            fault_outcome=episode.status,
            causal_role=CausalRole.INITIATING.value,
            line=identity_line,
            quote=identity_text,
            rank=extract_rank(identity_text),
            phase=(
                terminal_match.phase
                if terminal_match is not None and terminal_match.phase
                else _phase_for_line(identity_line, identity_text, progress)
            ),
            node=extract_node(identity_text),
            gpu=extract_gpu(identity_text),
            failure_iteration=(
                extract_failure_iteration(identity_text) or episode.terminal_exception_iteration
            ),
            role=RegistryRole.ROOT_CANDIDATE.value,
            root_fingerprint_source="observed_exception",
            retry_lifecycle=classify_retry_lifecycle(identity_text),
        )
    if (
        primary is not None
        and primary.fault_outcome in _PRIMARY_ELIGIBLE_OUTCOMES
        and not retry_lifecycle_blocks_primary(primary.retry_lifecycle)
    ):
        return primary
    return None


def _build_failure_episodes(
    lines: Sequence[LogLine],
    high_signal_lines: Sequence[int],
    matches: Sequence[FailureEvidence],
    progress: ProgressFacts,
    *,
    context_windows: Sequence[ContextWindow],
    event_lines: Mapping[str, Sequence[int]],
    cause_confirmations: Sequence[FailureEvidence],
    distributed_failure_incidents: Sequence[DistributedFailureIncident],
) -> list[FailureEpisode]:
    if not high_signal_lines:
        return []

    # Review on #549: the episode machinery picks the primary after the
    # registry has, and wins. Demoting the reset here while the registry had
    # already restored it left the restored reset ineligible, and any later
    # exception from another rank took the slot instead.
    hardware_fault_eligible = _hardware_fault_can_be_primary(matches)
    text_by_line = _line_text_map(lines, high_signal_lines)
    latest_progress = _last_progress_marker(progress)
    min_line = (latest_progress.line if latest_progress else 0) + 1
    terminal_lines = [
        line_no
        for line_no in high_signal_lines
        if line_no >= min_line and _terminal_episode_priority(text_by_line.get(line_no, "")) > 0
    ]
    if not terminal_lines and latest_progress is not None:
        terminal_lines = [
            line_no
            for line_no in high_signal_lines
            if _terminal_episode_priority(text_by_line.get(line_no, "")) > 0
        ]
    if not terminal_lines:
        return []

    starts: list[int] = []
    seen_terminal_keys: set[str] = set()
    for line_no in terminal_lines:
        start_line = _traceback_start_for_line(lines, line_no, lower_bound=min_line)
        terminal_key = (
            f"traceback:{start_line}"
            if _TRACEBACK_RE.search(text_by_line.get(start_line, ""))
            else _terminal_episode_key(text_by_line.get(line_no, ""))
        )
        if terminal_key in seen_terminal_keys:
            continue
        seen_terminal_keys.add(terminal_key)
        if start_line in starts:
            continue
        starts.append(start_line)
        if len(starts) >= MAX_FAILURE_EPISODES:
            break

    episodes: list[FailureEpisode] = []
    for start_line in starts:
        last_progress = _nearest_prior_progress_marker(progress, start_line)
        terminal_line = _terminal_exception_line(lines, start_line)
        terminal_text = _text_for_line(lines, terminal_line or start_line)
        progress_after = _first_progress_after(progress, last_progress, start_line)
        first_teardown_line = _first_later_line(event_lines["teardown"], start_line)
        first_process_termination_line = _first_at_or_after_line(
            event_lines["process_termination"], start_line
        )
        first_scheduler_cancel_line = _first_later_line(event_lines["scheduler_cancel"], start_line)
        downstream_cascade = _first_downstream_cascade(matches, start_line)
        status = _failure_episode_status(
            terminal_line=terminal_line,
            progress_after=progress_after,
            first_teardown_line=first_teardown_line,
            first_process_termination_line=first_process_termination_line,
            first_scheduler_cancel_line=first_scheduler_cancel_line,
            downstream_cascade=downstream_cascade,
        )
        end_line = max(
            candidate
            for candidate in (
                start_line,
                terminal_line,
                first_teardown_line,
                first_process_termination_line,
                first_scheduler_cancel_line,
                downstream_cascade.line if downstream_cascade else None,
            )
            if candidate is not None
        )
        episodes.append(
            FailureEpisode(
                episode_id=f"fe-{len(episodes) + 1}",
                status=status,
                start_line=start_line,
                end_line=end_line,
                first_exception_line=start_line,
                terminal_exception_line=terminal_line,
                terminal_exception_quote=terminal_text,
                terminal_exception_iteration=_iteration_value(terminal_text),
                terminal_exception_causal_role_hint=_traceback_causal_role_hint(
                    lines,
                    start_line,
                    terminal_line,
                    hardware_fault_can_be_primary=hardware_fault_eligible,
                ),
                exception_rank=extract_rank(terminal_text or text_by_line.get(start_line, "")),
                exception_node=extract_node(terminal_text or text_by_line.get(start_line, "")),
                exception_gpu=extract_gpu(terminal_text or text_by_line.get(start_line, "")),
                last_progress_before=last_progress,
                first_progress_after=progress_after,
                first_teardown_line=first_teardown_line,
                first_process_termination_line=first_process_termination_line,
                first_scheduler_cancel_line=first_scheduler_cancel_line,
                first_downstream_cascade=downstream_cascade,
                context_window_ids=_context_window_ids_for_episode(
                    context_windows,
                    start_line,
                    terminal_line,
                ),
                reason=_failure_episode_reason(
                    status,
                    prior_progress_observed=last_progress is not None,
                ),
            )
        )
    consolidated = _consolidate_failure_episodes(
        lines,
        episodes,
        progress,
        distributed_failure_incidents,
    )
    with_precursors = _attach_timeout_aligned_precursors(
        lines,
        consolidated,
        high_signal_lines,
        progress,
    )
    with_precursors = _attach_nearby_high_signal_precursors(
        lines,
        with_precursors,
        high_signal_lines,
        progress,
    )
    with_confirmations = _attach_cause_confirmations(
        lines,
        with_precursors,
        cause_confirmations,
        context_windows,
    )
    return _attach_rdma_port_lifecycle_episodes(
        lines,
        with_confirmations,
        progress,
        context_windows,
    )


def _build_rdma_port_lifecycles(
    events: Sequence[_RdmaPortLifecycleEvent],
    progress: ProgressFacts,
) -> tuple[_RdmaPortLifecycle, ...]:
    completed_progress_lines = tuple(sorted((*progress.progress_lines, *progress.checkpoint_lines)))
    current_by_entity: dict[tuple[str | None, str, str], _RdmaPortLifecycle] = {}
    completed: list[_RdmaPortLifecycle] = []
    for event in sorted(events, key=lambda item: item.line):
        current = current_by_entity.get(event.entity_key)
        if event.event_type == "port_error":
            progress_since_fault = bool(
                current
                and any(
                    current.fault_events[-1].line < line_no < event.line
                    for line_no in completed_progress_lines
                )
            )
            if current is None or current.recovery_confirmation_events or progress_since_fault:
                if current is not None:
                    completed.append(current)
                current_by_entity[event.entity_key] = _RdmaPortLifecycle.start(event)
            else:
                current.fault_events.append(event)
            continue
        if current is None:
            continue
        if event.event_type == "client_reregistration":
            current.recovery_attempt_events.append(event)
        elif event.event_type == "port_active":
            current.recovery_confirmation_events.append(event)

    completed.extend(current_by_entity.values())
    return tuple(sorted(completed, key=lambda item: item.fault_events[0].line))


def _attach_rdma_port_lifecycle_episodes(
    lines: Sequence[LogLine],
    episodes: Sequence[FailureEpisode],
    progress: ProgressFacts,
    context_windows: Sequence[ContextWindow],
) -> list[FailureEpisode]:
    lifecycles = _build_rdma_port_lifecycles(
        _collect_rdma_port_lifecycle_events(lines),
        progress,
    )
    if not lifecycles:
        return list(episodes)

    result = list(episodes)
    for lifecycle in lifecycles:
        fault_lines = tuple(event.line for event in lifecycle.fault_events)
        attempt_lines = tuple(event.line for event in lifecycle.recovery_attempt_events)
        confirmation_lines = tuple(event.line for event in lifecycle.recovery_confirmation_events)
        first_fault = lifecycle.fault_events[0]
        prior_progress = _nearest_prior_progress_marker(progress, first_fault.line)
        progress_after = _first_progress_after(progress, prior_progress, first_fault.line)
        lifecycle_status = (
            FaultOutcome.RECOVERED.value
            if confirmation_lines
            else (
                FaultOutcome.PROGRESSED_AFTER.value
                if progress_after is not None
                else FaultOutcome.UNRESOLVED.value
            )
        )

        if lifecycle_status in {
            FaultOutcome.RECOVERED.value,
            FaultOutcome.PROGRESSED_AFTER.value,
        }:
            result = [
                _remove_recovered_lifecycle_from_episode(episode, fault_lines) for episode in result
            ]
            result.append(
                _standalone_rdma_port_lifecycle_episode(
                    lifecycle,
                    lifecycle_status=lifecycle_status,
                    prior_progress=prior_progress,
                    progress_after=progress_after,
                    context_windows=context_windows,
                    episode_id="pending",
                )
            )
            continue

        target_index = next(
            (
                index
                for index, episode in enumerate(result)
                if set(fault_lines).intersection(_episode_evidence_lines(episode))
            ),
            None,
        )
        if target_index is None:
            result.append(
                _standalone_rdma_port_lifecycle_episode(
                    lifecycle,
                    lifecycle_status=lifecycle_status,
                    prior_progress=prior_progress,
                    progress_after=progress_after,
                    context_windows=context_windows,
                    episode_id="pending",
                )
            )
            continue

        episode = result[target_index]
        result[target_index] = replace(
            episode,
            start_line=min(episode.start_line, fault_lines[0]),
            lifecycle_family="rdma_port",
            lifecycle_source_dialects=tuple(
                sorted(
                    {
                        *episode.lifecycle_source_dialects,
                        *(event.source_dialect for event in lifecycle.fault_events),
                    }
                )
            ),
            lifecycle_entities=tuple(
                sorted({*episode.lifecycle_entities, first_fault.entity_label})
            ),
            lifecycle_fault_lines=tuple(sorted({*episode.lifecycle_fault_lines, *fault_lines})),
            recovery_attempt_lines=tuple(sorted({*episode.recovery_attempt_lines, *attempt_lines})),
            recovery_confirmation_lines=tuple(
                sorted({*episode.recovery_confirmation_lines, *confirmation_lines})
            ),
            reason=f"{episode.reason}; unrecovered NCCL RDMA port error precedes terminal failure",
        )

    ordered = sorted(result, key=lambda episode: (episode.start_line, episode.end_line))
    return [
        replace(episode, episode_id=f"fe-{index}") for index, episode in enumerate(ordered, start=1)
    ]


def _remove_recovered_lifecycle_from_episode(
    episode: FailureEpisode,
    fault_lines: Sequence[int],
) -> FailureEpisode:
    fault_line_set = set(fault_lines)
    remaining_precursors = tuple(
        line_no for line_no in episode.precursor_lines if line_no not in fault_line_set
    )
    if episode.identity_anchor_line not in fault_line_set:
        return replace(episode, precursor_lines=remaining_precursors)
    return replace(
        episode,
        precursor_lines=remaining_precursors,
        identity_anchor_line=episode.terminal_exception_line,
        identity_anchor_reason=_IDENTITY_REASON_TERMINAL,
    )


def _standalone_rdma_port_lifecycle_episode(
    lifecycle: _RdmaPortLifecycle,
    *,
    lifecycle_status: str,
    prior_progress: ProgressMarker | None,
    progress_after: ProgressMarker | None,
    context_windows: Sequence[ContextWindow],
    episode_id: str,
) -> FailureEpisode:
    fault_lines = tuple(event.line for event in lifecycle.fault_events)
    attempt_lines = tuple(event.line for event in lifecycle.recovery_attempt_events)
    confirmation_lines = tuple(event.line for event in lifecycle.recovery_confirmation_events)
    first_fault = lifecycle.fault_events[0]
    episode_lines = (*fault_lines, *attempt_lines, *confirmation_lines)
    if progress_after is not None:
        episode_lines = (*episode_lines, progress_after.line)
    end_line = max(episode_lines)
    reason = (
        "matching NCCL RDMA port-active event confirms same-port recovery"
        if lifecycle_status == FaultOutcome.RECOVERED.value
        else (
            "completed job progress observed after NCCL RDMA port error"
            if lifecycle_status == FaultOutcome.PROGRESSED_AFTER.value
            else "NCCL RDMA port error remains unresolved at the current log boundary"
        )
    )
    return FailureEpisode(
        episode_id=episode_id,
        status=lifecycle_status,
        start_line=fault_lines[0],
        end_line=end_line,
        first_exception_line=fault_lines[0],
        terminal_exception_line=None,
        terminal_exception_quote=None,
        terminal_exception_causal_role_hint=CausalRole.UNKNOWN.value,
        lifecycle_family="rdma_port",
        lifecycle_source_dialects=tuple(
            sorted({event.source_dialect for event in lifecycle.fault_events})
        ),
        lifecycle_entities=(first_fault.entity_label,),
        lifecycle_fault_lines=fault_lines,
        recovery_attempt_lines=attempt_lines,
        recovery_confirmation_lines=confirmation_lines,
        precursor_lines=fault_lines[1:],
        identity_anchor_line=fault_lines[0],
        identity_anchor_reason=_IDENTITY_REASON_RDMA_PORT_LIFECYCLE,
        exception_rank=first_fault.rank,
        exception_node=first_fault.node,
        last_progress_before=prior_progress,
        first_progress_after=progress_after,
        context_window_ids=_context_window_ids_for_episode(
            context_windows,
            fault_lines[0],
            end_line,
        ),
        reason=reason,
    )


def _consolidate_failure_episodes(
    lines: Sequence[LogLine],
    episodes: Sequence[FailureEpisode],
    progress: ProgressFacts,
    distributed_failure_incidents: Sequence[DistributedFailureIncident],
) -> list[FailureEpisode]:
    if len(episodes) < 2:
        return list(episodes)

    groups: list[list[tuple[FailureEpisode, str | None]]] = []
    current: list[tuple[FailureEpisode, str | None]] = [(episodes[0], None)]
    for episode in episodes[1:]:
        previous = current[-1][0]
        relation = _episode_relation(
            lines,
            previous,
            episode,
            progress,
            distributed_failure_incidents,
        )
        if relation is None:
            groups.append(current)
            current = [(episode, None)]
        else:
            current.append((episode, relation))
    groups.append(current)

    consolidated: list[FailureEpisode] = []
    for group in groups:
        members = [item[0] for item in group]
        if len(members) == 1:
            consolidated.append(members[0])
            continue

        duplicate_lines = {
            previous.terminal_exception_line
            for previous, current_item in zip(members, group[1:])
            if current_item[1] == "serialized_duplicate"
            and previous.terminal_exception_line is not None
        }
        duplicate_lines.update(
            member.terminal_exception_line
            for member, relation in group
            if relation in {"distributed_fanout", "duplicate_rendering"}
            and member.terminal_exception_line is not None
        )
        wrapper_lines = {
            member.terminal_exception_line
            for member, relation in group
            if relation in {"outer_wrapper", "teardown_follow_on"}
            and member.terminal_exception_line is not None
        }
        causal = next(
            (
                member
                for member in members
                if member.terminal_exception_line not in duplicate_lines
                and member.terminal_exception_line not in wrapper_lines
            ),
            members[0],
        )
        downstream = min(
            (
                member.first_downstream_cascade
                for member in members
                if member.first_downstream_cascade is not None
                and member.first_downstream_cascade.line is not None
            ),
            key=lambda item: item.line or 0,
            default=None,
        )
        context_ids = tuple(
            dict.fromkeys(
                window_id for member in members for window_id in member.context_window_ids
            )
        )
        relations = {relation for _, relation in group if relation is not None}
        if relations.issubset({"distributed_fanout", "distributed_timeout_wave"}):
            reason = (
                "consolidated distributed timeout wave; earliest observed terminal "
                f"timeout at line {causal.terminal_exception_line}"
            )
        else:
            reason = (
                "consolidated exception chain; canonical causal exception at "
                f"line {causal.terminal_exception_line}"
            )
        consolidated.append(
            FailureEpisode(
                episode_id=f"fe-{len(consolidated) + 1}",
                status=(
                    FaultOutcome.PROGRESSED_AFTER.value
                    if any(member.first_progress_after is not None for member in members)
                    else causal.status
                ),
                start_line=min(member.start_line for member in members),
                end_line=max(member.end_line for member in members),
                first_exception_line=min(member.first_exception_line for member in members),
                terminal_exception_line=causal.terminal_exception_line,
                terminal_exception_quote=causal.terminal_exception_quote,
                terminal_exception_iteration=causal.terminal_exception_iteration,
                terminal_exception_causal_role_hint=(causal.terminal_exception_causal_role_hint),
                precursor_lines=tuple(
                    dict.fromkeys(
                        line_no for member in members for line_no in member.precursor_lines
                    )
                ),
                identity_anchor_line=causal.identity_anchor_line,
                identity_anchor_reason=causal.identity_anchor_reason,
                exception_chain_lines=tuple(
                    member.terminal_exception_line
                    for member in members
                    if member.terminal_exception_line is not None
                ),
                duplicate_rendering_lines=tuple(sorted(duplicate_lines)),
                wrapper_exception_lines=tuple(sorted(wrapper_lines)),
                exception_rank=causal.exception_rank,
                exception_node=causal.exception_node,
                exception_gpu=causal.exception_gpu,
                last_progress_before=causal.last_progress_before,
                first_progress_after=min(
                    (
                        member.first_progress_after
                        for member in members
                        if member.first_progress_after is not None
                    ),
                    key=lambda marker: marker.line,
                    default=None,
                ),
                first_teardown_line=_minimum_optional(
                    member.first_teardown_line for member in members
                ),
                first_process_termination_line=_minimum_optional(
                    member.first_process_termination_line for member in members
                ),
                first_scheduler_cancel_line=_minimum_optional(
                    member.first_scheduler_cancel_line for member in members
                ),
                first_downstream_cascade=downstream,
                context_window_ids=context_ids,
                reason=reason,
            )
        )
    return consolidated


def _episode_relation(
    lines: Sequence[LogLine],
    previous: FailureEpisode,
    current: FailureEpisode,
    progress: ProgressFacts,
    distributed_failure_incidents: Sequence[DistributedFailureIncident],
) -> str | None:
    previous_terminal = previous.terminal_exception_line or previous.start_line
    current_start = current.start_line
    if current_start <= previous_terminal:
        return None
    if any(previous_terminal < line_no < current_start for line_no in progress.progress_lines):
        return None
    current_terminal = current.terminal_exception_line or current.start_line
    if any(
        previous_terminal in incident.member_event_lines
        and current_terminal in incident.member_event_lines
        for incident in distributed_failure_incidents
    ):
        return "distributed_fanout"
    previous_watchdog = _WATCHDOG_EXCEPTION_RE.search(previous.terminal_exception_quote or "")
    current_watchdog = _WATCHDOG_EXCEPTION_RE.search(current.terminal_exception_quote or "")
    if (
        previous_watchdog is not None
        and current_watchdog is not None
        and normalized_pattern(previous_watchdog.group("message"))
        == normalized_pattern(current_watchdog.group("message"))
        and previous.exception_rank == current.exception_rank
    ):
        return "duplicate_rendering"
    previous_operation = _timed_operation_identity(previous.terminal_exception_quote)
    current_operation = _timed_operation_identity(current.terminal_exception_quote)
    if previous_operation is not None and previous_operation == current_operation:
        return "distributed_fanout"
    if (
        previous_operation is not None
        and current_operation is not None
        and _same_timeout_detection_wave(
            previous.terminal_exception_quote,
            current.terminal_exception_quote,
        )
    ):
        return "distributed_timeout_wave"
    prior_terminal_markers = (
        previous.first_teardown_line,
        previous.first_process_termination_line,
        previous.first_scheduler_cancel_line,
    )
    if current.terminal_exception_causal_role_hint == CausalRole.TEARDOWN.value:
        if (
            previous.terminal_exception_causal_role_hint == CausalRole.TEARDOWN.value
            or current_start <= previous.end_line
            or any(
                marker is not None and marker < current_start for marker in prior_terminal_markers
            )
        ):
            return "teardown_follow_on"
    between = lines[previous_terminal:current_start]
    if any(_EXCEPTION_CHAIN_RE.search(item.text) for item in between):
        return "outer_wrapper"
    if (
        current_start - previous.start_line <= 10
        and _serialized_traceback(previous.terminal_exception_quote)
        and previous.exception_rank == current.exception_rank
    ):
        return "serialized_duplicate"
    return None


def _same_timeout_detection_wave(first: str | None, second: str | None) -> bool:
    if not first or not second:
        return False
    first_time = _time_of_day_seconds(first)
    second_time = _time_of_day_seconds(second)
    if first_time is None or second_time is None:
        return False
    first_timeout = _configured_timeout_seconds(first)
    second_timeout = _configured_timeout_seconds(second)
    if (
        first_timeout is not None
        and second_timeout is not None
        and abs(first_timeout - second_timeout) > 1.0
    ):
        return False
    tolerance = _distributed_timeout_wave_tolerance(first_timeout, second_timeout)
    return _time_of_day_distance(first_time, second_time) <= tolerance


def _timed_operation_identity(text: str | None) -> tuple[tuple[str, str], ...] | None:
    fields = _timed_operation_fields(text)
    if fields is None:
        return None
    return tuple((name, fields[name]) for name in ("seqnum", "optype"))


def _timed_operation_fields(text: str | None) -> dict[str, str] | None:
    if not text or not _TERMINAL_OPERATION_TIMEOUT_RE.search(text):
        return None
    fields = {
        match.group("name").lower(): match.group("value").lower()
        for match in _TIMED_OPERATION_FIELD_RE.finditer(text)
    }
    if not {"seqnum", "optype"}.issubset(fields):
        return None
    return fields


def _timed_operation_event(item: LogLine) -> _TimedOperationEvent | None:
    fields = _timed_operation_fields(item.text)
    if fields is None:
        return None
    return _TimedOperationEvent(
        line=item.line,
        text=item.text,
        timestamp_seconds=_time_of_day_seconds(item.text),
        timestamp_text=_time_of_day_text(item.text),
        configured_timeout_seconds=_configured_timeout_seconds(item.text),
        sequence_number=fields["seqnum"],
        operation_type=fields["optype"].lstrip("_"),
        rank=extract_rank(item.text),
    )


def _build_distributed_failure_incidents(
    lines: Sequence[LogLine],
    progress: ProgressFacts,
    observations: Sequence[_RegistryObservation],
) -> list[DistributedFailureIncident]:
    incidents = _build_collective_timeout_incidents(lines, progress)
    incidents.extend(
        _build_distributed_exception_fanout_incidents(
            lines,
            progress,
            observations,
            first_incident_number=len(incidents) + 1,
            excluded_lines={
                line_no for incident in incidents for line_no in incident.member_event_lines
            },
        )
    )
    return incidents


def _build_collective_timeout_incidents(
    lines: Sequence[LogLine],
    progress: ProgressFacts,
) -> list[DistributedFailureIncident]:
    if isinstance(lines, L0ObservationAccumulator):
        events = list(lines.timed_operation_events)
    else:
        events = [event for item in lines if (event := _timed_operation_event(item)) is not None]
    if not events:
        return []

    groups = _group_distributed_timeout_waves(events, progress)

    incidents: list[DistributedFailureIncident] = []
    for group in groups:
        primary = min(group, key=lambda event: event.line)
        last_progress = _nearest_prior_progress_marker(progress, primary.line)
        first_detection = min(
            (event for event in group if event.timestamp_seconds is not None),
            key=lambda event: event.timestamp_seconds or 0.0,
            default=primary,
        )
        configured_timeout = _common_configured_timeout(group)
        seconds_since_progress = _elapsed_time_of_day(
            last_progress.timestamp if last_progress is not None else None,
            first_detection.text,
        )
        detection_lag = (
            max(0.0, seconds_since_progress - configured_timeout)
            if seconds_since_progress is not None and configured_timeout is not None
            else None
        )
        phase = _incident_phase_for_line(primary.line, primary.text, progress)
        operation_signatures = tuple(
            sorted(
                {f"optype={event.operation_type},seqnum={event.sequence_number}" for event in group}
            )
        )
        operation_types = tuple(sorted({event.operation_type for event in group}))
        ranks = tuple(
            sorted(
                {event.rank for event in group if event.rank is not None},
                key=_rank_sort_key,
            )
        )
        later_progress = _first_progress_after(
            progress, last_progress, max(event.line for event in group)
        )
        status = (
            FaultOutcome.PROGRESSED_AFTER.value
            if later_progress is not None
            else FaultOutcome.TERMINAL.value
        )
        history_fingerprint = fingerprint_for(
            "distributed_incident",
            ["collective_operation_timeout", phase or "unknown_phase"],
        )
        incidents.append(
            DistributedFailureIncident(
                incident_id=f"di-{len(incidents) + 1}",
                incident_kind=DistributedIncidentKind.DISTRIBUTED_MECHANISM.value,
                incident_type="distributed_collective_timeout_wave",
                status=status,
                first_observed_line=min(event.line for event in group),
                last_observed_line=max(event.line for event in group),
                primary_observed_line=primary.line,
                primary_observed_quote=primary.text,
                member_event_lines=tuple(event.line for event in group),
                sample_lines=_distributed_incident_sample_lines(group),
                event_count=len(group),
                unique_operation_count=len(operation_signatures),
                operation_types=operation_types,
                operation_signatures=operation_signatures,
                observed_rank_count=len(ranks),
                rank_spread=ranks[:MAX_DISTRIBUTED_INCIDENT_RANK_SAMPLES],
                process_group_types=_process_group_types_for_wave(lines, group),
                phase=phase,
                configured_timeout_seconds=configured_timeout,
                last_progress_line=(last_progress.line if last_progress is not None else None),
                last_progress_timestamp=(
                    last_progress.timestamp if last_progress is not None else None
                ),
                first_detection_timestamp=first_detection.timestamp_text,
                seconds_since_last_progress=_rounded_seconds(seconds_since_progress),
                detection_lag_seconds=_rounded_seconds(detection_lag),
                history_fingerprint=history_fingerprint,
            )
        )
    return incidents


def _build_distributed_exception_fanout_incidents(
    lines: Sequence[LogLine],
    progress: ProgressFacts,
    observations: Sequence[_RegistryObservation],
    *,
    first_incident_number: int,
    excluded_lines: set[int],
) -> list[DistributedFailureIncident]:
    grouped: OrderedDict[tuple[str, str], dict[int, _RegistryObservation]] = OrderedDict()
    for observation in observations:
        if (
            observation.registry_id != "observed_exception"
            or observation.line in excluded_lines
            or observation.rank is None
        ):
            continue
        text = observation.quote
        if not _EXCEPTION_SUMMARY_RE.search(text):
            continue
        prior_progress = _nearest_prior_progress_marker(progress, observation.line)
        progress_segment = str(prior_progress.line if prior_progress is not None else 0)
        grouped.setdefault(
            (progress_segment, observation.normalized_shape),
            {},
        )[observation.line] = observation

    incidents: list[DistributedFailureIncident] = []
    for (_, pattern), by_line in grouped.items():
        members = [by_line[line_no] for line_no in sorted(by_line)]
        ranks = tuple(
            sorted(
                {member.rank for member in members if member.rank is not None},
                key=_rank_sort_key,
            )
        )
        if len(members) < 2 or len(ranks) < 2:
            continue
        primary = members[0]
        primary_line = primary.line or 0
        last_line = members[-1].line or primary_line
        last_progress = _nearest_prior_progress_marker(progress, primary_line)
        later_progress = _first_progress_after(progress, last_progress, last_line)
        primary_text = primary.quote or _text_for_line(lines, primary_line) or primary.signature
        exception_match = _EXCEPTION_SUMMARY_RE.search(primary_text)
        exception_type = (
            exception_match.group(0).rstrip(":") if exception_match is not None else "exception"
        )
        history_fingerprint, _ = _registry_observation_fingerprint(lines, primary)
        incidents.append(
            DistributedFailureIncident(
                incident_id=f"di-{first_incident_number + len(incidents)}",
                incident_kind=DistributedIncidentKind.DISTRIBUTED_FANOUT.value,
                incident_type="distributed_exception_fanout",
                status=(
                    FaultOutcome.PROGRESSED_AFTER.value
                    if later_progress is not None
                    else FaultOutcome.TERMINAL.value
                ),
                first_observed_line=primary_line,
                last_observed_line=last_line,
                primary_observed_line=primary_line,
                primary_observed_quote=primary_text,
                member_event_lines=tuple(
                    member.line for member in members if member.line is not None
                ),
                sample_lines=_sample_line_numbers(
                    tuple(member.line for member in members if member.line is not None),
                    MAX_DISTRIBUTED_INCIDENT_SAMPLE_LINES,
                ),
                event_count=len(members),
                unique_operation_count=1,
                operation_types=(exception_type,),
                operation_signatures=(pattern,),
                observed_rank_count=len(ranks),
                rank_spread=ranks[:MAX_DISTRIBUTED_INCIDENT_RANK_SAMPLES],
                phase=primary.phase
                or _incident_phase_for_line(
                    primary_line,
                    primary_text,
                    progress,
                ),
                last_progress_line=(last_progress.line if last_progress is not None else None),
                last_progress_timestamp=(
                    last_progress.timestamp if last_progress is not None else None
                ),
                history_fingerprint=history_fingerprint,
                history_fingerprint_source="l0_distributed_exception_fanout",
                root_cause_status=AssessmentStatus.UNKNOWN.value,
                interpretation="same_attempt_rank_fanout_not_cross_cycle_recurrence",
            )
        )
    return incidents


def _group_distributed_timeout_waves(
    events: Sequence[_TimedOperationEvent],
    progress: ProgressFacts,
) -> list[list[_TimedOperationEvent]]:
    progress_lines = tuple(sorted((*progress.progress_lines, *progress.checkpoint_lines)))
    groups: list[list[_TimedOperationEvent]] = []
    current_wave = _DistributedTimeoutWave.start(events[0])
    for event in events[1:]:
        if _timeout_event_belongs_to_wave(current_wave, event, progress_lines):
            current_wave.append(event)
            continue
        groups.append(current_wave.events)
        current_wave = _DistributedTimeoutWave.start(event)
    groups.append(current_wave.events)
    return groups


def _timeout_event_belongs_to_wave(
    current_wave: _DistributedTimeoutWave,
    current: _TimedOperationEvent,
    progress_lines: Sequence[int],
) -> bool:
    next_progress_index = bisect_right(progress_lines, current_wave.previous_line)
    if (
        next_progress_index < len(progress_lines)
        and progress_lines[next_progress_index] < current.line
    ):
        return False
    if (
        current_wave.first_configured_timeout_seconds is not None
        and current.configured_timeout_seconds is not None
        and abs(current_wave.first_configured_timeout_seconds - current.configured_timeout_seconds)
        > 1.0
    ):
        return False
    if current_wave.timestamp_seconds and current.timestamp_seconds is not None:
        tolerance = _distributed_timeout_wave_tolerance(
            current_wave.minimum_configured_timeout_seconds,
            current.configured_timeout_seconds,
        )
        return (
            _nearest_time_of_day_distance(
                current_wave.timestamp_seconds,
                current.timestamp_seconds,
            )
            <= tolerance
        )
    return current.line - current_wave.previous_line <= 1000


def _common_configured_timeout(events: Sequence[_TimedOperationEvent]) -> float | None:
    counts: dict[float, int] = defaultdict(int)
    for event in events:
        if event.configured_timeout_seconds is not None:
            counts[event.configured_timeout_seconds] += 1
    if not counts:
        return None
    return max(counts, key=lambda timeout: (counts[timeout], -timeout))


def _distributed_incident_sample_lines(
    events: Sequence[_TimedOperationEvent],
) -> tuple[int, ...]:
    selected: list[int] = []
    seen_signatures: set[tuple[str, str]] = set()
    for event in events:
        signature = (event.operation_type, event.sequence_number)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        selected.append(event.line)
    for line_no in (events[0].line, events[-1].line):
        if line_no not in selected:
            selected.append(line_no)
    return tuple(sorted(selected)[:MAX_DISTRIBUTED_INCIDENT_SAMPLE_LINES])


def _sample_line_numbers(line_numbers: Sequence[int], limit: int) -> tuple[int, ...]:
    ordered = tuple(sorted(dict.fromkeys(line_numbers)))
    if len(ordered) <= limit:
        return ordered
    head_count = max(1, limit - 1)
    return (*ordered[:head_count], ordered[-1])


def _process_group_types_for_wave(
    lines: Sequence[LogLine],
    events: Sequence[_TimedOperationEvent],
) -> tuple[str, ...]:
    event_times = sorted(
        event.timestamp_seconds for event in events if event.timestamp_seconds is not None
    )
    if not event_times:
        return ()
    tolerance = _distributed_timeout_wave_tolerance(
        *(event.configured_timeout_seconds for event in events)
    )
    lower_line = max(1, min(event.line for event in events) - 100)
    upper_line = min(len(lines), max(event.line for event in events) + 500)
    group_types: set[str] = set()
    for item in lines[lower_line - 1 : upper_line]:
        match = _PROCESS_GROUP_TYPE_RE.search(item.text)
        timestamp = _time_of_day_seconds(item.text)
        if match is None or timestamp is None:
            continue
        if _nearest_time_of_day_distance(event_times, timestamp) > tolerance:
            continue
        group_types.add(match.group("group_type").lower())
    return tuple(sorted(group_types))


def _apply_distributed_incident_identity(
    primary: FailureEvidence | None,
    incidents: Sequence[DistributedFailureIncident],
) -> FailureEvidence | None:
    if primary is None or primary.line is None:
        return primary
    for incident in incidents:
        if primary.line not in incident.member_event_lines:
            continue
        return replace(
            primary,
            root_fingerprint=incident.history_fingerprint,
            root_fingerprint_source=incident.history_fingerprint_source,
        )
    return primary


def _incident_phase_for_line(
    line_no: int,
    text: str,
    progress: ProgressFacts,
) -> str | None:
    prior_setup = [marker for marker in progress.setup_markers if marker.line <= line_no]
    prior_progress = [marker for marker in progress.progress_markers if marker.line <= line_no]
    if prior_setup:
        latest_setup = max(prior_setup, key=lambda marker: marker.line)
        latest_progress_line = max(
            (marker.line for marker in prior_progress),
            default=0,
        )
        if latest_setup.line > latest_progress_line:
            return latest_setup.marker_type
    return _phase_for_line(line_no, text, progress)


def _time_of_day_text(text: str) -> str | None:
    match = _TIME_OF_DAY_RE.search(text)
    return match.group(0) if match is not None else None


def _elapsed_time_of_day(start: str | None, end_text: str | None) -> float | None:
    if not start or not end_text:
        return None
    start_seconds = _time_of_day_seconds(start)
    end_seconds = _time_of_day_seconds(end_text)
    if start_seconds is None or end_seconds is None:
        return None
    elapsed = end_seconds - start_seconds
    if elapsed < 0:
        elapsed += 24 * 60 * 60
    return elapsed


def _time_of_day_distance(first: float, second: float) -> float:
    distance = abs(first - second)
    return min(distance, 24 * 60 * 60 - distance)


def _nearest_time_of_day_distance(
    sorted_reference_times: Sequence[float],
    target: float,
) -> float:
    insertion_index = bisect_left(sorted_reference_times, target)
    following = sorted_reference_times[insertion_index % len(sorted_reference_times)]
    preceding = sorted_reference_times[(insertion_index - 1) % len(sorted_reference_times)]
    return min(
        _time_of_day_distance(preceding, target),
        _time_of_day_distance(following, target),
    )


def _distributed_timeout_wave_tolerance(*timeouts: float | None) -> float:
    configured = [timeout for timeout in timeouts if timeout is not None]
    if not configured:
        return DISTRIBUTED_TIMEOUT_WAVE_SECONDS
    return max(
        DISTRIBUTED_TIMEOUT_WAVE_SECONDS,
        min(MAX_DISTRIBUTED_TIMEOUT_WAVE_SECONDS, min(configured) * 0.1),
    )


def _rounded_seconds(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


def _rank_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def _attach_timeout_aligned_precursors(
    lines: Sequence[LogLine],
    episodes: Sequence[FailureEpisode],
    high_signal_lines: Sequence[int],
    progress: ProgressFacts,
) -> list[FailureEpisode]:
    text_by_line = _line_text_map(lines, high_signal_lines)
    result: list[FailureEpisode] = []
    for episode in episodes:
        terminal_line = episode.terminal_exception_line
        terminal_text = episode.terminal_exception_quote or ""
        timeout_seconds = _configured_timeout_seconds(terminal_text)
        terminal_time = _time_of_day_seconds(terminal_text)
        if terminal_line is None or timeout_seconds is None or terminal_time is None:
            result.append(
                replace(
                    episode,
                    identity_anchor_line=episode.identity_anchor_line or terminal_line,
                    identity_anchor_reason=(
                        episode.identity_anchor_reason or _IDENTITY_REASON_TERMINAL
                    ),
                )
            )
            continue

        last_progress_line = (
            episode.last_progress_before.line if episode.last_progress_before is not None else 0
        )
        precursor_lines: list[int] = []
        for line_no in high_signal_lines:
            if not last_progress_line < line_no < terminal_line:
                continue
            candidate_text = text_by_line.get(line_no, "")
            if (
                _TERMINAL_OPERATION_TIMEOUT_RE.search(candidate_text)
                or _TRACEBACK_RE.search(candidate_text)
                or _CLEANUP_FRAME_RE.search(candidate_text)
                or retry_lifecycle_blocks_primary(classify_retry_lifecycle(candidate_text))
            ):
                continue
            candidate_time = _time_of_day_seconds(candidate_text)
            if candidate_time is None:
                continue
            elapsed = terminal_time - candidate_time
            if elapsed < 0:
                elapsed += 24 * 60 * 60
            tolerance = max(5.0, min(60.0, timeout_seconds * 0.1))
            if abs(elapsed - timeout_seconds) <= tolerance:
                precursor_lines.append(line_no)

        if precursor_lines:
            identity_anchor_line = min(precursor_lines)
            identity_anchor_reason = _IDENTITY_REASON_TIMEOUT_PRECURSOR
        else:
            identity_anchor_line = episode.identity_anchor_line or terminal_line
            identity_anchor_reason = episode.identity_anchor_reason or _IDENTITY_REASON_TERMINAL
        result.append(
            replace(
                episode,
                precursor_lines=tuple(dict.fromkeys((*episode.precursor_lines, *precursor_lines))),
                identity_anchor_line=identity_anchor_line,
                identity_anchor_reason=identity_anchor_reason,
            )
        )
    return result


def _attach_nearby_high_signal_precursors(
    lines: Sequence[LogLine],
    episodes: Sequence[FailureEpisode],
    high_signal_lines: Sequence[int],
    progress: ProgressFacts,
) -> list[FailureEpisode]:
    """Attach a nearby observed error that explains a following traceback or wrapper."""

    text_by_line = _line_text_map(lines, high_signal_lines)
    result: list[FailureEpisode] = []
    for episode in episodes:
        if episode.precursor_lines:
            result.append(episode)
            continue
        lower_bound = max(
            episode.start_line - NEARBY_EPISODE_PRECURSOR_LINES,
            (episode.last_progress_before.line + 1) if episode.last_progress_before else 1,
        )
        candidates = [
            line_no
            for line_no in high_signal_lines
            if lower_bound <= line_no < episode.start_line
            and _terminal_episode_priority(text_by_line.get(line_no, "")) == 0
            and _high_signal_priority(text_by_line.get(line_no, "")) >= 70
            and _SPECIFIC_FAILURE_CUE_RE.search(text_by_line.get(line_no, ""))
            and not _FAILURE_ANNOUNCEMENT_RE.search(text_by_line.get(line_no, ""))
            and not _CLEANUP_FRAME_RE.search(text_by_line.get(line_no, ""))
            and not retry_lifecycle_blocks_primary(
                classify_retry_lifecycle(text_by_line.get(line_no, ""))
            )
            and not any(
                line_no < progress_line < episode.start_line
                for progress_line in (*progress.progress_lines, *progress.checkpoint_lines)
            )
        ]
        if not candidates:
            result.append(episode)
            continue
        identity_anchor_line = min(candidates)
        result.append(
            replace(
                episode,
                precursor_lines=tuple(dict.fromkeys((*episode.precursor_lines, *candidates))),
                identity_anchor_line=identity_anchor_line,
                identity_anchor_reason=_IDENTITY_REASON_NEARBY_PRECURSOR,
            )
        )
    return result


def _attach_cause_confirmations(
    lines: Sequence[LogLine],
    episodes: Sequence[FailureEpisode],
    confirmations: Sequence[FailureEvidence],
    context_windows: Sequence[ContextWindow],
) -> list[FailureEpisode]:
    if not episodes or not confirmations:
        return list(episodes)

    assigned: dict[int, list[FailureEvidence]] = defaultdict(list)
    for confirmation in sorted(confirmations, key=_failure_evidence_order_key):
        # Where this sits in the log's ordering: its own line, or for a record
        # read from beside the log, the position its clock puts it at.
        # Skipping the latter is how a bare "Killed" in the log loses the
        # scheduler's count of oom_kill events that explains it - which is one
        # of the two surfaces host OOM is recognised by.
        position = confirmation.line if confirmation.line is not None else confirmation.order_line
        if position is None:
            continue
        eligible = [
            (index, episode)
            for index, episode in enumerate(episodes)
            if episode.start_line <= position
            and (
                episode.first_progress_after is None or episode.first_progress_after.line > position
            )
        ]
        if not eligible:
            continue
        termination_episodes = [
            item
            for item in eligible
            if _BARE_PROCESS_KILLED_RE.search(item[1].terminal_exception_quote or "")
            or _UNHANDLED_CUDA_ERROR_RE.search(item[1].terminal_exception_quote or "")
            or (
                item[1].first_process_termination_line is not None
                and item[1].first_process_termination_line <= position
            )
        ]
        if not termination_episodes:
            continue
        selected_index, _ = max(termination_episodes, key=lambda item: item[1].start_line)
        assigned[selected_index].append(confirmation)

    result: list[FailureEpisode] = []
    for index, episode in enumerate(episodes):
        sampled = _sample_cause_confirmations(assigned.get(index, ()))
        if not sampled:
            result.append(episode)
            continue
        # Only the confirmations that are in this log can extend its span,
        # pull in a context window or anchor an identity. One read from
        # beside it has no line here, and the position used to reach this
        # episode is an ordering, not a place in the text: resolving an
        # identity through it would read whatever the run happened to write
        # there.
        confirmation_lines = tuple(item.line for item in sampled if item.line is not None)
        context_ids = list(episode.context_window_ids)
        for line_no in confirmation_lines:
            for window_id in _context_window_ids_for_line(context_windows, line_no):
                if window_id not in context_ids:
                    context_ids.append(window_id)
        promote_confirmation = bool(confirmation_lines) and _episode_identity_is_cause_unknown(
            lines, episode
        )
        result.append(
            replace(
                episode,
                end_line=(
                    max(episode.end_line, *confirmation_lines)
                    if confirmation_lines
                    else episode.end_line
                ),
                identity_anchor_line=(
                    confirmation_lines[0] if promote_confirmation else episode.identity_anchor_line
                ),
                identity_anchor_reason=(
                    _IDENTITY_REASON_CAUSE_CONFIRMATION
                    if promote_confirmation
                    else episode.identity_anchor_reason
                ),
                cause_confirmations=sampled,
                context_window_ids=tuple(context_ids),
            )
        )
    return result


def _episode_identity_is_cause_unknown(
    lines: Sequence[LogLine],
    episode: FailureEpisode,
) -> bool:
    """Whether a linked cause confirmation may replace the current identity."""

    if episode.identity_anchor_reason in {
        _IDENTITY_REASON_TIMEOUT_PRECURSOR,
        _IDENTITY_REASON_NEARBY_PRECURSOR,
    }:
        return False

    identity_line = episode.identity_anchor_line or episode.terminal_exception_line
    identity_text = _text_for_line(lines, identity_line) if identity_line is not None else ""
    if _BARE_PROCESS_KILLED_RE.search(identity_text):
        return True
    # "unhandled cuda error" states outright that the operation does not know
    # what failed. A linked confirmation is strictly more informative, so it
    # may take the identity - as the oom_kill record does for a bare "Killed".
    if _UNHANDLED_CUDA_ERROR_RE.search(identity_text):
        return True
    if not _PROCESS_TERMINATION_RE.search(identity_text):
        return False
    return not any(
        pattern.search(identity_text)
        for pattern in (
            _EXCEPTION_SUMMARY_RE,
            _WATCHDOG_EXCEPTION_RE,
            _CUDA_RUNTIME_STATUS_RE,
            _TERMINAL_OPERATION_TIMEOUT_RE,
            _SPECIFIC_FAILURE_CUE_RE,
            _CONCRETE_TERMINATION_RE,
        )
    )


def _sample_cause_confirmations(
    confirmations: Sequence[FailureEvidence],
) -> tuple[FailureEvidence, ...]:
    if len(confirmations) <= 3:
        return tuple(confirmations)
    return tuple((*confirmations[:2], confirmations[-1]))


def _configured_timeout_seconds(text: str) -> float | None:
    match = _TIMEOUT_MS_RE.search(text)
    if match is None:
        return None
    return int(match.group("milliseconds")) / 1000.0


def _time_of_day_seconds(text: str) -> float | None:
    match = _TIME_OF_DAY_RE.search(text)
    if match is None:
        return None
    fraction = match.group("fraction") or ""
    fractional_seconds = float(f"0.{fraction}") if fraction else 0.0
    return (
        int(match.group("hour")) * 3600
        + int(match.group("minute")) * 60
        + int(match.group("second"))
        + fractional_seconds
    )


def _serialized_traceback(text: str | None) -> bool:
    if not text:
        return False
    return bool(_TRACEBACK_RE.search(text) and ("\\n" in text or text.lstrip().startswith("[")))


def _minimum_optional(values: Iterable[int | None]) -> int | None:
    present = [value for value in values if value is not None]
    return min(present) if present else None


def _last_progress_marker(progress: ProgressFacts) -> ProgressMarker | None:
    markers = [*progress.progress_markers, *progress.checkpoint_markers]
    if not markers:
        return None
    return max(markers, key=lambda marker: marker.line)


def _nearest_prior_progress_marker(
    progress: ProgressFacts,
    line_no: int,
) -> ProgressMarker | None:
    markers = [
        marker
        for marker in [*progress.progress_markers, *progress.checkpoint_markers]
        if marker.line < line_no
    ]
    if not markers:
        return None
    return max(markers, key=lambda marker: marker.line)


def _terminal_episode_priority(text: str) -> int:
    if retry_lifecycle_blocks_primary(classify_retry_lifecycle(text)):
        return 0
    if _TRACEBACK_RE.search(text):
        return 100
    if _EXCEPTION_SUMMARY_RE.search(text):
        return 95
    if _WATCHDOG_EXCEPTION_RE.search(text):
        return 94
    if _CUDA_RUNTIME_STATUS_RE.search(text):
        return 94
    if _BARE_PROCESS_KILLED_RE.search(text):
        return 90
    if _TERMINAL_OPERATION_TIMEOUT_RE.search(text):
        return 80
    return 0


def _traceback_start_for_line(
    lines: Sequence[LogLine],
    line_no: int,
    *,
    lower_bound: int,
) -> int:
    if 1 <= line_no <= len(lines) and _TRACEBACK_RE.search(lines[line_no - 1].text):
        return line_no
    start_index = max(0, line_no - 41)
    end_index = max(0, line_no - 1)
    for item in reversed(lines[start_index:end_index]):
        if item.line < lower_bound:
            break
        if _TRACEBACK_RE.search(item.text):
            return item.line
    return line_no


def _terminal_exception_line(lines: Sequence[LogLine], start_line: int) -> int | None:
    ranked_traceback, ranked_terminal = _ranked_traceback_terminal_line(lines, start_line)
    if ranked_traceback:
        return ranked_terminal or start_line

    pending_retry_observed = False
    for item in lines[start_line - 1 : min(len(lines), start_line + UNRANKED_TRACEBACK_SCAN_LINES)]:
        if retry_lifecycle_blocks_primary(classify_retry_lifecycle(item.text)):
            pending_retry_observed = True
            continue
        if _EXCEPTION_SUMMARY_RE.search(item.text):
            return item.line
        if _WATCHDOG_EXCEPTION_RE.search(item.text):
            return item.line
        if _CUDA_RUNTIME_STATUS_RE.search(item.text):
            return item.line
        if item.line == start_line and _TERMINAL_OPERATION_TIMEOUT_RE.search(item.text):
            return item.line
    return None if pending_retry_observed else start_line


def _ranked_traceback_terminal_line(
    lines: Sequence[LogLine],
    start_line: int,
) -> tuple[bool, int | None]:
    """Close an interleaved traceback with its same-rank exception summary."""

    start_text = _text_for_line(lines, start_line)
    if not _TRACEBACK_RE.search(start_text):
        return False, None
    rank = extract_rank(start_text)
    if rank is None:
        return False, None

    if isinstance(lines, L0ObservationAccumulator):
        traceback_starts: Iterable[LogLine] = lines.traceback_start_lines
        exception_summaries: Iterable[LogLine] = lines.exception_summary_lines
    else:
        traceback_starts = (item for item in lines if _TRACEBACK_RE.search(item.text))
        exception_summaries = (item for item in lines if _EXCEPTION_SUMMARY_RE.search(item.text))

    next_same_rank_start = next(
        (
            item.line
            for item in traceback_starts
            if item.line > start_line and extract_rank(item.text) == rank
        ),
        None,
    )
    for item in exception_summaries:
        if item.line <= start_line:
            continue
        if next_same_rank_start is not None and item.line >= next_same_rank_start:
            break
        if extract_rank(item.text) != rank:
            continue
        if retry_lifecycle_blocks_primary(classify_retry_lifecycle(item.text)):
            continue
        return True, item.line
    return True, None


def _traceback_causal_role_hint(
    lines: Sequence[LogLine],
    start_line: int,
    terminal_line: int | None,
    *,
    hardware_fault_can_be_primary: bool = True,
) -> str:
    if terminal_line is None:
        return CausalRole.UNKNOWN.value
    if terminal_line >= start_line and _exception_is_teardown(lines, terminal_line):
        return CausalRole.TEARDOWN.value
    # The episode machinery picks the primary after the registry has, and wins,
    # so demoting the observation alone left the reset episode eligible and it
    # still outranked the hardware fault that explains it.
    terminal_text = lines[terminal_line - 1].text if 1 <= terminal_line <= len(lines) else ""
    if (
        hardware_fault_can_be_primary
        and _TRANSPORT_WAKE_EXCEPTION_RE.search(terminal_text)
        and _exception_shares_cycle_with_hardware_fault(lines, terminal_line)
    ):
        # Only a cascade where the fault can take the slot it vacates. A
        # fault outside the window, or without a terminal outcome, is not
        # something the reset can be a cascade of.
        return CausalRole.CASCADE.value
    return CausalRole.UNKNOWN.value


def _first_progress_after(
    progress: ProgressFacts,
    last_progress: ProgressMarker | None,
    line_no: int,
) -> ProgressMarker | None:
    markers = sorted(
        [*progress.progress_markers, *progress.checkpoint_markers],
        key=lambda marker: marker.line,
    )
    for marker in markers:
        if marker.line <= line_no:
            continue
        if _compatible_progress_advance(last_progress, marker):
            return marker
    return None


def _compatible_progress_advance(
    previous: ProgressMarker | None,
    candidate: ProgressMarker,
) -> bool:
    if candidate.value is None:
        return False
    if previous is None:
        return True
    if candidate.marker_type != previous.marker_type:
        return True
    if not isinstance(candidate.value, int) or not isinstance(previous.value, int):
        return candidate.value != previous.value
    return candidate.value > previous.value


def _episode_event_lines(lines: Sequence[LogLine]) -> dict[str, tuple[int, ...]]:
    if isinstance(lines, L0ObservationAccumulator):
        return {
            name: tuple(line_numbers) for name, line_numbers in lines.episode_event_lines.items()
        }

    result: dict[str, list[int]] = {
        "teardown": [],
        "process_termination": [],
        "scheduler_cancel": [],
    }
    for item in lines:
        if _TEARDOWN_RE.search(item.text):
            result["teardown"].append(item.line)
        if _PROCESS_TERMINATION_RE.search(item.text) or _BARE_PROCESS_KILLED_RE.search(item.text):
            result["process_termination"].append(item.line)
        if _SCHEDULER_CANCEL_RE.search(item.text):
            result["scheduler_cancel"].append(item.line)
    return {name: tuple(line_numbers) for name, line_numbers in result.items()}


def _first_later_line(line_numbers: Sequence[int], line_no: int) -> int | None:
    index = bisect_right(line_numbers, line_no)
    return line_numbers[index] if index < len(line_numbers) else None


def _first_at_or_after_line(line_numbers: Sequence[int], line_no: int) -> int | None:
    for candidate in line_numbers:
        if candidate >= line_no:
            return candidate
    return None


def _terminal_episode_key(text: str) -> str:
    operation = _TIMED_OPERATION_SIGNATURE_RE.search(text)
    if operation:
        return "timed_operation:" + normalized_pattern(operation.group("operation"))
    return normalized_pattern(text)


def _failure_episode_status(
    *,
    terminal_line: int | None,
    progress_after: ProgressMarker | None,
    first_teardown_line: int | None,
    first_process_termination_line: int | None,
    first_scheduler_cancel_line: int | None,
    downstream_cascade: FailureEvidence | None,
) -> str:
    if progress_after is not None:
        return FaultOutcome.PROGRESSED_AFTER.value
    if terminal_line is not None and (
        first_teardown_line is not None
        or first_process_termination_line is not None
        or first_scheduler_cancel_line is not None
        or downstream_cascade is not None
    ):
        return FaultOutcome.TERMINAL.value
    if terminal_line is not None:
        return FaultOutcome.TERMINAL.value
    return FaultOutcome.UNRESOLVED.value


def _failure_episode_reason(status: str, *, prior_progress_observed: bool) -> str:
    if status == FaultOutcome.PROGRESSED_AFTER.value:
        return "compatible application or checkpoint progress appears after the episode"
    if status == FaultOutcome.TERMINAL.value:
        prefix = (
            "terminal-looking exception after observed prior progress"
            if prior_progress_observed
            else "terminal-looking exception; no prior progress marker was observed"
        )
        return f"{prefix}, with no later compatible progress"
    return "terminal-looking exception without enough later context"


def _build_post_fault_summaries(
    lines: Sequence[LogLine],
    high_signal_lines: Sequence[int],
    episodes: Sequence[FailureEpisode],
) -> list[PostFaultSummary]:
    episode_patterns = {
        episode.episode_id: normalized_pattern(_text_for_line(lines, anchor_line))
        for episode in episodes
        for anchor_line in [episode.terminal_exception_line]
        if anchor_line is not None
    }
    target_patterns = {pattern for pattern in episode_patterns.values() if pattern}
    matching_by_pattern: dict[str, list[int]] = defaultdict(list)
    if target_patterns:
        source_lines = (
            lines.exception_summary_lines if isinstance(lines, L0ObservationAccumulator) else lines
        )
        for item in source_lines:
            if not _EXCEPTION_SUMMARY_RE.search(item.text):
                continue
            pattern = normalized_pattern(item.text)
            if pattern in target_patterns:
                matching_by_pattern[pattern].append(item.line)
    summaries: list[PostFaultSummary] = []
    for episode in episodes:
        anchor_line = episode.terminal_exception_line
        if anchor_line is None:
            continue
        anchor_pattern = episode_patterns.get(episode.episode_id, "")
        pattern_lines = matching_by_pattern.get(anchor_pattern, [])
        matching_lines = pattern_lines[bisect_right(pattern_lines, anchor_line) :]
        later_high_signal = high_signal_lines[bisect_right(high_signal_lines, anchor_line) :]
        last_high_signal_line = later_high_signal[-1] if later_high_signal else None
        summaries.append(
            PostFaultSummary(
                episode_id=episode.episode_id,
                anchor_line=anchor_line,
                lines_after_anchor=max(0, len(lines) - anchor_line),
                progress_after_observed=episode.first_progress_after is not None,
                first_progress_after_line=(
                    episode.first_progress_after.line
                    if episode.first_progress_after is not None
                    else None
                ),
                later_matching_exception_count=len(matching_lines),
                later_matching_exception_lines=tuple(matching_lines[:20]),
                later_high_signal_count=len(later_high_signal),
                last_high_signal_line=last_high_signal_line,
                last_high_signal_quote=(
                    _text_for_line(lines, last_high_signal_line)
                    if last_high_signal_line is not None
                    else None
                ),
                first_teardown_line=episode.first_teardown_line,
                first_process_termination_line=episode.first_process_termination_line,
                first_scheduler_cancel_line=episode.first_scheduler_cancel_line,
                first_cascade_line=(
                    episode.first_downstream_cascade.line
                    if episode.first_downstream_cascade is not None
                    else None
                ),
            )
        )
    return summaries


def _iteration_value(text: str | None) -> int | None:
    if text is None:
        return None
    match = _ITERATION_VALUE_RE.search(text)
    return int(match.group("iteration")) if match else None


def _failure_episode_seed_lines(episodes: Sequence[FailureEpisode]) -> tuple[int, ...]:
    result: list[int] = []
    for episode in episodes:
        for line_no in (
            episode.start_line,
            episode.terminal_exception_line,
            *episode.lifecycle_fault_lines,
            *episode.recovery_attempt_lines,
            *episode.recovery_confirmation_lines,
        ):
            if line_no is not None and line_no not in result:
                result.append(line_no)
    return tuple(result)


def _secondary_episode_high_signal_lines(
    lines: Sequence[LogLine],
    episodes: Sequence[FailureEpisode],
) -> set[int]:
    result: set[int] = set()
    for episode in episodes:
        for line_no in (
            *episode.duplicate_rendering_lines,
            *episode.wrapper_exception_lines,
        ):
            result.add(line_no)
            result.add(
                _traceback_start_for_line(
                    lines,
                    line_no,
                    lower_bound=max(1, line_no - 120),
                )
            )
    return result


def _context_window_ids_for_episode(
    context_windows: Sequence[ContextWindow],
    start_line: int,
    terminal_line: int | None,
) -> tuple[str, ...]:
    lines = [start_line]
    if terminal_line is not None:
        lines.append(terminal_line)
    result: list[str] = []
    for line_no in lines:
        for window_id in _context_window_ids_for_line(context_windows, line_no):
            if window_id not in result:
                result.append(window_id)
    return tuple(result)


def _build_context_windows(
    lines: Sequence[LogLine],
    occurrence_groups: Sequence[NormalizedOccurrenceGroup],
    matches: Sequence[FailureEvidence],
    high_signal_lines: Sequence[int] = (),
    failure_episode_lines: Sequence[int] = (),
    cause_confirmation_lines: Sequence[int] = (),
) -> _ContextWindowSelection:
    occurrence_group_by_line: dict[int, str] = {}
    for group in occurrence_groups:
        for line_no in group.sample_lines:
            occurrence_group_by_line[line_no] = group.occurrence_group_id

    seed_lines: list[tuple[int, str]] = []
    seen_seed_lines: set[int] = set()

    def add_seed(line_no: int | None, source: str) -> None:
        if line_no is None or line_no in seen_seed_lines:
            return
        seed_lines.append((line_no, source))
        seen_seed_lines.add(line_no)

    for line_no in failure_episode_lines:
        add_seed(line_no, "failure_episode")

    for line_no in cause_confirmation_lines:
        add_seed(line_no, "cause_confirmation")

    for line_no in _select_high_signal_lines(
        lines,
        high_signal_lines,
        limit=MAX_CONTEXT_HIGH_SIGNAL_SEEDS,
    ):
        add_seed(line_no, "high_signal")

    seen_registry_groups: set[tuple[str | None, str]] = set()
    for match in matches:
        group_key = (
            match.registry_id,
            normalized_pattern(match.quote or match.signature),
        )
        if group_key in seen_registry_groups:
            continue
        seen_registry_groups.add(group_key)
        add_seed(match.line, "registry_candidate")

    windows: list[ContextWindow] = []
    selected_seeds = seed_lines[:MAX_CONTEXT_WINDOW_SEEDS]
    for index, (seed, selected_by) in enumerate(selected_seeds, start=1):
        start = max(1, seed - CONTEXT_WINDOW_BEFORE_LINES)
        end = min(len(lines), seed + CONTEXT_WINDOW_AFTER_LINES)
        window_lines = tuple(lines[start - 1 : end])
        occurrence_group_id = occurrence_group_by_line.get(seed)
        windows.append(
            ContextWindow(
                window_id=f"w-{index}",
                selected_by=selected_by,
                start_line=start,
                end_line=end,
                seed_lines=(seed,),
                occurrence_group_ids=(occurrence_group_id,) if occurrence_group_id else (),
                lines=window_lines,
                truncated=False,
            )
        )
    return _ContextWindowSelection(
        windows=tuple(windows),
        eligible_seed_count=len(seed_lines),
        selected_seed_count=len(selected_seeds),
        omitted_seed_count=max(0, len(seed_lines) - len(selected_seeds)),
        limit=MAX_CONTEXT_WINDOW_SEEDS,
    )


def _build_candidate_anchors(
    lines: Sequence[LogLine],
    high_signal_lines: Sequence[int],
    matches: Sequence[FailureEvidence],
    primary: FailureEvidence | None,
    progress: ProgressFacts,
    context_windows: Sequence[ContextWindow],
    failure_episodes: Sequence[FailureEpisode],
    cause_confirmations: Sequence[FailureEvidence],
) -> list[CandidateAnchor]:
    anchors: OrderedDict[int, list[str]] = OrderedDict()

    def add_anchor(line_no: int | None, source: str) -> None:
        if line_no is None or line_no < 1 or line_no > len(lines):
            return
        sources = anchors.setdefault(line_no, [])
        if source not in sources:
            sources.append(source)

    for line_no in _select_high_signal_lines(
        lines,
        high_signal_lines,
        limit=MAX_HIGH_SIGNAL_ANCHORS,
    ):
        add_anchor(line_no, "high_signal")
    for episode in failure_episodes:
        add_anchor(episode.start_line, "failure_episode")
        add_anchor(episode.terminal_exception_line, "terminal_exception")
    for confirmation in cause_confirmations:
        add_anchor(confirmation.line, "cause_confirmation")
    if primary is not None:
        add_anchor(primary.line, "registry_selection")
    seen_registry_groups: set[tuple[str | None, str]] = set()
    for match in matches:
        group_key = (
            match.registry_id,
            normalized_pattern(match.quote or match.signature),
        )
        if group_key in seen_registry_groups:
            continue
        seen_registry_groups.add(group_key)
        add_anchor(match.line, "registry_candidate")
        if len(anchors) >= MAX_CANDIDATE_ANCHORS:
            break

    match_by_line: dict[int, FailureEvidence] = {}
    for match in matches:
        if match.line is not None and match.line not in match_by_line:
            match_by_line[match.line] = match

    result: list[CandidateAnchor] = []
    episode_role_by_line: dict[int, str] = {}
    for episode in failure_episodes:
        if episode.terminal_exception_line is not None:
            episode_role_by_line[episode.terminal_exception_line] = (
                episode.terminal_exception_causal_role_hint
            )
        for wrapper_line in episode.wrapper_exception_lines:
            episode_role_by_line[wrapper_line] = CausalRole.TEARDOWN.value
    for index, (line_no, sources) in enumerate(
        sorted(anchors.items(), key=lambda item: item[0])[:MAX_CANDIDATE_ANCHORS],
        start=1,
    ):
        prior_progress_line = _nearest_prior_line(progress.progress_lines, line_no)
        later_progress_line = _nearest_next_line(progress.progress_lines, line_no)
        anchor_text = _text_for_line(lines, line_no)
        anchor_rank = extract_rank(anchor_text)
        later_progress_rank = _rank_for_line(lines, later_progress_line)
        result.append(
            CandidateAnchor(
                anchor_id=f"ca-{index}",
                line=line_no,
                quote=anchor_text,
                sources=tuple(sources),
                high_signal="high_signal" in sources,
                causal_role_hint=episode_role_by_line.get(
                    line_no,
                    CausalRole.UNKNOWN.value,
                ),
                anchor_rank=anchor_rank,
                taxonomy_match=match_by_line.get(line_no),
                prior_observed_progress_line=prior_progress_line,
                later_observed_progress_line=later_progress_line,
                prior_progress_rank=_rank_for_line(lines, prior_progress_line),
                later_progress_rank=later_progress_rank,
                later_progress_rank_relation=_rank_relation(anchor_rank, later_progress_rank),
                later_observation_proves_recovery=False,
                first_downstream_registry_match=_first_downstream_match(matches, line_no),
                first_downstream_cascade=_first_downstream_cascade(matches, line_no),
                context_window_ids=_context_window_ids_for_line(context_windows, line_no),
            )
        )
    return result


def _nearest_prior_line(line_numbers: Sequence[int], line_no: int) -> int | None:
    prior = [candidate for candidate in line_numbers if candidate < line_no]
    return max(prior) if prior else None


def _nearest_next_line(line_numbers: Sequence[int], line_no: int) -> int | None:
    after = [candidate for candidate in line_numbers if candidate > line_no]
    return min(after) if after else None


def _text_for_line(lines: Sequence[LogLine], line_no: int | None) -> str:
    if line_no is None or line_no < 1 or line_no > len(lines):
        return ""
    return lines[line_no - 1].text


def _line_text_map(
    lines: Sequence[LogLine],
    line_numbers: Iterable[int],
) -> dict[int, str]:
    if isinstance(lines, L0ObservationAccumulator):
        return lines.text_map(line_numbers)
    return {
        line_no: _text_for_line(lines, line_no)
        for line_no in dict.fromkeys(line_numbers)
        if 1 <= line_no <= len(lines)
    }


def _rank_for_line(lines: Sequence[LogLine], line_no: int | None) -> str | None:
    return extract_rank(_text_for_line(lines, line_no))


def _rank_relation(anchor_rank: str | None, progress_rank: str | None) -> str | None:
    if progress_rank is None:
        return None
    if anchor_rank is None:
        return "anchor_rank_unknown"
    if anchor_rank == progress_rank:
        return "same_rank"
    return "different_rank"


def _first_downstream_match(
    matches: Sequence[FailureEvidence],
    line_no: int,
) -> FailureEvidence | None:
    downstream = [match for match in matches if match.line is not None and match.line > line_no]
    return min(downstream, key=lambda match: match.line or 0) if downstream else None


def _first_downstream_cascade(
    matches: Sequence[FailureEvidence],
    line_no: int,
) -> FailureEvidence | None:
    downstream = [
        match
        for match in matches
        if match.line is not None
        and match.line > line_no
        and (
            match.causal_role in {CausalRole.CASCADE.value, CausalRole.TEARDOWN.value}
            or match.role == RegistryRole.CASCADE_CANDIDATE.value
            or match.registry_id == "observed_distributed_operation_timeout"
        )
    ]
    return min(downstream, key=lambda match: match.line or 0) if downstream else None


def _context_window_ids_for_line(
    context_windows: Sequence[ContextWindow],
    line_no: int,
) -> tuple[str, ...]:
    return tuple(
        window.window_id
        for window in context_windows
        if window.start_line <= line_no <= window.end_line
    )


def _materialize_cascade_matches(
    lines: Sequence[LogLine],
    observations: Sequence[_RegistryObservation],
    primary: FailureEvidence | None,
    distributed_incidents: Sequence[DistributedFailureIncident] = (),
) -> tuple[FailureEvidence, ...]:
    if primary is None or primary.line is None:
        return ()

    primary_incident_member_lines: set[int] = set()
    downstream_incident_member_lines: set[int] = set()
    downstream_incident_primary_lines: set[int] = set()
    for incident in distributed_incidents:
        if primary.line in incident.member_event_lines:
            primary_incident_member_lines.update(incident.member_event_lines)
            continue
        if incident.first_observed_line <= primary.line:
            continue
        downstream_incident_member_lines.update(incident.member_event_lines)
        downstream_incident_primary_lines.add(incident.primary_observed_line)

    materialized: list[FailureEvidence] = []
    for observation in observations:
        if observation.line <= primary.line:
            continue
        if observation.line in primary_incident_member_lines:
            continue
        if (
            observation.line in downstream_incident_member_lines
            and observation.line not in downstream_incident_primary_lines
        ):
            continue
        if (
            observation.causal_role in {CausalRole.CASCADE.value, CausalRole.TEARDOWN.value}
            or observation.role == RegistryRole.CASCADE_CANDIDATE.value
            or observation.registry_id == "observed_distributed_operation_timeout"
            or observation.line in downstream_incident_primary_lines
        ):
            materialized.append(
                _enrich_registry_observation(
                    lines,
                    observation,
                )
            )
    return tuple(materialized)


def build_cascades_for_primary(
    matches: Sequence[FailureEvidence],
    primary: FailureEvidence | None,
    distributed_incidents: Sequence[DistributedFailureIncident] = (),
) -> list[CascadeEvidence]:
    """Build cascades from materialized evidence for post-L1 public results."""

    if primary is None or primary.line is None:
        return []

    primary_incident_member_lines: set[int] = set()
    downstream_incident_member_lines: set[int] = set()
    cascades: list[CascadeEvidence] = []
    for incident in distributed_incidents:
        if primary.line in incident.member_event_lines:
            primary_incident_member_lines.update(incident.member_event_lines)
            continue
        if incident.first_observed_line <= primary.line:
            continue
        downstream_incident_member_lines.update(incident.member_event_lines)
        first_match = next(
            (match for match in matches if match.line == incident.primary_observed_line),
            None,
        )
        cascades.append(
            CascadeEvidence(
                failure_class=(
                    first_match.failure_class if first_match is not None else incident.incident_type
                ),
                cascade_fingerprint=incident.history_fingerprint,
                causal_role=CausalRole.CASCADE.value,
                first_line=incident.first_observed_line,
                last_line=incident.last_observed_line,
                count=incident.event_count,
                sample_lines=incident.sample_lines,
                rank_spread=incident.rank_spread,
                reason=(
                    "distributed fanout appears after primary candidate at line " f"{primary.line}"
                ),
            )
        )

    groups: dict[tuple[str, str | None, str], list[FailureEvidence]] = defaultdict(list)
    for match in matches:
        if match.line is None or match.line <= primary.line:
            continue
        if match.line in primary_incident_member_lines:
            continue
        if match.line in downstream_incident_member_lines:
            continue
        if (
            match.causal_role in {CausalRole.CASCADE.value, CausalRole.TEARDOWN.value}
            or match.role == RegistryRole.CASCADE_CANDIDATE.value
            or match.registry_id == "observed_distributed_operation_timeout"
        ):
            causal_role = (
                match.causal_role
                if match.causal_role in {CausalRole.CASCADE.value, CausalRole.TEARDOWN.value}
                else CausalRole.CASCADE.value
            )
            groups[(match.failure_class, match.root_fingerprint, causal_role)].append(match)

    for (failure_class, fingerprint, causal_role), group in sorted(
        groups.items(), key=lambda item: item[1][0].line or 0
    ):
        group_lines = [match.line for match in group if match.line is not None]
        cascades.append(
            CascadeEvidence(
                failure_class=failure_class,
                cascade_fingerprint=fingerprint,
                causal_role=causal_role,
                first_line=min(group_lines),
                last_line=max(group_lines),
                count=len(group),
                sample_lines=tuple(group_lines[:5]),
                rank_spread=tuple(sorted({match.rank for match in group if match.rank})),
                node_spread=tuple(sorted({match.node for match in group if match.node})),
                gpu_spread=tuple(sorted({match.gpu for match in group if match.gpu})),
                reason=f"appears after primary candidate at line {primary.line}",
            )
        )
    return cascades


def _collect_job_metadata(lines: Sequence[LogLine]) -> JobMetadata:
    if isinstance(lines, L0ObservationAccumulator):
        explicit_world_size = lines.explicit_world_size
        explicit_world_size_line = lines.explicit_world_size_line
        ranks = lines.observed_ranks
        nodes = lines.observed_nodes
        return _job_metadata_from_observations(
            explicit_world_size,
            explicit_world_size_line,
            ranks,
            nodes,
        )

    explicit_world_size: int | None = None
    explicit_world_size_line: int | None = None
    ranks: set[int] = set()
    nodes: set[str] = set()

    for item in lines:
        text = item.text
        if explicit_world_size is None:
            world_size_match = _WORLD_SIZE_RE.search(text)
            if world_size_match:
                explicit_world_size = int(world_size_match.group("world_size"))
                explicit_world_size_line = item.line

        rank = _numeric_field(extract_rank(text))
        if rank is not None:
            ranks.add(rank)

        node = extract_node(text)
        if node:
            nodes.add(node)

    return _job_metadata_from_observations(
        explicit_world_size,
        explicit_world_size_line,
        ranks,
        nodes,
    )


def _job_metadata_from_observations(
    explicit_world_size: int | None,
    explicit_world_size_line: int | None,
    ranks: set[int],
    nodes: set[str],
) -> JobMetadata:
    observed_rank_min = min(ranks) if ranks else None
    observed_rank_max = max(ranks) if ranks else None
    lower_bound = observed_rank_max + 1 if observed_rank_max is not None else None
    if explicit_world_size is not None:
        world_size_source = "explicit"
        world_size_confidence = "explicit"
    elif lower_bound is not None:
        world_size_source = "observed_rank_lower_bound"
        world_size_confidence = "observed_lower_bound"
    else:
        world_size_source = "not_found"
        world_size_confidence = "not_found"

    return JobMetadata(
        explicit_world_size=explicit_world_size,
        explicit_world_size_line=explicit_world_size_line,
        observed_rank_min=observed_rank_min,
        observed_rank_max=observed_rank_max,
        observed_rank_count=len(ranks),
        inferred_world_size_lower_bound=lower_bound,
        world_size_source=world_size_source,
        world_size_confidence=world_size_confidence,
        observed_node_count=len(nodes),
        rank_to_gpu_mapping_available=False,
    )


def _build_run_progress_summary(
    progress: ProgressFacts,
    failure_episodes: Sequence[FailureEpisode],
    distributed_incidents: Sequence[DistributedFailureIncident],
    primary: FailureEvidence | None,
) -> RunProgressSummary:
    iteration_markers = [
        marker
        for marker in progress.progress_markers
        if marker.marker_type == "iteration" and isinstance(marker.value, int)
    ]
    checkpoints = [
        marker for marker in progress.checkpoint_markers if isinstance(marker.value, int)
    ]
    checkpoint_loads = [
        marker
        for marker in progress.setup_markers
        if marker.marker_type in {"checkpoint_load", "checkpoint_load_start"}
        and marker.state in {"completed", "started"}
        and isinstance(marker.value, int)
    ]
    checkpoint_load_iteration = checkpoint_loads[-1].value if checkpoint_loads else None
    checkpoint_load_line = checkpoint_loads[-1].line if checkpoint_loads else None
    observed_failure_iteration = progress.latest_observed_failure_iteration
    observed_iterations_after_checkpoint_load = (
        observed_failure_iteration - int(checkpoint_load_iteration)
        if observed_failure_iteration is not None
        and checkpoint_load_iteration is not None
        and observed_failure_iteration >= int(checkpoint_load_iteration)
        else None
    )
    last_setup = progress.setup_markers[-1] if progress.setup_markers else None
    first_terminal_incident = next(
        (
            incident
            for incident in distributed_incidents
            if incident.status == FaultOutcome.TERMINAL.value
        ),
        None,
    )
    terminal_fields = {
        "first_terminal_incident_line": (
            first_terminal_incident.primary_observed_line if first_terminal_incident else None
        ),
        "first_terminal_incident_timestamp": (
            first_terminal_incident.first_detection_timestamp if first_terminal_incident else None
        ),
        "incident_configured_timeout_seconds": (
            first_terminal_incident.configured_timeout_seconds if first_terminal_incident else None
        ),
        "seconds_from_last_progress_to_terminal_incident": (
            first_terminal_incident.seconds_since_last_progress if first_terminal_incident else None
        ),
        "terminal_detection_lag_seconds": (
            first_terminal_incident.detection_lag_seconds if first_terminal_incident else None
        ),
    }
    if not iteration_markers:
        return RunProgressSummary(
            progress_marker_count=len(progress.progress_markers),
            checkpoint_marker_count=len(progress.checkpoint_markers),
            setup_marker_count=len(progress.setup_markers),
            last_checkpoint_iteration=checkpoints[-1].value if checkpoints else None,
            last_checkpoint_line=checkpoints[-1].line if checkpoints else None,
            checkpoint_load_iteration=checkpoint_load_iteration,
            checkpoint_load_line=checkpoint_load_line,
            latest_observed_failure_iteration=observed_failure_iteration,
            latest_observed_failure_iteration_line=(
                progress.latest_observed_failure_iteration_line
            ),
            observed_iterations_after_checkpoint_load=(observed_iterations_after_checkpoint_load),
            last_setup_marker_type=last_setup.marker_type if last_setup else None,
            last_setup_line=last_setup.line if last_setup else None,
            progress_after_failure_episode=_progress_after_failure_episode(
                failure_episodes,
                primary,
            ),
            **terminal_fields,
        )

    first = iteration_markers[0]
    last = iteration_markers[-1]
    first_iteration = int(first.value)
    last_iteration = int(last.value)
    first_consumed_samples = _secondary_int(first, "consumed_samples")
    last_consumed_samples = _secondary_int(last, "consumed_samples")
    return RunProgressSummary(
        first_iteration=first_iteration,
        first_iteration_line=first.line,
        first_iteration_timestamp=first.timestamp,
        last_iteration=last_iteration,
        last_iteration_line=last.line,
        last_iteration_timestamp=last.timestamp,
        iteration_delta=last_iteration - first_iteration,
        total_iterations=_secondary_int(last, "total_iterations"),
        first_consumed_samples=first_consumed_samples,
        last_consumed_samples=last_consumed_samples,
        consumed_samples_delta=(
            last_consumed_samples - first_consumed_samples
            if first_consumed_samples is not None and last_consumed_samples is not None
            else None
        ),
        progress_marker_count=len(progress.progress_markers),
        checkpoint_marker_count=len(progress.checkpoint_markers),
        setup_marker_count=len(progress.setup_markers),
        last_checkpoint_iteration=checkpoints[-1].value if checkpoints else None,
        last_checkpoint_line=checkpoints[-1].line if checkpoints else None,
        checkpoint_load_iteration=checkpoint_load_iteration,
        checkpoint_load_line=checkpoint_load_line,
        latest_observed_failure_iteration=observed_failure_iteration,
        latest_observed_failure_iteration_line=progress.latest_observed_failure_iteration_line,
        observed_iterations_after_checkpoint_load=observed_iterations_after_checkpoint_load,
        last_setup_marker_type=last_setup.marker_type if last_setup else None,
        last_setup_line=last_setup.line if last_setup else None,
        successful_runtime_seconds=_elapsed_seconds(first.timestamp, last.timestamp),
        iterations_since_checkpoint=(
            last_iteration - int(checkpoints[-1].value)
            if checkpoints and int(checkpoints[-1].value) <= last_iteration
            else None
        ),
        progress_after_failure_episode=_progress_after_failure_episode(
            failure_episodes,
            primary,
        ),
        **terminal_fields,
    )


def _build_operation_artifact_comparisons(
    lines: Sequence[LogLine],
    progress: ProgressFacts,
    primary: FailureEvidence | None,
    distributed_incidents: Sequence[DistributedFailureIncident],
) -> tuple[OperationArtifactComparisonEvidence, ...]:
    comparisons = (
        *_build_checkpoint_save_comparisons(
            lines,
            progress,
            primary,
            distributed_incidents,
        ),
        *_build_checkpoint_load_comparisons(lines, primary),
        *_build_dataloader_read_comparisons(lines),
    )
    return _remove_stale_operation_failure_links(comparisons, progress, primary)


def _remove_stale_operation_failure_links(
    comparisons: Sequence[OperationArtifactComparisonEvidence],
    progress: ProgressFacts,
    primary: FailureEvidence | None,
) -> tuple[OperationArtifactComparisonEvidence, ...]:
    """Keep completed historical operations from inheriting a later failure."""

    if primary is None or primary.line is None:
        return tuple(comparisons)
    continuation_lines = tuple(
        marker.line for marker in (*progress.progress_markers, *progress.checkpoint_markers)
    )
    normalized: list[OperationArtifactComparisonEvidence] = []
    for comparison in comparisons:
        completion_line = comparison.current_completion_line
        stale_failure_link = (
            comparison.failure_line == primary.line
            and completion_line is not None
            and completion_line < primary.line
            and any(completion_line < line < primary.line for line in continuation_lines)
        )
        if not stale_failure_link:
            normalized.append(comparison)
            continue
        normalized.append(
            replace(
                comparison,
                observation_kind=ArtifactObservationKind.CURRENT_LOG_COMPARISON.value,
                current_outcome="completed",
                failure_line=None,
                failed_observer_ranks=(),
            )
        )
    return tuple(normalized)


def _build_checkpoint_save_comparisons(
    lines: Sequence[LogLine],
    progress: ProgressFacts,
    primary: FailureEvidence | None,
    distributed_incidents: Sequence[DistributedFailureIncident],
) -> tuple[OperationArtifactComparisonEvidence, ...]:
    starts_by_artifact: dict[str, list[tuple[int, int]]] = defaultdict(list)
    source_lines = (
        lines.checkpoint_save_lines if isinstance(lines, L0ObservationAccumulator) else lines
    )
    for item in source_lines:
        match = _CHECKPOINT_SAVE_START_RE.search(item.text)
        if match is None:
            continue
        artifact_path = _normalized_artifact_path(match.group("artifact_path"))
        starts_by_artifact[artifact_path].append((item.line, int(match.group("iteration"))))
    if not starts_by_artifact:
        return ()

    completion_markers = tuple(
        marker for marker in progress.checkpoint_markers if isinstance(marker.value, int)
    )
    terminal_lines = sorted(
        {
            incident.primary_observed_line
            for incident in distributed_incidents
            if incident.status == FaultOutcome.TERMINAL.value
        }
        | ({primary.line} if primary is not None and primary.line is not None else set())
    )
    comparisons: list[OperationArtifactComparisonEvidence] = []
    for artifact_path, starts in sorted(starts_by_artifact.items()):
        starts.sort()
        completions: list[tuple[int, int]] = []
        for index, (start_line, value) in enumerate(starts):
            next_start_line = starts[index + 1][0] if index + 1 < len(starts) else None
            completion = next(
                (
                    marker
                    for marker in completion_markers
                    if marker.value == value
                    and marker.line > start_line
                    and (next_start_line is None or marker.line < next_start_line)
                ),
                None,
            )
            if completion is not None:
                completions.append((completion.line, value))

        current_start_line, current_value = starts[-1]
        terminal_line = next(
            (line for line in terminal_lines if line > current_start_line),
            None,
        )
        current_completion_line = next(
            (
                line
                for line, value in completions
                if value == current_value and line > current_start_line
            ),
            None,
        )
        if current_completion_line is not None:
            current_outcome = "completed"
            failure_line = None
        elif terminal_line is not None and terminal_line > current_start_line:
            current_outcome = "started_not_completed"
            failure_line = terminal_line
        else:
            current_outcome = "started_unresolved"
            failure_line = None

        successes = [(line, value) for line, value in completions if line < current_start_line]
        current_logical_id = _checkpoint_artifact_id(artifact_path, current_value)
        success_pairs = tuple(
            (_checkpoint_artifact_id(artifact_path, value), None) for _, value in successes
        )
        comparison_level, comparison_counts = _artifact_comparison_summary(
            current_logical_artifact_id=current_logical_id,
            current_physical_unit_id=None,
            success_identities=success_pairs,
        )
        relevant_lines = (
            *(line for line, _ in successes),
            *((failure_line,) if failure_line is not None else ()),
        )
        line_by_number = _line_text_map(lines, relevant_lines)
        comparisons.append(
            OperationArtifactComparisonEvidence(
                operation="checkpoint_save",
                artifact_path=artifact_path,
                logical_artifact_id=current_logical_id,
                observation_kind=ArtifactObservationKind.CURRENT_LOG_COMPARISON.value,
                comparison_level=comparison_level,
                comparison_counts=comparison_counts,
                success_count=len(successes),
                success_logical_artifact_ids=tuple(value for value, _ in success_pairs),
                success_lines=tuple(line for line, _ in successes),
                successful_observer_ranks=_observer_ranks(
                    line_by_number,
                    (line for line, _ in successes),
                ),
                failed_observer_ranks=_observer_ranks(
                    line_by_number,
                    (failure_line,) if failure_line is not None else (),
                ),
                current_start_line=current_start_line,
                current_completion_line=current_completion_line,
                current_outcome=current_outcome,
                failure_line=failure_line,
                interpretation=_comparison_interpretation(comparison_level),
            )
        )
    return tuple(comparisons)


def _build_checkpoint_load_comparisons(
    lines: Sequence[LogLine],
    primary: FailureEvidence | None,
) -> tuple[OperationArtifactComparisonEvidence, ...]:
    starts: list[tuple[int, str | None, int]] = []
    completions: list[tuple[int, str | None, int, str | None]] = []
    source_lines = (
        lines.checkpoint_load_lines if isinstance(lines, L0ObservationAccumulator) else lines
    )
    for item in source_lines:
        start = _CHECKPOINT_LOAD_START_RE.search(item.text)
        if start is not None:
            starts.append(
                (
                    item.line,
                    _optional_artifact_path(start.group("artifact_path")),
                    int(start.group("iteration")),
                )
            )
        completion = _CHECKPOINT_LOAD_COMPLETE_RE.search(item.text)
        if completion is not None:
            completions.append(
                (
                    item.line,
                    _optional_artifact_path(completion.group("artifact_path")),
                    int(completion.group("iteration")),
                    extract_rank(item.text),
                )
            )
    if not starts:
        return ()

    known_paths_by_iteration: dict[int, set[str]] = defaultdict(set)
    for _, path, iteration in starts:
        if path is not None:
            known_paths_by_iteration[iteration].add(path)
    resolved_completions: list[tuple[int, str | None, int, str | None]] = []
    for line, path, iteration, rank in completions:
        if path is None and len(known_paths_by_iteration[iteration]) == 1:
            path = next(iter(known_paths_by_iteration[iteration]))
        resolved_completions.append((line, path, iteration, rank))

    grouped_starts: dict[str | None, list[tuple[int, int]]] = defaultdict(list)
    for line, path, iteration in starts:
        grouped_starts[path].append((line, iteration))

    primary_text = " ".join(
        value
        for value in (
            primary.failure_class if primary is not None else None,
            primary.signature if primary is not None else None,
            primary.quote if primary is not None else None,
            primary.phase if primary is not None else None,
        )
        if value
    )
    primary_is_checkpoint_load = bool(
        primary is not None
        and primary.line is not None
        and re.search(
            r"\b(?:checkpoint|deserial|decode|state[_ ]dict|tensor_to_object)\b",
            primary_text,
            re.I,
        )
    )
    comparisons: list[OperationArtifactComparisonEvidence] = []
    for artifact_path, artifact_starts in sorted(
        grouped_starts.items(),
        key=lambda item: (item[0] or "", item[1][-1][0]),
    ):
        artifact_starts.sort()
        current_start_line, current_iteration = artifact_starts[-1]
        failure_line = (
            primary.line
            if primary_is_checkpoint_load
            and primary is not None
            and primary.line is not None
            and primary.line > current_start_line
            else None
        )
        current_logical_id = _checkpoint_artifact_id(artifact_path, current_iteration)
        success_rows: list[tuple[int, str, str | None]] = []
        current_completion_line = None
        for line, path, iteration, rank in resolved_completions:
            if artifact_path is not None and path != artifact_path:
                continue
            logical_id = _checkpoint_artifact_id(path, iteration)
            if line > current_start_line and iteration == current_iteration:
                current_completion_line = current_completion_line or line
                if failure_line is not None and line < failure_line:
                    success_rows.append((line, logical_id, rank))
            elif line < current_start_line:
                success_rows.append((line, logical_id, rank))

        if failure_line is not None and current_completion_line is not None:
            current_outcome = "mixed_success_and_failure"
        elif failure_line is not None:
            current_outcome = "started_not_completed"
        elif current_completion_line is not None:
            current_outcome = "completed"
        else:
            current_outcome = "started_unresolved"
        success_pairs = tuple((logical_id, None) for _, logical_id, _ in success_rows)
        comparison_level, comparison_counts = _artifact_comparison_summary(
            current_logical_artifact_id=current_logical_id,
            current_physical_unit_id=None,
            success_identities=success_pairs,
        )
        successful_ranks = tuple(
            sorted(
                {rank for _, _, rank in success_rows if rank is not None},
                key=_rank_sort_key,
            )
        )
        failed_rank = (
            primary.rank
            if primary is not None and primary.line == failure_line
            else extract_rank(_text_for_line(lines, failure_line))
        )
        failed_ranks = (failed_rank,) if failed_rank is not None else ()
        observation_kind = (
            ArtifactObservationKind.DISTRIBUTED_FANOUT.value
            if successful_ranks and failed_ranks and set(successful_ranks) != set(failed_ranks)
            else ArtifactObservationKind.CURRENT_LOG_COMPARISON.value
        )
        comparisons.append(
            OperationArtifactComparisonEvidence(
                operation="checkpoint_load",
                artifact_path=artifact_path,
                logical_artifact_id=current_logical_id,
                observation_kind=observation_kind,
                comparison_level=comparison_level,
                comparison_counts=comparison_counts,
                success_count=len(success_rows),
                success_logical_artifact_ids=tuple(logical_id for _, logical_id, _ in success_rows),
                success_lines=tuple(line for line, _, _ in success_rows),
                successful_observer_ranks=successful_ranks,
                failed_observer_ranks=failed_ranks,
                current_start_line=current_start_line,
                current_completion_line=current_completion_line,
                current_outcome=current_outcome,
                failure_line=failure_line,
                interpretation=_comparison_interpretation(comparison_level),
            )
        )
    return tuple(comparisons)


def _build_dataloader_read_comparisons(
    lines: Sequence[LogLine],
) -> tuple[OperationArtifactComparisonEvidence, ...]:
    events_by_unit: dict[str, list[tuple[int, str, str | None, str | None, str | None]]] = (
        defaultdict(list)
    )
    source_lines = lines.dataloader_lines if isinstance(lines, L0ObservationAccumulator) else lines
    for item in source_lines:
        match = _DATALOADER_READ_EVENT_RE.search(item.text)
        if match is None:
            continue
        outcome_text = match.group("outcome").lower()
        if "success" in outcome_text or "finished" in outcome_text or "complete" in outcome_text:
            outcome = "success"
        elif "failed" in outcome_text or "error" in outcome_text:
            outcome = "failure"
        else:
            outcome = "start"
        physical_unit = _normalized_artifact_path(match.group("physical_unit"))
        events_by_unit[physical_unit].append(
            (
                item.line,
                outcome,
                extract_rank(item.text),
                _data_region_identity(item.text),
                _integrity_marker(item.text),
            )
        )

    comparisons: list[OperationArtifactComparisonEvidence] = []
    all_successes = [
        (unit, event)
        for unit, unit_events in events_by_unit.items()
        for event in unit_events
        if event[1] == "success"
    ]
    for physical_unit, events in sorted(events_by_unit.items()):
        events.sort()
        failures = [event for event in events if event[1] == "failure"]
        if not failures:
            continue
        failure_line, _, failure_rank, data_region, integrity_marker = failures[-1]
        starts = [event for event in events if event[1] == "start" and event[0] < failure_line]
        current_start_line = starts[-1][0] if starts else None
        successes = [(unit, event) for unit, event in all_successes if event[0] < failure_line]
        same_unit_successes = [item for item in successes if item[0] == physical_unit]
        success_pairs = tuple((None, unit) for unit, _ in successes)
        comparison_level, comparison_counts = _artifact_comparison_summary(
            current_logical_artifact_id=None,
            current_physical_unit_id=physical_unit,
            success_identities=success_pairs,
        )
        successful_ranks = tuple(
            sorted(
                {rank for _, (_, _, rank, _, _) in successes if rank is not None},
                key=_rank_sort_key,
            )
        )
        same_unit_successful_ranks = {
            rank for _, (_, _, rank, _, _) in same_unit_successes if rank is not None
        }
        failed_ranks = (failure_rank,) if failure_rank is not None else ()
        observation_kind = (
            ArtifactObservationKind.DISTRIBUTED_FANOUT.value
            if same_unit_successes
            and same_unit_successful_ranks
            and failed_ranks
            and same_unit_successful_ranks != set(failed_ranks)
            else ArtifactObservationKind.CURRENT_LOG_COMPARISON.value
        )
        comparisons.append(
            OperationArtifactComparisonEvidence(
                operation="dataloader_read",
                artifact_path=physical_unit,
                physical_unit_id=physical_unit,
                data_region=data_region,
                integrity_marker=integrity_marker,
                observation_kind=observation_kind,
                comparison_level=comparison_level,
                comparison_counts=comparison_counts,
                success_count=len(successes),
                success_physical_unit_ids=tuple(unit for unit, _ in successes),
                success_data_regions=tuple(
                    region for _, (_, _, _, region, _) in successes if region is not None
                ),
                success_integrity_markers=tuple(
                    marker for _, (_, _, _, _, marker) in successes if marker is not None
                ),
                success_lines=tuple(line for _, (line, _, _, _, _) in successes),
                successful_observer_ranks=successful_ranks,
                failed_observer_ranks=failed_ranks,
                current_start_line=current_start_line,
                current_outcome=(
                    "mixed_success_and_failure" if same_unit_successes else "started_not_completed"
                ),
                failure_line=failure_line,
                interpretation=_comparison_interpretation(comparison_level),
            )
        )
    return tuple(comparisons)


def _checkpoint_artifact_id(artifact_path: str | None, iteration: int) -> str:
    path = artifact_path or "unknown_path"
    return f"{path}#checkpoint_iteration={iteration}"


def _optional_artifact_path(value: str | None) -> str | None:
    return _normalized_artifact_path(value) if value else None


def _normalized_artifact_path(value: str) -> str:
    stripped = value.strip().rstrip(",;:)]}")
    if stripped != "/":
        stripped = stripped.rstrip("/")
    return stripped


def _artifact_comparison_summary(
    *,
    current_logical_artifact_id: str | None,
    current_physical_unit_id: str | None,
    success_identities: Sequence[tuple[str | None, str | None]],
) -> tuple[str, Mapping[str, int]]:
    counts = {level.value: 0 for level in ArtifactComparisonLevel}
    for logical_artifact_id, physical_unit_id in success_identities:
        if current_physical_unit_id and physical_unit_id == current_physical_unit_id:
            level = ArtifactComparisonLevel.EXACT_PHYSICAL_UNIT.value
        elif current_logical_artifact_id and logical_artifact_id == current_logical_artifact_id:
            level = ArtifactComparisonLevel.SAME_LOGICAL_ARTIFACT_OTHER_OR_UNKNOWN_UNIT.value
        elif logical_artifact_id or physical_unit_id:
            level = ArtifactComparisonLevel.SAME_OPERATION_DIFFERENT_ARTIFACT.value
        else:
            level = ArtifactComparisonLevel.UNKNOWN_COMPARABILITY.value
        counts[level] += 1
    for level in (
        ArtifactComparisonLevel.EXACT_PHYSICAL_UNIT.value,
        ArtifactComparisonLevel.SAME_LOGICAL_ARTIFACT_OTHER_OR_UNKNOWN_UNIT.value,
        ArtifactComparisonLevel.SAME_OPERATION_DIFFERENT_ARTIFACT.value,
        ArtifactComparisonLevel.UNKNOWN_COMPARABILITY.value,
    ):
        if counts[level]:
            return level, counts
    return ArtifactComparisonLevel.UNKNOWN_COMPARABILITY.value, counts


def _comparison_interpretation(level: str) -> str:
    return {
        ArtifactComparisonLevel.EXACT_PHYSICAL_UNIT.value: (
            "same_physical_unit_success_observed; data_region_and_observer_locality_remain_explicit"
        ),
        ArtifactComparisonLevel.SAME_LOGICAL_ARTIFACT_OTHER_OR_UNKNOWN_UNIT.value: (
            "same_logical_artifact_success_observed_on_another_or_unknown_shard"
        ),
        ArtifactComparisonLevel.SAME_OPERATION_DIFFERENT_ARTIFACT.value: (
            "operation_pipeline_was_runnable; current_artifact_health_not_established"
        ),
        ArtifactComparisonLevel.UNKNOWN_COMPARABILITY.value: (
            "identity_is_insufficient_for_artifact_health_inference"
        ),
    }[level]


def _observer_ranks(
    line_by_number: Mapping[int, str],
    line_numbers: Iterable[int],
) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                rank
                for line in line_numbers
                if (rank := extract_rank(line_by_number.get(line, ""))) is not None
            },
            key=_rank_sort_key,
        )
    )


def _rank_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def _data_region_identity(text: str) -> str | None:
    match = re.search(
        r"\b(?P<kind>offset|byte(?:\s+position)?|sample|record|index|token)\b"
        r"\s*(?:=|:)\s*(?P<value>\d+)\b",
        text,
        re.I,
    )
    if match is None:
        return None
    kind = re.sub(r"\s+", "_", match.group("kind").lower())
    return f"{kind}={match.group('value')}"


def _integrity_marker(text: str) -> str | None:
    match = re.search(r"\b(?:checksum|crc|hash)\b[^,;\n]{0,120}", text, re.I)
    return match.group(0).strip() if match is not None else None


def _elapsed_seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        elapsed = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
    except ValueError:
        return None
    return max(0.0, elapsed)


def _build_later_progress_after_fault_observations(
    lines: Sequence[LogLine],
    observations: Sequence[_RegistryObservation],
    progress: ProgressFacts,
    failure_episodes: Sequence[FailureEpisode],
) -> list[LaterProgressAfterFaultObservation]:
    progress_lines = sorted({*progress.progress_lines, *progress.checkpoint_lines})
    fingerprint_cache: dict[tuple[int, str], str | None] = {}

    def fingerprint(observation: _RegistryObservation) -> str | None:
        key = (observation.line, observation.registry_id)
        if key not in fingerprint_cache:
            fingerprint_cache[key] = _registry_observation_fingerprint(
                lines,
                observation,
            )[0]
        return fingerprint_cache[key]

    terminal_fingerprints = {
        fingerprint(observation)
        for observation in observations
        if any(
            episode.start_line <= observation.line <= episode.end_line
            for episode in failure_episodes
        )
        if fingerprint(observation)
    }
    groups: OrderedDict[tuple[str, str | None], list[tuple[int, int]]] = OrderedDict()
    for observation in observations:
        if observation.causal_role in {
            CausalRole.CASCADE.value,
            CausalRole.TEARDOWN.value,
        } or observation.fault_outcome not in {
            FaultOutcome.PROGRESSED_AFTER.value,
            FaultOutcome.RECOVERED.value,
        }:
            continue
        later_progress = _nearest_next_line(progress_lines, observation.line)
        if later_progress is None:
            continue
        groups.setdefault(
            (observation.failure_class, fingerprint(observation)),
            [],
        ).append((observation.line, later_progress))

    result: list[LaterProgressAfterFaultObservation] = []
    for (failure_class, fingerprint), progress_observations in groups.items():
        result.append(
            LaterProgressAfterFaultObservation(
                failure_class=failure_class,
                root_fingerprint=fingerprint,
                event_count=len(progress_observations),
                sample_event_lines=tuple(line for line, _ in progress_observations[:5]),
                sample_later_progress_lines=tuple(line for _, line in progress_observations[:5]),
                matches_terminal_fingerprint=bool(
                    fingerprint and fingerprint in terminal_fingerprints
                ),
            )
        )
    return result


def _numeric_field(value: str | None) -> int | None:
    if value is None:
        return None
    return int(value) if value.isdigit() else None


def _secondary_int(marker: ProgressMarker, name: str) -> int | None:
    value = marker.secondary_value.get(name)
    return value if isinstance(value, int) else None


def _progress_after_failure_episode(
    failure_episodes: Sequence[FailureEpisode],
    primary: FailureEvidence | None,
) -> bool | None:
    if not failure_episodes or primary is None or primary.line is None:
        return None
    selected_episode = next(
        (
            episode
            for episode in failure_episodes
            if primary.line in _episode_evidence_lines(episode)
        ),
        None,
    )
    if selected_episode is None:
        return None
    return bool(
        selected_episode.status == FaultOutcome.PROGRESSED_AFTER.value
        or selected_episode.first_progress_after is not None
    )


def _coverage(
    *,
    path_hint_count: int,
    path_access_fact_count: int,
    occurrence_group_count: int,
    context_count: int,
    candidate_anchor_count: int,
    failure_episode_count: int,
    distributed_incident_count: int,
    progress: ProgressFacts,
    job_metadata: JobMetadata,
    primary: FailureEvidence | None,
    cascade_count: int,
) -> dict[str, str]:
    return {
        "path_hints": (
            CoverageStatus.CHECKED.value if path_hint_count else CoverageStatus.NOT_FOUND.value
        ),
        "path_access_facts": (
            CoverageStatus.FOUND.value if path_access_fact_count else CoverageStatus.NOT_FOUND.value
        ),
        "occurrence_groups": (
            CoverageStatus.FOUND.value if occurrence_group_count else CoverageStatus.NOT_FOUND.value
        ),
        "context_windows": (
            CoverageStatus.FOUND.value if context_count else CoverageStatus.NOT_FOUND.value
        ),
        "candidate_anchors": (
            CoverageStatus.FOUND.value if candidate_anchor_count else CoverageStatus.NOT_FOUND.value
        ),
        "application_progress": (
            CoverageStatus.FOUND.value
            if progress.progress_lines
            else CoverageStatus.NOT_FOUND.value
        ),
        "checkpoint_progress": (
            CoverageStatus.FOUND.value
            if progress.checkpoint_lines
            else CoverageStatus.NOT_FOUND.value
        ),
        "setup_progress": (
            CoverageStatus.FOUND.value if progress.setup_lines else CoverageStatus.NOT_FOUND.value
        ),
        "observed_failure_iteration": (
            CoverageStatus.FOUND.value
            if progress.latest_observed_failure_iteration is not None
            else CoverageStatus.NOT_FOUND.value
        ),
        "progress_segments": (
            CoverageStatus.FOUND.value if failure_episode_count else CoverageStatus.NOT_FOUND.value
        ),
        "distributed_failure_incidents": (
            CoverageStatus.FOUND.value
            if distributed_incident_count
            else CoverageStatus.NOT_FOUND.value
        ),
        "job_metadata": (
            CoverageStatus.FOUND.value
            if (
                job_metadata.explicit_world_size is not None
                or job_metadata.inferred_world_size_lower_bound is not None
            )
            else CoverageStatus.NOT_FOUND.value
        ),
        "first_failure_candidate": (
            CoverageStatus.FOUND.value if candidate_anchor_count else CoverageStatus.NOT_FOUND.value
        ),
        "deterministic_taxonomy_primary": (
            CoverageStatus.FOUND.value if primary else CoverageStatus.NOT_FOUND.value
        ),
        "cascade": CoverageStatus.FOUND.value if cascade_count else CoverageStatus.NOT_FOUND.value,
    }


def _has_after_context(primary: FailureEvidence | None, lines: Sequence[LogLine]) -> bool:
    return bool(primary and primary.line and primary.line < len(lines))
