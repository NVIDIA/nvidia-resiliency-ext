# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supplemental signatures and diagnostic-line roles for L0 assembly."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Pattern

from ..identity import fingerprint_for
from ..models import FailureClassifier, RegistryRole


@dataclass(frozen=True)
class SignatureRegistryRow:
    registry_id: str
    pattern: Pattern[str]
    role: str


@dataclass(frozen=True)
class NcclRdmaPortLifecycleMatch:
    """One explicit NCCL RDMA port-lifecycle event from a known source dialect."""

    event_type: str
    device: str
    port: str
    event_code: int
    source_dialect: str
    network_protocol: str | None = None
    node: str | None = None


_DIAGNOSTIC_CONTEXT_PATTERNS: tuple[tuple[str, Pattern[str]], ...] = (
    (
        "cuda_async_reporting_advice",
        re.compile(
            r"CUDA kernel errors might be asynchronously reported"
            r"|stacktrace (?:below )?might be incorrect",
            re.I,
        ),
    ),
    (
        "cuda_launch_blocking_advice",
        re.compile(r"(?:consider|set|passing).*CUDA_LAUNCH_BLOCKING", re.I),
    ),
    (
        "cuda_dsa_compile_advice",
        re.compile(r"Compile with [`']?TORCH_USE_CUDA_DSA", re.I),
    ),
)

#: slurmstepd's marker for a step that was stopped from outside the run.
#:
#: Defined once and used in two places: the row below, which is how the
#: marker is read when it lands in the application log, and the slurm_out
#: probe, which is how it is read when it lands in the batch output. The two
#: readers see the same line in different files, so a line either is this
#: marker or is not - one rule, not a copy per reader that can drift.
#:
#: slurm closes a step with the same marker however it ended, so the reason
#: is what separates a stop from outside from a step torn down because
#: something in it failed. "TASK FAILURE" is that teardown - the fault is in
#: the log and ordinary analysis already has it - and "NODE FAILURE" is
#: category 2. Matching either here reports an outside stop that never
#: happened.
SCHEDULER_CANCELLATION_RE = re.compile(
    r"\*\*\* (?:JOB|STEP) \S+ ON \S+ CANCELLED AT \S+"
    r"(?!.*DUE TO (?:TASK|NODE) FAILURE).*\*\*\*",
    re.I,
)

_CONDITIONAL_CAUSE_RE = re.compile(
    r"\b(?:might|may|could) be caused by\b"
    r"|\bit is possible that\b"
    r"|\bpossibly due to\b"
    r"|\bplease try\b",
    re.I,
)

_DISTRIBUTED_OPERATION_TIMEOUT_RE = re.compile(
    r"\b(?:watchdog\s+)?(?:caught\s+)?(?:collective\s+)?operation\s+timeout\b"
    r"|\boperation\b.*\btimed out\b",
    re.I,
)

_REJECTED_NONFINITE_ITERATION_RE = re.compile(
    r"\bunexpected\s+result\s+(?:nan|[-+]?inf(?:inity)?)\b"
    r"|\b(?:nan|[-+]?inf(?:inity)?)\s+result\s+rejected\b",
    re.I,
)

#: NCCL's wording for device exhaustion. Kept separate from _CUDA_OOM_RE so
#: the registry can file it as a confirmation rather than a root candidate: it
#: explains an exception raised elsewhere, since the collective that failed
#: reports only "unhandled cuda error".
_NCCL_DEVICE_OOM_RE = re.compile(
    r"\bCuda failure\s+\d+\s+'out of memory'" r"|\bFailed to CUDA calloc async\b",
    re.I,
)

_CUDA_OOM_RE = re.compile(
    r"\bCUDA(?:\s+error:)?\s+out of memory\b"
    r"|\btorch(?:\.cuda)?\.OutOfMemoryError\b"
    r"|\bCUBLAS_STATUS_ALLOC_FAILED\b",
    re.I,
)

_PORT_BIND_CONFLICT_RE = re.compile(
    r"\bAddress already in use\b|\bEADDRINUSE\b|\bErrno\s*98\b",
    re.I,
)

_NCCL_RDMA_PORT_LIFECYCLE_RE = re.compile(
    r"\bNCCL\s+WARN\s+NET/IB\s*:\s*"
    r"(?P<device>[A-Za-z0-9_.-]+):(?P<port>\d+)\s+"
    r"Got\s+non-fatal\s+async\s+event:\s*"
    r"(?P<event_type>port error|client reregistration|port active)"
    r"\((?P<event_code>\d+)\)",
    re.I,
)

_NCCL_RDMA_PORT_ERROR_RE = re.compile(
    r"\bNCCL\s+WARN\s+NET/IB\s*:\s*"
    r"[A-Za-z0-9_.-]+:\d+\s+Got\s+non-fatal\s+async\s+event:\s*"
    r"port error\(\d+\)",
    re.I,
)

_NCCL_NET_IB_SOURCE_NODE_RE = re.compile(
    r"(?:\[[^\]]+\]\s+)?(?P<node>[A-Za-z0-9_.-]+):\d+:\d+\s+\[\d+\]\s+" r"transport/net_ib\.cc:\d+",
    re.I,
)


MVP_SIGNATURES: tuple[SignatureRegistryRow, ...] = (
    SignatureRegistryRow(
        registry_id="gpu_hardware_fault",
        pattern=re.compile(
            r"\bXid\b|ECC.*(?:uncorrectable|DBE)|GPU.*(?:off bus|fallen off)"
            r"|NVLink.{0,24}(?:link down|uncorrectable(?: error)?|CRC error|recovery failed)"
            r"|NVLink\s+fatal\s+(?:error|failure)"
            r"|PCIe.{0,24}(?:AER(?: fatal)?|link down|fatal error|uncorrectable(?: error)?)"
            r"|thermal.{0,80}(?:shutdown|violation|fault)",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="rdma_memory_registration_failed",
        pattern=re.compile(
            # Bounded, like every other gap here: the verb sits a few words
            # from the call, and an unbounded gap would let any later mention
            # of memory on a long line answer for it.
            r"\bibv_reg_mr\w*\b.{0,80}?(?:Cannot allocate memory|\bENOMEM\b)",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="peer_gpu_memory_access_failure",
        pattern=re.compile(
            r"invalid access of peer GPU memory(?:\s+over\s+NVLink)?",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="infra_policy_event",
        pattern=re.compile(
            r"SLURM.*(?:preempt|node failure|NODE_FAIL)|\bpreempted\b|\bnode failure\b",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="time_limit",
        pattern=re.compile(
            r"\bDUE TO TIME LIMIT\b"
            r"|\b(?:time limit|wall[- ]?time(?: limit)?)\s+"
            r"(?:reached|exceeded|expired)\b"
            r"|\b(?:cancelled|canceled|terminated|killed)\b[^\n]{0,120}"
            r"\b(?:time limit|wall[- ]?time)\b",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        # slurmstepd's own marker for a step that was stopped rather than one
        # that ended. Category 1 names it, but nothing matched it, because the
        # marker says neither "scancel" nor "user" - it says who was told to
        # stop and when. It is a root candidate because on a cancelled run
        # nothing else is: the application log holds only whichever thread was
        # mid-handoff when the ranks went away.
        registry_id="scheduler_cancellation_marker",
        pattern=SCHEDULER_CANCELLATION_RE,
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="user_cancelled",
        pattern=re.compile(r"\bscancel\b|\bcancelled by user\b|\buser .*cancel", re.I),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        # torchelastic's report of the worker whose death ended the cycle. On
        # an in-job restart it is the only record of the cause anywhere: slurm
        # never sees one, so the batch output is silent, and the application
        # log holds only the surviving ranks noticing the store vanish.
        registry_id="worker_exited_on_signal",
        # Only the codes that mean something outside ended the process. A
        # worker killed this way leaves no reason anywhere else: slurm did not
        # see it, and the application log holds only the peers noticing.
        pattern=re.compile(
            r"failed \(exitcode: -(?:9|11|15)\) local_rank:|a worker exited with -(?:9|11|15)",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        # SIGABRT is the process ending itself after a fatal error it already
        # printed, so the reason is in this log and this line confirms it
        # rather than competing with it. As a root candidate it outranked an
        # uncorrectable NVLink error in the same cycle, three runs out of
        # three, and sent the verdict to the off-file category.
        registry_id="worker_self_aborted",
        pattern=re.compile(
            r"failed \(exitcode: -6\) local_rank:|a worker exited with -6",
            re.I,
        ),
        role=RegistryRole.CAUSE_CONFIRMATION.value,
    ),
    SignatureRegistryRow(
        registry_id="observed_exception",
        pattern=re.compile(
            r"\b[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):(?:\s|$)"
            r"|\bAssertion(?:Error)?\b.*\bfailed\b",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="configuration_validation_failure",
        pattern=re.compile(
            r"\binvalid (?:option|config(?:uration)?)\b" r"|\bmissing (?:config(?:uration)?|key)\b",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="argument_validation_failure",
        pattern=re.compile(r"\binvalid argument\b", re.I),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="artifact_or_path_not_found",
        pattern=re.compile(r"\bNo such file or directory\b", re.I),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="checkpoint_compatibility_mismatch",
        pattern=re.compile(r"\bcheckpoint\b.{0,160}\bmismatch\b", re.I),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="shape_mismatch",
        pattern=re.compile(r"\bshape mismatch\b", re.I),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="filesystem_permission_denied",
        pattern=re.compile(r"\bPermissionError\b|\bpermission denied\b|\bEACCES\b", re.I),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="cuda_oom",
        pattern=_CUDA_OOM_RE,
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="nan_or_inf",
        pattern=re.compile(
            r"(?:loss|grad(?:ient)?|activation)[=:\s]+(?:nan|[-+]?inf(?:inity)?)\b"
            r"|(?:nan|[-+]?inf(?:inity)?)\s+(?:loss|grad(?:ient)?|detected|encountered)"
            r"|non[- ]finite",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="bad_token_or_window",
        pattern=re.compile(
            r"bad token|bad sample|token window|skip(?:ping)? .*token|quarantine .*token",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="framework_crash",
        pattern=re.compile(
            r"segmentation fault|\bsegfault\b|illegal instruction|core dumped", re.I
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        # NCCL reports device exhaustion in its own words, which the PyTorch
        # allocator wording never matches. It is a confirmation rather than a
        # root candidate because it explains an exception raised elsewhere:
        # the collective that failed reports only "unhandled cuda error".
        registry_id="cuda_oom_confirmation",
        pattern=re.compile(
            r"\bCuda failure\s+\d+\s+'out of memory'" r"|\bFailed to CUDA calloc async\b",
            re.I,
        ),
        role=RegistryRole.CAUSE_CONFIRMATION.value,
    ),
    SignatureRegistryRow(
        # srun's per-task statement that the kernel took a rank. Unlike the
        # cgroup-level confirmation below, this one names the node, so it can
        # carry an affected entity. It is a root candidate because on these
        # runs nothing else is: the killed process writes nothing, and the
        # only thing the application log holds is the teardown that followed.
        registry_id="host_oom_task_killed",
        pattern=re.compile(r"\berror: \S+: task \d+: Out Of Memory\b", re.I),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        # An allocator refusing on its own configured ceiling, which is neither
        # of the two OOMs above: no process is killed and the kernel records
        # nothing. The exact wording belongs here rather than in the category
        # description, so the taxonomy stays about the mechanism and this stays
        # about the string one framework happens to print.
        registry_id="allocator_budget_exhausted",
        pattern=re.compile(
            r"\bbuffer budget exceeded\b"
            r"|\bbudget exceeded:\s*request=\d+\b"
            r"|\bpinned\b.{0,40}\bbudget (?:exceeded|exhausted)\b",
            re.I,
        ),
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        # The filesystem the job writes to is out of room.
        #
        # A confirmation rather than a root candidate. The exception that gets
        # raised is the writer's own wrapper - "An error is caught while
        # starting worker N" - and this errno is the line that says why. L0
        # builds its primary from the episode's terminal exception, so the
        # wrapper is what gets selected and an earlier line cannot displace
        # it; calling this a root candidate would assert a precedence the
        # selection does not implement.
        #
        # What the role does change is the identity retries are tracked on.
        # Replayed on the production cycle, L2 grounds
        # history_identities.primary.root_fingerprint as
        #   storage_capacity_exhausted:checkpointing_async_ckpt_filesystem_
        #   async_local_encountered_an_error_errno_122_disk_quota_exceeded
        # with root_fingerprint_source l0_registry, rather than the
        # observed:observed_failure:... form L0's own primary carries. Note
        # what that string still contains: the wrapper's wording is in there
        # beside the errno, so this does not make the identity independent of
        # how the writer phrases itself - it makes it recognisable as storage
        # exhaustion instead of an anonymous observed failure.
        registry_id="storage_capacity_exhausted",
        pattern=re.compile(
            # The errno has to be raised by the checkpoint write, not merely
            # present in the window. A metrics writer filling a local scratch
            # path says nothing about whether the checkpoint had room, and
            # prose asking the model to check that did not hold: given an
            # unrelated ENOSPC beside a BrokenPipeError on the save path, it
            # read the capacity error as the cause and returned this category.
            #
            # Either order. The writer may name itself first - a
            # filesystem_async logger raising the errno - or the errno may
            # come first and the path after it, as in
            # "[Errno 28] No space left on device: '/lustre/checkpoints/run'".
            r"(?:checkpoint|ckpt|filesystem_async|torch\.save|state_dict)"
            r"[^\n]{0,200}?"
            r"(?:\[Errno 28\]\s*No space left on device"
            r"|\[Errno 122\]\s*Disk quota exceeded"
            r"|No space left on device|Disk quota exceeded)"
            r"|(?:\[Errno 28\]\s*No space left on device"
            r"|\[Errno 122\]\s*Disk quota exceeded"
            r"|No space left on device|Disk quota exceeded)"
            r"[^\n]{0,200}?"
            r"(?:checkpoint|ckpt|filesystem_async|torch\.save|state_dict)",
            re.I,
        ),
        role=RegistryRole.CAUSE_CONFIRMATION.value,
    ),
    SignatureRegistryRow(
        # The container position mismatch a half-written checkpoint leaves
        # behind. PyTorch prints it as "unexpected pos <offset> vs <offset>",
        # so the two offsets are what the pattern requires - all 1045
        # occurrences on the run this was drawn from have that exact shape.
        # Requiring them keeps prose like "unexpected pos foo vs bar" out and
        # is clearer than a character window around the words.
        registry_id="checkpoint_write_truncated",
        pattern=re.compile(r"\bunexpected pos\s+\d+\s+vs\s+\d+", re.I),
        role=RegistryRole.CASCADE_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="linux_oom_kill_confirmation",
        pattern=re.compile(
            r"\bDetected\s+\d+\s+oom_kill events\b"
            r"|\b(?:Out of memory|Memory cgroup out of memory):\s+Killed process\b"
            r"|\bSome of the step tasks have been OOM Killed\b",
            re.I,
        ),
        role=RegistryRole.CAUSE_CONFIRMATION.value,
    ),
    SignatureRegistryRow(
        registry_id="observed_distributed_operation_timeout",
        pattern=_DISTRIBUTED_OPERATION_TIMEOUT_RE,
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="nccl_rdma_port_error_event",
        pattern=_NCCL_RDMA_PORT_ERROR_RE,
        role=RegistryRole.ROOT_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="nccl_cascade",
        pattern=re.compile(
            r"^(?!.*(?:watchdog\s+)?(?:caught\s+)?(?:collective\s+)?operation\s+timeout)"
            r".*NCCL.*(?:timeout|watchdog|abort|unhandled system error)",
            re.I,
        ),
        role=RegistryRole.CASCADE_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="cuda_previous_error_cascade",
        pattern=re.compile(
            r"operation failed due to a previous error during capture"
            # Not the out-of-memory variant: that is a resource exhaustion with
            # its own confirmation row, not a symptom of an earlier capture
            # error, and labelling it a cascade hides the only evidence of why
            # the collective failed.
            r"|NCCL WARN Cuda failure(?!\s+\d+\s+'out of memory')",
            re.I,
        ),
        role=RegistryRole.CASCADE_CANDIDATE.value,
    ),
    SignatureRegistryRow(
        registry_id="terminal_transport_failure_surface",
        pattern=re.compile(
            r"\b(?:connection (?:reset|closed|lost|aborted)|broken pipe|peer (?:closed|disconnected))\b"
            r"|\b(?:TCPStore|socket)\b.{0,120}\b(?:failed|error|closed|reset|disconnected)\b"
            r"|\breceived\s+0\s+bytes\b",
            re.I,
        ),
        role=RegistryRole.CASCADE_CANDIDATE.value,
    ),
)

_REGISTRY_TRIGGER_TERMS = (
    "error",
    # The exit report carries "failed", but the tally the probe appends
    # carries neither that nor any other term here, and the global filter
    # runs before any row is consulted.
    "exitcode",
    "worker exited",
    # Every form of the registration failure names the call, and some name
    # nothing else this list already carries. The global filter runs before
    # any row is consulted, so a line without the usual NCCL wording would
    # otherwise be dropped before the row that recognises it is reached.
    "ibv_reg",
    "no space left",
    "disk quota",
    # Production lines carry an "ERROR:" prefix and would pass on "error"
    # alone, which is how a rule can look tested while the bare form of the
    # line it matches never reaches it.
    "unexpected pos",
    "exception",
    "nccl",
    "checkpoint",
    "failed",
    "assert",
    "out of memory",
    "xid",
    "ecc",
    "gpu",
    "nvlink",
    "pcie",
    "thermal",
    "slurm",
    "preempt",
    "node fail",
    "time limit",
    "wall-time",
    "walltime",
    "scancel",
    "cancelled by user",
    "cancelled at",
    "no such file",
    "permission denied",
    "invalid ",
    "missing ",
    "shape mismatch",
    "cublas_status_alloc_failed",
    "bad token",
    "bad sample",
    "token window",
    "skipping",
    "quarantine",
    "segmentation fault",
    "segfault",
    "illegal instruction",
    "core dumped",
    "oom_kill",
    "oom killed",
    "out of memory: killed process",
    "memory cgroup out of memory",
    "watchdog",
    "connection reset",
    "connection closed",
    "connection lost",
    "broken pipe",
    "peer closed",
    "disconnected",
    "tcpstore",
    "received 0 bytes",
)
_NONFINITE_TRIGGER_RE = re.compile(
    r"(?<![a-z0-9_])(?:nan|[-+]?inf(?:inity)?)(?![a-z0-9_])" r"|non[- ]?finite",
    re.I,
)

_ROW_TRIGGER_TERMS: dict[str, tuple[str, ...]] = {
    "gpu_hardware_fault": ("xid", "ecc", "gpu", "nvlink", "pcie", "thermal"),
    "peer_gpu_memory_access_failure": ("peer gpu",),
    "rdma_memory_registration_failed": ("ibv_reg", "reg_mr"),
    "infra_policy_event": ("slurm", "preempt", "node fail", "node_fail"),
    "time_limit": ("time limit", "wall-time", "walltime", "wall time"),
    "user_cancelled": ("scancel", "cancelled by user", "user "),
    "worker_exited_on_signal": ("exitcode", "local_rank", "worker exited"),
    "worker_self_aborted": ("exitcode", "local_rank", "worker exited"),
    "observed_exception": ("error", "exception", "assertion"),
    "configuration_validation_failure": ("invalid ", "missing "),
    "argument_validation_failure": ("invalid argument",),
    "artifact_or_path_not_found": ("no such file or directory",),
    "checkpoint_compatibility_mismatch": ("checkpoint",),
    "shape_mismatch": ("shape mismatch",),
    "filesystem_permission_denied": ("permissionerror", "permission denied", "eacces"),
    "cuda_oom": (
        "cuda out of memory",
        "cuda error: out of memory",
        "outofmemoryerror",
        "cublas_status_alloc_failed",
    ),
    "bad_token_or_window": (
        "bad token",
        "bad sample",
        "token window",
        "skipping",
        "skip ",
        "quarantine",
    ),
    "framework_crash": (
        "segmentation fault",
        "segfault",
        "illegal instruction",
        "core dumped",
    ),
    "cuda_oom_confirmation": ("cuda failure", "calloc async"),
    "scheduler_cancellation_marker": ("cancelled at",),
    "host_oom_task_killed": ("out of memory",),
    "allocator_budget_exhausted": ("budget exceeded", "budget exhausted"),
    "storage_capacity_exhausted": ("no space left", "disk quota exceeded"),
    "checkpoint_write_truncated": ("unexpected pos", "inline_container"),
    "linux_oom_kill_confirmation": (
        "oom_kill",
        "oom killed",
        "out of memory",
        "memory cgroup",
    ),
    "observed_distributed_operation_timeout": ("timeout", "timed out"),
    "nccl_rdma_port_error_event": ("net/ib", "port error"),
    "nccl_cascade": ("nccl",),
    "cuda_previous_error_cascade": ("previous error", "nccl warn cuda failure"),
    "terminal_transport_failure_surface": (
        "connection reset",
        "connection closed",
        "connection lost",
        "broken pipe",
        "peer closed",
        "disconnected",
        "tcpstore",
        "socket",
        "received 0 bytes",
    ),
}


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    for term in terms:
        if term in text:
            return True
    return False


def _row_triggered(
    registry_id: str,
    lowered: str,
    *,
    has_nonfinite_trigger: bool,
) -> bool:
    if registry_id == "nan_or_inf":
        return has_nonfinite_trigger
    return _contains_any(lowered, _ROW_TRIGGER_TERMS[registry_id])


def match_registry(
    line: str,
    *,
    diagnostic_checked: bool = False,
    lowered: str | None = None,
) -> list[SignatureRegistryRow]:
    lowered = lowered if lowered is not None else line.lower()
    has_nonfinite_trigger = _NONFINITE_TRIGGER_RE.search(lowered) is not None
    if not _contains_any(lowered, _REGISTRY_TRIGGER_TERMS) and not has_nonfinite_trigger:
        return []
    if not diagnostic_checked and diagnostic_context_kind(line) is not None:
        return []
    return [
        row
        for row in MVP_SIGNATURES
        if _row_triggered(
            row.registry_id,
            lowered,
            has_nonfinite_trigger=has_nonfinite_trigger,
        )
        and row.pattern.search(line)
    ]


def failure_signal_classifiers(line: str) -> tuple[str, ...]:
    """Return policy-neutral classifiers for an observed failure line."""

    classifiers: list[str] = []
    if _CUDA_OOM_RE.search(line) or _NCCL_DEVICE_OOM_RE.search(line):
        classifiers.append(FailureClassifier.CUDA_OOM.value)
    if _PORT_BIND_CONFLICT_RE.search(line):
        classifiers.append(FailureClassifier.PORT_BIND_CONFLICT.value)
    if _REJECTED_NONFINITE_ITERATION_RE.search(line):
        classifiers.extend(
            (
                FailureClassifier.NAN_OR_INF.value,
                FailureClassifier.REJECTED_NONFINITE_ITERATION.value,
            )
        )
    return tuple(classifiers)


def parse_nccl_rdma_port_lifecycle_event(line: str) -> NcclRdmaPortLifecycleMatch | None:
    """Parse an explicit NCCL RDMA port lifecycle event from NET/IB output."""

    match = _NCCL_RDMA_PORT_LIFECYCLE_RE.search(line)
    if match is None:
        return None
    node_match = _NCCL_NET_IB_SOURCE_NODE_RE.search(line)
    return NcclRdmaPortLifecycleMatch(
        event_type=match.group("event_type").lower().replace(" ", "_"),
        device=match.group("device"),
        port=match.group("port"),
        event_code=int(match.group("event_code")),
        source_dialect="nccl_net_ib",
        node=node_match.group("node") if node_match is not None else None,
    )


def diagnostic_context_kind(line: str) -> str | None:
    """Return the stable role for non-causal CUDA/PyTorch debugging advice."""

    for kind, pattern in _DIAGNOSTIC_CONTEXT_PATTERNS:
        if pattern.search(line):
            return kind
    return None


def diagnostic_uncertainty_kind(line: str) -> str | None:
    """Identify causal suggestions without hiding the observed error line."""

    if _CONDITIONAL_CAUSE_RE.search(line):
        return "conditional_cause_language"
    return None


def signature_for(row: SignatureRegistryRow, line: str) -> str:
    match = row.pattern.search(line)
    if match is None:
        return line.strip()
    return match.group(0).strip()


def fingerprint_components(row: SignatureRegistryRow, line: str) -> list[str]:
    lowered = line.lower()
    if row.registry_id in ("cuda_oom", "cuda_oom_confirmation"):
        return ["allocation_failure"]
    if row.registry_id == "nccl_cascade":
        if "watchdog" in lowered:
            return ["watchdog_timeout"]
        return ["comm_abort"]
    if row.registry_id == "observed_distributed_operation_timeout":
        return ["collective_operation_timeout"]
    if row.registry_id == "nccl_rdma_port_error_event":
        return ["async_port_error"]
    if row.registry_id == "cuda_previous_error_cascade":
        return ["previous_capture_error"]
    if row.registry_id == "terminal_transport_failure_surface":
        if "tcpstore" in lowered:
            return ["tcpstore_connection_loss"]
        if "broken pipe" in lowered:
            return ["broken_pipe"]
        if "reset" in lowered:
            return ["connection_reset"]
        if "received 0 bytes" in lowered:
            return ["zero_byte_receive"]
        return ["connection_loss"]
    if row.registry_id == "time_limit":
        return ["time_limit"]
    if row.registry_id == "bad_token_or_window":
        return ["bad_token_or_window"]
    if row.registry_id == "nan_or_inf":
        if "grad norm" in lowered or "gradient" in lowered:
            return ["non_finite_gradient"]
        if "loss" in lowered:
            return ["non_finite_loss"]
        return ["non_finite_signal"]
    if row.registry_id == "gpu_hardware_fault":
        return ["hardware_event"]
    if row.registry_id == "peer_gpu_memory_access_failure":
        return ["peer_gpu_memory_access"]
    if row.registry_id == "infra_policy_event":
        return ["scheduler_or_node_event"]
    if row.registry_id == "user_cancelled":
        return ["user_cancelled"]
    if row.registry_id == "configuration_validation_failure":
        if "invalid option" in lowered:
            return ["invalid_option"]
        if "invalid config" in lowered or "invalid configuration" in lowered:
            return ["invalid_configuration"]
        if "missing key" in lowered:
            return ["missing_key"]
        return ["missing_configuration"]
    if row.registry_id == "argument_validation_failure":
        return ["invalid_argument"]
    if row.registry_id == "artifact_or_path_not_found":
        return ["not_found"]
    if row.registry_id == "checkpoint_compatibility_mismatch":
        return ["compatibility_mismatch"]
    if row.registry_id == "shape_mismatch":
        return ["shape_mismatch"]
    return [signature_for(row, line)]


def root_fingerprint(row: SignatureRegistryRow, line: str) -> str | None:
    if row.registry_id == "observed_exception":
        return None
    return fingerprint_for(row.registry_id, fingerprint_components(row, line))
