# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cluster class for Kubernetes deployments (one JobSet child Job per segment).

Node index comes from environment variables that the pod manifest sets from the
downward API. Topology labels and the node's taints come from the Kubernetes API,
read through the pod's service account (it needs ``get`` on ``nodes``).
"""

import hashlib
import logging
import os
import ssl
import threading
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import httpx

from ..retry import retry_with_delay
from .base import BaseCluster

logger = logging.getLogger("nvrx")

_SERVICE_ACCOUNT_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"

# infra_rank = [topology levels, broadest first | base rank]. It must stay below 2**63
# (OpenTelemetry integer attributes and the rendezvous use signed 64-bit values).
BASE_RANK_BITS = 20
TOTAL_RANK_BITS = 63
MAX_TOPOLOGY_LEVELS = 8

DEFAULT_DOMAIN_LABEL = "nvidia.com/gpu.clique"
DEFAULT_TOPOLOGY_LABEL_PREFIX = "fabric.topograph.run/tier-"

_HARD_TAINT_EFFECTS = ("NoSchedule", "NoExecute")


class NodeApiError(RuntimeError):
    """The node API could not be read (network, TLS, HTTP or JSON error). Worth retrying."""


def default_topology_labels(levels: int) -> List[str]:
    """Return the Topograph tier labels for ``levels`` levels, broadest first.

    ``tier-0`` is the level nearest the node (the leaf switch), so three levels are
    ``tier-2, tier-1, tier-0``.
    """
    if levels < 1:
        return []
    return [f"{DEFAULT_TOPOLOGY_LABEL_PREFIX}{i}" for i in range(levels - 1, -1, -1)]


def _stable_hash(value: str, bits: int) -> int:
    """Hash a label value to ``bits`` bits. Stable across processes and machines."""
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << bits) - 1)


class K8sCluster(BaseCluster):
    """Reads node identity from pod environment variables and the Kubernetes node API."""

    name = "k8s"

    def __init__(
        self,
        topology_labels: Sequence[str] = (),
        domain_label: str = DEFAULT_DOMAIN_LABEL,
        pods_per_job: Optional[int] = None,
        fetch_node: Optional[Callable[[str], dict]] = None,
        api_attempts: int = 6,
        retry_delay_ms: int = 2000,
    ):
        """Create the cluster object.

        Args:
            topology_labels: Node labels that give the switch hierarchy, broadest first. If
                given, every node must have every label (a missing one is an error).
                If empty, the rank is the plain node index.
            domain_label: Node label that holds the NVLink domain id.
            pods_per_job: Pods in one JobSet child Job (the segment size). Needed to turn a
                child Job index and a pod index into one node index.
            fetch_node: Returns the node object for a node name. Tests pass a fake; by
                default the Kubernetes API is called.
            api_attempts: How many times to try the node API before giving up.
            retry_delay_ms: Pause between node API attempts.
        """
        labels = list(topology_labels)
        if len(labels) > MAX_TOPOLOGY_LEVELS:
            raise ValueError(f"At most {MAX_TOPOLOGY_LEVELS} topology levels are supported")
        self._topology_labels = labels
        self._domain_label = domain_label
        if pods_per_job is not None and pods_per_job < 1:
            raise ValueError(f"pods_per_job must be at least 1, got {pods_per_job}")
        self._pods_per_job = pods_per_job
        self._fetch_node = fetch_node or self._fetch_node_from_api
        self._api_attempts = api_attempts
        self._retry_delay_ms = retry_delay_ms
        self._lock = threading.Lock()
        self._labels: Optional[Dict[str, str]] = None
        self._baseline_taints: Optional[FrozenSet[Tuple[str, str]]] = None

    # ----- node index (environment only; no API call) -----

    def base_rank(self) -> int:
        """Plain node index, unique per pod. Returns -1 if no source is set.

        Precedence: NVRX_INFRA_RANK; then NVRX_JOB_INDEX * pods_per_job +
        JOB_COMPLETION_INDEX (a JobSet child Job index and the pod index inside it);
        then JOB_COMPLETION_INDEX alone; then GROUP_RANK. pods_per_job comes from
        --ft-segment.
        """
        explicit = os.getenv("NVRX_INFRA_RANK")
        if explicit is not None:
            return self._non_negative("NVRX_INFRA_RANK", explicit)

        completion_index = os.getenv("JOB_COMPLETION_INDEX")
        if completion_index is not None:
            index = self._non_negative("JOB_COMPLETION_INDEX", completion_index)
            job_index = os.getenv("NVRX_JOB_INDEX")
            if job_index is None:
                return index
            if self._pods_per_job is None:
                raise RuntimeError(
                    "NVRX_JOB_INDEX is set, so the node index needs the number of pods per "
                    "child Job. Pass --ft-segment (the segment size), or set NVRX_INFRA_RANK."
                )
            return self._non_negative("NVRX_JOB_INDEX", job_index) * self._pods_per_job + index

        group_rank = os.getenv("GROUP_RANK")
        if group_rank is not None:
            return self._non_negative("GROUP_RANK", group_rank)
        return -1

    @staticmethod
    def _non_negative(name: str, value: str) -> int:
        try:
            number = int(value)
        except ValueError:
            raise ValueError(f"{name}={value!r} is not an integer") from None
        if number < 0:
            raise ValueError(f"{name}={value!r} must not be negative")
        return number

    def infra_rank(self, skip_nodename_logic: bool = False) -> int:
        """Node index, with the node's switch position in the high bits if topology labels are set.

        Nodes under the same switches get ranks that sort next to each other, so the
        rendezvous keeps neighbours together. Order among sibling switches is arbitrary
        but the same on every node. A hash collision only weakens grouping at that
        level; ranks stay unique because the low bits hold the node index.
        """
        base = self.base_rank()
        if skip_nodename_logic or not self._topology_labels:
            return base
        if base < 0:
            raise RuntimeError(
                "Topology labels are configured but no node index is set "
                "(NVRX_INFRA_RANK, or JOB_COMPLETION_INDEX)."
            )
        if base >= (1 << BASE_RANK_BITS):
            raise ValueError(
                f"Node index {base} does not fit in {BASE_RANK_BITS} bits; "
                "it cannot be combined with topology labels."
            )
        labels = self._node_labels()
        bits = (TOTAL_RANK_BITS - BASE_RANK_BITS) // len(self._topology_labels)
        key = 0
        for label in self._topology_labels:
            value = labels.get(label)
            if value is None:
                raise RuntimeError(
                    f"Node {os.getenv('NVRX_NODE_NAME')} has no label {label!r}, but "
                    "--ft-topology-labels requires it on every node. Label the node, or "
                    "do not pass the flag."
                )
            key = (key << bits) | _stable_hash(value, bits)
        rank = (key << BASE_RANK_BITS) | base
        logger.debug(f"infra_rank={rank} (base={base}, topology levels={self._topology_labels})")
        return rank

    def is_job_array(self) -> bool:
        """True when running as one child Job of a JobSet (NVRX_JOB_INDEX is set)."""
        return os.getenv("NVRX_JOB_INDEX") is not None

    def replacement_group_id(self) -> Optional[str]:
        """NVRX_REPLACEMENT_GROUP_ID if set, otherwise "<child Job index>.<restart attempt>".

        The rendezvous drops every participant of a group that failed its pre-join check, for
        the rest of that round. JobSet recreates a failed child Job with the same index, so the
        index alone would also drop its healthy replacement pods. The restart attempt
        (NVRX_JOB_RESTART_ATTEMPT, the label jobset.sigs.k8s.io/job-restart-attempt) changes
        with each recreation and is the same for all pods of one child Job. Without it, only
        the index is returned.
        """
        group_id = os.getenv("NVRX_REPLACEMENT_GROUP_ID")
        if group_id is not None:
            return group_id
        job_index = os.getenv("NVRX_JOB_INDEX")
        attempt = os.getenv("NVRX_JOB_RESTART_ATTEMPT")
        if job_index is None or attempt is None:
            return job_index
        return f"{job_index}.{attempt}"

    def replacement_group_size(self) -> Optional[int]:
        """Pods per child Job (--ft-segment) when running under a JobSet, else None."""
        if not self.is_job_array():
            return None
        if not self._pods_per_job:
            raise RuntimeError(
                "Running under a JobSet but --ft-segment is not set. Cannot derive "
                "replacement_group_size."
            )
        return self._pods_per_job

    def exit_zero_on_signal(self) -> bool:
        """SIGTERM means the pod was evicted or deleted. Exit non-zero so JobSet replaces the child Job."""
        return False

    def job_id(self) -> Optional[str]:
        """NVRX_JOB_ID if set, otherwise the JobSet UID (NVRX_JOBSET_UID).

        The UID is unique per JobSet object, so a second run under the same JobSet name
        gets a different id. It does not change when a child Job is replaced.
        """
        return os.getenv("NVRX_JOB_ID") or os.getenv("NVRX_JOBSET_UID") or None

    def log_rank(self) -> Optional[int]:
        """Plain node index for log prefixes, or None if unknown."""
        base = self.base_rank()
        return base if base >= 0 else None

    def log_local_rank(self) -> Optional[int]:
        """One launcher per pod, so the local index is 0."""
        return 0

    # ----- node API (labels are cached; taints are read fresh) -----

    def domain_id(self) -> str:
        """NVLink domain id from the node label (default nvidia.com/gpu.clique)."""
        value = self._node_labels().get(self._domain_label)
        if not value:
            raise RuntimeError(
                f"Node {os.getenv('NVRX_NODE_NAME')} has no label {self._domain_label!r}, "
                "which gives its NVLink domain."
            )
        return value

    def capture_baseline(self) -> None:
        """Remember the node's current taints. Later check_node_health calls report new ones."""
        self._node_labels()

    def check_node_health(self) -> Optional[str]:
        """Return a reason if the node is cordoned or has a new NoSchedule/NoExecute taint.

        Taints present when the baseline was taken (pod start) are ignored: the scheduler
        only placed this pod because it tolerates them. If the API cannot be reached, the
        node is reported healthy; an API outage should not fail good nodes.
        """
        try:
            node = self._fetch_with_retry()
        except RuntimeError as exc:
            logger.warning(f"Cannot check node health, assuming healthy: {exc}")
            return None
        with self._lock:
            if self._baseline_taints is None:
                self._remember(node)
            baseline = self._baseline_taints
        spec = node.get("spec") or {}
        if spec.get("unschedulable"):
            return "node is cordoned"
        new_taints = sorted(
            f"{t.get('key')}:{t.get('effect')}"
            for t in spec.get("taints") or []
            if t.get("effect") in _HARD_TAINT_EFFECTS
            and (t.get("key"), t.get("effect")) not in baseline
        )
        if new_taints:
            return "node has new taints: " + ", ".join(new_taints)
        return None

    def scheduler_health_checker(
        self, segment_health_check_dir: Optional[str] = None
    ) -> Optional[Callable[[], bool]]:
        """Check that the node is not cordoned and has no new taint. Logs the reason on failure.

        The check always runs. ``segment_health_check_dir`` is unused: Kubernetes reads the
        node object from the API, so there is no health directory. The parameter exists only
        to match the base class signature.
        """

        def node_is_ok() -> bool:
            problem = self.check_node_health()
            if problem:
                logger.error(f"Node {os.getenv('NVRX_NODE_NAME')} is marked bad: {problem}")
            return problem is None

        return node_is_ok

    def _node_labels(self) -> Dict[str, str]:
        """Labels of this node, read once per process and kept in memory."""
        with self._lock:
            if self._labels is not None:
                return self._labels
        node = self._fetch_with_retry()
        with self._lock:
            if self._labels is None:
                self._remember(node)
            return self._labels

    def _remember(self, node: dict) -> None:
        """Store labels and baseline taints from a node object. Call with the lock held."""
        self._labels = dict((node.get("metadata") or {}).get("labels") or {})
        taints = (node.get("spec") or {}).get("taints") or []
        self._baseline_taints = frozenset(
            (t.get("key"), t.get("effect"))
            for t in taints
            if t.get("effect") in _HARD_TAINT_EFFECTS
        )

    def _fetch_with_retry(self) -> dict:
        node_name = os.getenv("NVRX_NODE_NAME")
        if not node_name:
            raise RuntimeError(
                "NVRX_NODE_NAME is not set. Set it in the pod manifest from the downward API "
                "(fieldRef spec.nodeName)."
            )
        last_error: Optional[NodeApiError] = None
        for _ in retry_with_delay(self._retry_delay_ms, max_retries=self._api_attempts - 1):
            try:
                return self._fetch_node(node_name)
            except NodeApiError as exc:
                last_error = exc
        raise RuntimeError(
            f"Could not read node {node_name} from the Kubernetes API after "
            f"{self._api_attempts} attempts: {last_error}"
        )

    @staticmethod
    def _fetch_node_from_api(node_name: str) -> dict:
        host = os.getenv("KUBERNETES_SERVICE_HOST")
        port = os.getenv("KUBERNETES_SERVICE_PORT", "443")
        if not host:
            raise RuntimeError("KUBERNETES_SERVICE_HOST is not set; not running in a pod?")
        try:
            # The token rotates, so read it on every call.
            with open(f"{_SERVICE_ACCOUNT_DIR}/token", encoding="utf-8") as f:
                token = f.read().strip()
            context = ssl.create_default_context(cafile=f"{_SERVICE_ACCOUNT_DIR}/ca.crt")
            if ":" in host:  # IPv6
                host = f"[{host}]"
            # resourceVersion=0 lets the API server answer from its cache, which is cheap.
            response = httpx.get(
                f"https://{host}:{port}/api/v1/nodes/{node_name}",
                params={"resourceVersion": "0"},
                headers={"Authorization": f"Bearer {token}"},
                verify=context,
                timeout=10,
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise NodeApiError(f"HTTP {exc.response.status_code} from the node API") from None
        except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError) as exc:
            # transport and timeout errors, unreadable token or CA file, bad JSON
            raise NodeApiError(f"{type(exc).__name__}: {exc}") from None
