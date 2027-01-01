# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for K8sCluster: node index, topology-encoded rank, domain id and node health."""

import random

import httpx
import pytest

import nvidia_resiliency_ext.shared_utils.cluster as cluster_mod
import nvidia_resiliency_ext.shared_utils.cluster.k8s as k8s_mod
from nvidia_resiliency_ext.shared_utils.cluster import K8sCluster, set_cluster
from nvidia_resiliency_ext.shared_utils.cluster.k8s import (
    BASE_RANK_BITS,
    TOTAL_RANK_BITS,
    NodeApiError,
    default_topology_labels,
)

TIERS = default_topology_labels(3)  # tier-2 (core) ... tier-0 (leaf)

_ENV_VARS = (
    "NVRX_INFRA_RANK",
    "NVRX_JOB_INDEX",
    "JOB_COMPLETION_INDEX",
    "GROUP_RANK",
    "NVRX_NODE_NAME",
    "NVRX_REPLACEMENT_GROUP_ID",
    "NVRX_JOB_RESTART_ATTEMPT",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(cluster_mod, "_cluster", None)
    monkeypatch.setattr("nvidia_resiliency_ext.shared_utils.retry.time.sleep", lambda _s: None)


def node(labels=None, taints=None, unschedulable=False):
    obj = {"metadata": {"labels": labels or {}}, "spec": {}}
    if taints:
        obj["spec"]["taints"] = taints
    if unschedulable:
        obj["spec"]["unschedulable"] = True
    return obj


class FakeApi:
    """Stands in for the Kubernetes node API and counts calls."""

    def __init__(self, obj):
        self.obj = obj
        self.calls = 0
        self.fail_first = 0

    def __call__(self, node_name):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise NodeApiError("connection refused")
        return self.obj


def make(api, **kwargs):
    return K8sCluster(fetch_node=api, **kwargs)


def test_default_topology_labels_are_broadest_first():
    assert default_topology_labels(3) == [
        "fabric.topograph.run/tier-2",
        "fabric.topograph.run/tier-1",
        "fabric.topograph.run/tier-0",
    ]
    assert default_topology_labels(0) == []


class TestBaseRank:
    def test_unset_is_minus_one(self):
        assert K8sCluster().base_rank() == -1
        assert K8sCluster().log_rank() is None

    def test_explicit_wins(self, monkeypatch):
        monkeypatch.setenv("NVRX_INFRA_RANK", "11")
        monkeypatch.setenv("JOB_COMPLETION_INDEX", "3")
        assert K8sCluster().base_rank() == 11

    def test_jobset_index_and_pod_index(self, monkeypatch):
        monkeypatch.setenv("NVRX_JOB_INDEX", "2")
        monkeypatch.setenv("JOB_COMPLETION_INDEX", "3")
        cluster = K8sCluster(pods_per_job=4)
        assert cluster.base_rank() == 2 * 4 + 3
        assert cluster.log_rank() == 11

    def test_plain_indexed_job(self, monkeypatch):
        monkeypatch.setenv("JOB_COMPLETION_INDEX", "5")
        assert K8sCluster().base_rank() == 5

    def test_group_rank_fallback(self, monkeypatch):
        monkeypatch.setenv("GROUP_RANK", "7")
        assert K8sCluster().base_rank() == 7

    def test_job_index_without_pods_per_job_is_an_error(self, monkeypatch):
        monkeypatch.setenv("NVRX_JOB_INDEX", "1")
        monkeypatch.setenv("JOB_COMPLETION_INDEX", "0")
        with pytest.raises(RuntimeError, match="--ft-segment"):
            K8sCluster().base_rank()

    def test_pods_per_job_must_be_positive(self):
        with pytest.raises(ValueError, match="at least 1"):
            K8sCluster(pods_per_job=0)

    @pytest.mark.parametrize("value", ["-1", "abc"])
    def test_bad_values_are_errors(self, monkeypatch, value):
        monkeypatch.setenv("NVRX_INFRA_RANK", value)
        with pytest.raises(ValueError):
            K8sCluster().base_rank()


class TestGroups:
    def test_job_array_follows_job_index(self, monkeypatch):
        assert not K8sCluster().is_job_array()
        monkeypatch.setenv("NVRX_JOB_INDEX", "1")
        assert K8sCluster().is_job_array()

    def test_replacement_group_id(self, monkeypatch):
        cluster = K8sCluster()
        assert cluster.replacement_group_id() is None
        monkeypatch.setenv("NVRX_JOB_INDEX", "3")
        assert cluster.replacement_group_id() == "3"
        monkeypatch.setenv("NVRX_REPLACEMENT_GROUP_ID", "g")
        assert cluster.replacement_group_id() == "g"

    def test_replacement_group_id_changes_when_the_child_job_is_recreated(self, monkeypatch):
        """A recreated child Job keeps its index, so its replacement must not share the id of
        the group that was marked unhealthy."""
        cluster = K8sCluster()
        monkeypatch.setenv("NVRX_JOB_INDEX", "1")
        monkeypatch.setenv("NVRX_JOB_RESTART_ATTEMPT", "0")
        first = cluster.replacement_group_id()
        monkeypatch.setenv("NVRX_JOB_RESTART_ATTEMPT", "1")
        second = cluster.replacement_group_id()
        assert (first, second) == ("1.0", "1.1")

    def test_replacement_group_id_override_wins_over_restart_attempt(self, monkeypatch):
        monkeypatch.setenv("NVRX_JOB_INDEX", "1")
        monkeypatch.setenv("NVRX_JOB_RESTART_ATTEMPT", "4")
        monkeypatch.setenv("NVRX_REPLACEMENT_GROUP_ID", "g")
        assert K8sCluster().replacement_group_id() == "g"

    def test_restart_attempt_without_a_job_index_gives_no_group(self, monkeypatch):
        monkeypatch.setenv("NVRX_JOB_RESTART_ATTEMPT", "4")
        assert K8sCluster().replacement_group_id() is None

    def test_log_local_rank_is_zero(self):
        assert K8sCluster().log_local_rank() == 0


class TestTopologyRank:
    @pytest.fixture(autouse=True)
    def node_name(self, monkeypatch):
        monkeypatch.setenv("NVRX_NODE_NAME", "n1")

    def labels(self, core, agg, leaf):
        return {TIERS[0]: core, TIERS[1]: agg, TIERS[2]: leaf}

    def rank_of(self, monkeypatch, base, labels, skip=False):
        monkeypatch.setenv("NVRX_INFRA_RANK", str(base))
        return make(FakeApi(node(labels)), topology_labels=TIERS).infra_rank(skip)

    def test_no_labels_means_plain_rank(self, monkeypatch):
        monkeypatch.setenv("NVRX_INFRA_RANK", "9")
        api = FakeApi(node())
        assert make(api).infra_rank() == 9
        assert api.calls == 0  # no API call without topology labels

    def test_skip_nodename_logic_returns_plain_rank(self, monkeypatch):
        labels = self.labels("c", "a", "l")
        assert self.rank_of(monkeypatch, 4, labels, skip=True) == 4

    def test_low_bits_are_the_node_index(self, monkeypatch):
        rank = self.rank_of(monkeypatch, 5, self.labels("c", "a", "l"))
        assert rank & ((1 << BASE_RANK_BITS) - 1) == 5
        assert rank >> BASE_RANK_BITS > 0

    def test_deterministic(self, monkeypatch):
        labels = self.labels("c", "a", "l")
        assert self.rank_of(monkeypatch, 5, labels) == self.rank_of(monkeypatch, 5, labels)

    def test_same_switches_give_adjacent_groups(self, monkeypatch):
        """Nodes under the same leaf share all topology bits, so they sort together."""
        a = self.rank_of(monkeypatch, 1, self.labels("c", "a", "l1"))
        b = self.rank_of(monkeypatch, 2, self.labels("c", "a", "l1"))
        assert a >> BASE_RANK_BITS == b >> BASE_RANK_BITS
        other = self.rank_of(monkeypatch, 3, self.labels("c", "a", "l2"))
        assert other >> BASE_RANK_BITS != a >> BASE_RANK_BITS

    def test_outer_level_dominates_order(self, monkeypatch):
        """Nodes in the same aggregation switch stay together across leaf switches."""
        rng = random.Random(7)
        nodes = []
        for base in range(60):
            agg = f"agg-{rng.randrange(3)}"
            leaf = f"{agg}-leaf-{rng.randrange(4)}"
            nodes.append((base, agg, leaf))
        ranks = {
            base: self.rank_of(monkeypatch, base, self.labels("core", agg, leaf))
            for base, agg, leaf in nodes
        }
        assert len(set(ranks.values())) == len(ranks)  # unique
        assert all(0 <= r < (1 << TOTAL_RANK_BITS) for r in ranks.values())
        ordered = [agg for _, agg, _ in sorted(nodes, key=lambda n: ranks[n[0]])]
        # Each aggregation switch forms one contiguous run (barring a hash collision).
        runs = sum(1 for i, agg in enumerate(ordered) if i == 0 or ordered[i - 1] != agg)
        assert runs == len(set(ordered))

    def test_missing_label_fails_closed(self, monkeypatch):
        monkeypatch.setenv("NVRX_INFRA_RANK", "1")
        cluster = make(FakeApi(node({TIERS[0]: "c", TIERS[1]: "a"})), topology_labels=TIERS)
        with pytest.raises(RuntimeError, match="tier-0"):
            cluster.infra_rank()

    def test_needs_a_node_index(self):
        cluster = make(FakeApi(node(self.labels("c", "a", "l"))), topology_labels=TIERS)
        with pytest.raises(RuntimeError, match="no node index"):
            cluster.infra_rank()

    def test_index_too_large(self, monkeypatch):
        with pytest.raises(ValueError, match="does not fit"):
            self.rank_of(monkeypatch, 1 << BASE_RANK_BITS, self.labels("c", "a", "l"))

    def test_too_many_levels(self):
        with pytest.raises(ValueError, match="At most"):
            K8sCluster(topology_labels=[f"l{i}" for i in range(9)])

    def test_labels_are_cached(self, monkeypatch):
        monkeypatch.setenv("NVRX_INFRA_RANK", "1")
        api = FakeApi(node(self.labels("c", "a", "l")))
        cluster = make(api, topology_labels=TIERS)
        for _ in range(5):
            cluster.infra_rank()
        assert api.calls == 1


class TestDomainId:
    def test_reads_label(self, monkeypatch):
        monkeypatch.setenv("NVRX_NODE_NAME", "n1")
        cluster = make(FakeApi(node({"nvidia.com/gpu.clique": "uuid.1"})))
        assert cluster.domain_id() == "uuid.1"

    def test_custom_label(self, monkeypatch):
        monkeypatch.setenv("NVRX_NODE_NAME", "n1")
        cluster = make(FakeApi(node({"my/domain": "d"})), domain_label="my/domain")
        assert cluster.domain_id() == "d"

    def test_missing_label_is_an_error(self, monkeypatch):
        monkeypatch.setenv("NVRX_NODE_NAME", "n1")
        with pytest.raises(RuntimeError, match="gpu.clique"):
            make(FakeApi(node())).domain_id()


class TestApiAccess:
    def test_needs_node_name(self):
        with pytest.raises(RuntimeError, match="NVRX_NODE_NAME"):
            make(FakeApi(node())).domain_id()

    def test_retries_then_succeeds(self, monkeypatch):
        monkeypatch.setenv("NVRX_NODE_NAME", "n1")
        api = FakeApi(node({"nvidia.com/gpu.clique": "d"}))
        api.fail_first = 3
        assert make(api).domain_id() == "d"
        assert api.calls == 4

    def test_gives_up_with_a_clear_error(self, monkeypatch):
        monkeypatch.setenv("NVRX_NODE_NAME", "n1")
        api = FakeApi(node())
        api.fail_first = 99
        with pytest.raises(RuntimeError, match="after 6 attempts"):
            make(api).domain_id()
        assert api.calls == 6


class TestNodeHealth:
    @pytest.fixture(autouse=True)
    def node_name(self, monkeypatch):
        monkeypatch.setenv("NVRX_NODE_NAME", "n1")

    def test_healthy(self):
        assert make(FakeApi(node())).check_node_health() is None

    def test_cordoned(self):
        api = FakeApi(node())
        cluster = make(api)
        cluster.capture_baseline()
        api.obj = node(unschedulable=True)
        assert cluster.check_node_health() == "node is cordoned"

    @pytest.mark.parametrize("effect", ["NoSchedule", "NoExecute"])
    def test_new_hard_taint(self, effect):
        api = FakeApi(node())
        cluster = make(api)
        cluster.capture_baseline()
        api.obj = node(taints=[{"key": "nvrx-bad", "value": "true", "effect": effect}])
        assert cluster.check_node_health() == f"node has new taints: nvrx-bad:{effect}"

    def test_prefer_no_schedule_is_ignored(self):
        api = FakeApi(node())
        cluster = make(api)
        cluster.capture_baseline()
        api.obj = node(taints=[{"key": "soft", "effect": "PreferNoSchedule"}])
        assert cluster.check_node_health() is None

    def test_baseline_taints_are_ignored(self):
        gpu_taint = {"key": "nvidia.com/gpu", "value": "present", "effect": "NoSchedule"}
        api = FakeApi(node(taints=[gpu_taint]))
        cluster = make(api)
        cluster.capture_baseline()
        assert cluster.check_node_health() is None
        api.obj = node(taints=[gpu_taint, {"key": "nvrx-bad", "effect": "NoExecute"}])
        assert cluster.check_node_health() == "node has new taints: nvrx-bad:NoExecute"

    def test_taints_are_read_fresh_each_time(self):
        api = FakeApi(node())
        cluster = make(api)
        cluster.capture_baseline()
        cluster.check_node_health()
        cluster.check_node_health()
        assert api.calls == 3

    def test_api_failure_reports_healthy(self):
        api = FakeApi(node())
        api.fail_first = 99
        assert make(api).check_node_health() is None

    def test_scheduler_checker_is_bool_and_logs_reason(self):
        cluster = make(FakeApi(node(unschedulable=True)))
        check = cluster.scheduler_health_checker("/ignored")
        assert check() is False
        assert make(FakeApi(node())).scheduler_health_checker()() is True


def test_set_cluster_passes_options(monkeypatch):
    cluster = set_cluster("k8s", topology_labels=TIERS, domain_label="x/y")
    assert isinstance(cluster, K8sCluster)
    assert cluster._topology_labels == TIERS
    assert cluster._domain_label == "x/y"


class TestNodeApiCall:
    """The real HTTP call, with httpx.get replaced."""

    @pytest.fixture(autouse=True)
    def pod_env(self, monkeypatch, tmp_path):
        (tmp_path / "token").write_text("tok1\n")
        monkeypatch.setattr(k8s_mod, "_SERVICE_ACCOUNT_DIR", str(tmp_path))
        monkeypatch.setattr(k8s_mod.ssl, "create_default_context", lambda cafile=None: "ctx")
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
        monkeypatch.setenv("KUBERNETES_SERVICE_PORT", "443")
        self.dir = tmp_path

    def fake_get(self, monkeypatch, handler):
        calls = []

        def get(url, **kwargs):
            calls.append((url, kwargs))
            return handler(url, kwargs)

        monkeypatch.setattr(k8s_mod.httpx, "get", get)
        return calls

    @staticmethod
    def response(status, body=None):
        request = httpx.Request("GET", "https://x")
        return httpx.Response(status, json=body or {}, request=request)

    def test_success_sends_token_and_cache_param(self, monkeypatch):
        calls = self.fake_get(monkeypatch, lambda u, k: self.response(200, {"a": 1}))
        assert K8sCluster._fetch_node_from_api("n1") == {"a": 1}
        url, kwargs = calls[0]
        assert url == "https://10.0.0.1:443/api/v1/nodes/n1"
        assert kwargs["params"] == {"resourceVersion": "0"}
        assert kwargs["headers"] == {"Authorization": "Bearer tok1"}
        assert kwargs["verify"] == "ctx"

    def test_token_is_read_on_every_call(self, monkeypatch):
        calls = self.fake_get(monkeypatch, lambda u, k: self.response(200))
        K8sCluster._fetch_node_from_api("n1")
        (self.dir / "token").write_text("tok2")
        K8sCluster._fetch_node_from_api("n1")
        assert calls[1][1]["headers"]["Authorization"] == "Bearer tok2"

    def test_http_error_is_node_api_error(self, monkeypatch):
        self.fake_get(monkeypatch, lambda u, k: self.response(403))
        with pytest.raises(NodeApiError, match="HTTP 403"):
            K8sCluster._fetch_node_from_api("n1")

    def test_timeout_is_node_api_error(self, monkeypatch):
        def boom(u, k):
            raise httpx.ConnectTimeout("slow")

        self.fake_get(monkeypatch, boom)
        with pytest.raises(NodeApiError, match="ConnectTimeout"):
            K8sCluster._fetch_node_from_api("n1")

    def test_missing_token_file_is_node_api_error(self, monkeypatch):
        (self.dir / "token").unlink()
        with pytest.raises(NodeApiError, match="FileNotFoundError"):
            K8sCluster._fetch_node_from_api("n1")

    def test_not_in_a_pod_is_not_retried(self, monkeypatch):
        monkeypatch.delenv("KUBERNETES_SERVICE_HOST")
        with pytest.raises(RuntimeError, match="not running in a pod") as info:
            K8sCluster._fetch_node_from_api("n1")
        assert not isinstance(info.value, NodeApiError)


class TestJobId:
    def test_jobset_uid(self, monkeypatch):
        monkeypatch.delenv("NVRX_JOB_ID", raising=False)
        monkeypatch.setenv("NVRX_JOBSET_UID", "uid-1")
        assert K8sCluster().job_id() == "uid-1"

    def test_explicit_job_id_wins(self, monkeypatch):
        monkeypatch.setenv("NVRX_JOB_ID", "mine")
        monkeypatch.setenv("NVRX_JOBSET_UID", "uid-1")
        assert K8sCluster().job_id() == "mine"

    def test_none_when_unset(self, monkeypatch):
        monkeypatch.delenv("NVRX_JOB_ID", raising=False)
        monkeypatch.delenv("NVRX_JOBSET_UID", raising=False)
        assert K8sCluster().job_id() is None
