# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the cluster layer (get_cluster, SlurmCluster) and its log-prefix callers."""

import pytest

import nvidia_resiliency_ext.shared_utils.cluster as cluster_mod
from nvidia_resiliency_ext.shared_utils.cluster import (
    CLUSTER_NAMES,
    DEFAULT_CLUSTER,
    BaseCluster,
    SlurmCluster,
    get_cluster,
    set_cluster,
)
from nvidia_resiliency_ext.shared_utils.log_manager import LogConfig

_ENV_VARS = (
    "SLURM_PROCID",
    "SLURM_LOCALID",
    "SLURM_ARRAY_TASK_ID",
    "SLURM_NNODES",
    "SLURM_JOB_NUM_NODES",
    "NVRX_REPLACEMENT_GROUP_ID",
)


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(cluster_mod, "_cluster", None)


def test_default_is_slurm():
    assert DEFAULT_CLUSTER == "slurm"
    assert isinstance(get_cluster(), SlurmCluster)
    assert get_cluster() is get_cluster()


def test_set_cluster_and_unknown_name():
    for name in CLUSTER_NAMES:
        assert set_cluster(name).name == name
    with pytest.raises(ValueError, match="Unknown cluster"):
        set_cluster("nope")


def test_base_methods_are_not_implemented():
    base = BaseCluster()
    for call in (
        base.infra_rank,
        base.is_job_array,
        base.replacement_group_id,
        base.log_rank,
        base.log_local_rank,
    ):
        with pytest.raises(NotImplementedError):
            call()


def test_slurm_replacement_group_id_precedence(monkeypatch):
    cluster = SlurmCluster()
    assert cluster.replacement_group_id() is None
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    assert cluster.replacement_group_id() == "3"
    monkeypatch.setenv("NVRX_REPLACEMENT_GROUP_ID", "g7")
    assert cluster.replacement_group_id() == "g7"


def test_slurm_is_job_array(monkeypatch):
    cluster = SlurmCluster()
    assert not cluster.is_job_array()
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    assert cluster.is_job_array()


def test_slurm_log_rank_plain_and_array(monkeypatch):
    cluster = SlurmCluster()
    assert cluster.log_rank() is None
    monkeypatch.setenv("SLURM_PROCID", "5")
    assert cluster.log_rank() == 5
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    monkeypatch.setenv("SLURM_NNODES", "4")
    assert cluster.log_rank() == 2 * 4 + 5
    # Without a node count the array arithmetic is skipped, as before.
    monkeypatch.delenv("SLURM_NNODES")
    assert cluster.log_rank() == 5


def test_slurm_log_local_rank(monkeypatch):
    cluster = SlurmCluster()
    assert cluster.log_local_rank() is None
    monkeypatch.setenv("SLURM_LOCALID", "1")
    assert cluster.log_local_rank() == 1


def test_log_config_uses_cluster(monkeypatch):
    monkeypatch.setenv("SLURM_PROCID", "9")
    monkeypatch.setenv("SLURM_LOCALID", "0")
    assert LogConfig.get_infra_rank() == 9
    assert LogConfig.get_infra_local_rank() == 0


def test_log_config_follows_selected_cluster(monkeypatch):
    class Fake(BaseCluster):
        name = "fake"

        def log_rank(self):
            return 42

        def log_local_rank(self):
            return 7

    monkeypatch.setattr(cluster_mod, "_cluster", Fake())
    assert LogConfig.get_infra_rank() == 42
    assert LogConfig.get_infra_local_rank() == 7


def test_capture_baseline_and_node_health_on_slurm():
    cluster = SlurmCluster()
    assert cluster.capture_baseline() is None
    assert cluster.scheduler_health_checker() is None
    assert BaseCluster().capture_baseline() is None


def test_slurm_job_id_prefers_array_job_id(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "10")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "20")
    assert SlurmCluster().job_id() == "20"
    monkeypatch.delenv("SLURM_ARRAY_JOB_ID")
    assert SlurmCluster().job_id() == "10"
    monkeypatch.delenv("SLURM_JOB_ID")
    assert SlurmCluster().job_id() is None


def test_job_id_from_env_follows_the_cluster(monkeypatch):
    from nvidia_resiliency_ext.shared_utils.cluster import K8sCluster
    from nvidia_resiliency_ext.shared_utils.job_metadata import job_id_from_env

    monkeypatch.setattr(cluster_mod, "_cluster", K8sCluster())
    monkeypatch.setenv("NVRX_JOBSET_UID", "uid-1")
    monkeypatch.setenv("SLURM_JOB_ID", "10")
    assert job_id_from_env() == "uid-1"
