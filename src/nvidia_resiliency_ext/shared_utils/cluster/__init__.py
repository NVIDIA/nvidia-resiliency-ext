# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cluster (job scheduler) layer: one object per process, chosen by --ft-cluster."""

import threading
from typing import Optional

from .base import BaseCluster
from .k8s import K8sCluster
from .slurm import SlurmCluster

__all__ = [
    "BaseCluster",
    "K8sCluster",
    "SlurmCluster",
    "CLUSTER_NAMES",
    "DEFAULT_CLUSTER",
    "get_cluster",
    "set_cluster",
]

DEFAULT_CLUSTER = "slurm"
_CLUSTER_CLASSES = {"slurm": SlurmCluster, "k8s": K8sCluster}
CLUSTER_NAMES = tuple(_CLUSTER_CLASSES)

_lock = threading.Lock()
_cluster: Optional[BaseCluster] = None


def set_cluster(name: str, **options) -> BaseCluster:
    """Choose the cluster for this process. Call once at startup, before get_cluster().

    ``options`` go to the cluster class constructor (for example ``topology_labels`` for k8s).
    """
    global _cluster
    if name not in _CLUSTER_CLASSES:
        raise ValueError(f"Unknown cluster {name!r}; expected one of {CLUSTER_NAMES}")
    with _lock:
        _cluster = _CLUSTER_CLASSES[name](**options)
        return _cluster


def get_cluster() -> BaseCluster:
    """Return the cluster for this process. Defaults to Slurm, so existing sbatch jobs need no flag."""
    global _cluster
    if _cluster is None:
        with _lock:
            if _cluster is None:
                _cluster = _CLUSTER_CLASSES[DEFAULT_CLUSTER]()
    return _cluster
