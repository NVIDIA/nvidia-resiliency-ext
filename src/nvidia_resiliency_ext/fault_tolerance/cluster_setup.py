# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Set up the cluster object from the --ft-cluster flags.

Every NVRx process that reads cluster information (the launcher and the control-host
child processes) calls ``configure_cluster`` first, with the same parsed arguments.
"""

from nvidia_resiliency_ext.shared_utils.cluster import DEFAULT_CLUSTER, set_cluster
from nvidia_resiliency_ext.shared_utils.cluster.k8s import (
    DEFAULT_DOMAIN_LABEL,
    default_topology_labels,
)


def cluster_options(args) -> dict:
    """Cluster constructor options from the --ft-cluster related flags."""
    cluster = getattr(args, "ft_cluster", DEFAULT_CLUSTER)
    levels = getattr(args, "ft_topology_levels", 0)
    labels_arg = getattr(args, "ft_topology_labels", "")
    domain_label = getattr(args, "ft_domain_label", DEFAULT_DOMAIN_LABEL)
    if cluster != "k8s":
        if levels or labels_arg or domain_label != DEFAULT_DOMAIN_LABEL:
            raise ValueError(
                "--ft-topology-levels, --ft-topology-labels and --ft-domain-label need --ft-cluster k8s"
            )
        return {}
    labels = [label.strip() for label in labels_arg.split(",") if label.strip()]
    if not labels:
        labels = default_topology_labels(levels)
    return {
        "topology_labels": labels,
        "domain_label": domain_label,
        "pods_per_job": getattr(args, "ft_segment", None),
    }


def configure_cluster(args) -> None:
    """Create this process's cluster object from the parsed arguments."""
    set_cluster(getattr(args, "ft_cluster", DEFAULT_CLUSTER), **cluster_options(args))
