# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base class for the cluster (job scheduler) NVRx runs under.

A cluster object answers the few questions NVRx has about where it is running:
which physical position this node has, whether it is one of several launcher
groups, and what to print in log prefixes. Each scheduler has one subclass.
Subclasses are stateless: they read the environment at call time.
"""

from typing import Callable, Optional


class BaseCluster:
    """What NVRx needs from a cluster. Override every method in a subclass."""

    name = "base"

    def infra_rank(self, skip_nodename_logic: bool = False) -> int:
        """Return this node's infrastructure rank, or -1 if it is not set.

        The rendezvous orders nodes by this value. It must be unique per node,
        the same on every call, and fit in a signed 64-bit integer.

        Args:
            skip_nodename_logic: If True, return the plain node index and skip any
                value built from node names or topology. Used for logs and rank-zero checks.
        """
        raise NotImplementedError

    def is_job_array(self) -> bool:
        """Whether the job is split into several launcher groups that can be replaced one by one."""
        raise NotImplementedError

    def replacement_group_id(self) -> Optional[str]:
        """Return the id of this node's replacement group, or None if there is none."""
        raise NotImplementedError

    def replacement_group_size(self) -> Optional[int]:
        """Return the node count of one replacement group, or None if not a job array."""
        raise NotImplementedError

    def exit_zero_on_signal(self) -> bool:
        """Return True if a launcher stopped by a signal, with no failed ranks, exits with 0.

        False means it exits non-zero, so the scheduler sees the node as lost.
        """
        raise NotImplementedError

    def job_id(self) -> Optional[str]:
        """Return an id that is unique per run of the job, or None if there is none."""
        raise NotImplementedError

    def log_rank(self) -> Optional[int]:
        """Return the plain node index shown in log prefixes, or None if unknown."""
        raise NotImplementedError

    def log_local_rank(self) -> Optional[int]:
        """Return the launcher index on this node shown in log prefixes, or None if unknown."""
        raise NotImplementedError

    def domain_id(self) -> str:
        """Return the NVLink domain id of this node. Raise RuntimeError if it cannot be found."""
        raise NotImplementedError

    def scheduler_health_checker(
        self, segment_health_check_dir: Optional[str] = None
    ) -> Optional[Callable[[], bool]]:
        """Return a callable that is False when the scheduler marked this node or segment bad.

        Return None when there is nothing to check. The callable fails open: if the
        scheduler state cannot be read, it returns True.
        """
        raise NotImplementedError

    def capture_baseline(self) -> None:
        """Remember the node's state at launcher start, for later scheduler health checks.

        Does nothing by default.
        """
