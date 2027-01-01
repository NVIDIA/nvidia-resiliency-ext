# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cluster class for Slurm (sbatch) deployments."""

import logging
import os
import shutil
import subprocess
from typing import Callable, Optional

from .base import BaseCluster

logger = logging.getLogger("nvrx")


def parse_domain_id_from_nvidia_smi() -> str:
    """Parse domain ID from GPU using nvidia-smi to query ClusterUUID.

    The ClusterUUID serves as the domain identifier.
    All GPUs in the same NVLink domain share the same ClusterUUID.

    Returns:
        The ClusterUUID as the domain ID string.

    Raises:
        RuntimeError: If ClusterUUID cannot be retrieved.

    Example:
        >>> domain_id = parse_domain_id_from_nvidia_smi()
        >>> # domain_id is "abc9829a-d4c8-491c-8da5-ad28fb34876b"
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        raise RuntimeError("nvidia-smi command not found. Ensure NVIDIA drivers are installed.")

    try:
        # Run nvidia-smi to query ClusterUUID (full path via shutil.which avoids PATH hijack).
        # More Info: https://bandit.readthedocs.io/en/latest/plugins/b603_subprocess_without_shell_equals_true.html
        result = subprocess.run(  # nosec B603
            [nvidia_smi, "-q"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            shell=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"nvidia-smi command failed with return code {result.returncode}. "
                f"stderr: {result.stderr}"
            )

        # Parse output to find ClusterUUID
        cluster_uuid = None
        for line in result.stdout.split('\n'):
            if 'ClusterUUID' in line:
                # Format: "        ClusterUUID                       : abc9829a-d4c8-491c-8da5-ad28fb34876b"
                parts = line.split(':', 1)
                if len(parts) == 2:
                    cluster_uuid = parts[1].strip()
                    break

        if not cluster_uuid:
            raise RuntimeError(
                "ClusterUUID not found in nvidia-smi output. "
                "This may indicate that GPU fabric (NVLink domain) is not configured on this system. "
                "ClusterUUID is only available on systems with NVSwitch/NVLink fabrics (e.g., DGX, HGX systems)."
            )

        logger.debug(f"domain_id={cluster_uuid} (nvidia-smi ClusterUUID)")
        return cluster_uuid

    except FileNotFoundError:
        raise RuntimeError("nvidia-smi command not found. Ensure NVIDIA drivers are installed.")
    except subprocess.TimeoutExpired:
        raise RuntimeError("nvidia-smi command timed out after 10 seconds")
    except Exception as e:
        if isinstance(e, RuntimeError):
            raise
        raise RuntimeError(f"Failed to query domain ID from nvidia-smi: {e}")


class SlurmCluster(BaseCluster):
    """Reads node identity from SLURM_* environment variables."""

    name = "slurm"

    def infra_rank(self, skip_nodename_logic: bool = False) -> int:
        """Get infrastructure rank from environment variables with SLURM validation.

        Returns infrastructure rank with the following precedence:
        1. NVRX_INFRA_RANK_FROM_NODENAME (if set and not skipped) - calculate rank by extracting all digits from SLURMD_NODENAME
           - Example: "nvl72134-T01" -> rank 7213401
        2. CROSS_SLURM_PROCID (for multi-job coordination)
        3. SLURM_TOPOLOGY_ADDR with block awareness (if SLURM_TOPOLOGY_ADDR_PATTERN is "block.node" and not skipped)
           - Parses format "blockX.nodeY" and calculates rank as X * multiplier + Y
           - Default multiplier is 10^10 (10 billion), reserving 10 digits for node numbers
           - This keeps block index in MSB for proper ordering with 64-bit integers
           - Can be overridden with SLURM_TOPOLOGY_NODES_PER_BLOCK env var
           - Raises ValueError if node number >= 10^10 (exceeds 10 digits)
           - Examples with default multiplier=10^10:
             * "block5.node3"   -> rank 5*10^10 + 3 = 50000000003
             * "block5.node9"   -> rank 5*10^10 + 9 = 50000000009
             * "block5.node10"  -> rank 5*10^10 + 10 = 50000000010
             * "block6.node2"   -> rank 6*10^10 + 2 = 60000000002
        4. SLURM_PROCID (set by SLURM), with job array support
        5. GROUP_RANK (fallback, set by launcher)

        For SLURM job arrays with one task per node, the infrastructure rank is calculated as:
            array_task_id * nnodes_per_array_task + slurm_procid
        This ensures unique ranks across all nodes in all array tasks.

        If none are set, returns -1 to indicate it should be assigned deterministically.

        Args:
            skip_nodename_logic: If True, skip the NVRX_INFRA_RANK_FROM_NODENAME and SLURM_TOPOLOGY_ADDR logic
                               and fall through to SLURM array task ID calculation. Default is False.

        Returns:
            int: Infrastructure rank (>=0) or -1 if not set

        Raises:
            RuntimeError: If SLURM_JOB_ID is set but neither CROSS_SLURM_PROCID nor SLURM_PROCID is defined
            ValueError: If NVRX_INFRA_RANK_FROM_NODENAME is set (and not skipped) but SLURMD_NODENAME
                       is not set or contains no digits
            ValueError: If SLURM_TOPOLOGY_ADDR_PATTERN is "block.node" (and not skipped) but SLURM_TOPOLOGY_ADDR
                       does not match expected format or parts contain no digits
            ValueError: If node number in SLURM_TOPOLOGY_ADDR exceeds 10 digits (>= 10^10)
        """
        # Check NVRX_INFRA_RANK_FROM_NODENAME first (for nodename-based rank calculation)
        if not skip_nodename_logic and os.getenv('NVRX_INFRA_RANK_FROM_NODENAME') is not None:
            nodename = os.getenv('SLURMD_NODENAME')
            if nodename is None:
                raise ValueError(
                    "NVRX_INFRA_RANK_FROM_NODENAME is set but SLURMD_NODENAME environment variable is not set"
                )
            # Extract all digits from nodename
            digits = ''.join(c for c in nodename if c.isdigit())
            if not digits:
                raise ValueError(
                    f"NVRX_INFRA_RANK_FROM_NODENAME is set but SLURMD_NODENAME '{nodename}' contains no digits"
                )
            infra_rank = int(digits)
            logger.debug(f"infra_rank={infra_rank} from SLURMD_NODENAME '{nodename}'")
            return infra_rank

        # Check CROSS_SLURM_PROCID second (for multi-job scenarios)
        cross_slurm_procid = os.getenv('CROSS_SLURM_PROCID')
        if cross_slurm_procid is not None:
            infra_rank = int(cross_slurm_procid)
            logger.debug(f"infra_rank={infra_rank} from CROSS_SLURM_PROCID")
            return infra_rank

        # Check SLURM_TOPOLOGY_ADDR with block awareness third
        if not skip_nodename_logic:
            topology_addr = os.getenv('SLURM_TOPOLOGY_ADDR')
            topology_pattern = os.getenv('SLURM_TOPOLOGY_ADDR_PATTERN')

            if (
                topology_addr is not None
                and topology_pattern is not None
                and topology_pattern.lower() == 'block.node'
            ):
                # Parse block.node format to extract block and node numbers separately
                # Format: blockX.nodeY -> rank = X * multiplier + Y
                # The multiplier ensures block index stays in MSB for proper ordering
                parts = topology_addr.split('.')
                if len(parts) != 2:
                    raise ValueError(
                        f"SLURM_TOPOLOGY_ADDR_PATTERN is 'block.node' but SLURM_TOPOLOGY_ADDR '{topology_addr}' "
                        f"does not match expected format (expected 2 dot-separated parts, got {len(parts)})"
                    )

                # Extract digits from block part
                block_digits = ''.join(c for c in parts[0] if c.isdigit())
                if not block_digits:
                    raise ValueError(
                        f"SLURM_TOPOLOGY_ADDR_PATTERN is 'block.node' but block part '{parts[0]}' contains no digits"
                    )
                block_num = int(block_digits)

                # Extract digits from node part
                node_digits = ''.join(c for c in parts[1] if c.isdigit())
                if not node_digits:
                    raise ValueError(
                        f"SLURM_TOPOLOGY_ADDR_PATTERN is 'block.node' but node part '{parts[1]}' contains no digits"
                    )
                node_num = int(node_digits)

                # Calculate multiplier to ensure block index stays in MSB
                # Default to 10^10 (10 billion) to reserve 10 digits for node numbers
                # This works with 64-bit integers and ensures proper ordering
                multiplier_env = os.getenv('SLURM_TOPOLOGY_NODES_PER_BLOCK')
                if multiplier_env is not None:
                    multiplier = int(multiplier_env)
                else:
                    multiplier = 10_000_000_000  # 10^10: reserves 10 digits for node numbers

                # Validate node number doesn't exceed 10 digits
                if node_num >= multiplier:
                    raise ValueError(
                        f"Node number {node_num} exceeds maximum supported value {multiplier - 1}. "
                        f"Node numbers must fit within 10 digits when using default multiplier."
                    )

                # Calculate rank: block * multiplier + node
                # This keeps block index in MSB for proper ordering
                infra_rank = block_num * multiplier + node_num
                logger.debug(
                    f"Using infrastructure rank {infra_rank} from SLURM_TOPOLOGY_ADDR '{topology_addr}' "
                    f"(block={block_num}, node={node_num}, multiplier={multiplier}) with pattern '{topology_pattern}'"
                )
                return infra_rank

        # Get SLURM_PROCID once and reuse it
        slurm_procid = os.getenv('SLURM_PROCID')

        # Check if we're running in a SLURM job array
        slurm_array_task_id = os.getenv('SLURM_ARRAY_TASK_ID')

        if slurm_array_task_id is not None and slurm_procid is not None:
            # In a SLURM job array with one task per node, calculate global rank across all array tasks
            # based on node count rather than process count
            array_task_id = int(slurm_array_task_id)
            proc_id = int(slurm_procid)

            # Get the number of nodes per array task
            # SLURM_NNODES is the number of nodes allocated to the current job step
            nnodes_per_array = os.getenv('SLURM_NNODES', os.getenv('SLURM_JOB_NUM_NODES'))
            if nnodes_per_array is None:
                # If SLURM_NNODES is not set, we can't compute the offset
                # This should not happen in a properly configured SLURM array job
                raise RuntimeError(
                    "SLURM_ARRAY_TASK_ID is set but SLURM_NNODES/SLURM_JOB_NUM_NODES is not defined. "
                    "Cannot calculate infrastructure rank for job array. "
                    "Ensure the job array is properly configured."
                )

            nnodes = int(nnodes_per_array)

            # For one launcher per node, SLURM_PROCID should match SLURM_NODEID (local node ID within job)
            # Calculate global infrastructure rank: array_task_id * nodes_per_task + local_node_id
            infra_rank = array_task_id * nnodes + proc_id
            logger.debug(
                f"infra_rank={infra_rank} from SLURM job array "
                f"(array_task_id={array_task_id}, nnodes={nnodes}, procid={proc_id})"
            )
            return infra_rank

        # Try SLURM_PROCID (already retrieved), then fall back to GROUP_RANK (set by launcher)
        infra_rank_str = slurm_procid if slurm_procid is not None else os.getenv('GROUP_RANK')

        if infra_rank_str is not None:
            infra_rank = int(infra_rank_str)
            logger.debug(f"infra_rank={infra_rank} from environment")
            return infra_rank

        # Check if we're running under SLURM - if so, SLURM_PROCID should be defined
        # (unless CROSS_SLURM_PROCID was set, which we already handled)
        if os.getenv('SLURM_JOB_ID') is not None:
            raise RuntimeError(
                "SLURM_JOB_ID is set but neither CROSS_SLURM_PROCID nor SLURM_PROCID is defined. "
                "This indicates a SLURM deployment error. "
                "SLURM_PROCID should be automatically set by SLURM for each task."
            )

        # Neither env var is set - will be assigned deterministically later
        logger.debug(
            "Neither SLURM_PROCID nor GROUP_RANK is set. Infrastructure rank will be assigned deterministically."
        )
        return -1

    def is_job_array(self) -> bool:
        """True if running in a Slurm job array (SLURM_ARRAY_TASK_ID is set)."""
        return os.getenv('SLURM_ARRAY_TASK_ID') is not None

    def replacement_group_id(self) -> Optional[str]:
        """NVRX_REPLACEMENT_GROUP_ID if set, otherwise SLURM_ARRAY_TASK_ID."""
        replacement_group_id = os.getenv("NVRX_REPLACEMENT_GROUP_ID")
        if replacement_group_id is not None:
            return replacement_group_id
        return os.getenv("SLURM_ARRAY_TASK_ID")

    def replacement_group_size(self) -> Optional[int]:
        """SLURM_NNODES (or SLURM_JOB_NUM_NODES) for a job array, else None."""
        if not self.is_job_array():
            return None
        nnodes = os.getenv("SLURM_NNODES", os.getenv("SLURM_JOB_NUM_NODES"))
        if nnodes is None:
            raise RuntimeError(
                "SLURM_ARRAY_TASK_ID is set but SLURM_NNODES/SLURM_JOB_NUM_NODES is not "
                "defined. Cannot derive replacement_group_size for SLURM job-array rendezvous."
            )
        return int(nnodes)

    def exit_zero_on_signal(self) -> bool:
        """A signal (for example scancel) after a clean stop is a normal end."""
        return True

    def job_id(self) -> Optional[str]:
        """SLURM_ARRAY_JOB_ID if set, otherwise SLURM_JOB_ID."""
        return os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or None

    def log_rank(self) -> Optional[int]:
        """Node index for log prefixes: array_task_id * nnodes + SLURM_PROCID, else SLURM_PROCID."""
        slurm_array_task_id = os.environ.get("SLURM_ARRAY_TASK_ID")
        slurm_procid = os.environ.get("SLURM_PROCID")

        if slurm_array_task_id is not None and slurm_procid is not None:
            # SLURM job array deployment
            array_task_id = int(slurm_array_task_id)
            proc_id = int(slurm_procid)

            # Get number of nodes per array task
            nnodes_per_array = os.environ.get("SLURM_NNODES", os.environ.get("SLURM_JOB_NUM_NODES"))
            if nnodes_per_array is not None:
                nnodes = int(nnodes_per_array)
                return array_task_id * nnodes + proc_id
            # If we can't get nnodes, fall through to regular SLURM_PROCID

        # Regular SLURM deployment or fallback
        return int(slurm_procid) if slurm_procid else None

    def log_local_rank(self) -> Optional[int]:
        """SLURM_LOCALID for log prefixes."""
        return (
            int(os.environ.get("SLURM_LOCALID", "0")) if os.environ.get("SLURM_LOCALID") else None
        )

    def domain_id(self) -> str:
        """NVLink domain id: the ClusterUUID that ``nvidia-smi -q`` reports."""
        return parse_domain_id_from_nvidia_smi()

    def scheduler_health_checker(
        self, segment_health_check_dir: Optional[str] = None
    ) -> Optional[Callable[[], bool]]:
        """The segment health file check, when a directory is configured and this task is eligible."""
        # Imported here: fault_tolerance imports this package.
        from nvidia_resiliency_ext.fault_tolerance.segment_health_check import (
            get_segment_health_check,
        )

        return get_segment_health_check(segment_health_check_dir)
