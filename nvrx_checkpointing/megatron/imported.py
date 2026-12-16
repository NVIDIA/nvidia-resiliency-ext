# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# ruff: noqa: Q000, UP045
# fmt: off

"""Megatron-LM functions copied verbatim from commit c7601db20cc4b4721f9cac67396da4b46ebb6152.

Megatron's global state accessors remain imports, so each copy reads the training run's live state.
"""

from typing import Optional

import torch
from megatron.core import mpu
from megatron.training.global_vars import get_run_config


# megatron/training/checkpointing.py
def _build_sharded_state_dict_metadata(
    dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
    *,
    ckpt_format: Optional[str] = None,
) -> dict:
    """Builds metadata used for sharded_state_dict versioning.

    The whole content metadata is passed to ``shared_state_dict`` model and optimizer methods
    and therefore affects only the logic behind sharded_state_dict creation.
    The content metadata should be minimalistic, ideally flat (or with a single nesting level)
    and with semantically meaningful flag names (e.g. `distrib_optim_sharding_type`).
    In particular, a simple integer (or SemVer) versioning flag (e.g. `metadata['version'] = 3.4`)
    is discouraged, because the metadata serves for all models and optimizers and it's practically
    impossible to enforce a linearly increasing versioning for this whole space.

    Args:
        dp_cp_group: Data parallel + context parallel group (default: None, falls back to mpu API)
        ckpt_format: The format of the operation (default: the run's checkpoint section's)
    """
    cfg = get_run_config()
    checkpoint = cfg.checkpoint
    if ckpt_format is None:
        ckpt_format = checkpoint.ckpt_format
    metadata = {}

    # ``use_layer_wise_distributed_optimizer`` shares the DistOpt sub-optimizer
    # for non-Muon params (embeddings, biases, layernorm, ...), so it needs the
    # same sharding-type metadata when selected through its own flag or a deprecated alias.
    # Inference containers have no optimizer section and only need the shared metadata below.
    optimizer_cfg = getattr(cfg, 'optimizer', None)
    has_distributed_optimizer = optimizer_cfg is not None and (
        optimizer_cfg.use_distributed_optimizer
        or getattr(optimizer_cfg, 'use_layer_wise_distributed_optimizer', False)
    )

    if has_distributed_optimizer and ckpt_format == 'fsdp_dtensor':
        metadata['distrib_optim_sharding_type'] = 'fsdp_dtensor'

    if has_distributed_optimizer and ckpt_format != 'fsdp_dtensor':
        if checkpoint.dist_ckpt_optim_fully_reshardable:
            metadata['distrib_optim_sharding_type'] = 'fully_reshardable'
            metadata['distrib_optim_fully_reshardable_mem_efficient'] = (
                checkpoint.distrib_optim_fully_reshardable_mem_efficient
            )
        else:
            metadata['distrib_optim_sharding_type'] = 'dp_reshardable'

    metadata['singleton_local_shards'] = False
    metadata['chained_optim_avoid_prefix'] = True
    # Add dp_cp_group to metadata. If not provided, fallback to global parallel state.
    if dp_cp_group is None:
        dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True)
    metadata['dp_cp_group'] = dp_cp_group
    return metadata
