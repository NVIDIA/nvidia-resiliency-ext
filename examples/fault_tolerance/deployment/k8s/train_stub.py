# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stand-in training script for the kind cluster: a CPU all-reduce loop with a checkpoint file.

It does no training. Each step all workers run a small all-reduce (gloo backend), so
when a peer disappears the collective fails or times out, as real training would.
Rank 0 also keeps the "latest checkpointed iteration" file that the launcher's progress
tracker reads, and resumes from it after a restart, as a real job resumes from a checkpoint.

Environment:
  NVRX_RUN_DIR        Shared run directory. The iteration file is
                      $NVRX_RUN_DIR/checkpoints/latest_checkpointed_iteration.txt.
  NVRX_STUB_PROGRESS  "advance" (default): the iteration grows. "stuck": it stays at 5,
                      so every restart looks like no progress and NVRx stops the job
                      with exit code 93.
"""

import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

SAVE_EVERY = 5  # steps between "checkpoints"

rank = int(os.environ.get("RANK", "0"))
world = os.environ.get("WORLD_SIZE", "?")
run_dir = os.environ.get("NVRX_RUN_DIR", "/tmp")
stuck = os.environ.get("NVRX_STUB_PROGRESS", "advance") == "stuck"
iteration_file = os.path.join(run_dir, "checkpoints", "latest_checkpointed_iteration.txt")

print(
    f"worker rank={rank} world_size={world} group_rank={os.environ.get('GROUP_RANK')} "
    f"restart_count={os.environ.get('TORCHELASTIC_RESTART_COUNT')} "
    f"node={os.environ.get('NVRX_NODE_NAME')} job_index={os.environ.get('NVRX_JOB_INDEX')} "
    f"pid={os.getpid()}",
    flush=True,
)


def read_iteration() -> int:
    try:
        with open(iteration_file, encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return 0


def save_iteration(value: int) -> None:
    os.makedirs(os.path.dirname(iteration_file), exist_ok=True)
    tmp = f"{iteration_file}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{value}\n")
    os.replace(tmp, iteration_file)  # readers never see a half-written file


dist.init_process_group("gloo", timeout=timedelta(seconds=30))
step = read_iteration()  # resume from the last "checkpoint"
if stuck and rank == 0:
    save_iteration(5)
print(f"worker rank={rank} resuming at iteration {step}", flush=True)
while True:
    time.sleep(2)
    step += 1
    dist.all_reduce(torch.ones(1))
    print(f"worker rank={rank} step={step}", flush=True)
    if rank == 0 and not stuck and step % SAVE_EVERY == 0:
        save_iteration(step)
