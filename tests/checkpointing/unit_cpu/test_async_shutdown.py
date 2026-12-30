# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import subprocess
import sys

import pytest


@pytest.mark.parametrize("owner", ["queue", "wrapper"])
@pytest.mark.parametrize("exit_mode", ["success", "failure"])
def test_shutdown_before_first_save(owner, exit_mode):
    """Let Python tear down a module-level queue with an unused warmup worker."""
    result = subprocess.run(
        [sys.executable, __file__, owner, exit_mode],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if exit_mode == "failure":
        assert result.returncode == 1, result.stderr
        assert "RuntimeError: training failed before first save" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
    assert "Exception ignored" not in result.stderr, result.stderr


if __name__ == "__main__":
    from nvidia_resiliency_ext.checkpointing.async_ckpt import core, torch_ckpt

    owner, exit_mode = sys.argv[1:]
    checkpoint = core.AsyncCallsQueue() if owner == "queue" else torch_ckpt.TorchAsyncCheckpoint()
    core.AsyncCallsQueue.warmup_persistent_caller(rank=0, cpu_shm_mode=True)
    assert core.AsyncCallsQueue._warmup_persistent_caller.process.is_alive()
    if exit_mode == "failure":
        raise RuntimeError("training failed before first save")
