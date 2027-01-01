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

"""Unit tests of the shm drain that a cpu_shm_mode AsyncCallsQueue registers (CPU only)."""

import gc
import os
import subprocess
import sys
import textwrap
import weakref

import pytest

from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncCallsQueue
from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import FileSystemWriterAsync


@pytest.fixture(autouse=True)
def restore_shm_drain_callback():
    """Leave the class-level drain registry as each test found it."""
    saved = FileSystemWriterAsync._shm_drain_callback
    yield
    FileSystemWriterAsync._shm_drain_callback = saved


def test_close_unregisters_its_drain():
    queue = AsyncCallsQueue(persistent=False, cpu_shm_mode=True)
    assert FileSystemWriterAsync._shm_drain_callback is queue._shm_drain_callback is not None

    queue.close()

    assert FileSystemWriterAsync._shm_drain_callback is None


def test_close_keeps_the_drain_of_a_newer_queue():
    older = AsyncCallsQueue(persistent=False, cpu_shm_mode=True)
    newer = AsyncCallsQueue(persistent=False, cpu_shm_mode=True)
    newer_drain = newer._shm_drain_callback

    older.close()
    assert FileSystemWriterAsync._shm_drain_callback is newer_drain

    newer.close()
    assert FileSystemWriterAsync._shm_drain_callback is None


def test_repeated_close_does_not_touch_the_registry(monkeypatch):
    queue = AsyncCallsQueue(persistent=False, cpu_shm_mode=True)
    queue.close()

    def fail(*args, **kwargs):
        raise AssertionError("the drain was already unregistered")

    monkeypatch.setattr(FileSystemWriterAsync, "register_shm_drain_callback", fail)
    monkeypatch.setattr(FileSystemWriterAsync, "unregister_shm_drain_callback", fail)
    queue.close()


def test_replaced_queue_is_freed_at_once():
    """A replaced, unclosed queue must be freed by reference counting, so that its __del__
    drains its pending writes before the new queue reuses the shm tensors."""
    gc.disable()
    try:
        queue = AsyncCallsQueue(persistent=False, cpu_shm_mode=True)
        old = weakref.ref(queue)
        queue = AsyncCallsQueue(persistent=False, cpu_shm_mode=True)
        assert old() is None
        assert FileSystemWriterAsync._shm_drain_callback is queue._shm_drain_callback
    finally:
        gc.enable()
    queue.close()


def test_queue_without_cpu_shm_mode_does_not_register_a_drain():
    FileSystemWriterAsync.register_shm_drain_callback(None)

    queue = AsyncCallsQueue(persistent=False)
    assert FileSystemWriterAsync._shm_drain_callback is None
    queue.close()


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("explicit_close", [True, False])
def test_interpreter_shutdown_is_clean(persistent, explicit_close):
    """__del__ runs close() at interpreter shutdown, when imports are no longer possible."""
    script = textwrap.dedent(
        f"""
        from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncCallsQueue

        queue = AsyncCallsQueue(persistent={persistent}, cpu_shm_mode=True)
        if {explicit_close}:
            queue.close()
        """
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}

    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=90
    )

    assert result.returncode == 0, result.stderr
    assert "Exception ignored" not in result.stderr, result.stderr
