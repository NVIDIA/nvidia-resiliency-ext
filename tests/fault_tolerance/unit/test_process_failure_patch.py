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

"""Unit tests for the ProcessFailure patch that tolerates unreadable worker error files."""

import json
import signal
import sys
import textwrap
import types
from unittest.mock import patch

import pytest
from torch.distributed.elastic.multiprocessing import DefaultLogsSpecs
from torch.distributed.elastic.multiprocessing import errors as torch_errors
from torch.distributed.elastic.multiprocessing import start_processes
from torch.distributed.elastic.multiprocessing.api import SignalException
from torch.distributed.elastic.multiprocessing.errors import ProcessFailure

from nvidia_resiliency_ext.fault_tolerance import process_failure_patch

NOT_AVAILABLE = "<N/A>"


@pytest.fixture
def unpatched(monkeypatch):
    """Give the test torch's own ProcessFailure.__post_init__ and restore the state afterwards."""
    torch_post_init = process_failure_patch._original_post_init or ProcessFailure.__post_init__
    monkeypatch.setattr(ProcessFailure, "__post_init__", torch_post_init)
    monkeypatch.setattr(process_failure_patch, "_original_post_init", None)
    return torch_post_init


@pytest.fixture
def patched(unpatched):
    """Apply the patch for one test."""
    process_failure_patch.apply_process_failure_patch()


def _failure(error_file, exitcode):
    return ProcessFailure(local_rank=1, pid=1234, exitcode=exitcode, error_file=str(error_file))


UNREADABLE_CONTENTS = {
    "empty": b"",
    "truncated": b'{"message": {"message": "RuntimeError: x", "extraI',
    "not_utf8": b"\xff\xfe\x00\x01",
    "no_message_key": b'{"foo": 1}',
    "no_extra_info": b'{"message": {"message": "RuntimeError: x"}}',
    "not_an_object": b"[1, 2]",
}


@pytest.mark.usefixtures("patched")
class TestUnreadableErrorFile:
    @pytest.mark.parametrize("contents", UNREADABLE_CONTENTS.values(), ids=UNREADABLE_CONTENTS)
    def test_signaled_worker(self, tmp_path, contents):
        error_file = tmp_path / "error.json"
        error_file.write_bytes(contents)

        failure = _failure(error_file, exitcode=-signal.SIGABRT)

        assert failure.message == f"Signal {int(signal.SIGABRT)} (SIGABRT) received by PID 1234"
        assert failure.error_file == NOT_AVAILABLE
        assert failure.error_file_data == {"message": "<NONE>"}
        assert isinstance(failure.timestamp, int)

    @pytest.mark.parametrize("contents", UNREADABLE_CONTENTS.values(), ids=UNREADABLE_CONTENTS)
    def test_worker_with_exit_code(self, tmp_path, contents):
        error_file = tmp_path / "error.json"
        error_file.write_bytes(contents)

        failure = _failure(error_file, exitcode=1)

        assert failure.message == "Exited with code 1; error file was unreadable"
        assert failure.error_file == NOT_AVAILABLE
        assert isinstance(failure.timestamp, int)

    def test_unknown_signal_number(self, tmp_path):
        error_file = tmp_path / "error.json"
        error_file.write_bytes(b"")

        failure = _failure(error_file, exitcode=-200)

        assert failure.message == f"Signal 200 ({NOT_AVAILABLE}) received by PID 1234"


@pytest.mark.usefixtures("patched")
class TestReadableOrMissingErrorFile:
    def test_valid_error_file_is_parsed(self, tmp_path):
        error_file = tmp_path / "error.json"
        message = {
            "message": "RuntimeError: boom",
            "extraInfo": {"py_callstack": "Traceback ...", "timestamp": "1763524735"},
        }
        error_file.write_text(json.dumps({"message": message}))

        failure = _failure(error_file, exitcode=1)

        assert failure.message == message
        assert failure.timestamp == 1763524735
        assert failure.error_file == str(error_file)

    def test_missing_error_file_uses_torch_fallback(self, tmp_path):
        failure = _failure(tmp_path / "error.json", exitcode=-signal.SIGKILL)

        assert failure.message == f"Signal {int(signal.SIGKILL)} (SIGKILL) received by PID 1234"
        assert failure.error_file == NOT_AVAILABLE


def test_applying_twice_wraps_once(patched):
    original = process_failure_patch._original_post_init

    process_failure_patch.apply_process_failure_patch()

    assert process_failure_patch._original_post_init is original
    assert (
        ProcessFailure.__post_init__ is process_failure_patch._post_init_tolerating_bad_error_file
    )


def test_signal_while_reading_error_file_reaches_caller(patched, tmp_path, monkeypatch):
    # torch raises SignalException from its SIGTERM/SIGINT handler wherever the main thread
    # is, here while the error file is parsed. The launcher must still see it.
    def load_interrupted_by_sigterm(fp):
        raise SignalException("Process got signal: 15", sigval=signal.SIGTERM)

    monkeypatch.setattr(
        torch_errors, "json", types.SimpleNamespace(load=load_interrupted_by_sigterm)
    )
    error_file = tmp_path / "error.json"
    error_file.write_text("{}")

    with pytest.raises(SignalException):
        _failure(error_file, exitcode=-signal.SIGABRT)


def test_not_applied_without_set_no_reply_file(unpatched, monkeypatch):
    monkeypatch.delattr(ProcessFailure, "_set_no_reply_file")

    with patch.object(process_failure_patch.logger, "warning") as warning:
        process_failure_patch.apply_process_failure_patch()

    assert ProcessFailure.__post_init__ is unpatched
    assert process_failure_patch._original_post_init is None
    warning.assert_called_once()


# The worker does what @record does on an exception, open(file, "w"), and dies before
# anything is written, as when the NCCL watchdog aborts the process at that point.
_ABORT_WHILE_WRITING_ERROR_FILE = textwrap.dedent(
    """
    import os, resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    fp = open(os.environ["TORCHELASTIC_ERROR_FILE"], "w")
    os.abort()
    """
)


@pytest.mark.usefixtures("patched")
def test_worker_aborted_while_writing_error_file_does_not_raise(tmp_path):
    pcontext = start_processes(
        name="abort_while_writing_error_file",
        entrypoint=sys.executable,
        args={0: ("-c", _ABORT_WHILE_WRITING_ERROR_FILE)},
        envs={0: {}},
        logs_specs=DefaultLogsSpecs(log_dir=str(tmp_path)),
    )
    error_file = pcontext.error_files[0]
    try:
        result = pcontext.wait(timeout=30, period=0.1)
    finally:
        pcontext.close()

    assert result is not None and result.is_failed()
    failure = result.failures[0]
    assert failure.exitcode == -signal.SIGABRT
    assert (
        failure.message == f"Signal {int(signal.SIGABRT)} (SIGABRT) received by PID {failure.pid}"
    )
    with open(error_file, "rb") as fp:
        assert fp.read() == b""
