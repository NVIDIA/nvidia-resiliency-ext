# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A widened log source has to survive as far as the analysis that reads it.

The service used to install the sibling-evidence factory, log that it was
enabled, and then analyze every terminal cycle from a finalized L0A it had
accumulated itself. That path never opens a log source, so the probes never
ran: the deployment reported the feature on while reading the log alone.
"""

import threading

import pytest

pytest.importorskip("pydantic")
backend_mod = pytest.importorskip("nvidia_resiliency_ext.services.attrsvc.restart_agent_backend")

RestartAgentServiceBackend = backend_mod.RestartAgentServiceBackend


class _NullExecutor:
    """_start_terminal hands the analysis off at the end; nothing runs here."""

    def submit(self, *args, **kwargs):
        return None


class _SilentLog:
    """_start_terminal emits one operational line; the test does not read it."""

    def info(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None


class _Entry:
    """Enough of an execution entry for _start_terminal to act on."""

    def __init__(self, log_path):
        self.log_path = log_path
        self.status = "registered"
        self.accumulator = None
        self.progressive_phase = None
        self.progressive_evicted = False
        self.terminal_at = None
        self.error = "stale"
        self.next_poll_at = 1.0
        self.registered_at = 0.0
        self.precompute_future = None
        self.key = ("job", 0)
        self.future = None


def _backend(tmp_path, *, reads_beyond_log):
    accumulators = []

    def accumulator_factory(path):
        accumulators.append(path)
        return object()

    instance = RestartAgentServiceBackend.__new__(RestartAgentServiceBackend)
    instance._reads_beyond_log = reads_beyond_log
    instance._accumulator_factory = accumulator_factory
    instance._scheduler_wakeup = threading.Event()
    instance._operational_log = _SilentLog()
    instance._log_context = lambda entry: {}
    instance._executor = _NullExecutor()
    return instance, accumulators


def test_widened_source_stops_the_prepared_l0a_handoff(tmp_path):
    instance, accumulators = _backend(tmp_path, reads_beyond_log=True)
    entry = _Entry(str(tmp_path / "cycle0.log"))

    RestartAgentServiceBackend._start_terminal(instance, entry)

    # No accumulator means no finalized L0A, which is what sends the analysis
    # back through the log-source factory and so through the probes.
    assert accumulators == []
    assert entry.accumulator is None


def test_ordinary_source_still_reuses_the_accumulated_bytes(tmp_path):
    instance, accumulators = _backend(tmp_path, reads_beyond_log=False)
    entry = _Entry(str(tmp_path / "cycle0.log"))
    instance._ensure_accumulator = lambda e, allow_eviction=True: accumulators.append(e.log_path)

    RestartAgentServiceBackend._start_terminal(instance, entry)

    assert accumulators == [entry.log_path]


def test_an_accumulator_from_an_earlier_progressive_poll_is_dropped(tmp_path):
    """Review on #546: not creating one is not enough.

    A progressive submission earlier in the same cycle attaches an
    accumulator, and the terminal path prefers it whenever it is present. The
    analysis is then handed a finalized L0A built from the log alone, so the
    probes never run and the recorded fault is missed - the same silent loss
    the guard exists to prevent, reached by a different route.
    """

    instance, accumulators = _backend(tmp_path, reads_beyond_log=True)
    entry = _Entry(str(tmp_path / "cycle0.log"))
    entry.accumulator = object()  # an earlier progressive poll left this here

    RestartAgentServiceBackend._start_terminal(instance, entry)

    assert entry.accumulator is None
    assert accumulators == []
