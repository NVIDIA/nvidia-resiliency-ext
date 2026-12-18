# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional collector failures must stay off the launcher's progress path."""

import json
import signal
import socket
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from torch.distributed.elastic.multiprocessing.api import SignalException

from nvidia_resiliency_ext.fault_tolerance.launcher import _cleanup_launcher_logging
from nvidia_resiliency_ext.fault_tolerance.nico_manager import NicoManager
from nvidia_resiliency_ext.fault_tolerance.per_cycle_logs import PipeBasedLogsSpecs


def manager_for(tmp_path):
    prefix = str(tmp_path / "launcher" / "nvrx.log")
    return NicoManager(prefix, Mock(), poll_interval=0.1)


@pytest.mark.parametrize("operation", ["spawn", "publish", "writer_factory", "writer_close"])
@pytest.mark.parametrize("hang", [False, True])
def test_faults_and_hangs_never_block_launcher_hooks(tmp_path, operation, hang):
    manager = manager_for(tmp_path)
    entered, release = threading.Event(), threading.Event()
    caller = threading.get_ident()

    def fault(*args, **kwargs):
        assert threading.get_ident() != caller
        entered.set()
        if hang:
            assert release.wait(5)
        raise OSError("injected optional failure")

    def spawn(child, *args):
        if operation == "spawn":
            fault()
        child.settimeout(1)
        child.recv(8192)
        child.send(b"cycleid=0\n[host] evidence\n")
        return Mock(poll=Mock(return_value=0))

    factory = manager.writer_factory
    if operation == "writer_factory":
        factory.side_effect = fault
    elif operation == "writer_close":
        factory.return_value.close.side_effect = fault
    elif operation == "publish":
        factory.return_value.publish.side_effect = fault
    with patch.object(NicoManager, "_spawn", side_effect=spawn):
        try:
            manager.start_cycle(0, "job", 0)
            if operation == "writer_close":
                deadline = time.monotonic() + 2
                while not factory.return_value.publish.called:
                    assert time.monotonic() < deadline
                    time.sleep(0.005)
                manager.request_shutdown()
            assert entered.wait(2)
            started = time.monotonic()
            for cycle in range(1, 1001):
                manager.start_cycle(cycle, "job", 0)
            manager.request_shutdown()
            manager.request_shutdown()
            assert time.monotonic() - started < 0.5
        finally:
            release.set()
            manager.request_shutdown()
            manager.reader.join(2)
            assert not manager.reader.is_alive()


def test_launcher_sends_directly_during_stalled_spawn(tmp_path):
    manager = manager_for(tmp_path)
    entered, release = threading.Event(), threading.Event()
    received = []

    def spawn(child, *args):
        entered.set()
        assert release.wait(5)
        child.settimeout(1)
        for _ in range(2):
            received.append(json.loads(child.recv(8192)))
        raise OSError("no child needed")

    with patch.object(NicoManager, "_spawn", side_effect=spawn):
        manager.start_cycle(0, "job", 0)
        try:
            assert entered.wait(2)
            assert not manager.channel.getblocking()
            manager.logger = Mock()
            for i in range(10000):
                manager.start_cycle(i + 1, "job", 0)
                if manager.logger.warning.called:
                    break
            manager.logger.warning.assert_called_once()
            assert manager.logger.warning.call_args.args[1] == i + 1
            manager.request_shutdown()
            assert manager.reader.is_alive()
        finally:
            release.set()
            manager.request_shutdown()
            manager.reader.join(2)
        assert [packet["operation"] for packet in received] == ["start", "start"]
        assert [p["cycle"] for p in received] == [0, 1]


def test_signal_exception_is_not_swallowed_and_app_cleanup_runs(tmp_path):
    manager = manager_for(tmp_path)
    manager.reader = Mock()
    manager.process = Mock()
    manager._signal_collector = Mock()
    manager._signal_collector.side_effect = SignalException("shutdown", sigval=signal.SIGTERM)
    config = SimpleNamespace(nico_manager=manager, logs_specs=Mock(spec=PipeBasedLogsSpecs))
    with pytest.raises(SignalException):
        _cleanup_launcher_logging(config)
    config.logs_specs.cleanup.assert_called_once_with()


def test_hook_failure_warns_immediately_and_disables_collection(tmp_path):
    manager = manager_for(tmp_path)
    manager._start_receiver = Mock(side_effect=OSError("socket unavailable"))
    manager.request_shutdown = Mock()
    manager.logger = Mock()
    manager.start_cycle(0, "job", 0)
    assert manager.logger.warning.call_args.args[1:] == (
        "cycle start",
        "OSError",
        "socket unavailable",
    )
    manager.start_cycle(1, "job", 0)
    manager.logger.warning.assert_called_once()
    manager.request_shutdown.assert_called_once()
    manager._start_receiver.assert_called_once()


def test_cleanup_failure_does_not_skip_application_reader(tmp_path):
    manager = manager_for(tmp_path)
    manager.reader = Mock()
    manager.process = Mock()
    manager._signal_collector = Mock()
    manager._signal_collector.side_effect = OSError("collector failed")
    config = SimpleNamespace(nico_manager=manager, logs_specs=Mock(spec=PipeBasedLogsSpecs))
    _cleanup_launcher_logging(config)
    assert manager.error == "OSError"
    config.logs_specs.cleanup.assert_called_once_with()


def test_keyboard_interrupt_at_hook_is_not_swallowed(tmp_path):
    manager = manager_for(tmp_path)
    with patch("threading.Thread.start", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            manager.start_cycle(0, "job", 0)
    manager.request_shutdown()


def test_fast_restart_and_final_close_deliver_old_tail_without_launcher_wait(tmp_path, monkeypatch):
    ring = tmp_path / "ring"
    ring.write_text("[1.0] baseline\n")
    helper = tmp_path / "dmesg"
    helper.write_text('#!/bin/sh\ncat "$NICO_TEST_RING"\ntouch "$NICO_TEST_RING.ready"\n')
    helper.chmod(0o700)
    monkeypatch.setenv("NICO_TEST_RING", str(ring))
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    manager = manager_for(tmp_path)
    monkeypatch.setattr(
        "nvidia_resiliency_ext.fault_tolerance.nico_manager.COLLECTOR_SCRIPT",
        str(Path(__file__).resolve().parents[2] / "attribution/unit/kernel_polling.py"),
    )
    manager.poll_interval = 30
    logger = Mock()
    lines = []

    def publish(path, data, **kwargs):
        lines.append((path, data))
        return True

    def wait_for(condition):
        deadline = time.monotonic() + 3
        while not condition():
            assert time.monotonic() < deadline
            time.sleep(0.01)

    manager.writer_factory.return_value.publish = publish
    try:
        manager.start_cycle(0, "job", 0)
        wait_for(lambda: (tmp_path / "ring.ready").exists())
        manager.logger = logger
        ring.write_text("[1.0] baseline\n[2.0] tail\n")
        manager.start_cycle(1, "job", 0)
        wait_for(lambda: logger.info.called)
        started = time.monotonic()
        manager.request_shutdown()
        assert time.monotonic() - started < 0.5
    finally:
        manager.request_shutdown()
        manager.reader.join(8)
    assert not manager.reader.is_alive()
    summaries = [json.loads(call.args[1]) for call in logger.info.call_args_list]
    assert [row["cycle"] for row in summaries] == [0, 1]
    assert summaries[0]["uds"]["messages_received"] == 1
    assert len(lines) == 1
    assert lines[0][0].endswith("nvrx_collector_cycle0.log")
    prefix = f"[{socket.gethostname()}] ["
    assert lines[0][1].startswith(prefix) and lines[0][1].endswith("Z] [2.0] tail\n")
    stamp = lines[0][1].removeprefix(prefix).removesuffix("] [2.0] tail\n")
    observed = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S.%f%z").timestamp()
    assert observed == pytest.approx(time.time() - time.monotonic() + 2, abs=1)


def test_receiver_routes_batches_and_rejects_stale_or_failed_rotations():
    publish = Mock(return_value=True)
    manager = NicoManager("nvrx.log", Mock())
    manager._publish = publish
    manager.logger = Mock()
    manager.reader = Mock()
    manager.channel = Mock()
    manager.channel.send.side_effect = [None, None, None, BlockingIOError()]
    manager.start_cycle(0, "job", 0)
    packet = b"cycleid=0\n[host] line1\n[host] line2\n"
    manager._receive_lines(packet)
    assert publish.call_args.args == ("nvrx_collector_cycle0.log", "[host] line1\n[host] line2\n")
    can_wait = publish.call_args.kwargs["can_wait"]
    assert can_wait()
    manager.start_cycle(1, "job", 0)
    assert not can_wait()
    manager._receive_lines(packet)
    assert not publish.call_args.kwargs["can_wait"]()
    manager.start_cycle(2, "job", 0)
    manager._receive_lines(packet)
    manager.start_cycle(3, "job", 0)
    manager._receive_lines(b"cycleid=2\nlate\n")
    manager._receive_lines(b"cycleid=3\nunsent\n")
    assert publish.call_count == 2
    assert manager.packet_drops == 3
    assert manager.logger.warning.call_count == 3
