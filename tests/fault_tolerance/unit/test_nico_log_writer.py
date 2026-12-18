# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NICO logs have a bounded queue on the existing app stream."""

import logging
import queue
import threading
import time
from concurrent import futures
from unittest.mock import Mock

import grpc
import pytest

from nvidia_resiliency_ext.fault_tolerance import log_funnel
from nvidia_resiliency_ext.fault_tolerance import per_cycle_logs as logs
from nvidia_resiliency_ext.shared_utils.grpc_log_server import LogAggregationServicer
from nvidia_resiliency_ext.shared_utils.proto import data_records_aggregation_pb2_grpc as rpc


def eventually(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_local_nico_writer_creates_launcher_directory_in_background(tmp_path):
    path = tmp_path / "launcher" / "nested" / "nvrx_collector_cycle0.log"
    writer = logs._NicoLogWriter()
    try:
        line = "kernel evidence \u00e9\n"
        assert writer.publish(str(path), line)
        eventually(lambda: path.exists() and path.read_bytes() == line.encode("utf-8"))
    finally:
        writer.close()


@pytest.mark.parametrize("operation", ["open", "write"])
def test_stalled_local_collector_file_does_not_block_app_logs_or_cleanup(
    tmp_path, monkeypatch, operation
):
    entered, release = threading.Event(), threading.Event()
    real_open = open

    class StalledFile:
        def __init__(self, path, *args, **kwargs):
            self.file = real_open(path, *args, **kwargs)

        def __enter__(self):
            return self

        def write(self, data):
            entered.set()
            assert release.wait(10)
            return self.file.write(data)

        def __exit__(self, *args):
            self.file.close()

    def selective_open(path, *args, **kwargs):
        if "_collector_cycle" in str(path):
            if operation == "write":
                return StalledFile(path, *args, **kwargs)
            entered.set()
            assert release.wait(10)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(logs, "open", selective_open, raising=False)
    specs = logs.PipeBasedLogsSpecs(str(tmp_path / "app.log"))
    nico = logs._NicoLogWriter()
    app = tmp_path / "app.log"
    try:
        assert nico.publish(str(tmp_path / "nvrx_collector_cycle0.log"), "kernel\n")
        assert entered.wait(2)
        assert specs._reader_thread._write_queue is not nico.nico_to_writer_queue
        assert specs._reader_thread._writer_thread is not nico.writer
        accepted = sum(
            nico.publish(str(tmp_path / "nvrx_collector_cycle1.log"), "x" * 8192)
            for _ in range(128)
        )
        assert accepted == 32
        assert nico.nico_to_writer_queue.full()
        specs._reader_thread._write_queue.put((str(app), "APP_WHILE_KERNEL_STALLED\n"))
        eventually(lambda: app.exists() and "APP_WHILE_KERNEL_STALLED" in app.read_text())
        started = time.monotonic()
        specs.cleanup()
        assert time.monotonic() - started < 2
        assert not release.is_set()
    finally:
        release.set()
        nico.close()
        specs.cleanup()
        nico.writer.join(2)
        assert not nico.writer.is_alive()
    assert not nico.publish(str(app), "closed")


def test_shared_stream_priority_fairness_and_shutdown():
    app = logs.GrpcWriterThread(queue.Queue(), "unused", "node", logging.getLogger("test"))
    nico = logs._NicoLogWriter(app)
    for i in range(100):
        app.write_queue.put(("app", str(i)))
    for i in range(32):
        assert nico.publish("kernel", str(i))
    for i in range(64):
        assert app._next_log() == ("app", str(i))
    assert app._next_log() == ("kernel", "0")
    app.shutdown()
    for i in range(64, 100):
        assert app._next_log() == ("app", str(i))
    with pytest.raises(queue.Empty):
        app._next_log()
    assert nico.nico_to_writer_queue.qsize() == 31


@pytest.mark.parametrize("still_active", [False, True])
def test_full_nico_queue_rechecks_cycle_before_retry(still_active):
    app = logs.GrpcWriterThread(queue.Queue(), "unused", "node", logging.getLogger("test"))
    nico = logs._NicoLogWriter(app)
    for _ in range(32):
        assert nico.publish("kernel", "data")
    app.write_queue.put(("app", "priority"))
    entered, release = threading.Event(), threading.Event()

    def can_wait():
        if entered.is_set():
            return still_active
        entered.set()
        return release.wait(2)

    with futures.ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(nico.publish, "kernel", "tail", can_wait=can_wait)
        try:
            assert entered.wait(2)
            assert app._next_log() == ("app", "priority")
            assert app._next_log() == ("kernel", "data")
            assert not pending.done()
        finally:
            release.set()
        assert pending.result(timeout=2) is still_active
    assert nico.nico_to_writer_queue.qsize() == (32 if still_active else 31)


def test_one_rpc_for_app_and_nico(tmp_path):
    peers = []

    class SharedRoot(LogAggregationServicer):
        def StreamDataRecords(self, records, context):
            peers.append(context.peer())
            return super().StreamDataRecords(records, context)

    root = SharedRoot(allowed_roots=[str(tmp_path)], flush_interval=0.05)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    rpc.add_DataRecordAggregationServiceServicer_to_server(root, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    app = logs.GrpcWriterThread(
        queue.Queue(), f"127.0.0.1:{port}", "node", logging.getLogger("test")
    )
    nico = logs._NicoLogWriter(app)
    app.start()
    path = tmp_path / "app.log"
    evidence = tmp_path / "collector.log"
    try:
        assert nico.publish(str(evidence), "kernel\n")
        eventually(lambda: evidence.exists() and evidence.read_text() == "kernel\n")
        app.write_queue.put((str(path), "app\n"))
        eventually(lambda: path.exists() and path.read_text() == "app\n")
        nico.close()
        assert not app.shutdown_requested
        assert len(peers) == 1
    finally:
        app.shutdown()
        app.join(5)
        server.stop(0).wait(3)
        root.shutdown_event.set()
        root.flush_thread.join(2)
        for state in root.files.values():
            state["file_handle"].close()
        assert not app.is_alive()


@pytest.mark.parametrize("leaves", [1, 2])
@pytest.mark.parametrize("enabled", [False, True])
def test_shared_funnel_budgets_unchanged(tmp_path, monkeypatch, leaves, enabled):
    from argparse import Namespace

    commands = []

    def spawn(command, **kwargs):
        commands.append(command)
        return Mock(stdout=Mock(), pid=len(commands))

    monkeypatch.setattr(log_funnel.subprocess, "Popen", spawn)
    args = Namespace(
        nnodes="3000",
        ft_enable_node_collector=enabled,
        ft_per_cycle_applog_prefix=str(tmp_path / "app.log"),
    )
    procs = log_funnel._start_grpc_log_servers(
        args, log_funnel.LogFunnelPorts(50051, leaves), capture=Mock()
    )
    assert len(procs) == (1 if leaves == 1 else 3), "No dedicated kernel servers"
    expected = 3010 if leaves == 1 else 1600
    for command in commands if leaves == 1 else commands[1:]:
        assert int(command[command.index("--max-workers") + 1]) == expected
        if leaves > 1:
            assert int(command[command.index("--max-queue-chunks") + 1]) == 1600 * 256
