# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NICO applies backpressure before receiving data for the shared log FIFO."""

import logging
import queue
import socket
import threading
import time
from concurrent import futures
from unittest.mock import Mock

import grpc
import pytest

from nvidia_resiliency_ext.fault_tolerance import log_funnel
from nvidia_resiliency_ext.fault_tolerance import per_cycle_logs as logs
from nvidia_resiliency_ext.fault_tolerance.nico_manager import NicoManager
from nvidia_resiliency_ext.shared_utils.grpc_log_server import LogAggregationServicer
from nvidia_resiliency_ext.shared_utils.proto import data_records_aggregation_pb2_grpc as rpc


def eventually(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_local_collector_and_app_keep_separate_files(tmp_path):
    path = tmp_path / "launcher" / "nested" / "nvrx_collector_cycle0.log"
    app = tmp_path / "app.log"
    specs = logs.PipeBasedLogsSpecs(str(app))
    try:
        line = "kernel evidence \u00e9\n"
        assert specs.enqueue_log(str(path), line)
        specs._reader_thread._write_queue.put((str(app), "app\n"))
    finally:
        specs.cleanup()
    assert path.read_bytes() == line.encode("utf-8")
    assert app.read_text() == "app\n"
    assert not specs.enqueue_log(str(path), "closed")


def paused_writer():
    specs = logs.PipeBasedLogsSpecs.__new__(logs.PipeBasedLogsSpecs)
    reader = logs.MultiplexingReaderThread.__new__(logs.MultiplexingReaderThread)
    specs._reader_thread = reader
    reader._shutdown_requested = False
    reader._write_queue = queue.Queue()
    return specs, reader._write_queue


@pytest.mark.parametrize("resume", [True, False])
def test_congestion_leaves_packets_on_socket_until_fifo_drains(resume, monkeypatch):
    specs, fifo = paused_writer()
    for i in range(32):
        fifo.put(("app", str(i)))
    checked = threading.Event()
    depth = specs.log_queue_depth

    def observed_depth():
        value = depth()
        checked.set()
        return value

    monkeypatch.setattr(specs, "log_queue_depth", observed_depth)
    manager = NicoManager("nvrx.log", specs)
    manager._node = "host"
    manager.logger = Mock()
    manager.process = Mock()
    manager.process.poll.return_value = None
    receiver, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with receiver, child:
        receiver.setblocking(False)
        manager.channel = receiver
        manager.reader = threading.Thread(target=manager._receive, daemon=True)
        manager.start_cycle(0)
        child.recv(8192)
        packet = b"cycleid=0\n[host] evidence\n"
        child.send(packet)
        child.send(b'{"cycle":0,"messages_sent":1,"messages_dropped":0}')
        manager.reader.start()
        try:
            assert checked.wait(2)
            assert receiver.recv(8192, socket.MSG_PEEK) == packet
            fifo.put_nowait(("launcher", "still accepted"))
            manager.start_cycle(1)
            if resume:
                assert fifo.get_nowait() == ("app", "0")
                assert fifo.get_nowait() == ("app", "1")
                eventually(lambda: fifo.qsize() == 32)
                assert [fifo.get_nowait() for _ in range(30)] == [
                    ("app", str(i)) for i in range(2, 32)
                ]
                assert fifo.get_nowait() == ("launcher", "still accepted")
                assert fifo.get_nowait() == ("nvrx_collector_cycle0.log", "[host] evidence\n")
                eventually(lambda: manager.logger.debug.called)
                assert manager.packet_drops == 0
        finally:
            manager._shutdown_deadline = time.monotonic()
            manager.reader.join(1)
        assert not manager.reader.is_alive()
        if not resume:
            assert receiver.recv(8192, socket.MSG_PEEK) == packet


@pytest.mark.parametrize("buffered", [False, True])
def test_exit_during_congestion_warns_once_and_preserves_pending_data(buffered):
    specs, fifo = paused_writer()
    for _ in range(32):
        fifo.put(("app", "busy"))
    manager = NicoManager("nvrx.log", specs)
    manager._node = "host"
    manager.logger = Mock()
    manager.process = Mock()
    manager.process.poll.side_effect = [None, 1]
    receiver, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with receiver, child:
        receiver.setblocking(False)
        manager.channel = receiver
        manager.reader = threading.Thread(target=manager._receive, daemon=True)
        manager.start_cycle(0)
        child.recv(8192)
        if buffered:
            child.send(b"cycleid=0\n[host] tail\n")
        child.close()
        manager.reader.start()
        try:
            eventually(lambda: manager.logger.warning.called)
            assert manager.logger.warning.call_args.args[1] == 1
            if buffered:
                assert receiver.recv(8192, socket.MSG_PEEK) == b"cycleid=0\n[host] tail\n"
                for _ in range(32):
                    fifo.get_nowait()
                assert fifo.get(timeout=2) == ("nvrx_collector_cycle0.log", "[host] tail\n")
            manager.reader.join(2)
            assert not manager.reader.is_alive()
            manager.logger.warning.assert_called_once()
            assert manager.process.poll.call_count == 2
        finally:
            manager._shutdown_deadline = 0
            manager.reader.join(1)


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
    specs, app.write_queue = paused_writer()
    app.start()
    path = tmp_path / "app.log"
    evidence = tmp_path / "collector.log"
    try:
        assert specs.enqueue_log(str(evidence), "kernel\n")
        eventually(lambda: evidence.exists() and evidence.read_text() == "kernel\n")
        app.write_queue.put((str(path), "app\n"))
        eventually(lambda: path.exists() and path.read_text() == "app\n")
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
