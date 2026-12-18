# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for launcher pipe functionality in per_cycle_logs module."""

import json
import os
import queue
import tempfile
import threading
import time
from unittest.mock import Mock, patch

import pytest

from nvidia_resiliency_ext.fault_tolerance.nico_manager import NicoManager
from nvidia_resiliency_ext.fault_tolerance.per_cycle_logs import (
    GrpcWriterThread,
    MultiplexingReaderThread,
    PipeBasedLogsSpecs,
    _NicoLogWriter,
)


def test_nico_manager_connects_to_local_writer(tmp_path):
    specs = PipeBasedLogsSpecs(str(tmp_path / "app.log"))
    manager = NicoManager(str(tmp_path / "nvrx.log"), specs.make_nico_writer)
    packets = []

    def spawn(child, *args):
        child.settimeout(1)
        packets.append(json.loads(child.recv(8192)))
        child.send(b"cycleid=3\n[host] actual kernel line\n")
        return Mock(poll=Mock(return_value=0))

    with patch.object(NicoManager, "_spawn", side_effect=spawn):
        try:
            assert manager.reader is None
            manager.start_cycle(3, "job", 1)
            path = tmp_path / "nvrx_collector_cycle3.log"
            deadline = time.monotonic() + 2
            while not path.exists() or not path.stat().st_size:
                assert time.monotonic() < deadline
                time.sleep(0.005)
        finally:
            manager.request_shutdown()
            specs.cleanup()
            manager.reader.join(2)
    assert not manager.reader.is_alive()
    assert packets == [{"operation": "start", "cycle": 3}]
    assert path.read_text() == "[host] actual kernel line\n"


def test_nico_cycle_context_uses_launcher_destination_not_app_destination(tmp_path):
    manager = NicoManager(str(tmp_path / "launcher" / "nvrx.log"), Mock())
    manager.reader = Mock()
    manager.channel = Mock()
    manager.start_cycle(7, "job", 2)
    context = manager.context
    manager._receive_lines(b"cycleid=7\ntest\n")
    path = manager.writer.publish.call_args.args[0]
    assert path == str(tmp_path / "launcher" / "nvrx_collector_cycle7.log")
    assert (context.job_id, context.attempt, context.cycle) == ("job", 2, 7)


def test_nico_backlog_does_not_block_or_grow_queue():
    reader = MultiplexingReaderThread.__new__(MultiplexingReaderThread)
    reader._write_queue = queue.Queue()
    writer = _NicoLogWriter(Mock())
    for _ in range(256):
        reader._write_queue.put_nowait(("app.log", "application"))
    assert writer.publish("/tmp/nvrx_collector_cycle0.log", json.dumps({}))
    assert reader._write_queue.qsize() == 256
    for _ in range(31):
        assert writer.publish("collector.log", "data")
    assert not writer.publish("/tmp/nvrx_collector_cycle0.log", json.dumps({}))
    assert reader._write_queue.qsize() == 256


def test_nico_start_failure_stops_receiver_without_repeated_spawn(tmp_path):
    factory = Mock()
    manager = NicoManager(str(tmp_path / "launcher" / "nvrx.log"), factory)
    with patch.object(NicoManager, "_spawn", side_effect=OSError("denied")) as start:
        manager.start_cycle(0, "job", 2)
        manager.reader.join(2)
        assert not manager.reader.is_alive()
        manager.start_cycle(1, "job", 2)
    start.assert_called_once()
    assert manager.error is None
    assert manager.closed
    factory.assert_not_called()


def test_nico_receiver_thread_start_failure_does_not_publish_or_raise(tmp_path):
    factory = Mock()
    manager = NicoManager(str(tmp_path / "nvrx.log"), factory)
    with patch("threading.Thread.start", side_effect=RuntimeError("no thread")):
        manager.start_cycle(3, "job", 0)
    assert manager.error == "RuntimeError"
    assert manager.reader is None
    factory.assert_not_called()


def test_nico_shutdown_notifies_existing_collector_only():
    manager = NicoManager("nvrx.log", Mock())
    manager.request_shutdown()
    manager.start_cycle(0, "job", 0)
    assert manager.reader is None
    assert manager.process is None
    manager.writer_factory.assert_not_called()


def test_nico_cycle_starts_reuse_receiver():
    manager = NicoManager("nvrx.log", Mock())
    manager.reader = Mock()
    manager.channel = Mock()
    with patch.object(manager, "_start_receiver") as start:
        manager.start_cycle(0, "job", 0)
        manager.start_cycle(1, "job", 0)
    start.assert_not_called()
    assert manager.channel.send.call_count == 2


def test_nico_queue_item_budget_is_released_on_dequeue():
    writer = _NicoLogWriter(Mock())
    for _ in range(32):
        assert writer.publish("collector.log", "data")
    assert not writer.publish("collector.log", "overflow")
    assert writer.nico_to_writer_queue.get_nowait() == ("collector.log", "data")
    assert writer.publish("collector.log", "replacement")
    assert writer.nico_to_writer_queue.qsize() == 32


def test_nico_queue_caps_utf8_bytes_per_packet():
    writer = _NicoLogWriter(Mock())
    payload = "\u00e9" * 4096
    assert writer.publish("collector.log", payload)
    assert not writer.publish("collector.log", payload + "x")


class TestLauncherPipeFunctionality:
    """Tests for launcher pipe functionality."""

    @pytest.fixture
    def temp_log_files(self):
        """Create temporary log files."""
        fd1, worker_log = tempfile.mkstemp(suffix='_worker.log')
        fd2, launcher_log = tempfile.mkstemp(suffix='_launcher.log')
        os.close(fd1)
        os.close(fd2)
        yield worker_log, launcher_log
        # Cleanup
        for path in [worker_log, launcher_log]:
            if os.path.exists(path):
                os.remove(path)

    def test_launcher_pipe_no_prefix(self, temp_log_files):
        """Test that launcher logs have no rank prefix."""
        worker_log, launcher_log = temp_log_files

        # Create launcher pipe
        launcher_read_fd, launcher_write_fd = os.pipe()

        # Create worker pipe
        worker_read_fd, worker_write_fd = os.pipe()

        # Create reader thread with both launcher and worker pipes
        reader = MultiplexingReaderThread(
            pipes={0: worker_read_fd},  # Worker rank 0
            log_file_path=worker_log,
            world_size=1,
            local_to_global_rank={0: 0},
            launcher_pipe_fd=launcher_read_fd,
            launcher_log_file_path=launcher_log,
        )
        reader.start()

        # Write to launcher pipe
        os.write(launcher_write_fd, b'Launcher log line 1\n')
        os.write(launcher_write_fd, b'Launcher log line 2\n')

        # Write to worker pipe
        os.write(worker_write_fd, b'Worker log line 1\n')
        os.write(worker_write_fd, b'Worker log line 2\n')

        # Close pipes
        os.close(launcher_write_fd)
        os.close(worker_write_fd)

        # Wait for thread to process
        reader.shutdown()
        reader.join(timeout=5.0)

        # Check launcher log (no prefix)
        with open(launcher_log, 'r') as f:
            launcher_content = f.read()
        assert 'Launcher log line 1\n' in launcher_content
        assert 'Launcher log line 2\n' in launcher_content
        assert '0:' not in launcher_content  # No rank prefix

        # Check worker log (with prefix)
        with open(worker_log, 'r') as f:
            worker_content = f.read()
        assert '0: Worker log line 1\n' in worker_content
        assert '0: Worker log line 2\n' in worker_content

    def test_launcher_only_no_workers(self, temp_log_files):
        """Test launcher pipe with no worker pipes."""
        worker_log, launcher_log = temp_log_files

        # Create launcher pipe
        launcher_read_fd, launcher_write_fd = os.pipe()

        # Create reader thread with only launcher pipe
        reader = MultiplexingReaderThread(
            pipes={},  # No worker pipes
            log_file_path=worker_log,  # Won't be used but needs valid path
            world_size=None,
            local_to_global_rank={},
            launcher_pipe_fd=launcher_read_fd,
            launcher_log_file_path=launcher_log,
        )
        reader.start()

        # Write to launcher pipe
        os.write(launcher_write_fd, b'Launcher only line 1\n')
        os.write(launcher_write_fd, b'Launcher only line 2\n')

        # Close pipe
        os.close(launcher_write_fd)

        # Give thread time to process (since no pipes, it relies on polling timeout)
        time.sleep(0.5)

        # Shutdown thread
        reader.shutdown()
        reader.join(timeout=2.0)

        # Check launcher log
        with open(launcher_log, 'r') as f:
            content = f.read()
        assert 'Launcher only line 1\n' in content
        assert 'Launcher only line 2\n' in content

    def test_launcher_pipe_incomplete_line(self, temp_log_files):
        """Test that incomplete launcher logs are flushed properly."""
        worker_log, launcher_log = temp_log_files

        # Create launcher pipe
        launcher_read_fd, launcher_write_fd = os.pipe()

        # Create reader thread
        reader = MultiplexingReaderThread(
            pipes={},
            log_file_path=worker_log,
            world_size=None,
            local_to_global_rank={},
            launcher_pipe_fd=launcher_read_fd,
            launcher_log_file_path=launcher_log,
        )
        reader.start()

        # Write incomplete line (no trailing newline)
        os.write(launcher_write_fd, b'Incomplete launcher line')

        # Close pipe (should flush incomplete line)
        os.close(launcher_write_fd)

        # Give thread time to process
        time.sleep(0.5)

        # Shutdown thread
        reader.shutdown()
        reader.join(timeout=2.0)

        # Check that incomplete line was flushed
        with open(launcher_log, 'r') as f:
            content = f.read()
        assert 'Incomplete launcher line\n' in content

    def test_pipe_based_logs_specs_early_thread_start(self):
        """Test that PipeBasedLogsSpecs starts thread immediately when launcher pipe provided."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_log = os.path.join(tmpdir, "base.log")
            launcher_log = os.path.join(tmpdir, "launcher.log")

            # Create launcher pipe
            launcher_read_fd, launcher_write_fd = os.pipe()

            # Create PipeBasedLogsSpecs - should start thread immediately
            logs_specs = PipeBasedLogsSpecs(
                base_log_file=base_log,
                launcher_pipe_fd=launcher_read_fd,
                launcher_log_file=launcher_log,
            )

            # Verify thread was started
            assert logs_specs._reader_thread is not None
            assert logs_specs._reader_thread.is_alive()

            # Write to launcher pipe
            os.write(launcher_write_fd, b'Early launcher log\n')
            os.close(launcher_write_fd)

            # Give thread time to process
            time.sleep(0.1)

            # Cleanup
            logs_specs.cleanup()

            # Verify log was written to launcher log file
            assert os.path.exists(launcher_log)
            with open(launcher_log, 'r') as f:
                content = f.read()
            assert 'Early launcher log\n' in content

    def test_update_pipes_preserves_launcher_pipe(self, temp_log_files):
        """Test that update_pipes maintains launcher pipe across cycles."""
        worker_log1, launcher_log = temp_log_files
        worker_log2 = worker_log1.replace('_worker.log', '_worker2.log')

        try:
            # Create launcher pipe
            launcher_read_fd, launcher_write_fd = os.pipe()

            # Create first worker pipe
            worker_read_fd1, worker_write_fd1 = os.pipe()

            # Create reader thread
            reader = MultiplexingReaderThread(
                pipes={0: worker_read_fd1},
                log_file_path=worker_log1,
                world_size=1,
                local_to_global_rank={0: 0},
                launcher_pipe_fd=launcher_read_fd,
                launcher_log_file_path=launcher_log,
            )
            reader.start()

            # Write to both pipes
            os.write(launcher_write_fd, b'Launcher cycle 0\n')
            os.write(worker_write_fd1, b'Worker cycle 0\n')
            os.close(worker_write_fd1)

            # Give time to process
            time.sleep(0.1)

            # Update pipes for new cycle (simulate restart)
            worker_read_fd2, worker_write_fd2 = os.pipe()
            reader.update_pipes(
                new_pipes={0: worker_read_fd2},
                new_log_file=worker_log2,
                new_world_size=1,
                new_local_to_global_rank={0: 0},
                new_launcher_pipe_fd=launcher_read_fd,  # Same launcher pipe
                new_launcher_log_file=launcher_log,
            )

            # Write to both pipes again
            os.write(launcher_write_fd, b'Launcher cycle 1\n')
            os.write(worker_write_fd2, b'Worker cycle 1\n')
            os.close(worker_write_fd2)
            os.close(launcher_write_fd)

            # Wait for thread
            reader.shutdown()
            reader.join(timeout=5.0)

            # Check launcher log has both cycles
            with open(launcher_log, 'r') as f:
                launcher_content = f.read()
            assert 'Launcher cycle 0\n' in launcher_content
            assert 'Launcher cycle 1\n' in launcher_content

            # Check worker logs are separate
            with open(worker_log1, 'r') as f:
                assert 'Worker cycle 0\n' in f.read()
            with open(worker_log2, 'r') as f:
                assert 'Worker cycle 1\n' in f.read()

        finally:
            if os.path.exists(worker_log2):
                os.remove(worker_log2)


def test_forwarding_unavailable_as_soon_as_reader_shutdown_starts(tmp_path, monkeypatch):
    streaming = threading.Event()
    release_stream = threading.Event()
    channel = Mock()

    def stream_logs(self, channel):
        streaming.set()
        assert release_stream.wait(5)

    monkeypatch.setattr(GrpcWriterThread, "_wait_for_server_ready", lambda self: channel)
    monkeypatch.setattr(GrpcWriterThread, "_stream_logs", stream_logs)
    read_fd, write_fd = os.pipe()
    specs = PipeBasedLogsSpecs(
        base_log_file=str(tmp_path / "app.log"),
        launcher_pipe_fd=read_fd,
        launcher_log_file=str(tmp_path / "launcher.log"),
        grpc_server_address="unused:1234",
        node_id="test",
    )
    try:
        assert streaming.wait(5)
        assert specs.launcher_forwarding_available

        def shutdown_grace(_):
            # shutdown() must disable forwarding before its existing sleep/drain.
            assert not specs.launcher_forwarding_available

        monkeypatch.setattr(
            "nvidia_resiliency_ext.fault_tolerance.per_cycle_logs.time.sleep", shutdown_grace
        )
        specs._reader_thread.shutdown()
        assert not specs.launcher_forwarding_available
    finally:
        release_stream.set()
        specs.cleanup()
        os.close(write_fd)
