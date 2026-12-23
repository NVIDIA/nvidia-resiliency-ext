# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import errno
import json
import os
import signal
import socket
import subprocess
import time
from collections import Counter
from unittest.mock import Mock, patch

import pytest
from kernel_polling import KernelSnapshot, PollingReader

from nvidia_resiliency_ext.attribution.kernel_reader import CollectionUnavailable, KmsgReader
from nvidia_resiliency_ext.attribution.nico import _Collector
from nvidia_resiliency_ext.fault_tolerance.nico_manager import NicoManager


@pytest.fixture
def stream():
    # Model one record per read and a nonblocking empty ring.
    records = []
    reader = KmsgReader()
    reader.stats = Counter()
    original_read = os.read

    def read(handle, size):
        if handle != reader.fd:
            return original_read(handle, size)
        if not records:
            raise BlockingIOError()
        item = records.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def start():
        reader.fd = os.open(os.devnull, os.O_RDONLY)

    with patch.object(reader, "open", side_effect=start), patch("os.read", side_effect=read):
        try:
            yield reader, records
        finally:
            reader.close()


def test_cursor_opens_read_only_at_tail_and_closes():
    reader = KmsgReader()
    with (
        patch("os.open", return_value=123) as opened,
        patch("os.lseek") as seek,
        patch("os.close") as close,
    ):
        reader.open()
        opened.assert_called_once_with("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK)
        seek.assert_called_once_with(123, 0, os.SEEK_END)
        reader.close()
        reader.close()
        close.assert_called_once_with(123)


@patch("nvidia_resiliency_ext.attribution.nico_format.utc_offset_us", lambda: 0)
def test_stream_cycle_boundaries_do_not_mix_sources(stream):
    reader, records = stream
    channel = Mock()
    collector = _Collector(channel, 2, reader=reader)
    collector.start_cycle(0)
    records.append(b"6,10,1230000,-;same\n DEVICE=ignored\n")
    collector.start_cycle(1)
    stats = json.loads(channel.send.call_args.args[0])
    assert stats == {"cycle": 0, "messages_sent": 1, "messages_dropped": 0}
    records.append(b"6,11,1230000,-,caller=T1;same\n")
    collector.poll()
    collector.finish_cycle()
    packets = [call.args[0] for call in channel.send.call_args_list]
    assert [packet for packet in packets if packet.startswith(b"cycleid=")] == [
        f"cycleid={cycle}\n[{socket.gethostname()}] [1970-01-01T00:00:01.230000Z] [1.230000] [seq={10 + cycle}] [info] same\n".encode()
        for cycle in (0, 1)
    ]
    assert not any(b"coverage_gap" in packet for packet in packets)
    reader.open.assert_called_once()


@patch("nvidia_resiliency_ext.attribution.nico_format.utc_offset_us", lambda: 0)
def test_sequence_gap_and_severity_survive_batching(stream):
    reader, records = stream
    channel = Mock()
    collector = _Collector(channel, 2, reader=reader)
    collector.start_cycle(0)
    records.append(b"6,1,1,-;info")
    collector.poll()
    records.extend([b"11,2,2,-;error", b"4,6,3,-;warning"])
    collector.poll()
    single, batch = [call.args[0] for call in channel.send.call_args_list]
    prefix = f"[{socket.gethostname()}] "
    assert (
        single.decode()
        == f"cycleid=0\n{prefix}[1970-01-01T00:00:00.000001Z] [0.000001] [seq=1] [info] info\n"
    )
    assert batch.decode() == (
        f"cycleid=0\n{prefix}[1970-01-01T00:00:00.000002Z] [0.000002] [seq=2] [error] error\n"
        f"{prefix}[1970-01-01T00:00:00.000003Z] [0.000003] [seq=6] [warning] warning\n"
    )


def test_resuming_after_idle_seeks_past_overrun(stream):
    reader, records = stream
    reader.open()
    records.append(b"3,1,1,-;old")
    list(reader.records())
    records.append(BrokenPipeError())
    with patch("os.lseek", side_effect=lambda *_: records.clear()) as seek:
        reader.skip_to_end()
        seek.assert_called_once_with(reader.fd, 0, os.SEEK_END)
    records.append(b"4,50,2,-;new")
    lines = list(reader.records())
    assert not reader.stats
    assert lines[0][1].endswith("[0.000002] [seq=50] [warning] new")


def test_stream_consumes_each_record_once(stream):
    reader, records = stream
    reader.open()
    records.append(b"3,1,1,-;old")
    first = list(reader.records())
    records.append(b"4,2,2,-;new")
    second = list(reader.records())
    assert len(first) == len(second) == 1
    assert first[0][1].endswith("old") and second[0][1].endswith("new")
    assert list(reader.records()) == []
    assert not reader.stats


def test_overrun_and_sequence_gaps_do_not_restart_stream(stream):
    reader, records = stream
    reader.open()
    records.extend([b"6,1,1,-;old", b"6,3,2,-;new", BrokenPipeError(), b"6,6,3,-;tail"])
    lines = list(reader.records())
    assert reader.stats == {"kernel_sequence_gap": 1, "kernel_overrun": 1}
    assert len(lines) == 3
    assert lines[-1][1].endswith("[0.000003] [seq=6] [info] tail")


def test_overrun_retries_reset_after_each_successful_read(stream):
    reader, records = stream
    reader.open()
    for seq in (10, 20):
        records.extend(BrokenPipeError() for _ in range(3))
        records.append(f"6,{seq},{seq},-;survivor".encode())
    assert [elapsed for elapsed, _ in reader.records()] == [10, 20]
    assert reader.stats == {"kernel_overrun": 6}


def test_four_consecutive_overruns_end_poll_without_consuming_next_record(stream):
    reader, records = stream
    reader.open()
    records.extend(BrokenPipeError() for _ in range(4))
    records.append(b"6,10,10,-;survivor")
    assert list(reader.records()) == []
    assert reader.stats == {"kernel_overrun": 4}
    assert [elapsed for elapsed, _ in reader.records()] == [10]


def test_boundary_overrun_seeks_without_retry(stream):
    reader, records = stream
    reader.open()
    records.extend([BrokenPipeError(), b"6,10,10,-;old"])
    with patch("os.lseek") as seek:
        assert reader.discard_unread() == 0
    seek.assert_called_once_with(reader.fd, 0, os.SEEK_END)
    assert records == [b"6,10,10,-;old"]
    assert reader.stats == {"kernel_overrun": 1}


@pytest.mark.parametrize("tail", [[], [b"6,4,2,-;old", b"6,5,3,-;older"], [BrokenPipeError()]])
def test_boundary_probes_after_full_packet(stream, tail):
    reader, records = stream
    channel = Mock()
    collector = _Collector(channel, 2, reader=reader)
    collector.start_cycle(0)
    records.extend(f"6,{seq},1,-;".encode() + b"x" * 3000 for seq in range(1, 4))
    records.extend(tail)
    with patch("os.lseek", side_effect=lambda *_: records.clear()) as seek:
        collector.start_cycle(1)
    stats = json.loads(channel.send.call_args.args[0])
    assert stats["messages_sent"] == 3
    if tail:
        seek.assert_called_once_with(reader.fd, 0, os.SEEK_END)
    else:
        seek.assert_not_called()
    if tail and isinstance(tail[0], bytes):
        assert stats["boundary_drain_limited"] == 1
        assert stats["messages_dropped"] == 1  # Only the probe record is countable.
    else:
        assert "boundary_drain_limited" not in stats
        assert stats["messages_dropped"] == 0
        if tail:
            assert stats["kernel_overrun"] == 1
    assert not collector._pending and not records


@pytest.mark.parametrize("failure", [OSError("stream lost"), b"invalid header"])
@pytest.mark.parametrize("blocked", [False, True])
def test_terminal_failure_flushes_completed_lines_before_stats(stream, failure, blocked):
    reader, records = stream
    channel = Mock()
    if blocked:
        channel.send.side_effect = [BlockingIOError(errno.EAGAIN, "full"), None]
    collector = _Collector(channel, 2, reader=reader)
    collector.start_cycle(3)
    records.extend([b"3,1,1000,-;first", b"3,2,2000,-;second", failure])
    collector.shutdown_deadline = 0  # Enter the final poll without waiting.
    collector.run()

    data, report = [call.args[0] for call in channel.send.call_args_list]
    header, first, second = data.splitlines()
    assert header == b"cycleid=3"
    assert first.endswith(b" first") and second.endswith(b" second")
    stats = json.loads(report)
    assert stats["cycle"] == 3
    assert stats["messages_sent"] == (0 if blocked else 2)
    assert stats["messages_dropped"] == (2 if blocked else 0)
    assert stats["stream_interrupted"] == stats["collection_unavailable"] == 1
    assert reader.fd is None


def test_stream_loss_closes_descriptor_without_polling(stream):
    reader, records = stream
    reader.open()
    records.append(OSError("stream lost"))
    with pytest.raises(CollectionUnavailable, match="stream lost"):
        list(reader.records())
    assert reader.fd is None
    assert reader.stats == {"stream_interrupted": 1}
    reader.open.assert_called_once()


@pytest.mark.parametrize(
    "error", [FileNotFoundError(), PermissionError(), OSError(errno.ENOMEM, "busy")]
)
def test_no_fallback_on_open_failure(error):
    reader = _Collector(Mock(), 2).reader
    with patch("os.open", side_effect=error) as opened, patch("subprocess.run") as run:
        with pytest.raises(CollectionUnavailable):
            reader.open()
    opened.assert_called_once_with("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK)
    run.assert_not_called()


def test_explicit_polling_does_not_probe_stream():
    reader = PollingReader()
    reader.snapshot = Mock(return_value=KernelSnapshot([]))
    with patch("os.open") as opened:
        reader.open()
        opened.assert_not_called()


@pytest.mark.parametrize("stats_only", [False, True])
def test_launcher_socket_closed_exits_cleanly(stream, stats_only):
    reader, records = stream
    channel = Mock()
    channel.send.side_effect = ConnectionRefusedError(errno.ECONNREFUSED, "closed")
    collector = _Collector(channel, 2, reader=reader)
    collector.start_cycle(0)
    if not stats_only:
        records.append(b"6,1,1,-;last message")
    with pytest.raises(SystemExit) as result:
        collector.finish_cycle()
    assert result.value.code == 0
    channel.send.assert_called_once()


def test_unexpected_socket_error_is_not_suppressed(stream):
    reader, _ = stream
    channel = Mock()
    channel.send.side_effect = OSError(errno.EIO, "unexpected send failure")
    collector = _Collector(channel, 2, reader=reader)
    collector.start_cycle(0)
    with pytest.raises(OSError, match="unexpected send failure"):
        collector.finish_cycle()


def test_stream_leaves_backlog_in_ring_until_send_resumes(stream):
    reader, records = stream
    channel = Mock()
    collector = _Collector(channel, 0.1, reader=reader)
    collector.start_cycle(0)
    records.extend(f"6,{seq},1,-;".encode() + b"x" * 3000 for seq in range(1, 4))
    records.append(b"4,4,2,-;tail")
    channel.send.side_effect = BlockingIOError(errno.EAGAIN, "full")
    collector.poll()
    collector.poll()
    assert records == [b"4,4,2,-;tail"]
    channel.reset_mock()
    channel.send.side_effect = None
    collector.poll()
    channel.send.assert_called_once()
    assert records == [b"4,4,2,-;tail"]
    collector.poll()
    first, second = [call.args[0] for call in channel.send.call_args_list]
    assert len(first) == len(b"cycleid=0\n") + 3 * 2048
    assert first.endswith(b" [truncated]\n")
    assert second.endswith(b"[warning] tail\n")
    assert not records


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_cleanup_leaves_exited_collector_alone():
    manager = NicoManager("nvrx.log", Mock())
    manager.process = Mock()
    manager.process.poll.return_value = 0
    with patch("os.killpg") as kill_group:
        manager._terminate()
    kill_group.assert_not_called()
    manager.process.terminate.assert_not_called()
    manager.process.kill.assert_not_called()
    manager.process.wait.assert_not_called()


@pytest.mark.parametrize("stalled", [False, True])
def test_cleanup_escalates_only_for_stalled_collector(stalled):
    manager = NicoManager("nvrx.log", Mock())
    process = manager.process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("nico", 1), 0] if stalled else [0]
    manager._terminate()
    process.terminate.assert_called_once_with()
    assert process.kill.call_count == int(stalled)
    assert process.wait.call_count == (2 if stalled else 1)


def test_polling_reader_reaps_timed_out_dmesg(tmp_path, monkeypatch):
    from kernel_polling import read_snapshot

    pidfile = tmp_path / "pid"
    helper = tmp_path / "dmesg"
    helper.write_text('#!/bin/sh\necho $$ > "$TEST_PIDFILE"\nexec /bin/sleep 30\n')
    helper.chmod(0o700)
    monkeypatch.setenv("TEST_PIDFILE", str(pidfile))
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(subprocess.TimeoutExpired):
        read_snapshot()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)


def test_failed_sigterm_does_not_wait_again_for_exited_process():
    collector = NicoManager("nvrx.log", Mock())
    collector.closed = False
    collector.channel = Mock()
    collector._shutdown_deadline = None
    collector.process = Mock()
    collector.process.poll.return_value = 0
    collector.process.send_signal.side_effect = ProcessLookupError("peer finalizing")
    collector.reader = Mock()
    collector.logger = Mock()
    calls = []
    collector.process.wait.side_effect = lambda **kwargs: calls.append("wait")
    collector._terminate = Mock(side_effect=lambda: calls.append("terminate"))
    collector.request_shutdown()
    collector.process.send_signal.assert_called_once_with(signal.SIGTERM)
    collector.logger.warning.assert_called_once()
    assert "SIGTERM forwarding failed" in collector.logger.warning.call_args.args[0]
    assert not collector._shutdown_expired()
    collector._cleanup_process()
    assert calls == ["terminate"]
    collector.process.send_signal.assert_called_once_with(signal.SIGTERM)
    collector.channel.send.assert_not_called()
    collector.logger.warning.assert_called_once()


@pytest.mark.parametrize("error", [OSError("busy"), subprocess.TimeoutExpired("dmesg", 1)])
@patch("nvidia_resiliency_ext.attribution.nico_format.utc_offset_us", lambda: 0)
def test_transient_boundary_failure_recovers_without_replaying_history(error):
    reader = PollingReader(snapshot=Mock())
    old = "[1.0] history"
    reader.snapshot.side_effect = [error, KernelSnapshot([old]), KernelSnapshot([old, "[2.0] new"])]
    channel = Mock()
    collector = _Collector(channel, 2, reader=reader)
    collector.start_cycle(0)
    collector.poll()
    collector.poll()
    packets = [call.args[0] for call in channel.send.call_args_list]
    rows = [json.loads(packet) for packet in packets if packet.startswith(b"{")]
    assert not rows
    assert reader.stats == {
        "messages_sent": 1,
        "snapshot_failed": 1,
        "snapshot_access_resumed": 1,
        "baseline_missing": 1,
    }
    assert (
        packets[-1]
        == f"cycleid=0\n[{socket.gethostname()}] [1970-01-01T00:00:02.000000Z] [2.0] new\n".encode()
    )


@pytest.mark.parametrize("scenario", ["startup", "missing", "polling", "runtime", "transition"])
def test_no_usable_reader_exits_zero_and_unblocks_current_and_future_cycles(tmp_path, scenario):
    code = '''
import os, pathlib, runpy, signal, socket, subprocess, sys
import os.path
sys.path.insert(0, os.path.dirname(sys.argv[1]))
module = runpy.run_path(sys.argv[1])
root = pathlib.Path(sys.argv[6])
case = sys.argv[5]
sys.path.insert(0, sys.argv[7])
from kernel_polling import PollingReader
reader = PollingReader() if case == "polling" else module["kernel_reader"].KmsgReader()
def access():
    with (root / "reads").open("a") as output:
        output.write("read\\n")
    if case == "missing":
        raise FileNotFoundError("kmsg missing")
    if case not in ("runtime", "transition"):
        raise PermissionError("reader denied")
    return real_open(os.devnull, os.O_RDONLY)
if case == "polling":
    reader.snapshot = access
else:
    real_open, real_read = os.open, os.read
    def read(fd, size):
        if fd != reader.fd:
            return real_read(fd, size)
        if (root / "fail").exists():
            raise OSError("stream lost")
        raise BlockingIOError()
    os.open = lambda path, flags: access() if path == "/dev/kmsg" else real_open(path, flags)
    os.read = read
channel = socket.socket(fileno=int(sys.argv[2]))
channel.setblocking(False)
collector = module["_Collector"](channel, 0.05, reader=reader, parent_pid=int(sys.argv[4]))
signal.signal(signal.SIGTERM, collector.begin_shutdown)
try:
    collector.run()
finally:
    reader.close()
'''
    original = subprocess.Popen

    def spawn(command, **kwargs):
        return original(
            [
                command[0],
                "-u",
                "-c",
                code,
                *command[2:],
                scenario,
                str(tmp_path),
                os.path.dirname(__file__),
            ],
            **kwargs,
        )

    logs = Mock()
    logs.log_queue_depth.return_value = 0
    with patch(
        "nvidia_resiliency_ext.fault_tolerance.nico_manager.subprocess.Popen", side_effect=spawn
    ) as start:
        collector = NicoManager(str(tmp_path / "nvrx.log"), logs)
        collector._start_receiver()
        collector.logger = Mock()
        wait_for(lambda: collector.process is not None)
    try:
        started = time.monotonic()
        collector.start_cycle(0)
        assert time.monotonic() - started < 0.2
        wait_for(lambda: (tmp_path / "reads").exists() or collector.closed)
        if scenario == "runtime":
            (tmp_path / "fail").touch()
        elif scenario == "transition":
            (tmp_path / "fail").touch()
            started = time.monotonic()
            collector.start_cycle(1)
            assert time.monotonic() - started < 2
        wait_for(lambda: collector.closed and collector.process.returncode is not None)
        assert collector.process.wait(timeout=3) == 0
        collector.reader.join(2)
        assert not collector.reader.is_alive()
        warnings = collector.logger.warning.call_count
        end = next(
            json.loads(call.args[1])
            for call in collector.logger.info.call_args_list
            if call.args[0] == "NICO cycle_stats %s"
        )
        assert end["nico"]["collection_unavailable"] == 1
        reads = (tmp_path / "reads").read_text()
        started = time.monotonic()
        collector.start_cycle(2)
        assert time.monotonic() - started < 0.2
        assert collector.logger.warning.call_count == warnings
        logs.enqueue_log.assert_not_called()
        start.assert_called_once()
        assert (tmp_path / "reads").read_text() == reads
    finally:
        collector.request_shutdown()
        collector.reader.join(4)
        assert not collector.reader.is_alive()


def test_explicit_polling_missing_command_is_terminal():
    reader = PollingReader(snapshot=Mock(side_effect=FileNotFoundError("dmesg missing")))
    with pytest.raises(CollectionUnavailable, match="dmesg missing"):
        reader.open()
    reader.snapshot.assert_called_once()
