# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import errno
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time
from unittest.mock import Mock, patch

import kernel_polling
import pytest
from kernel_polling import (
    KernelSnapshot,
    PollingReader,
    SnapshotCursor,
    elapsed_us,
    read_snapshot,
    snapshot_overlap,
)

from nvidia_resiliency_ext.attribution import nico_format
from nvidia_resiliency_ext.attribution.nico import _Collector
from nvidia_resiliency_ext.fault_tolerance import nico_manager
from nvidia_resiliency_ext.fault_tolerance.nico_manager import NicoManager


def wait_until(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "collector did not reach expected state"
        time.sleep(0.005)


def started_manager(publish=None, poll_interval=2):
    """Start the receiver before sending cycle commands in subprocess fixtures."""
    logs = Mock()
    logs.log_queue_depth.return_value = 0
    if publish is not None:
        logs.enqueue_log = publish
    manager = NicoManager("nvrx.log", logs, poll_interval)
    manager._start_receiver()
    return manager


def close_collector(collector):
    collector.request_shutdown()
    collector.reader.join(9)
    assert not collector.reader.is_alive()


def receive_command_then_expire_shutdown(collector, channel, command):
    def receive(_):
        # Model SIGTERM arriving during command handling; grace timing has its
        # own real-child tests, so expire it immediately in these protocol tests.
        collector.begin_shutdown()
        collector.shutdown_deadline = 0
        return command

    channel.recv.side_effect = receive


@pytest.mark.parametrize(
    "before,after,overlap",
    [
        ([], [], 0),
        (["a"], ["a"], 1),
        (["a"], ["a", "b"], 1),
        (["a", "b", "c"], ["b", "c", "d"], 2),
        (["a", "a"], ["a", "a", "b"], 2),
        (["a"], ["b"], 0),
    ],
)
def test_snapshot_overlap(before, after, overlap):
    assert snapshot_overlap(before, after) == overlap


def test_cursor_skips_history_and_unchanged_snapshots():
    cursor = SnapshotCursor()
    cursor.baseline(["[1.0] old"])
    assert cursor.advance(["[1.0] old"]) == ([], None)
    assert cursor.advance(["[1.0] old", "[2.0] new", "continuation"]) == (
        ["[2.0] new", "continuation"],
        None,
    )


def test_wrap_retains_new_tail_without_gap_when_overlap_survives():
    cursor = SnapshotCursor()
    cursor.baseline(["[1.0] old", "[2.0] retained"])
    assert cursor.advance(["[2.0] retained", "[3.0] new"]) == (["[3.0] new"], None)


def test_lost_overlap_reports_gap_without_replaying_history():
    cursor = SnapshotCursor()
    cursor.baseline(["[2.0] latest"])
    assert cursor.advance(["[1.0] historical", "continuation", "[3.0] new"]) == (
        ["[3.0] new"],
        "snapshot_overlap_lost",
    )


def test_missing_baseline_does_not_replay_ring():
    assert SnapshotCursor().advance(["[1.0] old"]) == ([], "baseline_missing")


def test_empty_ring_then_new_records():
    cursor = SnapshotCursor()
    cursor.baseline([])
    assert cursor.advance(["[1.0] new"]) == (["[1.0] new"], None)


def test_utc_conversion_preserves_microseconds():
    with (
        patch("time.monotonic_ns", side_effect=[1_000_000, 1_002_000]),
        patch("time.time_ns", return_value=1_704_067_200_001_000_000),
    ):
        offset = nico_format.utc_offset_us()
    assert offset == 1_704_067_199_999_999
    formatter = nico_format.CycleFormatter(0)
    formatter.offset_us = offset
    line = "[    0.000002] error"
    assert formatter.encode_line(elapsed_us(line), line) == (
        formatter.prefix + b"[2024-01-01T00:00:00.000001Z] [    0.000002] error\n"
    )


def make_collector(snapshot, interval=0.1):
    channel = Mock()
    collector = _Collector(
        channel, interval, reader=PollingReader(lambda: KernelSnapshot(snapshot()))
    )
    collector.formatter = nico_format.CycleFormatter(0)
    collector.formatter.offset_us = 0
    return collector, channel


def unpack_packet(packet):
    if packet.startswith(b"{"):
        return {"record": dict(event="cycle_stats", **json.loads(packet))}
    prefix = f"[{socket.gethostname()}] "
    header, _, payload = packet.partition(b"\n")
    assert header.startswith(b"cycleid=")
    cycle = int(header.removeprefix(b"cycleid="))
    formatted = payload.decode().splitlines()
    assert all(line.startswith(prefix) for line in formatted)
    lines = [line.removeprefix(prefix) for line in formatted]
    if len(lines) == 1:
        return {"record": dict(event="kernel_message", cycle=cycle, message=lines[0])}
    return {"record": dict(event="kernel_batch", cycle=cycle, lines=lines)}


def records(channel):
    return [unpack_packet(call.args[0])["record"] for call in channel.send.call_args_list]


def test_failure_then_access_resumes_is_explicit():
    collector, channel = make_collector(Mock(side_effect=[OSError("denied"), ["[1.0] old"]]))
    collector.reader.open()
    collector.poll()
    channel.send.assert_not_called()
    assert collector.stats == {
        "snapshot_failed": 1,
        "snapshot_access_resumed": 1,
        "baseline_missing": 1,
    }


def test_repeated_access_failure_is_not_spammed():
    collector, channel = make_collector(Mock(side_effect=OSError("denied")))
    collector.poll()
    collector.poll()
    channel.send.assert_not_called()
    collector.finish_cycle(read_final=False)
    (stats,) = records(channel)
    assert stats["snapshot_failed"] == 2
    assert "diagnostic_samples" not in stats
    assert stats["messages_dropped"] == 0


def test_diagnostic_storm_fits_one_stats_packet():
    collector, channel = make_collector(lambda: [])
    for _ in range(1000):
        for reason in ("kernel_overrun", "kernel_sequence_gap", "stream_interrupted"):
            collector.stats[reason] += 1
    channel.send.assert_not_called()
    collector.finish_cycle(read_final=False)
    channel.send.assert_called_once()
    assert len(channel.send.call_args.args[0]) <= 8192
    (stats,) = records(channel)
    assert "diagnostics" not in stats
    assert stats["kernel_sequence_gap"] == stats["stream_interrupted"] == 1000
    assert stats["kernel_overrun"] == 1000
    assert stats["messages_dropped"] == 0


def test_messages_have_timestamp_and_bounded_raw_text():
    collector, channel = make_collector(lambda: ["[2.0] " + "x" * 10000])
    collector.reader.cursor.baseline([])
    collector.poll()
    record = records(channel)[0]
    assert record["message"].startswith("[1970-01-01T00:00:02.000000Z] ")
    assert record["message"].endswith(" [truncated]")
    assert len(channel.send.call_args.args[0].partition(b"\n")[2]) == 2048


def send_test_lines(collector, lines):
    if collector._pending is not None:
        return False
    collector._pending = collector.formatter.packet((0, line.decode()) for line in lines)
    return collector._flush_pending()


def test_ipc_backpressure_defers_without_counting_message_loss():
    collector, channel = make_collector(lambda: [])
    channel.send.side_effect = BlockingIOError(errno.EAGAIN, "full")
    assert not send_test_lines(collector, [b"deferred"])
    channel.send.side_effect = len
    collector.finish_cycle()
    initial, retry, stats = channel.send.call_args_list
    assert retry == initial
    counts = json.loads(stats.args[0])
    assert counts["messages_sent"] == 1
    assert counts["messages_dropped"] == 0


def test_multibyte_messages_stay_within_record_limits():
    collector, channel = make_collector(lambda: ["[2.0] " + chr(0x1F600) * 2000])
    collector.reader.cursor.baseline([])
    collector.poll()
    packet = channel.send.call_args.args[0]
    assert len(packet) <= 8192
    record = unpack_packet(packet)["record"]
    assert len(packet.partition(b"\n")[2]) <= 2048
    assert record["message"].endswith(" [truncated]")


@patch("nvidia_resiliency_ext.attribution.nico_format.utc_offset_us", side_effect=[0, 60_000_000])
def test_cycle_transition_preserves_destinations_and_between_cycle_history(offset):
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    parent.settimeout(2)
    child.setblocking(False)
    snapshot = Mock(return_value=KernelSnapshot(["[1.0] old"]))
    collector = _Collector(child, 0.01, reader=PollingReader(snapshot))
    thread = threading.Thread(target=collector.run)
    seen = []
    grace = patch("nvidia_resiliency_ext.attribution.nico.COLLECTION_GRACE_SECONDS", 0.05)
    grace.start()
    thread.start()
    try:
        for index in range(4):
            cycle = index // 2
            lines = ["[1.0] old"]
            if cycle == 1:
                lines += ["[2.0] cycle0", "[3.0] between"]
            if index % 2:
                lines += [f"[{2 + cycle * 2}.0] cycle{cycle}"]
            snapshot.return_value = KernelSnapshot(lines)
            if index % 2:
                seen.append(unpack_packet(parent.recv(8192))["record"])
                assert seen[-1]["event"] == "kernel_message"
                if cycle == 0:
                    collector.stats["kernel_overrun"] += 1
                continue
            parent.send(json.dumps(dict(operation="start", cycle=cycle)).encode())
            if cycle == 0:
                wait_until(lambda: collector.reader.cursor.previous is not None)
                continue
            while True:
                record = unpack_packet(parent.recv(8192))["record"]
                seen.append(record)
                if record["event"] == "cycle_stats":
                    break
        collector.begin_shutdown()
        seen.append(unpack_packet(parent.recv(8192))["record"])
        assert [r["event"] for r in seen] == [
            "kernel_message",
            "kernel_message",
            "cycle_stats",
            "kernel_message",
            "cycle_stats",
        ]
        assert [r["message"] for r in seen if r["event"] == "kernel_message"] == [
            "[1970-01-01T00:00:02.000000Z] [2.0] cycle0",
            "[1970-01-01T00:00:03.000000Z] [3.0] between",
            "[1970-01-01T00:01:04.000000Z] [4.0] cycle1",
        ]
        assert seen[2]["cycle"] == 0
        assert seen[2]["messages_sent"] == 2
        assert seen[2]["kernel_overrun"] == 1
        assert "kernel_overrun" not in seen[-1]
        assert seen[-1]["messages_sent"] == 1
        assert seen[-1]["cycle"] == 1
    finally:
        collector.begin_shutdown()
        collector.shutdown_deadline = 0
        thread.join(timeout=2)
        parent.close()
        child.close()
        grace.stop()
    assert not thread.is_alive()


@pytest.fixture
def readable_dmesg(tmp_path, monkeypatch):
    monkeypatch.setattr(nico_manager, "COLLECTOR_SCRIPT", kernel_polling.__file__)
    binary = tmp_path / "bin" / "dmesg"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\ntouch \"$NICO_READY\"\nprintf '[1.0] baseline\\n'\n")
    monkeypatch.setenv("NICO_READY", str(tmp_path / "ready"))
    binary.chmod(0o700)
    monkeypatch.setenv("PATH", str(binary.parent) + os.pathsep + os.environ["PATH"])


def capture_stats(collector):
    summaries = []
    collector.logger = Mock()

    def capture(fmt, *args):
        if fmt == "NICO cycle_stats %s":
            summaries.append(json.loads(args[0]))

    collector.logger.debug.side_effect = collector.logger.info.side_effect = capture
    return summaries


def test_real_child_boundary_protocol_and_shutdown(tmp_path, readable_dmesg):
    collector = started_manager(poll_interval=0.1)
    seen = capture_stats(collector)
    try:
        collector.start_cycle(0)
        assert not collector.closed
        wait_until(lambda: (tmp_path / "ready").exists())
        collector.start_cycle(1)
        wait_until(lambda: seen)
        assert seen[0]["cycle"] == 0
        assert seen[0]["uds"] == {"messages_received": 0}
        collector.logs.enqueue_log.assert_not_called()
    finally:
        close_collector(collector)
    assert collector.process.poll() is not None
    assert not collector.reader.is_alive()


def test_dead_collector_is_bounded_and_does_not_raise(tmp_path):
    collector = started_manager()
    wait_until(lambda: collector.process is not None)
    collector.process.kill()
    collector.process.wait(timeout=2)
    try:
        collector.start_cycle(0)
        collector.reader.join(2)
        assert collector.closed and not collector.reader.is_alive()
        collector.logs.enqueue_log.assert_not_called()
    finally:
        close_collector(collector)


def test_notifications_warn_once_per_cycle_and_recover():
    collector = NicoManager("nvrx.log", Mock())
    collector.reader = Mock()
    collector.logger = Mock()
    collector.channel = Mock()
    collector.channel.send.side_effect = [BlockingIOError(), BlockingIOError(), None]
    for cycle in range(3):
        collector.start_cycle(cycle)
        assert collector.logger.warning.call_count == min(cycle + 1, 2)
    packets = [json.loads(call.args[0]) for call in collector.channel.send.call_args_list]
    assert [p["operation"] for p in packets] == ["start"] * 3
    assert [p["cycle"] for p in packets] == [0, 1, 2]
    assert collector.logger.warning.call_count == 2
    assert [call.args[1] for call in collector.logger.warning.call_args_list] == [0, 1]
    assert collector.current_cycle == 2


def test_snapshot_uses_bounded_non_destructive_syslog_read():
    with patch("kernel_polling.subprocess.run") as run:

        def complete(args, **kwargs):
            kwargs["stdout"].write(b"[1.0] sample\n")
            assert "--syslog" in args
            assert "--clear" not in args
            assert kwargs["timeout"] == 1.0
            return subprocess.CompletedProcess(args, 0, stderr=b"")

        run.side_effect = complete
        assert read_snapshot() == KernelSnapshot(["[1.0] sample"])


def test_large_formatted_snapshot_keeps_newest_complete_lines():
    with (
        patch("kernel_polling.SNAPSHOT_BYTES", 40),
        patch("kernel_polling.subprocess.run") as run,
    ):

        def complete(args, **kwargs):
            kwargs["stdout"].write(b"[1.0] " + b"x" * 80 + b"\n[2.0] fresh\n")
            return subprocess.CompletedProcess(args, 0, stderr=b"")

        run.side_effect = complete
        assert read_snapshot() == KernelSnapshot(["[2.0] fresh"], output_limited=True)


def test_output_limit_reports_notice_once_without_claiming_loss():
    channel = Mock()
    snapshot = Mock(
        side_effect=[
            KernelSnapshot(["[1.0] old"], True),
            KernelSnapshot(["[1.0] old", "[2.0] new"], True),
        ]
    )
    collector = _Collector(channel, 1, reader=PollingReader(snapshot))
    collector.start_cycle(0)
    collector.poll()
    observed = records(channel)
    assert [r["event"] for r in observed] == ["kernel_message"]
    assert collector.stats == {"snapshot_output_limited": 1, "messages_sent": 1}
    assert observed[-1]["message"].endswith("Z] [2.0] new")


def test_output_limit_notice_does_not_hide_lost_overlap():
    channel = Mock()
    snapshot = Mock(
        side_effect=[
            KernelSnapshot(["[1.0] old"]),
            KernelSnapshot(["[3.0] new"], output_limited=True),
        ]
    )
    collector = _Collector(channel, 1, reader=PollingReader(snapshot))
    collector.start_cycle(0)
    collector.poll()
    observed = records(channel)
    assert [r["event"] for r in observed] == ["kernel_message"]
    assert collector.stats == {
        "snapshot_output_limited": 1,
        "snapshot_overlap_lost": 1,
        "messages_sent": 1,
    }


def test_marker_does_not_wait_on_full_socket():
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with parent, child:
        child.setblocking(False)
        collector = _Collector(child, 60)
        collector.formatter = nico_format.CycleFormatter(0)
        fill_socket(child)
        with patch("nvidia_resiliency_ext.attribution.nico.select.select") as wait:
            assert not collector._emit_stats()
        wait.assert_not_called()
        assert collector.stats["messages_dropped"] == 0
        parent.send(b'{"operation":"start","cycle":1}')
        assert json.loads(child.recv(8192))["cycle"] == 1


def test_stats_retry_precedes_next_scheduled_data_poll():
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with parent, child:
        parent.settimeout(2)
        child.setblocking(False)
        collector = _Collector(
            child, 0.1, reader=PollingReader(lambda: KernelSnapshot(["[1.0] line"]))
        )
        collector.formatter = nico_format.CycleFormatter(1)
        collector.reader.cursor.baseline([])
        fill_socket(child)
        assert not collector._emit_stats()
        assert not send_test_lines(collector, [b"line"])
        assert collector.stats["messages_dropped"] == 0
        thread = threading.Thread(target=collector.run)
        thread.start()
        try:
            packet = parent.recv(8192)
            while packet == b"fill":
                packet = parent.recv(8192)
            assert json.loads(packet) == {"cycle": 1, "messages_sent": 0, "messages_dropped": 0}
            assert unpack_packet(parent.recv(8192))["record"]["message"].endswith("[1.0] line")
            assert collector.stats["messages_dropped"] == 0
        finally:
            collector.shutdown_deadline = 0
            parent.send(b'{"operation":"end","cycle":1}')
            thread.join(2)
            assert not thread.is_alive()


def test_new_start_replaces_blocked_stats_without_counting_kernel_loss():
    collector, channel = make_collector(lambda: [])
    collector.formatter = nico_format.CycleFormatter(1)
    collector.reader.cursor.baseline([])
    channel.send.side_effect = BlockingIOError(errno.EAGAIN, "full")
    assert not collector._emit_stats()
    receive_command_then_expire_shutdown(collector, channel, b'{"operation":"start","cycle":2}')
    with patch("select.select", return_value=([channel], [], [])):
        collector.run()
    stats = [row for row in records(channel) if row["cycle"] == 1]
    assert stats[-1]["event"] == "cycle_stats"
    assert stats[-1]["messages_dropped"] == 0


def test_shutdown_sends_stats_once_without_retry():
    collector, channel = make_collector(lambda: [])
    collector.reader.cursor.baseline([])
    collector.shutdown_deadline = 10
    channel.send.side_effect = BlockingIOError(errno.EAGAIN, "full")
    with patch("time.monotonic", return_value=10), patch("time.sleep") as sleep:
        collector.run()
    sleep.assert_not_called()
    channel.send.assert_called_once()
    assert records(channel)[0]["event"] == "cycle_stats"


def fill_socket(channel):
    while True:
        try:
            channel.send(b"fill")
        except OSError as exc:
            assert exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.ENOBUFS)
            return


def test_real_child_burst_does_not_disable_next_cycle(tmp_path):
    # A test-only child fixture exercises production IPC/control code with a
    # constrained real socket, without writing messages to the host kernel.
    code = '''
import itertools, runpy, signal, socket, sys
import os.path
sys.path.insert(0, os.path.dirname(sys.argv[1]))
module = runpy.run_path(sys.argv[1])
sys.path.insert(0, sys.argv[-1])
import kernel_polling
module["_Collector"].__init__.__globals__["COLLECTION_GRACE_SECONDS"] = 0.05
channel = socket.socket(fileno=int(sys.argv[2]))
# Darwin also uses SO_SNDBUF as the maximum datagram size.
channel.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, module["PACKET_BYTES"])
channel.setblocking(False)
burst = [f"[{i + 1}.000000] " + "burst " * 16 for i in range(5000)]
samples = itertools.chain([[]], itertools.repeat(burst))
snapshot = lambda: kernel_polling.KernelSnapshot(next(samples))
collector = module["_Collector"](channel, 0.01, reader=kernel_polling.PollingReader(snapshot), parent_pid=int(sys.argv[4]))
signal.signal(signal.SIGTERM, collector.begin_shutdown)
collector.run()
'''
    paused = False
    resumed = threading.Event()
    boundary_seconds = []

    def publish(path, data, **kwargs):
        nonlocal paused
        if data.startswith("["):
            assert path.endswith("cycle0.log")
            if not paused:
                paused = True
                time.sleep(0.1)
                resumed.set()
        else:
            pytest.fail("non-kernel record reached writer")
        return True

    original = subprocess.Popen

    def spawn(args, **kwargs):
        return original(
            [args[0], "-u", "-c", code, *args[2:], str(pathlib.Path(__file__).parent)], **kwargs
        )

    with patch(
        "nvidia_resiliency_ext.fault_tolerance.nico_manager.subprocess.Popen", side_effect=spawn
    ):
        collector = started_manager(publish, poll_interval=60)
        collector.channel.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, nico_format.PACKET_BYTES)
        observed = capture_stats(collector)
        wait_until(lambda: collector.process is not None)
    try:
        collector.start_cycle(0)
        wait_until(lambda: paused)
        started = time.monotonic()
        collector.start_cycle(1)
        boundary_seconds.append(time.monotonic() - started)
        assert boundary_seconds[-1] < 0.2
        # Markers during saturation are best effort. After the socket drains,
        # the child must still be able to close the new cycle.
        assert resumed.wait(2)
        collector.request_shutdown()
        wait_until(lambda: len(observed) == 2)
        previous = observed[0]
        assert [row["cycle"] for row in observed] == [0, 1]
        assert previous["nico"]["messages_dropped"] > 0
        assert previous["nico"]["messages_sent"] + previous["nico"]["messages_dropped"] == 5000
        assert not any(r.get("reason") == "collector_unavailable" for r in observed)
        print(
            "NICO_BURST_RESULT "
            + json.dumps(
                dict(
                    cycles=2,
                    burst_records=5000,
                    previous_stats=previous,
                    boundary_seconds=boundary_seconds,
                    collector_disabled=collector.closed,
                )
            )
        )
    finally:
        close_collector(collector)
    assert collector.process.returncode == 0


def test_unchanged_snapshot_skips_overlap_and_timestamp_parsing():
    cursor = SnapshotCursor()
    cursor.baseline(["[1.0] unchanged"])
    with patch("kernel_polling.snapshot_overlap") as overlap:
        with patch.object(cursor, "baseline") as baseline:
            assert cursor.advance(["[1.0] unchanged"]) == ([], None)
        baseline.assert_not_called()
    overlap.assert_not_called()


def test_batches_are_bounded_and_independently_attributable():
    collector, channel = make_collector(lambda: [f"[{i}.0] message" for i in range(50)])
    collector.reader.cursor.baseline([])
    collector.poll()
    observed = records(channel)
    batches = [r for r in observed if r["event"] == "kernel_batch"]
    assert batches
    messages = [m for r in observed for m in r.get("lines", [r.get("message")])]
    assert messages == [f"[1970-01-01T00:00:{i:02d}.000000Z] [{i}.0] message" for i in range(50)]
    assert len(observed) < 10
    assert all(r["cycle"] == 0 for r in observed)
    assert all(len(call.args[0]) <= 8192 for call in channel.send.call_args_list)


@pytest.mark.parametrize("interval", [0.1, 2, 10])
def test_one_packet_per_poll_resumes_unchanged_ring_without_duplicates(interval):
    lines = [f"[{i}.0] " + "x" * 100 for i in range(100)]
    collector, channel = make_collector(lambda: lines, interval=interval)
    collector.reader.cursor.baseline([])
    for _ in range(4):
        before = len(channel.send.call_args_list)
        collector.poll()
        sent = channel.send.call_args_list[before:]
        assert len(sent) <= 1
        if sent:
            assert len(sent[0].args[0]) <= 8192
    assert collector.reader.cursor.position == len(lines)
    observed = records(channel)
    messages = [m for r in observed for m in r.get("lines", [r.get("message")])]
    assert messages == [
        f"[1970-01-01T00:{i // 60:02d}:{i % 60:02d}.000000Z] [{i}.0] " + "x" * 100
        for i in range(100)
    ]
    assert not any(r["event"] == "coverage_gap" for r in observed)


def test_deferred_cursor_detects_unread_overwrite_even_with_surviving_overlap():
    cursor = SnapshotCursor()
    cursor.baseline([])
    assert cursor.advance([f"[{i}.0] line" for i in range(1, 6)], commit=False)[1] is None
    cursor.commit(2)
    fresh, gap = cursor.advance(["[4.0] line", "[5.0] line", "[6.0] line"], commit=False)
    assert gap == "snapshot_overlap_lost"
    assert fresh == ["[4.0] line", "[5.0] line", "[6.0] line"]


def test_deferred_cursor_survives_wrap_without_unread_loss():
    cursor = SnapshotCursor()
    cursor.baseline([])
    cursor.advance(["[1.0] a", "[2.0] b", "[3.0] c"], commit=False)
    cursor.commit(2)
    assert cursor.advance(["[2.0] b", "[3.0] c", "[4.0] d"], commit=False) == (
        ["[3.0] c", "[4.0] d"],
        None,
    )


def test_ipc_deferral_retries_the_same_batch():
    collector, channel = make_collector(lambda: ["[1.0] retained"])
    collector.reader.cursor.baseline([])
    channel.send.side_effect = [BlockingIOError(errno.EAGAIN, "full"), 1]
    collector.poll()
    assert collector._pending.lines == 1
    payload = collector._pending.payload
    collector.poll()  # Retrying uses this poll without reading the ring.
    assert channel.send.call_args.args[0] is payload
    assert channel.send.call_args_list[0] == channel.send.call_args_list[1]
    assert collector._pending is None
    assert collector.stats["messages_dropped"] == 0


def test_blocked_data_and_stats_reuse_one_slot_without_mixing_datagrams():
    collector, channel = make_collector(lambda: [])
    collector.reader.cursor.baseline([])
    channel.send.side_effect = BlockingIOError(errno.EAGAIN, "full")
    assert not send_test_lines(collector, [b"first", b"second"])
    data = collector._pending
    assert data.lines == 2 and data.payload.startswith(b"cycleid=0\n[")
    collector.start_cycle(1)
    stats = collector._pending
    assert stats.lines == 0
    assert json.loads(stats.payload) == {
        "cycle": 0,
        "messages_sent": 0,
        "messages_dropped": 2,
    }
    assert channel.send.call_args_list[1].args[0] is data.payload
    assert channel.send.call_args_list[2].args[0] is stats.payload
    channel.send.side_effect = None
    collector.poll()
    assert channel.send.call_args.args[0] is stats.payload
    assert collector._pending is None
    assert collector.stats["messages_dropped"] == 0


def test_shutdown_reports_pending():
    collector, channel = make_collector(lambda: ["[1.0] retained"])
    collector.reader.cursor.baseline([])
    channel.send.side_effect = [BlockingIOError(errno.EAGAIN, "full")] * 2 + [1]
    collector.poll()
    collector.shutdown_deadline = 0
    with (
        patch("nvidia_resiliency_ext.attribution.nico.time.monotonic", return_value=100),
        patch(
            "nvidia_resiliency_ext.attribution.nico.select.select",
            return_value=([channel], [], []),
        ),
    ):
        collector.run()
    first, retry, final = channel.send.call_args_list
    assert first == retry
    stats = unpack_packet(final.args[0])["record"]
    assert stats["messages_dropped"] == 1
    assert stats["event"] == "cycle_stats"


@pytest.mark.parametrize("forwarded", [False, True])
def test_sigterm_child_uses_three_second_background_grace(tmp_path, readable_dmesg, forwarded):
    collector = started_manager(poll_interval=60)
    seen = capture_stats(collector)
    try:
        collector.start_cycle(0)
        wait_until(lambda: (tmp_path / "ready").exists())
        started = time.monotonic()
        if forwarded:
            collector.request_shutdown()
        else:
            collector.process.send_signal(signal.SIGTERM)
        collector.reader.join(7)
        assert not collector.reader.is_alive()
        assert 2.5 <= time.monotonic() - started < 5
        assert seen[-1]["cycle"] == 0 and seen[-1]["nico"] is not None
    finally:
        close_collector(collector)
    assert collector.process.poll() is not None


def test_shutdown_request_is_nonblocking_and_idempotent():
    collector, _ = make_collector(lambda: [])
    with patch("nvidia_resiliency_ext.attribution.nico.time.monotonic", return_value=100):
        collector.begin_shutdown()
    with patch("nvidia_resiliency_ext.attribution.nico.time.monotonic", return_value=101):
        collector.begin_shutdown()
    assert collector.shutdown_deadline == 103


def test_launcher_signals_collector_pid_once_without_ipc_or_wait():
    collector = NicoManager("nvrx.log", Mock())
    collector.reader = Mock()
    collector.channel = Mock()
    collector.process = Mock()
    collector.request_shutdown()
    collector.process.send_signal.assert_called_once_with(signal.SIGTERM)
    collector.request_shutdown()
    collector._signal_collector()  # Concurrent startup notices the same shutdown.
    assert not collector._shutdown_expired()
    collector.process.send_signal.assert_called_once_with(signal.SIGTERM)
    collector.process.wait.assert_not_called()
    collector.channel.send.assert_not_called()


def test_shutdown_during_spawn_is_forwarded_when_pid_is_available():
    entered, release = threading.Event(), threading.Event()
    process = Mock()
    process.poll.return_value = 0

    def spawn(*args):
        entered.set()
        assert release.wait(3)
        return process

    with (
        patch.object(NicoManager, "_spawn", side_effect=spawn),
        patch.object(NicoManager, "_terminate"),
    ):
        collector = started_manager()
        try:
            assert entered.wait(2)
            collector.request_shutdown()
            process.send_signal.assert_not_called()
        finally:
            release.set()
            close_collector(collector)
    process.send_signal.assert_called_once_with(signal.SIGTERM)


def test_shutdown_does_not_signal_a_closed_collector():
    collector = NicoManager("nvrx.log", Mock())
    collector.closed = True
    collector._shutdown_deadline = None
    collector.request_shutdown()
    assert collector._shutdown_deadline is None


def test_normal_close_uses_sigterm_and_allows_child_grace(tmp_path, readable_dmesg):
    collector = started_manager(poll_interval=60)
    seen = capture_stats(collector)
    try:
        collector.start_cycle(0)
        wait_until(lambda: (tmp_path / "ready").exists())
        started = time.monotonic()
        collector.request_shutdown()
        assert time.monotonic() - started < 0.2
        collector.reader.join(8)
        assert 2.5 <= time.monotonic() - started < 5
        assert collector.process.returncode == 0
        assert seen[-1]["cycle"] == 0 and seen[-1]["nico"] is not None
    finally:
        close_collector(collector)


def test_close_reuses_original_sigterm_deadline_without_ipc():
    collector = NicoManager("nvrx.log", Mock())
    collector.reader = Mock()
    collector.process = Mock()
    collector.channel = Mock()
    with patch("nvidia_resiliency_ext.attribution.nico.time.monotonic", return_value=100):
        collector.request_shutdown()
        assert not collector._shutdown_expired()
    with patch("nvidia_resiliency_ext.attribution.nico.time.monotonic", return_value=103):
        collector.request_shutdown()
        assert not collector._shutdown_expired()
    with patch("nvidia_resiliency_ext.attribution.nico.time.monotonic", return_value=106):
        assert collector._shutdown_expired()
    collector.process.send_signal.assert_called_once_with(signal.SIGTERM)
    collector.channel.send.assert_not_called()


def test_collection_continues_through_teardown_until_next_start():
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    parent.settimeout(2)
    child.setblocking(False)
    snapshot = Mock(return_value=KernelSnapshot([]))
    collector = _Collector(child, 0.01, reader=PollingReader(snapshot))
    thread = threading.Thread(target=collector.run)
    thread.start()
    seen = []

    def command(operation, **fields):
        parent.send(json.dumps(dict(operation=operation, **fields)).encode())
        if fields["cycle"] == 0:
            wait_until(lambda: collector.reader.cursor.previous is not None)
        else:
            seen.append(unpack_packet(parent.recv(8192))["record"])
            assert seen[-1]["event"] == "cycle_stats"

    try:
        command("start", cycle=0)
        snapshot.return_value = KernelSnapshot(["[1.0] teardown"])
        late = unpack_packet(parent.recv(8192))["record"]
        assert late["event"] == "kernel_message" and late["cycle"] == 0
        seen.append(late)
        started = time.monotonic()
        command("start", cycle=1)
        assert time.monotonic() - started < 0.5
        end = seen[-1]
        assert end["cycle"] == 0
        assert end["messages_dropped"] == 0
        snapshot.return_value = KernelSnapshot(["[1.0] teardown", "[2.0] next"])
        new = unpack_packet(parent.recv(8192))["record"]
        assert new["cycle"] == 1 and new["message"].endswith("Z] [2.0] next")
    finally:
        collector.begin_shutdown()
        collector.shutdown_deadline = 0
        thread.join(timeout=2)
        parent.close()
        child.close()
    assert not thread.is_alive()


def test_parent_death_stops_child_loop():
    collector, _ = make_collector(lambda: [])
    collector.parent_pid = -1
    collector.run()


def test_start_failure_closes_sockets():
    with patch(
        "nvidia_resiliency_ext.fault_tolerance.nico_manager.subprocess.Popen",
        side_effect=OSError("no"),
    ):
        collector = started_manager()
        try:
            wait_until(lambda: collector.closed)
        finally:
            close_collector(collector)
    assert collector.channel.fileno() == -1


def test_text_packets_do_not_expand_json_escapes():
    collector, channel = make_collector(lambda: ['[1.0] ' + '"' * 2048, "[2.0] next"])
    collector.reader.cursor.baseline([])
    collector.poll()
    assert collector.reader.cursor.position == 2
    assert collector.stats["messages_dropped"] == 0
    assert records(channel)[0]["lines"][-1] == "[1970-01-01T00:00:02.000000Z] [2.0] next"


def test_collector_reports_cycle_drops_on_final_marker():
    collector, channel = make_collector(lambda: [])
    collector.reader.cursor.baseline([])
    collector.stats["messages_dropped"] = 2
    collector.finish_cycle()
    channel.send.assert_called_once()
    end = json.loads(channel.send.call_args.args[0])
    assert end["messages_dropped"] == 2


def summary_receiver():
    client = NicoManager("nvrx.log", Mock())
    client._shutdown_deadline = time.monotonic() + 5  # Expected exit after SIGTERM.
    client.process = Mock()
    client.process.poll.return_value = 0
    client._summary = None
    client._node = "host"
    client.packet_drops = 0
    client._warned_drop_cycle = -1
    client.current_cycle = 3
    client.logger = Mock()
    client.channel = Mock()
    client.logs.log_queue_depth.return_value = 0
    client.logs.enqueue_log.return_value = True
    return client


@pytest.mark.parametrize("status", [0, 1])
def test_unexpected_exit_without_stats_warns_once(status):
    client = summary_receiver()
    client._shutdown_deadline = None
    client.process.poll.return_value = status
    client.channel.recv.side_effect = BlockingIOError()
    client._receive()
    client.logger.warning.assert_called_once()
    assert f"unexpectedly with status {status}" in str(client.logger.warning.call_args.args[1])


def test_stale_stats_do_not_close_active_summary():
    client = summary_receiver()
    client.channel.recv.side_effect = [
        b"cycleid=3\n[host] data\n",
        b'{"cycle":1,"messages_sent":0,"messages_dropped":0}',
        b'{"cycle":3,"messages_sent":1,"messages_dropped":0}',
        BlockingIOError(),
        BlockingIOError(),
    ]
    client._receive()
    summaries = [
        json.loads(call.args[1])
        for call in client.logger.info.call_args_list
        if call.args[0] == "NICO cycle_stats %s"
    ]
    assert len(summaries) == 1
    assert summaries[0]["cycle"] == 3
    assert summaries[0]["uds"] == {"messages_received": 1, "invalid_packets": 1}
    client.logger.debug.assert_not_called()


def test_rollover_stats_are_charged_to_previous_cycle_only():
    client = summary_receiver()
    client.channel.recv.side_effect = [
        b'{"cycle":2,"messages_sent":0,"messages_dropped":11,"kernel_overrun":3}',
        b'{"cycle":3,"messages_sent":0,"messages_dropped":0}',
        BlockingIOError(),
        BlockingIOError(),
    ]
    client._receive()
    client.logger.debug.assert_called_once()
    client.logger.info.assert_called_once()
    client.logs.enqueue_log.assert_not_called()
    previous = json.loads(client.logger.info.call_args.args[1])
    assert previous["cycle"] == 2 and previous["nico"]["messages_dropped"] == 11
    assert set(previous) == {"node", "cycle", "collected_at", "nico", "uds", "writer_queue"}
    assert previous["nico"]["kernel_overrun"] == 3
    assert previous["uds"] == {"messages_received": 0}
    assert previous["writer_queue"] == {"messages_enqueued": 0, "bytes_enqueued": 0}
    assert json.loads(client.logger.debug.call_args.args[1])["cycle"] == 3


def test_cycle_summary_resets_and_reports_missing_stats_on_rotation():
    client = summary_receiver()
    client.channel.recv.side_effect = [
        b"cycleid=2\n[host] good\n",
        b'{"cycle":3,"messages_sent":0,"messages_dropped":0}',
        BlockingIOError(),
        BlockingIOError(),
    ]
    client._receive()
    client.logger.debug.assert_called_once()
    client.logger.info.assert_called_once()
    previous = json.loads(client.logger.info.call_args.args[1])
    assert previous["cycle"] == 2 and previous["nico"] is None
    assert previous["uds"] == {"messages_received": 1, "stats_missing": True}
    assert previous["writer_queue"] == {"messages_enqueued": 1, "bytes_enqueued": 12}
    current = json.loads(client.logger.debug.call_args.args[1])
    assert current["cycle"] == 3 and current["uds"] == {"messages_received": 0}


def test_exit_after_empty_socket_still_drains_final_marker():
    client = summary_receiver()
    client.process.poll.side_effect = [None, 0]
    client.channel.recv.side_effect = [
        BlockingIOError(),
        b'{"cycle":3,"messages_sent":0,"messages_dropped":0}',
        BlockingIOError(),
    ]
    with patch("nvidia_resiliency_ext.fault_tolerance.nico_manager.select.select"):
        client._receive()
    assert client.process.poll.call_count == 2
    client.logger.warning.assert_not_called()
    client.logger.info.assert_not_called()
    client.logger.debug.assert_called_once()
    client.logs.enqueue_log.assert_not_called()


def test_summary_reports_writer_and_collector_drops_separately():
    client = summary_receiver()
    client.logs.enqueue_log.return_value = False
    client.channel.recv.side_effect = [
        b"cycleid=3\n[host] dropped\n[host] also dropped\n",
        b'{"cycle":3,"messages_sent":0,"messages_dropped":2}',
        BlockingIOError(),
        BlockingIOError(),
    ]
    client._receive()
    client.logger.warning.assert_not_called()
    client.logger.info.assert_called_once()
    final = json.loads(client.logger.info.call_args.args[1])
    assert final["nico"]["messages_dropped"] == 2
    assert final["uds"] == {"messages_received": 2}
    assert final["writer_queue"] == {
        "messages_enqueued": 0,
        "bytes_enqueued": 0,
        "messages_dropped": 2,
    }


def test_summary_counts_lines_and_encoded_bytes_not_datagrams():
    client = summary_receiver()
    data = "[host] one\n[host] \u00e9\n".encode()
    client.channel.recv.side_effect = [
        b"cycleid=3\n" + data,
        b'{"cycle":3,"messages_sent":2,"messages_dropped":0}',
        BlockingIOError(),
        BlockingIOError(),
    ]
    client._receive()
    client.logger.warning.assert_not_called()
    client.logger.info.assert_not_called()
    final = json.loads(client.logger.debug.call_args.args[1])
    assert final["nico"] == {"messages_sent": 2, "messages_dropped": 0}
    assert "messages_sent" not in final
    assert final["uds"] == {"messages_received": 2}
    assert final["writer_queue"] == {"messages_enqueued": 2, "bytes_enqueued": len(data)}


def test_invalid_datagrams_do_not_interrupt_next_batch():
    client = summary_receiver()
    invalid = [
        b"",
        b"no hostname\n",
        b"cycleid=3\n",
        b"cycleid=03\n[host] noncanonical\n",
        b"cycleid=-1\n[host] negative\n",
        b"cycleid=4\n[host] future\n",
        b"cycleid=3\nno hostname\n",
        b"cycleid=3\n[host] unterminated",
        b"cycleid=3\n[host] \xff\n",
        b"{invalid",
        b'{"cycle":3,"messages_sent":0}',
        b'{"cycle":3,"messages_sent":false,"messages_dropped":0}',
        b'{"cycle":3,"messages_sent":1,"messages_dropped":-1}',
        b'{"cycle":3,"messages_sent":1,"messages_dropped":0,"extra":{}}',
    ]
    client.channel.recv.side_effect = [
        *invalid,
        b"cycleid=3\n[node] good\n",
        b'{"cycle":3,"messages_sent":0,"messages_dropped":0}',
        BlockingIOError(),
        BlockingIOError(),
    ]
    client._receive()
    client.logger.info.assert_called_once()
    final = json.loads(client.logger.info.call_args.args[1])
    assert final["uds"] == {"messages_received": 1, "invalid_packets": len(invalid)}
    client.logger.warning.assert_called_once()
    assert "dropping packet" in client.logger.warning.call_args.args[0]
    client.logs.enqueue_log.assert_called_once()
    assert client.logs.enqueue_log.call_args.args == ("nvrx_collector_cycle3.log", "[node] good\n")
    client.process.poll.assert_called_once()


def test_summary_reports_missing_boundaries_on_shutdown():
    client = summary_receiver()
    client.channel.recv.side_effect = [
        b"cycleid=3\n[host] tail\n",
        BlockingIOError(),
        BlockingIOError(),
    ]
    client._receive()
    client.logger.warning.assert_not_called()
    client.logger.info.assert_called_once()
    final = json.loads(client.logger.info.call_args.args[1])
    assert final["uds"] == {"messages_received": 1, "stats_missing": True}


def test_start_during_slow_poll_does_not_wait_for_baseline(tmp_path):
    ready = tmp_path / "poll_started"
    code = '''
import pathlib, runpy, socket, sys, time
import os.path
sys.path.insert(0, os.path.dirname(sys.argv[1]))
module = runpy.run_path(sys.argv[1])
sys.path.insert(0, sys.argv[-1])
import kernel_polling
channel = socket.socket(fileno=int(sys.argv[2]))
channel.setblocking(False)
calls = 0
def snapshot():
    global calls
    calls += 1
    if calls == 2:
        pathlib.Path(sys.argv[5]).touch()
    if calls in (2, 3):
        time.sleep(0.3)
    return kernel_polling.KernelSnapshot([])
module["_Collector"](channel, 0.05, reader=kernel_polling.PollingReader(snapshot), parent_pid=int(sys.argv[4])).run()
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
                str(ready),
                str(pathlib.Path(__file__).parent),
            ],
            **kwargs,
        )

    seen = []
    with patch(
        "nvidia_resiliency_ext.fault_tolerance.nico_manager.subprocess.Popen", side_effect=spawn
    ):
        collector = started_manager()
        seen = capture_stats(collector)
        wait_until(lambda: collector.process is not None)
    try:
        collector.start_cycle(0)
        wait_until(ready.exists)
        started = time.monotonic()
        collector.start_cycle(1)
        assert time.monotonic() - started < 0.2
        wait_until(lambda: seen and seen[0]["cycle"] == 0)
        assert not collector.closed
    finally:
        close_collector(collector)


def test_final_snapshot_captures_tail_on_sigterm():
    collector, channel = make_collector(lambda: ["[1.0] old", "[2.0] final error"])
    collector.reader.cursor.baseline(["[1.0] old"])
    collector.shutdown_deadline = 0
    with patch(
        "nvidia_resiliency_ext.attribution.nico.select.select", return_value=([channel], [], [])
    ):
        collector.run()
    packets = [unpack_packet(call.args[0]) for call in channel.send.call_args_list]
    observed = [packet["record"] for packet in packets if "record" in packet]
    assert [row["event"] for row in observed] == ["kernel_message", "cycle_stats"]
    assert observed[0]["message"] == "[1970-01-01T00:00:02.000000Z] [2.0] final error"
    assert observed[-1]["messages_dropped"] == 0
    assert "snapshot_failed" not in observed[-1]


@patch("nvidia_resiliency_ext.attribution.nico_format.utc_offset_us", lambda: 0)
def test_polling_reader_keeps_position_across_cycles():
    samples = Mock(
        side_effect=[
            ["[1.0] old", "[2.0] old tail"],
            ["[1.0] old", "[2.0] old tail", "[3.0] new tail"],
        ]
    )
    collector, channel = make_collector(samples)
    collector.reader.cursor.baseline(["[1.0] old"])
    receive_command_then_expire_shutdown(
        collector,
        channel,
        b'{"operation":"start","cycle":1}',
    )
    with patch(
        "nvidia_resiliency_ext.attribution.nico.select.select", return_value=([channel], [], [])
    ):
        collector.run()
    packets = [unpack_packet(call.args[0]) for call in channel.send.call_args_list]
    messages = [
        packet["record"]
        for packet in packets
        if packet.get("record", {}).get("event") == "kernel_message"
    ]
    assert [row["cycle"] for row in messages] == [0, 1]
    assert [row["message"] for row in messages] == [
        "[1970-01-01T00:00:02.000000Z] [2.0] old tail",
        "[1970-01-01T00:00:03.000000Z] [3.0] new tail",
    ]
    assert samples.call_count == 2


def test_failed_final_read_does_not_claim_zero_pending_means_complete():
    collector, channel = make_collector(Mock(side_effect=OSError("denied")))
    collector.reader.cursor.baseline([])
    assert collector.finish_cycle() is None
    observed = records(channel)
    assert observed[0]["snapshot_failed"] == 1
    assert observed[-1]["messages_dropped"] == 0


def test_attribution_collector_import_needs_no_torch_or_service_extras():
    repo = pathlib.Path(__file__).resolve().parents[3]
    code = "import sys; import nvidia_resiliency_ext.attribution.nico; assert 'torch' not in sys.modules; assert 'fastapi' not in sys.modules"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, PYTHONPATH=str(repo / "src")),
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr


def test_snapshot_permission_diagnostic_uses_child_locale(tmp_path, monkeypatch):
    helper = tmp_path / "dmesg"
    helper.write_text(
        '#!/bin/sh\n[ "$LC_ALL" = C ] && echo "Operation not permitted" >&2\nexit 1\n'
    )
    helper.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("LC_ALL", "fr_FR.UTF-8")
    with pytest.raises(PermissionError, match="Operation not permitted"):
        read_snapshot()
    assert os.environ["LC_ALL"] == "fr_FR.UTF-8"


def test_interrupted_snapshot_has_nonempty_exit_status_detail():
    result = subprocess.CompletedProcess(["dmesg"], -signal.SIGTERM, stderr=b"")
    with patch("kernel_polling.subprocess.run", return_value=result):
        with pytest.raises(OSError, match="status -15"):
            read_snapshot()


def test_group_sigterm_interrupts_helper_but_collector_resumes_before_exit(tmp_path):
    # Only this collector's private process group is signalled, never the test
    # runner or host. A controlled helper makes the in-flight read deterministic.
    ready = tmp_path / "helper_pid"
    code = '''
import os, pathlib, runpy, signal, socket, subprocess, sys
import os.path
sys.path.insert(0, os.path.dirname(sys.argv[1]))
module = runpy.run_path(sys.argv[1])
sys.path.insert(0, sys.argv[-1])
import kernel_polling
module["_Collector"].__init__.__globals__["COLLECTION_GRACE_SECONDS"] = 0.5
real_run = subprocess.run
first = True
def run(command, **kwargs):
    global first
    if first:
        first = False
        helper = "\\n".join([
            "import os, pathlib, sys, time",
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))",
            "time.sleep(30)",
        ])
        return real_run([sys.executable, "-c", helper, sys.argv[5]], **kwargs)
    kwargs["stdout"].write(b"[2.0] resumed\\n")
    return subprocess.CompletedProcess(command, 0, stderr=b"")
subprocess.run = run
calls = 0
def snapshot():
    global calls
    calls += 1
    return kernel_polling.KernelSnapshot([]) if calls == 1 else kernel_polling.read_snapshot()
channel = socket.socket(fileno=int(sys.argv[2]))
channel.setblocking(False)
collector = module["_Collector"](channel, 0.01, reader=kernel_polling.PollingReader(snapshot), parent_pid=int(sys.argv[4]))
reader, writer = socket.socketpair()
with reader, writer:
    reader.setblocking(False)
    writer.setblocking(False)
    signal.signal(signal.SIGTERM, collector.begin_shutdown)
    signal.set_wakeup_fd(writer.fileno())
    try:
        collector.run(wakeup_fd=reader.fileno())
    finally:
        signal.set_wakeup_fd(-1)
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
                str(ready),
                str(pathlib.Path(__file__).parent),
            ],
            **kwargs,
        )

    seen, lines = [], []

    def publish(path, data, **kwargs):
        if data.startswith("{"):
            seen.append(json.loads(data))
        else:
            lines.extend(data.splitlines())
        return True

    with patch(
        "nvidia_resiliency_ext.fault_tolerance.nico_manager.subprocess.Popen", side_effect=spawn
    ):
        collector = started_manager(publish)
        seen = capture_stats(collector)
        wait_until(lambda: collector.process is not None)
    try:
        collector.start_cycle(0)
        wait_until(lambda: ready.exists() and ready.stat().st_size > 0)
        helper_pid = int(ready.read_text())
        assert os.getpgid(collector.process.pid) == collector.process.pid
        assert os.getpgid(helper_pid) == collector.process.pid
        os.killpg(collector.process.pid, signal.SIGTERM)
        collector.reader.join(3)
        assert not collector.reader.is_alive()
        assert seen[-1]["nico"]["snapshot_failed"] == 1
        assert seen[-1]["nico"]["snapshot_access_resumed"] == 1
        assert any(line.endswith("Z] [2.0] resumed") for line in lines)
        with pytest.raises(ProcessLookupError):
            os.kill(helper_pid, 0)
    finally:
        close_collector(collector)
