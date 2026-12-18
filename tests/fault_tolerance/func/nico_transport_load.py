# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic logical-node traffic through real writers, leaf and root.

This measures shared transport throughput, not thousands of live connections or
node collectors. Run inside the dev container with generated protobuf modules.
"""

import argparse
import json
import logging
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

from nvidia_resiliency_ext.fault_tolerance.per_cycle_logs import GrpcWriterThread


def free_port():
    with socket.socket() as channel:
        channel.bind(("127.0.0.1", 0))
        return channel.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=3000)
    parser.add_argument("--streams", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    processes, writers = [], []
    stop = threading.Event()
    peaks = dict(driver=0, root=0, leaf=0, writer_queue_items=0)
    with tempfile.TemporaryDirectory(prefix="nico-load-") as directory:
        output = Path(directory) / "nvrx_collector_cycle0.log"
        root_port, leaf_port = free_port(), free_port()
        while leaf_port == root_port:
            leaf_port = free_port()
        queues = [queue.Queue(maxsize=2048) for _ in range(args.streams)]
        log = open(Path(directory) / "servers.log", "w+")
        try:
            for module, extra in (
                ("grpc_log_server", ["--port", str(root_port)]),
                (
                    "grpc_log_leaf_server",
                    [
                        "--port",
                        str(leaf_port),
                        "--upstream",
                        f"127.0.0.1:{root_port}",
                        "--max-workers",
                        str(args.streams + 4),
                        "--max-queue-chunks",
                        "1024",
                    ],
                ),
            ):
                processes.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            f"nvidia_resiliency_ext.shared_utils.{module}",
                            "--host",
                            "127.0.0.1",
                            "--allowed-root",
                            directory,
                            "--graceful-shutdown-timeout",
                            "2",
                            *extra,
                        ],
                        stdout=log,
                        stderr=log,
                    )
                )
            for index, work in enumerate(queues):
                writer = GrpcWriterThread(
                    work, f"127.0.0.1:{leaf_port}", index, logging.getLogger("nico-load")
                )
                writer.start()
                writers.append(writer)
            assert all(w.forwarding_ready.wait(30) for w in writers), "writers not ready"

            def monitor():
                while not stop.wait(0.02):
                    for name, pid in zip(
                        ("driver", "root", "leaf"),
                        [psutil.Process().pid, *[p.pid for p in processes]],
                    ):
                        try:
                            peaks[name] = max(peaks[name], psutil.Process(pid).memory_info().rss)
                        except psutil.NoSuchProcess:
                            pass
                    peaks["writer_queue_items"] = max(
                        peaks["writer_queue_items"], max(q.qsize() for q in queues)
                    )

            sampler = threading.Thread(target=monitor, daemon=True)
            sampler.start()
            expected_bytes = 0
            drain_seconds = []
            offered_bytes = []
            round_rss = []
            started = time.monotonic()
            for round_id in range(args.rounds):
                round_start = time.monotonic()
                before = expected_bytes
                for node in range(args.nodes):
                    for part in range(3):
                        batch = round_id * 3 + part
                        data = "".join(
                            f"[synthetic-{node}] [{batch}.{index}] [info] {'x' * 1000}\n"
                            for index in (0, 1)
                        )
                        expected_bytes += len(data.encode())
                        queues[node % args.streams].put((str(output), data), timeout=10)
                offered_bytes.append(expected_bytes - before)
                deadline = time.monotonic() + 60
                while not output.exists() or output.stat().st_size < expected_bytes:
                    assert time.monotonic() < deadline, "root write deadline exceeded"
                    assert all(p.poll() is None for p in processes), "server exited"
                    time.sleep(0.02)
                drain_seconds.append(time.monotonic() - round_start)
                round_rss.append([psutil.Process(p.pid).memory_info().rss for p in processes])
                time.sleep(max(0, 2 - (time.monotonic() - round_start)))
            seen = set()
            count = 0
            with output.open() as stream:
                for line in stream:
                    node, stamp, _ = line.split(" ", 2)
                    assert node.startswith("[synthetic-")
                    key = (node, stamp)
                    assert key not in seen, "duplicate line"
                    seen.add(key)
                    count += 1
            assert count == args.nodes * args.rounds * 6
            assert output.stat().st_size == expected_bytes
            print(
                "NICO_TRANSPORT_LOAD "
                + json.dumps(
                    dict(
                        logical_nodes=args.nodes,
                        live_streams=args.streams,
                        rounds=args.rounds,
                        batches=count // 2,
                        bytes_written=expected_bytes,
                        elapsed=time.monotonic() - started,
                        round_root_write_seconds=drain_seconds,
                        round_bytes=offered_bytes,
                        round_root_leaf_rss_bytes=round_rss,
                        peak_rss_bytes={
                            k: v for k, v in peaks.items() if k != "writer_queue_items"
                        },
                        max_writer_queue_items=peaks["writer_queue_items"],
                        missing=0,
                        duplicates=0,
                        qualification="synthetic throughput; not full connection/collector scale",
                    )
                ),
                flush=True,
            )
        except BaseException:
            log.flush()
            log.seek(0)
            print(log.read()[-12000:], file=sys.stderr)
            raise
        finally:
            stop.set()
            for writer in writers:
                writer.shutdown()
            for writer in writers:
                writer.join(timeout=5)
            for process in reversed(processes):
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            log.close()


if __name__ == "__main__":
    main()
