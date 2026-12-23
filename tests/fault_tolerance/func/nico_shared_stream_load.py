# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Loopback gRPC queue-to-receiver comparison. No storage or host kernel changes."""
import json
import logging
import queue
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import grpc
import psutil

from nvidia_resiliency_ext.fault_tolerance.nico_manager import LOG_QUEUE_HIGH_WATER
from nvidia_resiliency_ext.fault_tolerance.per_cycle_logs import GrpcWriterThread
from nvidia_resiliency_ext.shared_utils.proto import data_records_aggregation_pb2 as pb
from nvidia_resiliency_ext.shared_utils.proto import data_records_aggregation_pb2_grpc as rpc


def run(enabled):
    latencies = []
    count = 20000
    done = threading.Event()
    recovered = threading.Event()
    expected_kernel = len(range(0, count, 256)) * 64 if enabled else 0
    process = psutil.Process()
    kernel_count = 0
    streams = 0

    class Sink(rpc.DataRecordAggregationServiceServicer):
        def HealthCheck(self, request, context):
            return pb.HealthResponse(healthy=True)

        def StreamDataRecords(self, records, context):
            nonlocal kernel_count, streams
            streams += 1
            for record in records:
                chunk = record.log_chunk
                if chunk.file_path == "app":
                    latencies.append((time.monotonic_ns() - int(chunk.data[:20])) / 1e6)
                    if len(latencies) == count:
                        done.set()
                else:
                    kernel_count += 1
                    if kernel_count == expected_kernel:
                        recovered.set()
            return pb.StreamResponse(status="OK", bytes_received=0)

    server = grpc.server(ThreadPoolExecutor(max_workers=4))
    rpc.add_DataRecordAggregationServiceServicer_to_server(Sink(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    q = queue.Queue(256)
    writer = GrpcWriterThread(q, f"127.0.0.1:{port}", "node", logging.getLogger("bench"))
    writer.start()
    try:
        assert writer.forwarding_ready.wait(10)
        payload = "x" * (4096 - 20)
        peak = baseline = process.memory_info().rss
        start = time.monotonic()
        deferred = 0
        for i in range(count):
            if i % 256 == 0:
                if enabled:
                    deferred += 64
                    while deferred and q.qsize() < LOG_QUEUE_HIGH_WATER:
                        q.put_nowait(("kernel", "k" * 8192))
                        deferred -= 1
                peak = max(peak, process.memory_info().rss)
            q.put(("app", f"{time.monotonic_ns():020d}" + payload), timeout=5)
        assert done.wait(15)
        elapsed = time.monotonic() - start
        # Replay synthetic demand after measuring app latency. This measures FIFO
        # recovery, not how long the kernel ring would retain a real burst.
        backlog = deferred
        if enabled:
            deadline = time.monotonic() + 15
            while deferred:
                assert time.monotonic() < deadline, "FIFO did not resume"
                if q.qsize() >= LOG_QUEUE_HIGH_WATER:
                    time.sleep(0.001)
                    continue
                q.put_nowait(("kernel", "k" * 8192))
                deferred -= 1
            assert recovered.wait(15), "Missing kernel batches after recovery"
        assert streams == 1 and kernel_count == expected_kernel
        return dict(
            enabled=enabled,
            mib_s=count / 256 / elapsed,
            p95_ms=statistics.quantiles(latencies, n=100)[94],
            rss_mib=peak / 2**20,
            growth_mib=(peak - baseline) / 2**20,
            kernel=kernel_count,
            deferred_at_app_end=backlog,
        )
    finally:
        writer.shutdown()
        writer.join(5)
        server.stop(0).wait(3)
        assert not writer.is_alive()


if __name__ == "__main__":
    run(False)
    for mode in [False, True, True, False, False, True]:
        print("BENCH", json.dumps(run(mode)), flush=True)
