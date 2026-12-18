# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real launcher SIGTERM while an isolated worker spends six seconds cleaning up."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def free_port():
    with socket.socket() as channel:
        channel.bind(("127.0.0.1", 0))
        return channel.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--test-polling", action="store_true", help="Use the dev-only dmesg reader")
    args = parser.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.worker:

        def finish(signum, frame):
            print("WORKER_SIGTERM: six-second cleanup", flush=True)
            time.sleep(6)
            (root / "worker_done").write_text(datetime.now(timezone.utc).isoformat())
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, finish)
        (root / "ready").touch()
        while True:
            time.sleep(1)

    assert not (root / "ready").exists(), "use a new output directory per test"
    port, log_port = free_port(), free_port()
    while log_port == port:
        log_port = free_port()
    launcher = ["-m", "nvidia_resiliency_ext.fault_tolerance.launcher"]
    if args.test_polling:
        launcher = [str(Path(__file__).resolve()), "--polling-launcher"]
    command = [
        sys.executable,
        *launcher,
        "--nnodes=1",
        "--nproc-per-node=1",
        "--rdzv-backend=c10d",
        f"--rdzv-endpoint=127.0.0.1:{port}",
        "--rdzv-id=nico-sigterm",
        "--rdzv-conf=is_host=true",
        "--max-restarts=0",
        "--monitor-interval=1",
        "--ft-enable-nic-healthcheck=false",
        "--ft-enable-log-server=true",
        f"--ft-log-server-port={log_port}",
        "--ft-log-aggregator-count=1",
        "--ft-log-server-graceful-shutdown-timeout=2",
        "--ft-enable-node-collector=true",
        f"--ft-per-cycle-applog-prefix={root / 'app' / 'app.log'}",
        f"--ft-nvrx-logfile={root / 'launcher' / 'nvrx.log'}",
        str(Path(__file__).resolve()),
        "--worker",
        "--output",
        str(root),
    ]
    with (root / "launcher.out").open("w") as output:
        process = subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 60
            while not (root / "ready").exists():
                assert process.poll() is None, "launcher exited before worker readiness"
                assert time.monotonic() < deadline, "worker readiness timeout"
                time.sleep(0.05)
            requested = datetime.now(timezone.utc)
            process.send_signal(signal.SIGTERM)
            returncode = process.wait(timeout=45)
            assert returncode in (128 + signal.SIGTERM, -signal.SIGTERM), returncode
            records = [
                json.JSONDecoder().raw_decode(line.partition("NICO cycle_stats ")[2])[0]
                for line in (root / "launcher" / "nvrx_agent.log").read_text().splitlines()
                if "NICO cycle_stats " in line
            ]
            (end,) = records
            assert end["cycle"] == 0
            assert not end["nico"].get("collection_unavailable"), end
            for path in (root / "launcher").glob("nvrx_collector_cycle*.log"):
                assert all(line.startswith("[") for line in path.read_text().splitlines())
            end_time = datetime.fromisoformat(end["collected_at"])
            worker_done = datetime.fromisoformat((root / "worker_done").read_text())
            elapsed = (end_time - requested).total_seconds()
            assert end["nico"]["messages_dropped"] == 0, end
            assert 2.5 <= elapsed < 5, elapsed
            assert end_time < worker_done, "NICO grace did not overlap worker teardown"
            print(
                "NICO_SIGTERM_SMOKE "
                + json.dumps(
                    dict(
                        returncode=returncode,
                        grace_seconds=elapsed,
                        completed_before_worker_cleanup=True,
                        messages_sent=end["nico"]["messages_sent"],
                        output=str(root),
                    )
                ),
                flush=True,
            )
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == "__main__":
    if os.environ.get("_NVRX_LAUNCH_CONFIG_FD"):
        from nvidia_resiliency_ext.fault_tolerance import nico_manager, node_agent

        nico_manager.COLLECTOR_SCRIPT = str(
            Path(__file__).resolve().parents[2] / "attribution/unit/kernel_polling.py"
        )
        node_agent.main()
    elif sys.argv[1:2] == ["--polling-launcher"]:
        from nvidia_resiliency_ext.fault_tolerance import control_supervisor, launcher

        # The supervisor execs the node agent, which owns the collector.
        original = control_supervisor.spawn_child

        def spawn(module, args, **kwargs):
            if module == "nvidia_resiliency_ext.fault_tolerance.node_agent":
                module = Path(__file__).stem
            return original(module, args, **kwargs)

        os.environ["PYTHONPATH"] = (
            str(Path(__file__).resolve().parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
        )
        control_supervisor.spawn_child = spawn
        launcher.main(sys.argv[2:])
    else:
        main()
