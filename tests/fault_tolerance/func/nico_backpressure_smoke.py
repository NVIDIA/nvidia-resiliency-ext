# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simulate FIFO pressure before NICO socket reads; verify app and launcher progress.

Uses test-owned dmesg output, never host kernel injection or HC RPCs. gRPC cases
use the unmodified shared root/leaf servers. Server-side disk stalls remain shared.
"""

import argparse
import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def install_fault(root, fault):
    from nvidia_resiliency_ext.fault_tolerance import nico_manager
    from nvidia_resiliency_ext.fault_tolerance import per_cycle_logs as logs

    nico_manager.COLLECTOR_SCRIPT = str(
        Path(__file__).resolve().parents[2] / "attribution/unit/kernel_polling.py"
    )
    timings = []

    def measured(method):
        def call(self, *args, **kwargs):
            started = time.monotonic()
            try:
                return method(self, *args, **kwargs)
            finally:
                timings.append(dict(hook=method.__name__, seconds=time.monotonic() - started))

        return call

    for name in (
        "start_cycle",
        "request_shutdown",
    ):
        setattr(nico_manager.NicoManager, name, measured(getattr(nico_manager.NicoManager, name)))
    atexit.register(lambda: (root / f"hooks-{os.getpid()}.json").write_text(json.dumps(timings)))

    if fault == "pressure":

        def congested(self):
            (root / "receiver-paused").touch()
            return nico_manager.LOG_QUEUE_HIGH_WATER

        logs.PipeBasedLogsSpecs.log_queue_depth = congested


def launch(forwarded, root, fault):
    from nvidia_resiliency_ext.fault_tolerance import control_supervisor, launcher

    # The supervisor execs a fresh node-agent. Route only that child through this
    # test module so it simulates queue pressure where NICO actually runs.
    original = control_supervisor.spawn_child

    def spawn(module, args, **kwargs):
        if module == "nvidia_resiliency_ext.fault_tolerance.node_agent":
            module = Path(__file__).stem
        return original(module, args, **kwargs)

    control_supervisor.spawn_child = spawn
    install_fault(root, fault)
    sys.argv = ["ft_launcher", *forwarded]
    launcher.main()


def worker(root, signal_worker):
    cycle = int(os.environ["TORCHELASTIC_RESTART_COUNT"])

    def finish(signum, frame):
        print("APP_SIGNAL_CLEANUP", flush=True)
        (root / "worker-signal-done").touch()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, finish)
    for index in range(300 if signal_worker else 40):
        print(f"APP_PROGRESS cycle={cycle} index={index}", flush=True)
        time.sleep(0.1)
    (root / f"worker-{cycle}-done").touch()
    raise SystemExit(17 if cycle == 0 else 0)


def port():
    with socket.socket() as channel:
        channel.bind(("127.0.0.1", 0))
        return channel.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role", choices=("driver", "launcher", "worker"), default="driver")
    parser.add_argument("--fault", default="none")
    parser.add_argument("--signal-worker", action="store_true")
    args_list = sys.argv[1:]
    boundary = args_list.index("--") if "--" in args_list else len(args_list)
    args = parser.parse_args(args_list[:boundary])
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.role == "launcher":
        launch(args_list[boundary + 1 :], root, args.fault)
        return
    if args.role == "worker":
        worker(root, args.signal_worker)
        return

    results = []
    cases = [
        ("grpc-control", "none", 1, False),
        ("grpc-pressure", "pressure", 1, False),
        ("leaf-pressure", "pressure", 2, False),
        ("local-pressure", "pressure", 0, False),
        ("grpc-sigterm", "pressure", 1, True),
    ]
    for name, fault, leaves, shutdown in cases:
        target = root / name
        target.mkdir()
        binary = target / "bin"
        binary.mkdir()
        shim = binary / "dmesg"
        shim.write_text(
            '#!/bin/sh\nn=$(cat "$NICO_TEST_ROOT/count" 2>/dev/null || printf 0)\nn=$((n+1))\nprintf "%s\\n" "$n" > "$NICO_TEST_ROOT/count"\nprintf "[%s.000000] test-owned message\\n" "$n" >> "$NICO_TEST_ROOT/ring"\ncat "$NICO_TEST_ROOT/ring"\n'
        )
        shim.chmod(0o700)
        endpoint, base = port(), port()
        while abs(endpoint - base) < 4 or base > 65532:
            base = port()
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--role=launcher",
            f"--fault={fault}",
            "--output",
            str(target),
            "--",
            "--nnodes=1",
            "--nproc-per-node=1",
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint=127.0.0.1:{endpoint}",
            "--rdzv-id=nico-backpressure",
            "--rdzv-conf=is_host=true",
            "--max-restarts=1",
            "--monitor-interval=0.1",
            "--ft-restart-check-interval=0.1",
            "--ft-enable-nic-healthcheck=false",
            "--ft-enable-log-server=true",
            f"--ft-log-server-port={base}",
            f"--ft-log-aggregator-count={max(1, leaves)}",
            "--ft-log-server-graceful-shutdown-timeout=2",
            "--ft-enable-node-collector=true",
            f"--ft-per-cycle-applog-prefix={target / 'app' / 'app.log'}",
            f"--ft-nvrx-logfile={target / 'launcher' / 'nvrx.log'}",
        ]
        if not leaves:
            command.append("--standalone")
        command += [str(Path(__file__).resolve()), "--role=worker", "--output", str(target)]
        if shutdown:
            command.append("--signal-worker")
        env = dict(
            os.environ,
            NICO_TEST_ROOT=str(target),
            NVRX_LOG_DEBUG="1",
            NICO_TEST_FAULT=fault,
            PATH=str(binary) + os.pathsep + os.environ["PATH"],
            PYTHONPATH=str(Path(__file__).parent) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        )
        started = time.monotonic()
        progress_seconds = None
        with (target / "launcher.out").open("w") as output:
            process = subprocess.Popen(
                command, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                if fault != "none":
                    deadline = time.monotonic() + 35
                    while not (target / "receiver-paused").exists():
                        assert process.poll() is None, target / "launcher.out"
                        assert time.monotonic() < deadline, target / "launcher.out"
                        time.sleep(0.02)

                    def size():
                        return sum(
                            path.stat().st_size
                            for path in (target / "app").glob("app_cycle[0-9].log")
                        )

                    before = size()
                    paused = time.monotonic()
                    deadline = paused + 6
                    while size() <= before:
                        assert process.poll() is None, target / "launcher.out"
                        assert time.monotonic() < deadline, "App log stopped while NICO paused"
                        time.sleep(0.02)
                    progress_seconds = time.monotonic() - paused
                if shutdown:
                    process.send_signal(signal.SIGTERM)
                expected = 143 if shutdown else 0
                assert process.wait(60) == expected, target / "launcher.out"
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        timings = [
            item for path in target.glob("hooks-*.json") for item in json.loads(path.read_text())
        ]
        assert timings
        maximum = max(item["seconds"] for item in timings)
        assert maximum < 0.5, timings
        if shutdown:
            assert (target / "worker-signal-done").exists()
        else:
            assert all((target / f"worker-{cycle}-done").exists() for cycle in (0, 1))
            for cycle in (0, 1):
                assert (
                    f"APP_PROGRESS cycle={cycle}"
                    in (target / "app" / f"app_cycle{cycle}.log").read_text()
                )
        if fault == "none":
            assert "NICO cycle_stats " in (target / "launcher" / "nvrx_agent.log").read_text()
            path = target / "launcher" / "nvrx_collector_cycle0.log"
            lines = path.read_text().splitlines()
            assert lines and all(line.startswith("[") for line in lines)
        result = dict(
            case=name,
            seconds=time.monotonic() - started,
            returncode=process.returncode,
            max_hook_seconds=maximum,
            app_progress_while_paused_seconds=progress_seconds,
        )
        results.append(result)
        print(json.dumps(result), flush=True)
    (root / "results.json").write_text(json.dumps(results, indent=2))
    print("NICO_BACKPRESSURE_PASSED", flush=True)


if __name__ == "__main__":
    if os.environ.get("_NVRX_LAUNCH_CONFIG_FD"):
        from nvidia_resiliency_ext.fault_tolerance.child_process import read_child_args
        from nvidia_resiliency_ext.fault_tolerance.launcher import main as launcher_main

        child_args = read_child_args()
        child_args._is_control_host_agent = True
        install_fault(Path(os.environ["NICO_TEST_ROOT"]), os.environ["NICO_TEST_FAULT"])
        launcher_main(child_args)
    else:
        main()
