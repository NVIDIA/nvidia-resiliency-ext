# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real launcher recovery with optional NICO operations failing or hanging."""

import argparse
import atexit
import json
import os
import runpy
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["driver", "launcher", "worker"], default="driver")
    parser.add_argument("--fault", default="disabled")
    parser.add_argument("--signal-worker", action="store_true")
    parser.add_argument("--only-signals", action="store_true")
    parser.add_argument("--fail-all", action="store_true")
    arguments = sys.argv[1:]
    boundary = arguments.index("--") if "--" in arguments else len(arguments)
    args = parser.parse_args(arguments[:boundary])
    launcher_args = arguments[boundary + 1 :]
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.mode == "worker":
        cycle = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
        print(f"WORKER_PROGRESS cycle={cycle}", flush=True)
        if args.signal_worker:

            def finish(signum, frame):
                time.sleep(1)
                (root / "worker-signal-done").touch()
                raise SystemExit(0)

            signal.signal(signal.SIGTERM, finish)
            (root / "worker-ready").touch()
            while True:
                time.sleep(1)
        time.sleep(1)
        (root / f"worker-{cycle}").write_text("completed")
        raise SystemExit(17 if cycle == 0 or args.fail_all else 0)
    if args.mode == "launcher":
        from nvidia_resiliency_ext.fault_tolerance import nico_manager

        timings = []

        def measure(method):
            def wrapped(self, *a, **kw):
                started = time.monotonic()
                try:
                    return method(self, *a, **kw)
                finally:
                    timings.append(dict(hook=method.__name__, seconds=time.monotonic() - started))

            return wrapped

        for name in (
            "start_cycle",
            "request_shutdown",
        ):
            setattr(
                nico_manager.NicoManager, name, measure(getattr(nico_manager.NicoManager, name))
            )
        atexit.register(lambda: (root / "hooks.json").write_text(json.dumps(timings)))

        operation, behavior = args.fault.split(":") if ":" in args.fault else (args.fault, "ok")

        def fault():
            (root / "fault-entered").write_text(operation)
            if behavior == "hang":
                # Longer than the entire smoke deadline; never joined by launcher.
                time.sleep(120)
            raise OSError("injected NICO failure")

        def simulate_collector(self, child, poll_interval):
            # Stall on the receiver side, never replace the launcher's non-blocking send.
            if operation == "factory":
                fault()
            if operation == "start":
                child.settimeout(30)
                while json.loads(child.recv(8192))["operation"] != operation:
                    pass
                fault()
            if operation in ("shutdown", "close"):
                while self._shutdown_deadline is None:
                    time.sleep(0.01)
                fault()
            if operation == "publish":
                child.settimeout(30)
                cycle = json.loads(child.recv(8192))["cycle"]
                self._receive_lines(f"cycleid={cycle}\n[host] evidence\n".encode())
            raise OSError("injected unavailable collector")

        if not operation.startswith("real"):
            nico_manager.NicoManager._spawn = simulate_collector
        if operation == "publish":
            from nvidia_resiliency_ext.fault_tolerance.per_cycle_logs import PipeBasedLogsSpecs

            PipeBasedLogsSpecs.enqueue_log = lambda *a, **kw: fault()
        sys.argv = ["ft_launcher", *launcher_args]
        runpy.run_module("nvidia_resiliency_ext.fault_tolerance.launcher", run_name="__main__")
        return

    results = []
    cases = ["disabled", "real", "real-exhausted"] + [
        f"{op}:{behavior}"
        for op in ("factory", "start", "close", "publish")
        for behavior in ("raise", "hang")
    ]
    signal_cases = ["sigterm-disabled", "sigterm-start:hang", "sigterm-shutdown:hang"]
    cases = signal_cases if args.only_signals else cases + signal_cases
    for case in cases:
        shutdown_test = case.startswith("sigterm-")
        injection = case.removeprefix("sigterm-") if shutdown_test else case
        target = root / case.replace(":", "-")
        target.mkdir()
        endpoint, log_port = port(), port()
        while endpoint == log_port:
            log_port = port()
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode=launcher",
            f"--fault={injection}",
            "--output",
            str(target),
            "--",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=1",
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint=127.0.0.1:{endpoint}",
            "--rdzv-id=nico-isolation",
            "--rdzv-conf=is_host=true",
            "--max-restarts=1",
            "--monitor-interval=0.1",
            "--ft-restart-check-interval=0.1",
            "--ft-enable-nic-healthcheck=false",
            "--ft-enable-log-server=true",
            f"--ft-log-server-port={log_port}",
            "--ft-log-aggregator-count=1",
            "--ft-log-server-graceful-shutdown-timeout=2",
            f"--ft-enable-node-collector={'false' if injection == 'disabled' else 'true'}",
            f"--ft-per-cycle-applog-prefix={target / 'app' / 'app.log'}",
            f"--ft-nvrx-logfile={target / 'launcher' / 'nvrx.log'}",
            str(Path(__file__).resolve()),
            "--mode=worker",
            "--output",
            str(target),
        ]
        if shutdown_test:
            command.append("--signal-worker")
        if injection == "real-exhausted":
            command.append("--fail-all")
        started = time.monotonic()
        with (target / "launcher.out").open("w") as output:
            process = subprocess.Popen(
                command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                if shutdown_test:
                    deadline = time.monotonic() + 30
                    while not (target / "worker-ready").exists():
                        assert process.poll() is None, target / "launcher.out"
                        assert time.monotonic() < deadline
                        time.sleep(0.02)
                    process.send_signal(signal.SIGTERM)
                # Standalone returns success when SIGTERM workers exit gracefully.
                expected = 1 if injection == "real-exhausted" else 0
                assert process.wait(45) == expected, target / "launcher.out"
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        elapsed = time.monotonic() - started
        timings = json.loads((target / "hooks.json").read_text())
        assert bool(timings) == (injection != "disabled"), timings
        hook_max = max((row["seconds"] for row in timings), default=0)
        assert hook_max < 0.5, timings
        if shutdown_test:
            assert (target / "worker-signal-done").exists()
        else:
            assert all((target / f"worker-{cycle}").exists() for cycle in (0, 1))
        if injection != "disabled" and not injection.startswith("real"):
            assert (target / "fault-entered").exists(), case
        for cycle in (0,) if shutdown_test else (0, 1):
            assert (
                f"WORKER_PROGRESS cycle={cycle}"
                in (target / "app" / f"app_cycle{cycle}.log").read_text()
            )
        if injection.startswith("real"):
            for path in (target / "launcher").glob("nvrx_collector_cycle*.log"):
                assert all(line.startswith("[") for line in path.read_text().splitlines())
        results.append(
            dict(
                case=case,
                elapsed=elapsed,
                max_hook_seconds=hook_max,
                returncode=process.returncode,
                expected_returncode=expected,
            )
        )
        print(json.dumps(results[-1]), flush=True)
    (root / "results.json").write_text(json.dumps(results, indent=2))
    print("NICO_ISOLATION_SMOKE_PASSED", flush=True)


if __name__ == "__main__":
    main()
