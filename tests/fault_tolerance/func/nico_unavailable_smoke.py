# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deny /dev/kmsg in the collector and verify recovery without invoking dmesg."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def free_port():
    with socket.socket() as channel:
        channel.bind(("127.0.0.1", 0))
        return channel.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    reads = root / "reads"
    if args.worker:
        cycle = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
        # Collection now starts asynchronously; workload startup never waits for it.
        time.sleep(1)
        before = reads.read_text()
        time.sleep(1)
        assert reads.read_text() == before, "NICO kept probing unavailable readers"
        (root / f"worker-{cycle}.json").write_text(
            json.dumps(dict(cycle=cycle, reads=len(before.splitlines())))
        )
        print(f"WORKER_CONTINUED_WITHOUT_NICO cycle={cycle}", flush=True)
        raise SystemExit(17 if cycle == 0 else 0)

    reads.touch()
    fixture = root / "bin"
    fixture.mkdir()
    command_file = fixture / "dmesg"
    command_file.write_text(
        '#!/bin/sh\nprintf "read\\n" >> "$NICO_SMOKE_READS"\nprintf "synthetic dmesg access denied\\n" >&2\nexit 1\n'
    )
    command_file.chmod(0o700)
    port, log_port = free_port(), free_port()
    while log_port == port:
        log_port = free_port()
    command = [
        sys.executable,
        str(Path(__file__).resolve().with_name("nico_test_launcher.py")),
        "unavailable",
        "--nnodes=1",
        "--nproc-per-node=1",
        "--rdzv-backend=c10d",
        f"--rdzv-endpoint=127.0.0.1:{port}",
        "--rdzv-id=nico-unavailable",
        "--rdzv-conf=is_host=true",
        "--max-restarts=1",
        "--monitor-interval=1",
        "--ft-restart-check-interval=1",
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
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=dict(
                os.environ,
                PATH=str(fixture) + os.pathsep + os.environ["PATH"],
                NICO_SMOKE_READS=str(reads),
                NICO_SMOKE_DENIALS=str(root / "denials"),
            ),
        )
        try:
            assert process.wait(timeout=90) == 0, root / "launcher.out"
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    workers = [json.loads((root / f"worker-{cycle}.json").read_text()) for cycle in (0, 1)]
    assert workers[0]["reads"] == workers[1]["reads"] == 0
    assert (root / "denials").read_text().splitlines() == ["denied"]
    assert not reads.read_text(), "dmesg was invoked"
    assert not list((root / "launcher").glob("nvrx_collector_cycle*.log"))
    agent = (root / "launcher" / "nvrx_agent.log").read_text()
    end = next(
        json.JSONDecoder().raw_decode(line.partition("NICO cycle_stats ")[2])[0]
        for line in agent.splitlines()
        if "NICO cycle_stats " in line
    )
    assert end["cycle"] == 0 and end["nico"]["collection_unavailable"] == 1
    assert "NICO collector_unavailable" not in agent
    assert "notification failed" not in agent
    log = "\n".join(
        path.read_text()
        for path in [root / "launcher.out", *sorted((root / "launcher").glob("*.log"))]
    )
    assert "collector cycle boundary timed out" not in log
    assert "NICO shutdown completion unconfirmed" not in log
    print(
        "NICO_UNAVAILABLE_SMOKE_PASSED "
        + json.dumps(dict(returncode=process.returncode, workers=workers, output=str(root))),
        flush=True,
    )


if __name__ == "__main__":
    main()
