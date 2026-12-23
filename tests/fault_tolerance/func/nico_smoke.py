# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, non-destructive NICO smoke. No HC RPC or kernel fault injection.

Run ft_launcher with NVRX_LOG_DEBUG=1 and --worker so clean stats are logged.
Use --verify to check files after all launchers exit.
"""

import argparse
import json
import os
import pathlib
import sys
import time


def verify(root, nodes, enabled):
    root = pathlib.Path(root)
    files = sorted((root / "launcher").glob("nvrx_collector_cycle*.log"))
    if not enabled:
        assert not files, files
        assert (root / "app" / "app_cycle0.log").is_file()
        assert (root / "app" / "app_cycle1.log").is_file()
        print("PASS: default-off recovery produced app logs and no collector files")
        return
    agent = (root / "launcher" / "nvrx_agent.log").read_text()
    reports = [
        json.JSONDecoder().raw_decode(line.partition("NICO cycle_stats ")[2])[0]
        for line in agent.splitlines()
        if "NICO cycle_stats " in line
    ]
    # Rollover closes cycle zero. Final stats may be lost on launcher exit.
    first = [row for row in reports if row["cycle"] == 0]
    assert len(first) == len({row["node"] for row in first}) == nodes, first
    for row in first:
        assert row["nico"]["messages_dropped"] == 0
        assert row["nico"]["messages_sent"] == row["uds"]["messages_received"]
        assert row["nico"]["messages_sent"] == row["writer_queue"]["messages_enqueued"]
    for path in files:
        assert all(line.startswith("[") for line in path.read_text().splitlines()), path
    print(f"PASS: {nodes} launcher summaries, {len(files)} collector files")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--verify")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--enabled", action="store_true")
    args = parser.parse_args()
    if args.worker:
        cycle = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
        if "NICO_SMOKE_EXPECT" in os.environ:
            import psutil

            expected = int(os.environ["NICO_SMOKE_EXPECT"])
            launcher = psutil.Process(os.getppid())
            # Worker startup does not wait for the asynchronous collector spawn.
            deadline = time.monotonic() + 5
            while True:
                collectors = []
                for child in launcher.children():
                    try:
                        if any(arg.endswith("/attribution/nico.py") for arg in child.cmdline()):
                            collectors.append(child.pid)
                    except psutil.NoSuchProcess:
                        continue
                if len(collectors) >= expected or time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
            assert len(collectors) == expected, (expected, collectors)
            print(f"NICO processes: {collectors}", flush=True)
        print(f"NICO smoke worker: cycle={cycle} rank={os.environ['RANK']}", flush=True)
        time.sleep(4)
        # Fail only this isolated workload, never inject a GPU/kernel/node failure.
        sys.exit(17 if cycle == 0 else 0)
    verify(args.verify, args.nodes, args.enabled)


if __name__ == "__main__":
    main()
