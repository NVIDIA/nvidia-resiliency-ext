# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a supervised smoke test with a collector fixture in the node agent."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    if os.environ.get("_NVRX_LAUNCH_CONFIG_FD"):
        from nvidia_resiliency_ext.fault_tolerance import nico_manager, node_agent

        nico_manager.COLLECTOR_SCRIPT = os.environ["NICO_TEST_SCRIPT"]
        node_agent.main()
    else:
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
        fixture = {"polling": "kernel_polling.py", "unavailable": "kernel_unavailable.py"}[
            sys.argv[1]
        ]
        os.environ["NICO_TEST_SCRIPT"] = str(
            Path(__file__).resolve().parents[2] / "attribution/unit" / fixture
        )
        launcher.main(sys.argv[2:])
