# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deny the real NICO reader's device open in this test child only."""

import os
import sys
from pathlib import Path


def deny_kmsg(event, args):
    if event == "open" and args[0] == "/dev/kmsg":
        with open(os.environ["NICO_SMOKE_DENIALS"], "a") as output:
            output.write("denied\n")
        raise PermissionError("synthetic /dev/kmsg denial")


if __name__ == "__main__":
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "src/nvidia_resiliency_ext/attribution")
    )
    import nico

    sys.addaudithook(deny_kmsg)
    nico.main(nico.kernel_reader.KmsgReader())
