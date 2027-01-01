# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Native asynchronous checkpointing.

The compiled extension and the checkpoint server program are built together with the
wheel when ``NVRX_BUILD_NATIVE`` is enabled, and are installed in this package.
"""

import importlib.util
from pathlib import Path

_checkpoint_spec = importlib.util.find_spec(f"{__name__}.checkpoint")
if _checkpoint_spec is None or _checkpoint_spec.origin is None:
    raise ImportError(
        "Native checkpointing is not built in this installation of nvidia-resiliency-ext. "
        "It needs Python 3.12 or newer and a build with NVRX_BUILD_NATIVE=1 or prebuilt."
    )

SHLIB_PATH = Path(_checkpoint_spec.origin)
SERVER_PATH = SHLIB_PATH.parent / "checkpoint_server"

from . import ckpt_diag  # noqa: E402

ckpt_diag.enable_checkpoint_server_core_dumps(SERVER_PATH)
