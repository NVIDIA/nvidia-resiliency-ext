# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
import importlib.util
from pathlib import Path

# check if buildinline is available without try catch
spec = importlib.util.find_spec("nvrx_checkpointing.buildinline")
if spec is not None:
    from . import buildinline

    __path__.insert(0, buildinline.get_path_dir().as_posix())

SHLIB_PATH = Path(importlib.util.find_spec("nvrx_checkpointing.checkpoint").origin)
SERVER_PATH = SHLIB_PATH.parent / "checkpoint_server"

from . import ckpt_diag  # noqa: E402

ckpt_diag.enable_checkpoint_server_core_dumps(SERVER_PATH)
