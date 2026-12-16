# ruff: noqa: ANN401, PLC0415
# Copyright (c) 2022-2023, NVIDIA CORPORATION.  All rights reserved.

"""Install native checkpointing into Megatron entrypoints."""

from __future__ import annotations

import inspect
import runpy
import sys
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SUPPORTED_MEGATRON_COMMIT = "16251ac1221f4814cd39350def05cefa3c36734a"
DEFAULT_MEGATRON_COMMIT = "c7601db20cc4b4721f9cac67396da4b46ebb6152"

_NATIVE_SAVE_MARKER = "_nvrx_checkpointing_native_save_installed"
_NATIVE_ASYNC_MARKER = "_nvrx_checkpointing_native_async_installed"
_NATIVE_LOAD_MARKER = "_nvrx_checkpointing_native_load_installed"
_NATIVE_SAVE_TIME_MARKER = "_nvrx_checkpointing_native_save_time_installed"


def _read_metadata_uncached(strategy: Any) -> None:
    """Make a load strategy chain read checkpoint metadata directly.

    Megatron's only cached metadata reader belongs to NVIDIA Resiliency
    Extension, and a training process loads its checkpoint once.
    """
    while (base := getattr(strategy, "base_strategy", None)) is not None:
        strategy = base
    if getattr(strategy, "cache_metadata", False):
        strategy.cache_metadata = False


def _install_load_wrapper() -> None:
    """Preserve quantized load templates and disable cached checkpoint metadata."""
    from megatron.core import dist_checkpointing
    from megatron.training import training as training_module

    if getattr(dist_checkpointing, _NATIVE_LOAD_MARKER, False):
        return

    from . import save as native_save

    original_load = dist_checkpointing.load

    @wraps(original_load)
    def load(sharded_state_dict: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        _read_metadata_uncached(args[1] if len(args) > 1 else kwargs.get("sharded_strategy"))
        return original_load(sharded_state_dict, *args, **kwargs)

    dist_checkpointing.load = load
    setattr(dist_checkpointing, _NATIVE_LOAD_MARKER, True)
    training_module.load_checkpoint = native_save._wrap_load_checkpoint(training_module.load_checkpoint)  # noqa: SLF001


def _install_async_queue_bindings() -> None:
    """Bind Megatron's training-loop callbacks to native's rank-local queue."""
    from megatron.training import initialize as initialize_module
    from megatron.training import training as training_module

    if getattr(training_module, _NATIVE_ASYNC_MARKER, False):
        return

    from . import save as native_save

    initialize_module.init_persistent_async_worker = native_save.init_persistent_async_worker
    training_module.maybe_finalize_async_save = native_save.maybe_finalize_async_save

    setattr(training_module, _NATIVE_ASYNC_MARKER, True)


def _install_save_timer_wrapper() -> None:
    """Disable Megatron's post-save collection for native checkpoint saves."""
    from megatron.training import training as training_module

    if getattr(training_module, _NATIVE_SAVE_TIME_MARKER, False):
        return
    original_save_checkpoint_and_time = training_module.save_checkpoint_and_time
    gc_without_collect = SimpleNamespace(collect=lambda *_args, **_kwargs: 0)

    @wraps(original_save_checkpoint_and_time)
    def save_checkpoint_and_time(*args: Any, **kwargs: Any) -> Any:
        original_gc = training_module.gc
        training_module.gc = gc_without_collect
        try:
            return original_save_checkpoint_and_time(*args, **kwargs)
        finally:
            training_module.gc = original_gc

    training_module.save_checkpoint_and_time = save_checkpoint_and_time
    setattr(training_module, _NATIVE_SAVE_TIME_MARKER, True)


def _install_save_wrapper() -> None:
    """Route Megatron's public training save binding to the native writer."""
    from megatron.training import training as training_module

    if getattr(training_module, _NATIVE_SAVE_MARKER, False):
        return

    original_save_checkpoint = training_module.save_checkpoint
    save_signature = inspect.signature(original_save_checkpoint)

    @wraps(original_save_checkpoint)
    def save_checkpoint(*args: Any, **kwargs: Any) -> Any:
        from . import save as native_save

        call = save_signature.bind(*args, **kwargs)
        call.apply_defaults()
        values = call.arguments
        return native_save.save_checkpoint(
            native_save.SaveCheckpointArgs(
                iteration=values["iteration"],
                model=values["model"],
                optimizer=values["optimizer"],
                opt_param_scheduler=values["opt_param_scheduler"],
                num_floating_point_operations_so_far=values["num_floating_point_operations_so_far"],
                train_data_iterator=values.get("train_data_iterator"),
                tp_group=values.get("tp_group"),
                pp_group=values.get("pp_group"),
                dp_cp_group=values.get("dp_cp_group"),
                dp_group=values.get("dp_group"),
                dp_gtp_remat_group=values.get("dp_gtp_remat_group"),
                cp_group=values.get("cp_group"),
                rng_state_key_prefix=values.get("rng_state_key_prefix", ""),
                output_directory=values.get("save"),
                verify_integrity=values.get("verify_integrity"),
                on_saved=values.get("on_saved"),
            ),
        )

    training_module.save_checkpoint = save_checkpoint

    setattr(training_module, _NATIVE_SAVE_MARKER, True)


def install() -> None:
    """Install native checkpointing into the current Megatron process."""
    _install_async_queue_bindings()
    _install_load_wrapper()
    _install_save_wrapper()
    _install_save_timer_wrapper()


def main(argv: list[str] | None = None) -> None:
    """Run a Megatron entrypoint with the native provider installed."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit(
            "usage: python -m nvrx_checkpointing.megatron.integration <megatron-entrypoint.py> [args ...]",
        )

    entrypoint = Path(args[0]).resolve()
    if not entrypoint.is_file():
        raise SystemExit(f"Megatron entrypoint not found: {entrypoint}")

    sys.path.insert(0, str(entrypoint.parent))
    sys.argv = [str(entrypoint), *args[1:]]
    install()
    runpy.run_path(str(entrypoint), run_name="__main__")


__all__ = ["DEFAULT_MEGATRON_COMMIT", "SUPPORTED_MEGATRON_COMMIT", "install", "main"]


if __name__ == "__main__":
    main()
