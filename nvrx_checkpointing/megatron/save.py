# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Native checkpoint save integration for Megatron-LM."""

from __future__ import annotations

import io
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from megatron.core import mpu
from megatron.core.dist_checkpointing import validation as checkpoint_validation
from megatron.core.dist_checkpointing.state_dict_utils import save_preprocess
from megatron.core.msc_utils import maybe_msc
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.utils import unwrap_model
from megatron.training import checkpointing as checkpointing_module
from megatron.training import global_vars
from megatron.training.checkpointing import (
    generate_state_dict,
    get_checkpoint_name,
    get_checkpoint_tracker_filename,
    get_rng_state,
    maybe_save_dataloader_state,
)
from megatron.training.global_vars import get_args
from megatron.training.utils import print_rank_0

from .. import checkpoint  # noqa: TID252
from ..ckpt_diag import diagnose_checkpoint_server_failure  # noqa: TID252
from ..peers import detect_peers  # noqa: TID252
from ..quantized_snapshot import preserve_quantized_tensors  # noqa: TID252
from ..telemetry import assert_cuda_memory_unchanged, managed_span  # noqa: TID252
from .imported import _build_sharded_state_dict_metadata

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager


_DCP_COMMON_STATE_KEY = "common_state/shard_0_1"
_CONTENT_METADATA_KEY = "content_metadata"
_RERUN_STATE_KEY = "rerun_state_machine"
_RNG_STATE_KEY = "rng_state"


class CheckpointWriter:
    """Own the C++ checkpoint root and its snapshot sequence."""

    def __init__(self, session_id: int) -> None:
        self.peers, rank, world_size = detect_peers()
        self.session_id = session_id
        self.root = checkpoint.model_state.create_root(self.session_id, rank, world_size, **self.peers.checkpoint_args())
        self.snapshot_id: int | None = None


@dataclass
class SaveCheckpointArgs:
    """State passed from Megatron's save wrapper to the native provider."""

    iteration: int
    model: object
    optimizer: object | None
    opt_param_scheduler: object | None
    num_floating_point_operations_so_far: int
    train_data_iterator: object | None = None
    tp_group: object | None = None
    pp_group: object | None = None
    dp_cp_group: object | None = None
    dp_group: object | None = None
    dp_gtp_remat_group: object | None = None
    cp_group: object | None = None
    rng_state_key_prefix: str = ""
    output_directory: str | None = None
    verify_integrity: bool | None = None
    on_saved: Callable[[], None] | None = None


@dataclass
class _PendingSave:
    future: Future[None]
    finalize_fns: list[Callable[[], None]] = field(default_factory=list)

    def add_finalize_fn(self, callback: Callable[[], None]) -> None:
        self.finalize_fns.append(callback)


_pending: _PendingSave | None = None
_executor: ThreadPoolExecutor | None = None


def _wrap_load_checkpoint(load_checkpoint: Callable) -> Callable:
    """Preserve quantized state and read uncached metadata while Megatron loads."""

    @wraps(load_checkpoint)
    def wrapped(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        original = checkpointing_module.generate_state_dict

        @wraps(original)
        def generate_quantized_state_dict(*generate_args, **generate_kwargs):  # noqa: ANN002, ANN003, ANN202
            with preserve_quantized_tensors():
                return original(*generate_args, **generate_kwargs)

        checkpointing_module.generate_state_dict = generate_quantized_state_dict
        try:
            return load_checkpoint(*args, **kwargs)
        finally:
            checkpointing_module.generate_state_dict = original

    return wrapped


def _checkpoint_span(name: str, iteration: int) -> AbstractContextManager[object]:
    """Create a checkpoint span with the iteration and native snapshot ID."""
    return managed_span(
        "checkpoint",
        name,
        is_goodput_span=True,
        **{"megatron.iteration": iteration, "nvrx.snapshot_id": iteration},
    )


def save_state_dict_checkpoint(  # noqa: PLR0913, PLR0917
    state_dict: dict,
    checkpoint_dir: str | Path,
    snapshot_id: int,
    async_save: bool = False,
    content_metadata: dict | None = None,
    verify_integrity: bool = False,
) -> _PendingSave | None:
    """Save complete state with fixed shard keys and tensor layouts."""
    global _executor, _pending  # noqa: PLW0603
    maybe_finalize_async_save(blocking=True)
    if content_metadata is not None:
        state_dict = {**state_dict, _CONTENT_METADATA_KEY: content_metadata}
    writer = getattr(save_state_dict_checkpoint, "writer", None) or CheckpointWriter(0)
    save_state_dict_checkpoint.writer = writer  # pyright: ignore[reportFunctionMemberAccess]
    root = writer.root
    with preserve_quantized_tensors():
        sharded_part, common = save_preprocess(state_dict, validate_access_integrity=False)
        captured = dict(sharded_part)
        if root.globalRank == 0:
            with _checkpoint_span("nvrx.checkpoint.register_state_dict.serialize_common_state", snapshot_id):
                buffer = io.BytesIO()
                torch.save([common], buffer)
                captured[_DCP_COMMON_STATE_KEY] = buffer.getvalue()
    root.register_state_dict(captured)
    if writer.snapshot_id is None:
        root.finalize_registry()
        root.wait_for_async_completion()
    writer.snapshot_id = snapshot_id
    root.startedAt = time.time_ns()
    root.save_async(snapshot_id, checkpoint_dir)
    root.wait_for_async_completion()
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-ckpt-finalize")
    future = _executor.submit(checkpoint.wait_for_ckpt_finalize, root.session_id, snapshot_id)
    _pending = request = _PendingSave(future)
    if verify_integrity and root.globalRank == 0:
        request.add_finalize_fn(lambda: checkpoint_validation.save_integrity_manifest(checkpoint_dir))
    if async_save:
        return request
    maybe_finalize_async_save(blocking=True)
    return None


class NativeAsyncCallsQueue:
    """Progress the process's pending native checkpoint save."""

    def schedule_async_request(self, request: _PendingSave) -> None:
        del request

    def maybe_finalize_async_calls(self, blocking: bool = False, no_dist: bool = False) -> list:
        del no_dist
        maybe_finalize_async_save(blocking=blocking)
        return []

    def get_num_unfinalized_calls(self) -> int:
        return int(_pending is not None)

    def close(self, abort: bool = False) -> None:
        global _pending  # noqa: PLW0603
        if abort:
            _pending = None
        maybe_finalize_async_save(blocking=True, terminate=True)


def init_persistent_async_worker(rank: int, mp_mode: str = "spawn") -> None:
    """Satisfy Megatron's async-worker lifecycle hook; native owns no process worker."""
    del rank, mp_mode


def maybe_finalize_async_save(blocking: bool = False, terminate: bool = False) -> None:
    """Run local finalizers after Native reports global checkpoint durability."""
    global _executor, _pending  # noqa: PLW0603
    request = _pending
    if request is not None and (blocking or request.future.done()):
        try:
            request.future.result()
        except Exception as error:
            raise RuntimeError("native async checkpoint failed during background execution") from error
        _pending = None
        try:
            for callback in request.finalize_fns:
                callback()
        except Exception as error:
            raise RuntimeError("native async checkpoint failed during finalization") from error

    if terminate and _executor is not None:
        if _pending is not None:
            raise RuntimeError("cannot terminate native async worker with a pending request")
        _executor.shutdown(wait=True)
        _executor = None


def _timestamp() -> str:
    """Format checkpoint log timestamps like Megatron."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")


def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR0915
    """Build and save Megatron's current training state through native checkpointing."""
    with _checkpoint_span("nvrx.checkpoint.save", save_args.iteration) as span:
        try:
            with assert_cuda_memory_unchanged(span):
                iteration = save_args.iteration
                args = checkpointing_module.project_checkpoint_policy(
                    get_args(),
                    global_vars.get_run_config().checkpoint,
                    **({} if save_args.output_directory is None else {"save": save_args.output_directory}),
                )
                rank = args.rank
                with _checkpoint_span("nvrx.checkpoint.prepare", iteration):
                    with _checkpoint_span("nvrx.checkpoint.wait_previous", iteration):
                        wait_started_at = None
                        if _pending is not None and not _pending.future.done():
                            wait_started_at = time.monotonic()
                            if rank == 0:
                                print(  # noqa: T201
                                    f"  [{_timestamp()}] WARNING: checkpoint save at iteration {iteration:7d} waiting for prev save ... ",
                                    end="",
                                    flush=True,
                                )
                        maybe_finalize_async_save(blocking=True)
                        if wait_started_at is not None:
                            wait_milliseconds = (time.monotonic() - wait_started_at) * 1000
                            print_rank_0(f"Took {wait_milliseconds:.3f} ms")

                    with _checkpoint_span("megatron.checkpoint.save.state_dict", iteration):
                        metadata = _build_sharded_state_dict_metadata(dp_cp_group=save_args.dp_cp_group, ckpt_format="torch_dist")
                        if args.use_distributed_optimizer:
                            print_rank_0(
                                f"Storing distributed optimizer sharded state of type {metadata['distrib_optim_sharding_type']}",
                            )
                        rng_state = get_rng_state(
                            "torch_dist",
                            save_args.tp_group or mpu.get_tensor_model_parallel_group(),
                            save_args.pp_group or mpu.get_pipeline_model_parallel_group(),
                            dp_cp_group=save_args.dp_cp_group,
                            dp_group=save_args.dp_group,
                            key_prefix=save_args.rng_state_key_prefix,
                        )
                        rerun_state = get_rerun_state_machine().state_dict(
                            data_iterator=save_args.train_data_iterator,
                            ckpt_format="torch_dist",
                        )
                        with preserve_quantized_tensors():
                            state_dict = generate_state_dict(
                                args,
                                unwrap_model(save_args.model),
                                save_args.optimizer,
                                save_args.opt_param_scheduler,
                                rng_state,
                                iteration=iteration,
                                optim_sd_kwargs={"metadata": metadata},
                                model_sd_kwargs={"metadata": metadata},
                                rerun_state=rerun_state,
                                ckpt_format="torch_dist",
                                save=args.save,
                                verify_integrity=args.verify_integrity,
                            )
                        state_dict["num_floating_point_operations_so_far"] = save_args.num_floating_point_operations_so_far
                        train_state = None
                        if rank == 0:
                            state_dict[_CONTENT_METADATA_KEY] = {key: value for key, value in metadata.items() if key != "dp_cp_group"}
                            if (state := global_vars.get_train_state()) is not None:
                                train_state = replace(
                                    state,
                                    iteration=iteration,
                                    num_floating_point_operations_so_far=save_args.num_floating_point_operations_so_far,
                                    release=False,
                                ).state_dict()

                        # Native checkpoints always use the torch_dist format.
                        print_rank_0(
                            f"[{_timestamp()}] saving checkpoint at iteration {iteration:7d} to {args.save} in torch_dist format",
                        )
                        checkpoint_dir = Path(get_checkpoint_name(args.save, iteration, return_base_dir=True))

                with _checkpoint_span("megatron.checkpoint.save.io_write", iteration):
                    # Loader state lands before snapshot submission, so the tracker never names an iteration without it.
                    with _checkpoint_span("megatron.checkpoint.save.dataloader_state", iteration):
                        maybe_save_dataloader_state(
                            save_args.train_data_iterator,
                            save_args.iteration,
                            getattr(args, "dataloader_save", None),
                            tp_group=save_args.tp_group,
                            pp_group=save_args.pp_group,
                            dp_group=save_args.dp_gtp_remat_group if save_args.dp_gtp_remat_group is not None else save_args.dp_group,
                            cp_group=save_args.cp_group,
                        )

                    def finalize_fn() -> None:
                        with _checkpoint_span("nvrx.checkpoint.finalize", iteration):
                            if rank == 0:
                                if train_state is not None:
                                    train_state_filename = checkpointing_module.get_checkpoint_train_state_filename
                                    torch.save(train_state, train_state_filename(str(checkpoint_dir)))
                                    torch.save(train_state, train_state_filename(args.save, prefix="latest"))
                                tracker = get_checkpoint_tracker_filename(args.save)
                                retain_interval = getattr(args, "save_retain_interval", None)
                                previous_iteration = 0
                                if retain_interval is not None:
                                    try:
                                        with maybe_msc.open(tracker, "r") as tracker_file:
                                            previous_iteration = int(tracker_file.read().strip())
                                    except FileNotFoundError:
                                        pass
                                with maybe_msc.open(tracker, "w") as tracker_file:
                                    tracker_file.write(str(iteration))
                                if (
                                    retain_interval is not None
                                    and 0 < previous_iteration < iteration
                                    and previous_iteration % retain_interval != 0
                                ):
                                    previous_checkpoint = Path(
                                        get_checkpoint_name(args.save, iteration=previous_iteration, return_base_dir=True),
                                    )
                                    if previous_checkpoint.is_symlink():
                                        print_rank_0(
                                            f"  skipping deleting checkpoint from iteration {previous_iteration:7d} "
                                            f"at {args.save} since it is a symbolic link",
                                        )
                                    else:
                                        threading.Thread(
                                            target=checkpointing_module._async_delete_checkpoint_impl,  # noqa: SLF001
                                            args=(args.save, previous_iteration, getattr(args, "log_progress", False)),
                                            name="native-ckpt-retention",
                                            daemon=False,
                                        ).start()
                            print_rank_0(
                                f"  [{_timestamp()}] successfully saved checkpoint from iteration {iteration:7d} to {args.save}",
                            )
                            if save_args.on_saved is not None:
                                save_args.on_saved()

                    with _checkpoint_span("nvrx.checkpoint.save_state_dict", iteration):
                        needs_rng = _RNG_STATE_KEY not in state_dict and not getattr(args, "no_save_rng", False)
                        if needs_rng or _RERUN_STATE_KEY not in state_dict:
                            state_dict = dict(state_dict)
                        if _RERUN_STATE_KEY not in state_dict:
                            state_dict[_RERUN_STATE_KEY] = get_rerun_state_machine().state_dict(
                                data_iterator=None,
                                ckpt_format="torch_dist",
                                force=True,
                            )
                        if needs_rng:
                            state_dict[_RNG_STATE_KEY] = get_rng_state(
                                "torch_dist",
                                mpu.get_tensor_model_parallel_group(),
                                mpu.get_pipeline_model_parallel_group(),
                            )
                        request = save_state_dict_checkpoint(
                            state_dict,
                            checkpoint_dir,
                            iteration,
                            async_save=getattr(args, "async_save", False),
                            verify_integrity=getattr(args, "verify_integrity", False),
                        )
                    if request is None:
                        finalize_fn()
                    else:
                        request.add_finalize_fn(finalize_fn)
                        print_rank_0(
                            f"  [{_timestamp()}] scheduled an async checkpoint save at iteration {iteration:7d} to {args.save}",
                        )
                del state_dict
        except Exception as error:
            diagnose_checkpoint_server_failure(error)
            print_rank_0(f"Error saving checkpoint at iteration {save_args.iteration}: {error}")
            raise


__all__ = [
    "CheckpointWriter",
    "NativeAsyncCallsQueue",
    "SaveCheckpointArgs",
    "init_persistent_async_worker",
    "maybe_finalize_async_save",
    "save_checkpoint",
    "save_state_dict_checkpoint",
]
