# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# ruff: noqa: INP001, S101, SLF001

from __future__ import annotations

import ast
import importlib.util
import io
import os
import pickle
import random
import shutil
import sys
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import nvrx_checkpointing.megatron as nvrx_megatron
import pytest
import torch
import torch.distributed.checkpoint as dcp
from nvrx_checkpointing import peers
from nvrx_checkpointing.megatron.mapping import ShardedObject, ShardedTensor

if TYPE_CHECKING:
    from collections.abc import Callable, Generator


def _module(name: str, **attributes: object) -> ModuleType:
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


@pytest.fixture
def save(monkeypatch: pytest.MonkeyPatch) -> Generator[ModuleType]:
    monkeypatch.delattr(peers.detect_peers, "peers", raising=False)

    state_dict_utils = _module("megatron.core.dist_checkpointing.state_dict_utils", save_preprocess=lambda state, **_kwargs: (state, {}))
    msc_utils = _module("megatron.core.msc_utils", maybe_msc=SimpleNamespace(open=open))
    rerun = _module("megatron.core.rerun_state_machine", get_rerun_state_machine=SimpleNamespace)
    core_utils = _module("megatron.core.utils", unwrap_model=lambda model: model)
    checkpointing = _module(
        "megatron.training.checkpointing",
        _build_sharded_state_dict_metadata=lambda *_args, **_kwargs: {},
        generate_state_dict=lambda *_args, **_kwargs: {},
        get_checkpoint_name=lambda *_args, **_kwargs: "checkpoint",
        get_checkpoint_tracker_filename=lambda *_args, **_kwargs: "tracker",
        get_rng_state=lambda *_args, **_kwargs: {},
        maybe_save_dataloader_state=lambda *_args, **_kwargs: None,
        project_checkpoint_policy=lambda args, checkpoint, **overrides: SimpleNamespace(**{**vars(args), **vars(checkpoint), **overrides}),
    )
    run_config = SimpleNamespace(checkpoint=SimpleNamespace(verify_integrity=False))
    global_vars = _module(
        "megatron.training.global_vars",
        get_args=SimpleNamespace,
        get_run_config=lambda: run_config,
        get_train_state=lambda: None,
    )
    training_utils = _module("megatron.training.utils", print_rank_0=lambda _message: None)
    core = _module(
        "megatron.core",
        mpu=SimpleNamespace(
            get_tensor_model_parallel_group=lambda: None,
            get_pipeline_model_parallel_group=lambda: None,
            get_data_parallel_group=lambda **_kwargs: None,
        ),
    )
    core.__path__ = []
    training = _module("megatron.training")
    training.__path__ = []
    training.checkpointing = checkpointing
    megatron = _module("megatron", core=core, training=training)
    megatron.__path__ = []
    modules = {
        "megatron": megatron,
        "megatron.core": core,
        "megatron.core.dist_checkpointing": _module("megatron.core.dist_checkpointing", validation=SimpleNamespace()),
        "megatron.core.dist_checkpointing.state_dict_utils": state_dict_utils,
        "megatron.core.msc_utils": msc_utils,
        "megatron.core.rerun_state_machine": rerun,
        "megatron.core.utils": core_utils,
        "megatron.training": training,
        "megatron.training.checkpointing": checkpointing,
        "megatron.training.global_vars": global_vars,
        "megatron.training.utils": training_utils,
        "nemo": None,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    package_dir = Path(nvrx_megatron.__path__[0])
    spec = importlib.util.spec_from_file_location("nvrx_checkpointing.megatron._save_test", package_dir / "save.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "assert_cuda_memory_unchanged", lambda _span: nullcontext())
    monkeypatch.setattr(module, "diagnose_checkpoint_server_failure", lambda _error: None)
    monkeypatch.setattr(module, "detect_peers", lambda: (peers.OrderedPeers(("localhost",), 1), 0, 1))
    yield module
    module._pending = None
    if isinstance(module._executor, ThreadPoolExecutor):
        module._executor.shutdown(wait=True)


def _queue(
    save: ModuleType,
    async_fn: Callable[[], None],
    finalize_fn: Callable[[], None] = lambda: None,
) -> None:
    save._executor = ThreadPoolExecutor(max_workers=1)
    future = save._executor.submit(async_fn)
    save._pending = save._PendingSave(future, finalize_fns=[finalize_fn])


def _writer_for(save: ModuleType) -> object:
    writer = getattr(save.save_state_dict_checkpoint, "writer", None)
    if writer is None:
        writer = save.CheckpointWriter(0)
        save.save_state_dict_checkpoint.writer = writer
    return writer


def _save_args(save: ModuleType, *args: object, **kwargs: object) -> object:
    return save.SaveCheckpointArgs(*args, **kwargs)


def _submit_state(save: ModuleType, state: dict, directory: Path, **kwargs: object) -> Future[None]:
    snapshot_id = kwargs.pop("snapshot_id", (_writer_for(save).snapshot_id or 0) + 1)
    request = save.save_state_dict_checkpoint(state, directory, snapshot_id, async_save=True, **kwargs)
    assert request is save._pending
    return request.future


def _save_iteration(save: ModuleType, iteration: int, **kwargs: object) -> None:
    save.save_checkpoint(_save_args(save, iteration, object(), None, None, 0, **kwargs))


def _record_tracker(save: ModuleType, monkeypatch: pytest.MonkeyPatch, events: list, event: object) -> None:
    @contextmanager
    def tracker(_path: Path, mode: str) -> Generator[io.StringIO]:
        assert mode == "w"
        yield io.StringIO()
        events.append(event)

    monkeypatch.setattr(save, "maybe_msc", SimpleNamespace(open=tracker))


def _mock_registration(save: ModuleType, root: object) -> None:
    root.session_id = 123
    root.globalRank = 0
    root.globalWorldSize = 1
    root.register_state_dict = lambda _state: None
    writer = _writer_for(save)
    writer.root = root
    writer.snapshot_id = 39


def _complete_future(future: Future[None], fn: Callable[..., None], *args: object) -> Future[None]:
    try:
        future.set_result(fn(*args))
    except RuntimeError as error:
        future.set_exception(error)
    return future


@pytest.fixture
def retention(
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Generator[SimpleNamespace]:
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.write_text("100")
    args = SimpleNamespace(
        rank=0,
        save=tmp_path,
        save_retain_interval=10000,
        log_progress=True,
        use_distributed_optimizer=False,
        async_save=False,
    )
    deleted: list[tuple[int, str, bool]] = []
    threads: list[threading.Thread] = []
    thread_type = threading.Thread

    def checkpoint_name(directory: Path, iteration: int, **_kwargs: object) -> Path:
        return directory / f"iter_{iteration:07d}"

    def delete(directory: Path, iteration: int, log_progress: bool) -> None:
        deleted.append((iteration, tracker.read_text(), log_progress))
        shutil.rmtree(checkpoint_name(directory, iteration))

    def start_thread(**kwargs: object) -> threading.Thread:
        thread = thread_type(**kwargs)
        threads.append(thread)
        return thread

    def wait() -> None:
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()

    state_save = save.save_state_dict_checkpoint
    monkeypatch.setattr(save, "get_args", lambda: args)
    monkeypatch.setattr(save, "get_rerun_state_machine", lambda: SimpleNamespace(state_dict=lambda **_kwargs: {}))
    monkeypatch.setattr(save, "save_state_dict_checkpoint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save, "get_checkpoint_name", checkpoint_name)
    monkeypatch.setattr(save, "get_checkpoint_tracker_filename", lambda _directory: tracker)
    monkeypatch.setattr(save.checkpointing_module, "_async_delete_checkpoint_impl", delete, raising=False)
    monkeypatch.setattr(save.threading, "Thread", start_thread)
    for iteration in (20, 80, 100, 120):
        checkpoint_name(tmp_path, iteration).mkdir()
    yield SimpleNamespace(
        args=args,
        tracker=tracker,
        deleted=deleted,
        threads=threads,
        wait=wait,
        checkpoint=checkpoint_name,
        state_save=state_save,
    )
    wait()


@pytest.mark.parametrize("async_save", [False, True])
def test_save_releases_temporary_state_before_cuda_memory_check(
    save: ModuleType,
    retention: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    async_save: bool,
) -> None:
    retention.args.async_save = async_save
    retention.args.save_retain_interval = None
    padding_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    durability: Future[None] = Future()
    request = save._PendingSave(durability)
    events = []

    def generate_state(*_args: object, **_kwargs: object) -> dict:
        padding = torch.empty(384, dtype=torch.float32)
        padding_refs.append(weakref.ref(padding))
        return {"optimizer": {"padding": padding}}

    def stage(state: dict, *_args: object, async_save: bool, **_kwargs: object) -> object | None:
        assert padding_refs[0]() is state["optimizer"]["padding"]
        events.append("staged")
        if async_save:
            save._pending = request
            return request
        durability.set_result(None)
        return None

    @contextmanager
    def check_memory(_span: object) -> Generator[None]:
        yield
        assert padding_refs[0]() is None
        assert durability.done() == (not async_save)
        if async_save:
            assert len(request.finalize_fns) == 1
        events.append("memory_checked")

    monkeypatch.setattr(save, "generate_state_dict", generate_state)
    monkeypatch.setattr(save, "save_state_dict_checkpoint", stage)
    monkeypatch.setattr(save, "assert_cuda_memory_unchanged", check_memory)

    _save_iteration(save, 120)

    assert events == ["staged", "memory_checked"]
    if async_save:
        assert retention.tracker.read_text() == "100"
        durability.set_result(None)
        save.maybe_finalize_async_save(blocking=True)
    assert retention.tracker.read_text() == "120"


@pytest.mark.parametrize("initialized", [True, False])
def test_retention_deletes_only_previous_tracked_checkpoint_after_publication(
    save: ModuleType,
    retention: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    initialized: bool,
) -> None:
    monkeypatch.setattr(save.torch.distributed, "is_initialized", lambda: initialized)
    if not initialized:
        monkeypatch.setattr(save.torch.distributed, "get_rank", lambda: pytest.fail("uninitialized process has no rank"))

    _save_iteration(save, 120)
    retention.wait()

    assert retention.tracker.read_text() == "120"
    assert retention.deleted == [(100, "120", True)]
    assert not retention.checkpoint(retention.args.save, 100).exists()
    assert all(retention.checkpoint(retention.args.save, iteration).is_dir() for iteration in (20, 80, 120))
    assert all(not thread.daemon for thread in retention.threads)


@pytest.mark.parametrize(
    ("previous", "current"),
    [(0, 20), (10000, 10020), (120, 120), (140, 120)],
)
def test_retention_preserves_milestones_and_nonolder_checkpoints(
    save: ModuleType,
    retention: SimpleNamespace,
    previous: int,
    current: int,
) -> None:
    retention.tracker.write_text(str(previous))

    _save_iteration(save, current)
    retention.wait()

    assert retention.tracker.read_text() == str(current)
    assert retention.deleted == []
    assert retention.threads == []


def test_retention_first_checkpoint_has_no_previous_checkpoint(
    save: ModuleType,
    retention: SimpleNamespace,
) -> None:
    retention.tracker.unlink()

    _save_iteration(save, 120)
    retention.wait()

    assert retention.tracker.read_text() == "120"
    assert retention.deleted == []


@pytest.mark.parametrize("explicit", [True, False])
def test_disabled_retention_does_not_read_previous_tracker(
    save: ModuleType,
    retention: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    if explicit:
        retention.args.save_retain_interval = None
    else:
        del retention.args.save_retain_interval
    retention.tracker.write_text("release")

    def write_only(path: Path, mode: str):  # noqa: ANN202
        assert mode == "w"
        return path.open(mode)

    monkeypatch.setattr(save.maybe_msc, "open", write_only)

    _save_iteration(save, 120)
    retention.wait()

    assert retention.tracker.read_text() == "120"
    assert retention.deleted == []
    assert retention.checkpoint(retention.args.save, 100).is_dir()


def test_retention_preserves_symlinked_previous_checkpoint(
    save: ModuleType,
    retention: SimpleNamespace,
    tmp_path: Path,
) -> None:
    previous = retention.checkpoint(retention.args.save, 100)
    previous.rmdir()
    target = tmp_path / "retained-external-checkpoint"
    target.mkdir()
    previous.symlink_to(target, target_is_directory=True)

    _save_iteration(save, 120)
    retention.wait()

    assert retention.tracker.read_text() == "120"
    assert previous.is_symlink()
    assert target.is_dir()
    assert retention.deleted == []


def test_nonzero_global_rank_does_not_publish_or_delete_checkpoints(
    save: ModuleType,
    retention: SimpleNamespace,
) -> None:
    retention.args.rank = 4
    _save_iteration(save, 120)
    retention.wait()

    assert retention.tracker.read_text() == "100"
    assert retention.deleted == []


def test_retention_does_not_delete_when_tracker_publication_fails(
    save: ModuleType,
    retention: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_write(path: Path, mode: str):  # noqa: ANN202
        if mode == "w":
            raise OSError("tracker publication failed")
        return path.open(mode)

    monkeypatch.setattr(save.maybe_msc, "open", fail_write)

    with pytest.raises(OSError, match="tracker publication failed"):
        _save_iteration(save, 120)
    retention.wait()

    assert retention.tracker.read_text() == "100"
    assert retention.checkpoint(retention.args.save, 100).is_dir()
    assert retention.deleted == []


def _complete_async_retention_save(
    save: ModuleType,
    retention: SimpleNamespace,
    future: Future[None],
    wait: tuple[Callable[..., None], tuple[object, ...]],
    failure: bool,
) -> None:
    save.maybe_finalize_async_save()
    assert retention.tracker.read_text() == "100"
    assert retention.deleted == []
    fn, args = wait
    _complete_future(future, fn, *args)
    if failure:
        with pytest.raises(RuntimeError, match="failed during background execution"):
            save.maybe_finalize_async_save()
    else:
        save.maybe_finalize_async_save()


@pytest.mark.parametrize("async_save", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_retention_waits_for_successful_durable_completion(
    save: ModuleType,
    retention: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    async_save: bool,
    failure: bool,
) -> None:
    monkeypatch.setattr(save, "save_state_dict_checkpoint", retention.state_save)
    future: Future[None] = Future()
    waits: list[tuple[Callable[..., None], tuple[object, ...]]] = []
    retention.args.async_save = async_save
    retention.args.use_distributed_optimizer = False
    callbacks = []
    save_args = _save_args(save, 120, object(), None, None, 0, on_saved=lambda: callbacks.append(retention.tracker.read_text()))

    class Root:
        startedAt = 0  # noqa: N815

        @staticmethod
        def finalize_registry() -> None:
            return

        @staticmethod
        def save_async(_iteration: int, _checkpoint_dir: Path) -> None:
            assert retention.tracker.read_text() == "100"

        @staticmethod
        def wait_for_async_completion() -> None:
            assert retention.tracker.read_text() == "100"

    class ManualExecutor:
        @staticmethod
        def submit(fn: Callable[..., None], *args: object) -> Future[None]:
            waits.append((fn, args))
            return future if async_save else _complete_future(future, fn, *args)

    def wait_for_finalize(_session: int, _iteration: int) -> None:
        assert retention.tracker.read_text() == "100"
        assert retention.checkpoint(retention.args.save, 100).is_dir()
        if failure:
            raise RuntimeError("checkpoint durability failed")

    monkeypatch.setattr(save, "get_args", lambda: retention.args)
    monkeypatch.setattr(save, "get_rng_state", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(save, "get_rerun_state_machine", lambda: SimpleNamespace(state_dict=lambda **_kwargs: {}))
    monkeypatch.setattr(save, "generate_state_dict", lambda *_args, **_kwargs: {})
    _mock_registration(save, Root())
    monkeypatch.setattr(save, "_executor", ManualExecutor())
    monkeypatch.setattr(save.checkpoint, "wait_for_ckpt_finalize", wait_for_finalize)

    if not async_save and failure:
        with pytest.raises(RuntimeError, match="failed during background execution") as raised:
            save.save_checkpoint(save_args)
        assert str(raised.value.__cause__) == "checkpoint durability failed"
    else:
        save.save_checkpoint(save_args)
    if async_save:
        _complete_async_retention_save(save, retention, future, waits.pop(), failure)
    retention.wait()

    if failure:
        assert callbacks == []
        assert retention.tracker.read_text() == "100"
        assert retention.checkpoint(retention.args.save, 100).is_dir()
        assert retention.deleted == []
    else:
        assert callbacks == ["120"]
        assert retention.tracker.read_text() == "120"
        assert not retention.checkpoint(retention.args.save, 100).exists()
        assert retention.deleted == [(100, "120", True)]


def test_save_checkpoint_diagnoses_errors_inside_telemetry(save: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    events = []
    original_error = ValueError("state generation failed")
    save_span = object()

    @contextmanager
    def checkpoint_span(name: str, _iteration: int) -> Generator[object]:
        events.append(("begin", name))
        try:
            yield save_span
        finally:
            events.append(("end", name))

    @contextmanager
    def cuda_memory(span: object) -> Generator[None]:
        assert span is save_span
        events.append("memory begin")
        try:
            yield
        finally:
            events.append("memory end")

    def get_args() -> None:
        raise original_error

    monkeypatch.setattr(save, "_checkpoint_span", checkpoint_span)
    monkeypatch.setattr(save, "assert_cuda_memory_unchanged", cuda_memory)
    monkeypatch.setattr(save, "get_args", get_args)
    monkeypatch.setattr(save, "diagnose_checkpoint_server_failure", lambda error: events.append(("diagnose", error)))
    monkeypatch.setattr(save, "print_rank_0", lambda message: events.append(("log", message)))

    with pytest.raises(ValueError, match="state generation failed") as raised:
        _save_iteration(save, 125)

    assert raised.value is original_error
    assert events[0] == ("begin", "nvrx.checkpoint.save")
    assert events[1] == "memory begin"
    assert events[-4:] == [
        "memory end",
        ("diagnose", original_error),
        ("log", "Error saving checkpoint at iteration 125: state generation failed"),
        ("end", "nvrx.checkpoint.save"),
    ]


@pytest.mark.parametrize("rank", [0, 4])
def test_save_callback_runs_after_publication_on_every_rank(
    save: ModuleType,
    retention: SimpleNamespace,
    rank: int,
) -> None:
    retention.args.rank = rank
    callbacks = []

    _save_iteration(save, 120, on_saved=lambda: callbacks.append(retention.tracker.read_text()))
    retention.wait()

    assert callbacks == ["120" if rank == 0 else "100"]


def test_save_writes_to_the_requested_directory(
    save: ModuleType,
    retention: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    converted = tmp_path / "converted"
    converted.mkdir()
    directories = []
    monkeypatch.setattr(save, "save_state_dict_checkpoint", lambda _state, directory, *_args, **_kwargs: directories.append(directory))
    monkeypatch.setattr(save, "get_checkpoint_tracker_filename", lambda directory: Path(directory) / retention.tracker.name)

    _save_iteration(save, 120, output_directory=converted)

    assert directories == [converted / "iter_0000120"]
    assert (converted / retention.tracker.name).read_text() == "120"
    assert retention.tracker.read_text() == "100"


def test_checkpoint_span_preserves_names_and_attributes(save: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, dict[str, object]]] = []

    def managed_span(scope: str, name: str, **attributes: object) -> nullcontext[None]:
        calls.append((scope, name, attributes))
        return nullcontext()

    monkeypatch.setattr(save, "managed_span", managed_span)

    with save._checkpoint_span("nvrx.checkpoint.save", 42):
        pass

    assert calls == [
        (
            "checkpoint",
            "nvrx.checkpoint.save",
            {"is_goodput_span": True, "megatron.iteration": 42, "nvrx.snapshot_id": 42},
        ),
    ]


def test_native_async_save_runs_and_finalizes_off_thread(save: ModuleType) -> None:
    events: list[str] = []
    background_thread: list[int] = []

    def async_fn() -> None:
        background_thread.append(threading.get_ident())
        events.append("background")

    _queue(save, async_fn, lambda: events.append("finalize"))
    save.maybe_finalize_async_save(blocking=True, terminate=True)

    assert events == ["background", "finalize"]
    assert background_thread != [threading.get_ident()]


def test_next_save_waits_for_previous_save_to_finalize(save: ModuleType) -> None:
    previous_started = threading.Event()
    release_previous = threading.Event()
    events: list[str] = []

    def previous_save() -> None:
        previous_started.set()
        if not release_previous.wait(timeout=5):
            raise TimeoutError("test did not release previous save")
        events.append("previous durable")

    _queue(save, previous_save, lambda: events.append("previous finalized"))
    assert previous_started.wait(timeout=1)

    waiter = threading.Thread(target=save.maybe_finalize_async_save, kwargs={"blocking": True})
    waiter.start()
    try:
        waiter.join(timeout=0.05)
        assert waiter.is_alive()
        release_previous.set()
        waiter.join(timeout=1)
        assert not waiter.is_alive()
        assert events == ["previous durable", "previous finalized"]
    finally:
        release_previous.set()
        waiter.join(timeout=1)


def test_native_async_save_propagates_background_failure(save: ModuleType) -> None:
    def fail() -> None:
        raise ValueError("write failed")

    _queue(save, fail)
    with pytest.raises(RuntimeError, match="failed during background execution") as error:
        save.maybe_finalize_async_save(blocking=True)

    assert isinstance(error.value.__cause__, ValueError)


def test_async_finalize_wait_starts_after_client_send(
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []

    class Root:
        startedAt = 0  # noqa: N815

        @staticmethod
        def finalize_registry() -> None:
            return

        def save_async(self, _iteration: int, _checkpoint_dir: Path) -> None:
            events.append("save_async")

        def wait_for_async_completion(self) -> None:
            events.append("client_send_complete")

    class ImmediateExecutor:
        @staticmethod
        def submit(fn: Callable[..., None], *args: object) -> Future[None]:
            events.append("submit_finalize_wait")
            future: Future[None] = Future()
            future.set_result(fn(*args))
            return future

    args = SimpleNamespace(rank=0, use_distributed_optimizer=False, async_save=True, save=tmp_path)
    save_args = _save_args(
        save,
        iteration=40,
        model=object(),
        optimizer=None,
        opt_param_scheduler=None,
        num_floating_point_operations_so_far=0,
    )
    monkeypatch.setattr(save, "get_args", lambda: args)
    monkeypatch.setattr(save, "get_rng_state", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(save, "get_rerun_state_machine", lambda: SimpleNamespace(state_dict=lambda **_kwargs: {}))
    monkeypatch.setattr(save, "generate_state_dict", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(save, "get_checkpoint_name", lambda *_args, **_kwargs: tmp_path / "iter_0000040")
    _mock_registration(save, Root())
    monkeypatch.setattr(save, "_executor", ImmediateExecutor())
    monkeypatch.setattr(
        save.checkpoint,
        "wait_for_ckpt_finalize",
        lambda _session, _iteration: events.append("wait_for_finalize"),
    )

    save.save_checkpoint(save_args)

    assert events == ["save_async", "client_send_complete", "submit_finalize_wait", "wait_for_finalize"]


def test_async_finalize_publishes_inside_its_iteration_span(
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []

    class Root:
        startedAt = 0  # noqa: N815

        @staticmethod
        def finalize_registry() -> None:
            return

        @staticmethod
        def save_async(_iteration: int, _checkpoint_dir: Path) -> None:
            return

        @staticmethod
        def wait_for_async_completion() -> None:
            return

    class ImmediateExecutor:
        @staticmethod
        def submit(fn: Callable[..., None], *args: object) -> Future[None]:
            future: Future[None] = Future()
            future.set_result(fn(*args))
            return future

    @contextmanager
    def managed_span(_scope: str, name: str, **attributes: object) -> Generator[None]:
        events.append(f"enter {name} {attributes['megatron.iteration']} {attributes['nvrx.snapshot_id']}")
        yield
        events.append(f"exit {name}")

    args = SimpleNamespace(rank=0, use_distributed_optimizer=False, async_save=True, save=tmp_path)
    save_args = _save_args(save, 40, object(), None, None, 0)
    monkeypatch.setattr(save, "get_args", lambda: args)
    monkeypatch.setattr(save, "get_rng_state", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(save, "get_rerun_state_machine", lambda: SimpleNamespace(state_dict=lambda **_kwargs: {}))
    monkeypatch.setattr(save, "generate_state_dict", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(save, "get_checkpoint_name", lambda *_args, **_kwargs: tmp_path / "iter_0000040")
    _mock_registration(save, Root())
    monkeypatch.setattr(save, "_executor", ImmediateExecutor())
    _record_tracker(save, monkeypatch, events, "publish 40")
    monkeypatch.setattr(save.checkpoint, "wait_for_ckpt_finalize", lambda _session, _iteration: None)
    save.save_checkpoint(save_args)
    monkeypatch.setattr(save, "managed_span", managed_span)

    save.maybe_finalize_async_save(blocking=True)

    assert events == ["enter nvrx.checkpoint.finalize 40 40", "publish 40", "exit nvrx.checkpoint.finalize"]


@pytest.mark.parametrize("async_save", [False, True])
def test_save_publishes_training_state_after_durability(
    save: ModuleType,
    retention: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    async_save: bool,
) -> None:
    @dataclass
    class TrainState:
        iteration: int = 35
        consumed_train_samples: int = 216
        num_floating_point_operations_so_far: int = 20
        release: bool = True

        def state_dict(self) -> dict:
            return dict(vars(self))

    state = TrainState()
    files = [retention.checkpoint(retention.args.save, 120) / "train_state.pt", retention.args.save / "latest_train_state.pt"]
    durability: Future[None] = Future()

    def stage(*_args: object, async_save: bool, **_kwargs: object) -> object | None:
        assert not any(path.exists() for path in files)
        if not async_save:
            return None
        save._pending = save._PendingSave(durability)
        return save._pending

    retention.args.async_save = async_save
    monkeypatch.setattr(save.global_vars, "get_train_state", lambda: state)
    monkeypatch.setattr(save, "save_state_dict_checkpoint", stage)
    monkeypatch.setattr(
        save.checkpointing_module,
        "get_checkpoint_train_state_filename",
        lambda directory, prefix=None: Path(directory) / ("latest_train_state.pt" if prefix else "train_state.pt"),
        raising=False,
    )

    save.save_checkpoint(_save_args(save, 120, object(), None, None, 50))

    assert state == TrainState()
    if async_save:
        assert not any(path.exists() for path in files)
        state.consumed_train_samples += 32
        durability.set_result(None)
        save.maybe_finalize_async_save(blocking=True)
    expected = {"iteration": 120, "consumed_train_samples": 216, "num_floating_point_operations_so_far": 50, "release": False}
    assert [torch.load(path) for path in files] == [expected, expected]


@pytest.mark.parametrize("async_save", [False, True])
@pytest.mark.parametrize("failure", ["checkpoint shard write failed: Input/output error", "checkpoint finalize timed out"])
def test_finalize_failure_preserves_tracker_and_prevents_success(
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    async_save: bool,
    failure: str,
) -> None:
    messages: list[str] = []
    deleted: list[tuple[object, ...]] = []
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.write_text("30")
    previous = tmp_path / "iter_0000030"
    previous.mkdir()
    previous_payload = previous / "checkpoint"
    previous_payload.write_text("last successful checkpoint")
    finalize_error = RuntimeError(failure)

    class Root:
        startedAt = 0  # noqa: N815

        @staticmethod
        def finalize_registry() -> None:
            return

        @staticmethod
        def save_async(_iteration: int, _checkpoint_dir: Path) -> None:
            return

        @staticmethod
        def wait_for_async_completion() -> None:
            return

    def fail_finalize(session: int, iteration: int) -> None:
        assert (session, iteration) == (123, 40)
        raise finalize_error

    args = SimpleNamespace(rank=0, use_distributed_optimizer=False, async_save=async_save, save=tmp_path, save_retain_interval=10000)
    save_args = _save_args(
        save,
        iteration=40,
        model=object(),
        optimizer=None,
        opt_param_scheduler=None,
        num_floating_point_operations_so_far=0,
    )
    monkeypatch.setattr(save, "get_args", lambda: args)
    monkeypatch.setattr(save, "get_rerun_state_machine", lambda: SimpleNamespace(state_dict=lambda **_kwargs: {}))
    monkeypatch.setattr(save, "get_checkpoint_name", lambda *_args, **_kwargs: tmp_path / "iter_0000040")
    monkeypatch.setattr(save, "get_checkpoint_tracker_filename", lambda _path: tracker)
    monkeypatch.setattr(save, "maybe_msc", SimpleNamespace(open=Path.open))
    _mock_registration(save, Root())
    monkeypatch.setattr(save, "print_rank_0", messages.append)
    monkeypatch.setattr(save.checkpoint, "wait_for_ckpt_finalize", fail_finalize)
    monkeypatch.setattr(save.checkpointing_module, "_async_delete_checkpoint_impl", lambda *args: deleted.append(args), raising=False)

    if async_save:
        save.save_checkpoint(save_args)
        with pytest.raises(RuntimeError) as error:
            save.maybe_finalize_async_save(blocking=True)
        assert error.value.__cause__ is finalize_error
    else:
        with pytest.raises(RuntimeError) as error:
            save.save_checkpoint(save_args)
        assert error.value.__cause__ is finalize_error
    assert tracker.read_text() == "30"
    assert previous_payload.read_text() == "last successful checkpoint"
    assert deleted == []
    assert not any("successfully saved checkpoint" in message for message in messages)


@pytest.mark.parametrize(
    ("dp_gtp_remat_group", "expected_dp_group"),
    [("dp-gtp-remat", "dp-gtp-remat"), (None, "dp")],
)
@pytest.mark.parametrize("initialized", [False, True])
def test_dataloader_state_is_saved_before_snapshot_submission(  # noqa: PLR0913, PLR0917
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dp_gtp_remat_group: str | None,
    expected_dp_group: str,
    initialized: bool,
) -> None:
    events: list[object] = []

    class Root:
        startedAt = 0  # noqa: N815

        def finalize_registry(self) -> None:
            events.append("finalize_registry")

        def save_async(self, _iteration: int, _checkpoint_dir: Path) -> None:
            events.append("save_async")

        def wait_for_async_completion(self) -> None:
            events.append("client_send_complete")

    def current_dataloader_state(  # noqa: PLR0913
        iterator: object,
        iteration: int,
        save_path: object,
        *,
        tp_group: object = None,
        pp_group: object = None,
        dp_group: object = None,
        cp_group: object = None,
    ) -> None:
        groups = {"tp_group": tp_group, "pp_group": pp_group, "dp_group": dp_group, "cp_group": cp_group}
        events.append(("dataloader_state", iterator, iteration, save_path, groups))

    args = SimpleNamespace(rank=0, use_distributed_optimizer=False, async_save=False, save=tmp_path, dataloader_save=tmp_path)
    save_args = _save_args(
        save,
        iteration=20,
        model=object(),
        optimizer=None,
        opt_param_scheduler=None,
        num_floating_point_operations_so_far=0,
        train_data_iterator="iterator",
        tp_group="tp",
        pp_group="pp",
        dp_group="dp",
        dp_gtp_remat_group=dp_gtp_remat_group,
        cp_group="cp",
    )
    monkeypatch.setattr(save, "get_args", lambda: args)
    monkeypatch.setattr(save, "get_rng_state", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(save, "get_rerun_state_machine", lambda: SimpleNamespace(state_dict=lambda **_kwargs: {}))
    monkeypatch.setattr(save, "generate_state_dict", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(save, "get_checkpoint_name", lambda *_args, **_kwargs: tmp_path / "iter_0000020")
    monkeypatch.setattr(save, "maybe_save_dataloader_state", current_dataloader_state)
    root = Root()

    root.session_id = 123
    root.globalRank = 0
    root.globalWorldSize = 1
    root.register_state_dict = lambda _state: events.append("register")
    checkpoint_writer = _writer_for(save)
    checkpoint_writer.root = root
    if initialized:
        checkpoint_writer.snapshot_id = 19
    public_save = save.save_state_dict_checkpoint

    def submit(state: dict, directory: Path, snapshot_id: int, **kwargs: object) -> object:
        return public_save(state, directory, snapshot_id, **kwargs)

    monkeypatch.setattr(save, "save_state_dict_checkpoint", submit)
    submit.writer = checkpoint_writer
    _record_tracker(save, monkeypatch, events, "tracker")
    monkeypatch.setattr(
        save.checkpoint,
        "wait_for_ckpt_finalize",
        lambda _session, _iteration: events.append("wait_for_finalize"),
    )

    save.save_checkpoint(save_args)

    expected_groups = {"tp_group": "tp", "pp_group": "pp", "dp_group": expected_dp_group, "cp_group": "cp"}
    assert events == [
        (
            "dataloader_state",
            "iterator",
            20,
            tmp_path,
            expected_groups,
        ),
        "register",
        *([] if initialized else ["finalize_registry", "client_send_complete"]),
        "save_async",
        "client_send_complete",
        "wait_for_finalize",
        "tracker",
    ]


def test_common_state_serialization_uses_each_save_values(
    save: ModuleType,
    writer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payloads = iter((b"a" * 100, b"b" * 100, b"c" * 100))
    monkeypatch.setattr(save.torch, "save", lambda _value, buffer: buffer.write(next(payloads)))
    state = {"rerun_state_machine": "rerun handler"}

    for iteration in range(3):
        _submit_state(save, state, tmp_path / str(iteration)).result(timeout=5)

    actual = [state[save._DCP_COMMON_STATE_KEY] for state in writer.roots[0].states]
    assert actual == [b"a" * 100, b"b" * 100, b"c" * 100]


@pytest.fixture
def writer(save: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Generator[SimpleNamespace]:
    events = []
    roots = []
    released = threading.Event()
    released.set()
    started = threading.Event()

    class Root:
        def __init__(self, session: int, rank: int, world_size: int, **peers: object) -> None:
            self.identity = session, rank, world_size, peers
            self.session_id = session
            self.globalRank = rank
            self.globalWorldSize = world_size
            self.states = []
            roots.append(self)

        def register_state_dict(self, state: dict) -> None:
            self.states.append(state)
            events.append("register")

        def finalize_registry(self) -> None:
            events.append("finalize")

        def save_async(self, snapshot: int, directory: Path) -> None:
            events.append(("save", snapshot, directory))

        def wait_for_async_completion(self) -> None:
            events.append("staged")

    def durable(session: int, snapshot: int) -> None:
        assert "staged" in events
        events.append(("durable", session, snapshot))
        started.set()
        assert released.wait(5)

    monkeypatch.setattr(save, "checkpoint", SimpleNamespace(model_state=SimpleNamespace(create_root=Root), wait_for_ckpt_finalize=durable))
    yield SimpleNamespace(roots=roots, events=events, release=released, started=started)
    released.set()


def test_state_dict_save_initializes_one_owner_and_uses_caller_snapshot_ids(
    save: ModuleType,
    writer: SimpleNamespace,
    tmp_path: Path,
) -> None:
    state = {"weight": ShardedTensor.from_rank_offsets("weight", torch.ones(4))}
    snapshot_ids = (0, 7, 11)
    for snapshot_id in snapshot_ids:
        save.save_state_dict_checkpoint(state, tmp_path / str(snapshot_id), snapshot_id)

    assert len(writer.roots) == 1
    assert _writer_for(save).root is writer.roots[0]
    assert _writer_for(save).snapshot_id == snapshot_ids[-1]
    assert writer.events.count("finalize") == 1
    assert [event[1] for event in writer.events if isinstance(event, tuple) and event[0] == "save"] == [0, 7, 11]
    assert writer.roots[0].identity == (0, 0, 1, {"peers": ["localhost"], "ranks_per_peer": 1})


def test_state_dict_save_retries_failed_owner_initialization(
    save: ModuleType,
    writer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    constructor = save.CheckpointWriter

    def fail(_session_id: int) -> None:
        raise OSError("writer allocation failed")

    monkeypatch.setattr(save, "CheckpointWriter", fail)
    with pytest.raises(OSError, match="writer allocation failed"):
        save.save_state_dict_checkpoint({}, tmp_path, 0)
    assert not hasattr(save.save_state_dict_checkpoint, "writer")
    assert writer.roots == []

    monkeypatch.setattr(save, "CheckpointWriter", constructor)
    save.save_state_dict_checkpoint({}, tmp_path, 0)
    assert len(writer.roots) == 1


@pytest.mark.parametrize("async_save", [False, True])
def test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api(
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    async_save: bool,
) -> None:
    args = SimpleNamespace(rank=0, save=tmp_path, use_distributed_optimizer=False, async_save=async_save, verify_integrity=False)
    save_args = _save_args(save, 40, object(), "optimizer", "scheduler", 99, train_data_iterator="loader")
    rng = {"cpu": "rng state"}
    rerun = {"counter": "rerun state"}
    payload = {"model": {"weight": torch.ones(2)}, "optimizer": {"step": 40}, "rng_state": rng, "rerun_state_machine": rerun}
    events = []
    future: Future[None] = Future()

    def generate(*values: object, **kwargs: object) -> dict:
        assert values == (args, save_args.model, "optimizer", "scheduler", rng)
        assert kwargs["rerun_state"] is rerun
        assert kwargs["iteration"] == save_args.iteration
        return payload

    def save_state(state: dict, directory: Path, snapshot_id: int, **kwargs: object) -> object:
        assert state is payload
        assert directory == tmp_path / "iter_0000040"
        assert snapshot_id == save_args.iteration
        assert kwargs == {"async_save": async_save, "verify_integrity": False}
        events.append("shared API")
        if async_save:
            save._pending = request = save._PendingSave(future)
            return request
        return None

    monkeypatch.setattr(save, "get_args", lambda: args)
    monkeypatch.setattr(save, "get_rng_state", lambda *_args, **_kwargs: rng)
    monkeypatch.setattr(save, "get_rerun_state_machine", lambda: SimpleNamespace(state_dict=lambda **_kwargs: rerun))
    monkeypatch.setattr(save, "generate_state_dict", generate)
    monkeypatch.setattr(save, "_build_sharded_state_dict_metadata", lambda *_args, **_kwargs: {"dp_cp_group": "group", "version": 3})
    monkeypatch.setattr(save, "get_checkpoint_name", lambda *_args, **_kwargs: tmp_path / "iter_0000040")
    monkeypatch.setattr(save, "maybe_save_dataloader_state", lambda *_args, **_kwargs: events.append("loader"))
    _record_tracker(save, monkeypatch, events, "published")
    monkeypatch.setattr(save, "save_state_dict_checkpoint", save_state)

    save.save_checkpoint(save_args)

    assert payload["num_floating_point_operations_so_far"] == save_args.num_floating_point_operations_so_far
    assert payload["content_metadata"] == {"version": 3}
    expected = ["loader", "shared API"]
    if async_save:
        assert events == expected
        save.maybe_finalize_async_save()
        assert events == expected
        future.set_result(None)
        save.maybe_finalize_async_save(blocking=True)
    assert events == [*expected, "published"]
    assert save._pending is None


@pytest.mark.parametrize("omitted", [None, {}], ids=["disabled", "empty"])
def test_legacy_save_completes_omitted_runtime_state_after_loader_sidecar(
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    omitted: object,
) -> None:
    args = SimpleNamespace(rank=0, save=tmp_path, use_distributed_optimizer=False, async_save=False, no_save_rng=False)
    generated = {"args": args, "model": "model state"}
    marker = []
    events = []
    rng_calls = []
    rerun_calls = []
    captured = []

    def rng(*values: object, **kwargs: object) -> object:
        rng_calls.append((values, kwargs))
        events.append("rng")
        return {"loader_marker": list(marker)} if marker else omitted

    def rerun(**kwargs: object) -> object:
        rerun_calls.append(kwargs)
        events.append("forced rerun" if kwargs.get("force") else "rerun")
        return {"loader_marker": list(marker)} if kwargs.get("force") else omitted

    def generate(*values: object, **kwargs: object) -> dict:
        assert not values[4]
        assert not kwargs["rerun_state"]
        events.append("generate")
        return generated

    def loader(*_args: object, **_kwargs: object) -> None:
        marker.append("sidecar captured")
        events.append("loader")

    iteration = 8

    def save_state(state: dict, _directory: Path, snapshot_id: int, *, async_save: bool, verify_integrity: bool) -> None:
        assert not async_save
        assert not verify_integrity
        assert snapshot_id == iteration
        captured.append(state)
        events.append("shared API")

    monkeypatch.setattr(save, "get_args", lambda: args)
    monkeypatch.setattr(save, "get_rng_state", rng)
    monkeypatch.setattr(save, "get_rerun_state_machine", lambda: SimpleNamespace(state_dict=rerun))
    monkeypatch.setattr(save, "generate_state_dict", generate)
    monkeypatch.setattr(save, "maybe_save_dataloader_state", loader)
    monkeypatch.setattr(save, "save_state_dict_checkpoint", save_state)
    _record_tracker(save, monkeypatch, events, "published")

    save.save_checkpoint(_save_args(save, 8, "model", None, None, 0, train_data_iterator="loader"))

    assert events == ["rng", "rerun", "generate", "loader", "forced rerun", "rng", "shared API", "published"]
    assert rerun_calls == [
        {"data_iterator": "loader", "ckpt_format": "torch_dist"},
        {"data_iterator": None, "ckpt_format": "torch_dist", "force": True},
    ]
    assert len(rng_calls) == len(rerun_calls)
    assert rng_calls[1] == (("torch_dist", None, None), {})
    assert captured[0]["rng_state"] == captured[0]["rerun_state_machine"] == {"loader_marker": ["sidecar captured"]}
    assert "rng_state" not in generated
    assert "rerun_state_machine" not in generated


def test_shared_submit_stages_then_returns_only_a_durability_future(
    save: ModuleType,
    writer: SimpleNamespace,
    tmp_path: Path,
) -> None:
    writer.release.clear()
    future = _submit_state(save, {"iteration": 0}, tmp_path / "exact-directory")

    assert isinstance(future, Future)
    assert writer.started.wait(5)
    assert not future.done()
    assert save._pending.future is future
    assert writer.events[:5] == ["register", "finalize", "staged", ("save", 1, tmp_path / "exact-directory"), "staged"]
    writer.release.set()
    future.result(timeout=5)
    save.maybe_finalize_async_save(blocking=True)
    assert save._pending is None


def test_shared_submit_preserves_complete_common_state_without_training_globals(
    save: ModuleType,
    writer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state = {"model": {"weight": "tensor"}, "iteration": 0, "optimizer": {"param_groups": []}}
    metadata = {"distrib_optim_sharding_type": "fully_sharded_model_space"}
    captured = []

    def preprocess(value: dict, **_kwargs: object) -> tuple[dict, dict]:
        captured.append(value)
        return {"model": value["model"]}, {key: item for key, item in value.items() if key != "model"}

    monkeypatch.setattr(save, "save_preprocess", preprocess)
    for name in ["get_args", "get_rng_state", "get_rerun_state_machine"]:
        monkeypatch.setattr(save, name, lambda: pytest.fail("captured state does not require training globals"))

    _submit_state(save, state, tmp_path, content_metadata=metadata).result(timeout=5)

    common = save.torch.load(io.BytesIO(writer.roots[0].states[0][save._DCP_COMMON_STATE_KEY]), weights_only=False)
    assert common == [{"iteration": 0, "optimizer": {"param_groups": []}, "content_metadata": metadata}]
    assert set(captured[0]) == {*state, "content_metadata"}
    assert "content_metadata" not in state
    assert writer.roots[0].states[0]["model"] is state["model"]


def test_shared_submit_reuses_root_and_opaque_snapshot_ids(
    save: ModuleType,
    writer: SimpleNamespace,
    tmp_path: Path,
) -> None:
    for index in range(2):
        _submit_state(save, {"iteration": 0}, tmp_path / str(index)).result(timeout=5)

    assert len(writer.roots) == 1
    assert writer.events.count("finalize") == 1
    assert [event for event in writer.events if isinstance(event, tuple) and event[0] == "save"] == [
        ("save", 1, tmp_path / "0"),
        ("save", 2, tmp_path / "1"),
    ]
    session = writer.roots[0].identity[0]
    assert session == 0
    assert ("durable", session, 1) in writer.events
    assert ("durable", session, 2) in writer.events
    save.maybe_finalize_async_save(blocking=True)
    assert save._pending is None


@pytest.mark.usefixtures("writer")
def test_shared_submit_does_not_consume_application_rng(save: ModuleType, tmp_path: Path) -> None:
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()  # noqa: NPY002
    torch_rng = save.torch.get_rng_state().clone()

    _submit_state(save, {"iteration": 0}, tmp_path).result(timeout=5)

    assert random.getstate() == python_rng
    actual_numpy = np.random.get_state()  # noqa: NPY002
    assert actual_numpy[0] == numpy_rng[0]
    assert np.array_equal(actual_numpy[1], numpy_rng[1])
    assert actual_numpy[2:] == numpy_rng[2:]
    assert save.torch.equal(save.torch.get_rng_state(), torch_rng)


@pytest.mark.usefixtures("writer")
def test_shared_submit_writer_errors_remain_on_the_future(
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail(*_args: object) -> None:
        raise OSError("durability failure")

    monkeypatch.setattr(save.checkpoint, "wait_for_ckpt_finalize", fail)
    future = _submit_state(save, {}, tmp_path)

    with pytest.raises(OSError, match="durability failure"):
        future.result(timeout=5)
    assert save._pending.future is future
    with pytest.raises(RuntimeError, match="failed during background execution"):
        save.maybe_finalize_async_save(blocking=True)


def test_shared_submit_preserves_local_preparation_error_without_registering(
    save: ModuleType,
    writer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    error = pickle.PicklingError("common serialization failed")

    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(save, "save_preprocess", fail)
    with pytest.raises(pickle.PicklingError, match="common serialization failed") as raised:
        _submit_state(save, {}, tmp_path)

    assert raised.value is error
    assert writer.events == []
    assert writer.roots[0].states == []
    assert save._executor is None


def test_shared_submit_staging_failure_does_not_enqueue_a_writer(
    save: ModuleType,
    writer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail(_self: object) -> None:
        raise RuntimeError("staging failed")

    monkeypatch.setattr(save.checkpoint.model_state.create_root, "wait_for_async_completion", fail)
    with pytest.raises(RuntimeError, match="staging failed"):
        _submit_state(save, {}, tmp_path)
    assert not writer.started.is_set()
    assert save._executor is None
    assert save._pending is None


def test_cached_writer_refreshes_object_values(
    save: ModuleType,
    writer: SimpleNamespace,
    tmp_path: Path,
) -> None:
    values = ("a" * 32, "b" * 32)
    for index, payload in enumerate(values):
        state = {"rng_state": ShardedObject("rng_state", {"payload": payload}, (1,), (0,))}
        _submit_state(save, state, tmp_path / str(index)).result(timeout=5)

    assert len(writer.roots) == 1
    assert [state["rng_state"].data for state in writer.roots[0].states] == [{"payload": value} for value in values]


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("MEGATRON_NATIVE_RUN_SERVER_TESTS") != "1", reason="requires checkpoint-server IPC support")
@pytest.mark.parametrize("use_queue", [False, True])
def test_shared_submit_role_rng_shards_roundtrip_fixed_size_values(
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    use_queue: bool,
) -> None:
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args: None if name == "megatron" else find_spec(name, *args))
    raw_sizes = []
    for index, marker in enumerate(("a", "b"), 1):
        roles = {
            f"rng_state.{role}": ShardedObject(f"rng_state.{role}", {"payload": role + marker * 32}, (1,), (0,))
            for role in ("language", "vision")
        }
        unrelated = ShardedObject("extra_state", {"model": "unchanged"}, (1,), (0,))
        objects = [*roles.values(), unrelated]
        target = tmp_path / f"save{index}"
        if use_queue:
            request = save.save_state_dict_checkpoint(
                {**roles, "model_extra": unrelated},
                target,
                index,
                async_save=True,
            )
            queue = save.NativeAsyncCallsQueue()
            queue.schedule_async_request(request)
            queue.maybe_finalize_async_calls(blocking=True)
            assert queue.get_num_unfinalized_calls() == 0
        else:
            _submit_state(save, {**roles, "model_extra": unrelated}, target).result(timeout=30)

        buffer = io.BytesIO()
        save.torch.save([roles["rng_state.language"].data], buffer)
        raw_sizes.append(buffer.tell())
        loaded = {value.unique_key: io.BytesIO() for value in objects}
        dcp.load(loaded, checkpoint_id=target)
        for value in objects:
            actual = loaded[value.unique_key]
            if isinstance(actual, io.BytesIO):
                actual.seek(0)
                actual = save.torch.load(actual, weights_only=False)
            assert actual == [value.data]

    assert raw_sizes[0] == raw_sizes[1]


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("MEGATRON_NATIVE_RUN_SERVER_TESTS") != "1", reason="requires checkpoint-server IPC support")
def test_state_dict_api_roundtrips_complete_async_snapshots(  # noqa: PLR0915
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args: None if name == "megatron" else find_spec(name, *args))
    prepared = []

    def preprocess(state: dict, *, validate_access_integrity: bool) -> tuple[dict, dict]:
        assert not validate_access_integrity
        prepared.append(state)
        sharded = {key: state[key] for key in ("model", "optimizer", "rng_state")}
        common = {key: value for key, value in state.items() if key not in sharded}
        return sharded, common

    monkeypatch.setattr(save, "save_preprocess", preprocess)
    queue = save.NativeAsyncCallsQueue()
    published = []
    roots = []
    owner = threading.get_ident()
    snapshot_ids = (0, 7, 11)
    for index, snapshot_id in enumerate(snapshot_ids):
        target = tmp_path / f"save{snapshot_id}"
        tensors = {
            "model.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4) + index,
            "model.bias": torch.arange(2, dtype=torch.float32) + index,
            "optimizer.state.exp_avg.weight": torch.full((2, 4), float(index)),
            "optimizer.state.exp_avg_sq.weight": torch.full((2, 4), float(index + 1)),
            "optimizer.state.fp32_param.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4) + index + 10,
        }
        shards = {key: ShardedTensor.from_rank_offsets(key, value) for key, value in tensors.items()}
        rng = {"cpu_rng": torch.arange(8, dtype=torch.uint8) + index, "marker": chr(ord("a") + index) * 32}
        rng_object = ShardedObject("rng_state", rng, (1,), (0,))
        common = {"iteration": snapshot_id, "lr": 0.1 + index, "run": "fixed payload", "content_metadata": {"version": 3}}
        payload = {
            "model": {"weight": shards["model.weight"], "bias": shards["model.bias"]},
            "optimizer": {
                "state": {
                    0: {"exp_avg": shards["optimizer.state.exp_avg.weight"], "exp_avg_sq": shards["optimizer.state.exp_avg_sq.weight"]},
                },
                "fp32_from_fp16_params": [[shards["optimizer.state.fp32_param.weight"]]],
            },
            "rng_state": rng_object,
            **{key: value for key, value in common.items() if key != "content_metadata"},
        }
        request = save.save_state_dict_checkpoint(payload, target, snapshot_id, async_save=True, content_metadata={"version": 3})
        assert request is save._pending
        assert "content_metadata" not in payload
        assert prepared[-1]["model"] is payload["model"]
        roots.append(_writer_for(save).root)

        snapshot = SimpleNamespace(target=target, tensors=tensors, rng_object=rng_object, common=common, rng=rng, snapshot_id=snapshot_id)

        def publish(snapshot: SimpleNamespace = snapshot) -> None:
            assert threading.get_ident() == owner
            assert save._pending is None
            metadata = dcp.FileSystemReader(snapshot.target).read_metadata()
            assert set(metadata.state_dict_metadata) == {*snapshot.tensors, snapshot.rng_object.unique_key, save._DCP_COMMON_STATE_KEY}
            loaded = {key: torch.zeros_like(value) for key, value in snapshot.tensors.items()}
            loaded.update({snapshot.rng_object.unique_key: io.BytesIO(), save._DCP_COMMON_STATE_KEY: io.BytesIO()})
            dcp.load(loaded, checkpoint_id=snapshot.target)
            for key, value in snapshot.tensors.items():
                torch.testing.assert_close(loaded[key], value, rtol=0, atol=0)
            for key in (snapshot.rng_object.unique_key, save._DCP_COMMON_STATE_KEY):
                if isinstance(loaded[key], io.BytesIO):
                    loaded[key].seek(0)
                    loaded[key] = torch.load(loaded[key], weights_only=False)
            assert loaded[save._DCP_COMMON_STATE_KEY] == [snapshot.common]
            assert len(loaded[snapshot.rng_object.unique_key]) == 1
            actual_rng = loaded[snapshot.rng_object.unique_key][0]
            assert set(actual_rng) == set(snapshot.rng)
            assert torch.equal(actual_rng["cpu_rng"], snapshot.rng["cpu_rng"])
            assert actual_rng["marker"] == snapshot.rng["marker"]
            published.append(snapshot.snapshot_id)

        request.add_finalize_fn(publish)
        queue.schedule_async_request(request)
        assert len(published) == index
        queue.maybe_finalize_async_calls(blocking=True)
        assert published == list(snapshot_ids[: index + 1])
        assert queue.get_num_unfinalized_calls() == 0
        assert _writer_for(save).snapshot_id == snapshot_id

    assert all(root is roots[0] for root in roots)
    assert len(prepared) == len(snapshot_ids)
    queue.close()


def test_prepared_save_preserves_payload_and_defers_caller_publication(
    save: ModuleType,
    writer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events = []
    polling_thread = threading.get_ident()
    payload = {"model": {"peft": torch.ones(2)}, "optimizer": {"step": 7}, "rng": "caller RNG"}
    writer.release.clear()

    def integrity(path: Path) -> None:
        assert path == tmp_path
        assert threading.get_ident() == polling_thread
        assert save._pending is None
        events.append("integrity")

    def publish() -> None:
        assert threading.get_ident() == polling_thread
        assert save._pending is None
        events.append("published")

    monkeypatch.setattr(save.checkpoint_validation, "save_integrity_manifest", integrity, raising=False)
    request = save.save_state_dict_checkpoint(
        payload,
        tmp_path,
        7,
        async_save=True,
        content_metadata={"version": 3},
        verify_integrity=True,
    )
    assert request is save._pending
    assert writer.started.wait(5)
    request.add_finalize_fn(publish)
    queue = save.NativeAsyncCallsQueue()
    assert queue.schedule_async_request(request) is None
    queue.maybe_finalize_async_calls()
    assert events == []
    assert queue.get_num_unfinalized_calls() == 1
    assert writer.roots[0].states[0]["model"] is payload["model"]
    assert writer.roots[0].states[0]["content_metadata"] == {"version": 3}
    assert "content_metadata" not in payload
    writer.release.set()
    queue.maybe_finalize_async_calls(blocking=True)
    assert events == ["integrity", "published"]
    assert queue.get_num_unfinalized_calls() == 0
    queue.close()


def test_prepared_sync_save_finishes_integrity_before_return(
    save: ModuleType,
    writer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events = []
    monkeypatch.setattr(save.checkpoint_validation, "save_integrity_manifest", events.append, raising=False)
    assert save.save_state_dict_checkpoint({}, tmp_path, 7, verify_integrity=True) is None
    assert writer.events[-1][0] == "durable"
    assert events == [tmp_path]
    assert save._pending is None


def test_save_module_has_no_distributed_operations(save: ModuleType) -> None:
    tree = ast.parse(Path(save.__file__).read_text())
    aliases = {
        alias.asname or "torch" for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names if alias.name == "torch"
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("torch.distributed") for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("torch.distributed")
            assert node.module != "torch" or all(alias.name != "distributed" for alias in node.names)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert node.value.id not in aliases or node.attr != "distributed"


@pytest.mark.parametrize("failure", [False, True])
def test_load_preserves_quantized_templates_without_registering_or_reading_training_globals(
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    failure: bool,
) -> None:
    events = []
    active = []
    error = OSError("load failed")

    @contextmanager
    def preserve() -> Generator[None]:
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    def generate(template: str) -> str:
        assert active == [True]
        events.append(template)
        return "loaded template"

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("loading does not initialize or register a native writer")

    def load() -> tuple[int, int]:
        assert save.checkpointing_module.generate_state_dict("checkpoint template") == "loaded template"
        if failure:
            raise error
        return 7, 50

    monkeypatch.setattr(save, "preserve_quantized_tensors", preserve)
    monkeypatch.setattr(save.checkpointing_module, "generate_state_dict", generate)
    monkeypatch.setattr(save, "get_args", forbidden)
    monkeypatch.setattr(save, "CheckpointWriter", forbidden)
    monkeypatch.setattr(save, "save_state_dict_checkpoint", forbidden)
    wrapped = save._wrap_load_checkpoint(load)
    if failure:
        with pytest.raises(OSError, match="load failed") as raised:
            wrapped()
        assert raised.value is error
    else:
        assert wrapped() == (7, 50)
    assert save.checkpointing_module.generate_state_dict is generate
    assert not hasattr(save.save_state_dict_checkpoint, "writer")
    assert events == ["checkpoint template"]
    assert active == []


def test_first_complete_save_registers_optimizer_created_after_load(
    save: ModuleType,
    writer: SimpleNamespace,
    tmp_path: Path,
) -> None:
    events = writer.events
    weight = torch.ones(4)
    state = {"model": {"weight": ShardedTensor.from_rank_offsets("weight", weight)}}

    def load() -> tuple[int, int]:
        save.checkpointing_module.generate_state_dict("load template")
        return 7, 50

    assert save._wrap_load_checkpoint(load)() == (7, 50)
    assert events == []
    assert not hasattr(save.save_state_dict_checkpoint, "writer")
    state["optimizer"] = {"exp_avg": ShardedTensor.from_rank_offsets("optimizer.exp_avg", torch.zeros(4))}
    _submit_state(save, state, tmp_path / "first-real-save").result(timeout=5)
    save.maybe_finalize_async_save(blocking=True)
    assert len(writer.roots) == 1
    assert len(writer.roots[0].states) == 1
    assert writer.roots[0].states[0]["optimizer"] is state["optimizer"]
    assert events.count("finalize") == 1


@pytest.mark.parametrize("rank", [0, 1])
def test_shared_save_uses_the_initialized_writer_identity_without_collectives(
    save: ModuleType,
    writer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rank: int,
) -> None:
    monkeypatch.setattr(save, "detect_peers", lambda: (peers.OrderedPeers(("localhost",), 2), rank, 2))
    checkpoint_writer = _writer_for(save)
    root = checkpoint_writer.root
    integrity = []
    monkeypatch.setattr(save.checkpoint_validation, "save_integrity_manifest", integrity.append, raising=False)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("saving does not enter a training-process-group collective")

    for name in ("all_reduce", "broadcast_object_list", "all_gather_object", "barrier", "get_backend", "is_initialized"):
        monkeypatch.setattr(torch.distributed, name, forbidden)
    for index in range(2):
        _submit_state(save, {}, tmp_path / str(index), verify_integrity=True).result(timeout=5)
    save.maybe_finalize_async_save(blocking=True)
    assert root.identity[:3] == (0, rank, 2)
    assert (save._DCP_COMMON_STATE_KEY in root.states[0]) is (rank == 0)
    assert writer.events.count("finalize") == 1
    assert ("durable", 0, 1) in writer.events
    assert ("durable", 0, 2) in writer.events
    assert integrity == ([tmp_path / "0", tmp_path / "1"] if rank == 0 else [])


def test_finalization_progresses_the_local_future_without_distributed_calls(
    save: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    future = Future()
    save._pending = request = save._PendingSave(future, [lambda: events.append("published")])

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("completion consumes the local global-durability future")

    monkeypatch.setattr(torch.distributed, "all_reduce", forbidden)
    monkeypatch.setattr(torch.distributed, "barrier", forbidden)
    save.maybe_finalize_async_save()
    assert save._pending is request
    assert events == []
    future.set_result(None)
    save.maybe_finalize_async_save()
    assert save._pending is None
    assert events == ["published"]


@pytest.mark.parametrize("state", ["pending", "ready", "failed"])
def test_native_queue_abort_discards_callbacks_and_closes_the_executor(save: ModuleType, state: str) -> None:
    events = []
    future = Future()
    if state == "ready":
        future.set_result(None)
    elif state == "failed":
        future.set_exception(OSError("write failed during teardown"))

    class Executor:
        @staticmethod
        def shutdown(*, wait: bool) -> None:
            assert wait
            assert save._pending is None
            events.append("shutdown")

    save._executor = Executor()
    save._pending = save._PendingSave(future, [lambda: events.append("published")])
    queue = save.NativeAsyncCallsQueue()
    queue.close(abort=True)
    assert save._pending is None
    assert save._executor is None
    assert queue.get_num_unfinalized_calls() == 0
    assert events == ["shutdown"]
