# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

# ruff: noqa: INP001, PLR2004, S101

from __future__ import annotations

import gc
import io
import os
import random
import subprocess
import sys
import threading
import time
import weakref
from enum import Enum, auto
from itertools import count, pairwise
from typing import TYPE_CHECKING, ClassVar, Self

import pytest
import torch
import torch.distributed.checkpoint as dcp
from nvidia_resiliency_ext.checkpointing.native import checkpoint
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor, ShardedTensorFactory

if TYPE_CHECKING:
    from pathlib import Path


_SESSION_IDS = count(1000)
_REQUIRES_CHECKPOINT_SERVER = pytest.mark.skipif(
    os.environ.get("MEGATRON_NATIVE_RUN_SERVER_TESTS") != "1",
    reason="requires checkpoint-server IPC support",
)
pytestmark = [pytest.mark.integration, _REQUIRES_CHECKPOINT_SERVER]


def _create_root(
    global_rank: int = 0,
    global_world_size: int = 1,
    peers: list[str] | None = None,
    ranks_per_peer: int = 1,
):
    return checkpoint.model_state.create_root(
        next(_SESSION_IDS),
        global_rank,
        global_world_size,
        ["localhost"] if peers is None else peers,
        ranks_per_peer,
    )


class _CudaGraphModule(Enum):
    MAMBA = auto()
    ATTN = auto()
    MOE_ROUTER = auto()


@pytest.mark.parametrize("session_id", [0, 1 << 31, (1 << 32) - 2])
def test_writer_session_identity_is_unsigned_and_read_only(session_id: int) -> None:
    root = checkpoint.model_state.create_root(session_id, 0, 1, ["localhost"], 1)
    assert type(root.session_id) is int
    assert root.session_id == session_id
    assert type(root.globalRank) is type(root.globalWorldSize) is int
    assert (root.globalRank, root.globalWorldSize) == (0, 1)

    root.register_state_dict({"weight": torch.arange(4, dtype=torch.float32)})
    root.finalize_registry()
    root.wait_for_async_completion()

    assert root.session_id == session_id
    assert (root.globalRank, root.globalWorldSize) == (0, 1)
    with pytest.raises(AttributeError):
        root.session_id = 1
    assert root.session_id == session_id


class _StorageLessQuantizedTensor(torch.Tensor):
    dequantized: ClassVar[list[weakref.ReferenceType[torch.Tensor]]] = []

    @staticmethod
    def __new__(cls: type[Self], source: torch.Tensor) -> Self:
        tensor = torch.Tensor._make_wrapper_subclass(  # noqa: SLF001
            cls,
            source.shape,
            dtype=source.dtype,
            device=source.device,
            requires_grad=False,
        )
        tensor.source = source
        return tensor

    @classmethod
    def __torch_dispatch__(cls, func, _types, args=(), kwargs=None):  # noqa: ANN001, ANN206
        del kwargs
        if func == torch.ops.aten.detach.default:
            return args[0]
        if func == torch.ops.aten.is_pinned.default:
            return False
        raise NotImplementedError(func)

    def dequantize(self) -> torch.Tensor:
        result = self.source.clone()
        self.dequantized.append(weakref.ref(result))
        return result


def test_concurrent_first_registration_initializes_type_cache(tmp_path: Path) -> None:
    script = """
import importlib.util
import threading
import time

import torch
from nvidia_resiliency_ext.checkpointing.native import checkpoint

entered = threading.Event()
second_scan = threading.Event()
find_spec = importlib.util.find_spec
initializations = []


def paused_find_spec(name, *args, **kwargs):
    if name == "megatron":
        initializations.append(threading.get_ident())
        entered.set()
        assert second_scan.wait(10), "second registration did not enter its scan"
        time.sleep(0.05)
    return find_spec(name, *args, **kwargs)


class SecondState(dict):
    def keys(self):
        second_scan.set()
        return super().keys()


try:
    roots = [checkpoint.model_state.create_root(97201, rank, 2, ["localhost"], 2) for rank in range(2)]
    importlib.util.find_spec = paused_find_spec
    roots[0].register_state_dict({"weight": torch.arange(4), "dtype": torch.int64})
    assert entered.wait(10), "first registration did not initialize its type cache"
    roots[1].register_state_dict(SecondState(weight=torch.arange(4), dtype=torch.int64))
    for root in roots:
        root.finalize_registry()
    for root in roots:
        root.wait_for_async_completion()
    assert len(initializations) == 1
    assert sum(root.snapshot_size for root in roots) == 32
    for root in roots:
        root.register_state_dict({"weight": torch.arange(4) + 10, "dtype": torch.int64})
    for root in roots:
        root.wait_for_async_completion()
    assert len(initializations) == 1
    assert sum(root.snapshot_size for root in roots) == 32
    print("cold and warm registrations completed", flush=True)
finally:
    importlib.util.find_spec = find_spec
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "cold and warm registrations completed" in result.stdout


def test_register_state_dict_accepts_multiple_two_axis_shards() -> None:
    tensors = [
        ShardedTensor.from_rank_offsets(
            "decoder.layers.mlp.experts.experts.linear_fc1.weight",
            torch.arange(8, dtype=torch.float32).reshape(2, 4),
            (0, layer, 2),
            (1, expert, 2),
            (2, partition, 4),
            prepend_axis_num=2,
        )
        for layer in range(2)
        for expert in range(2)
        for partition in range(4)
    ]
    root = _create_root()

    root.register_state_dict({"weight_shards": tensors})
    root.finalize_registry()
    assert root.snapshot_size == sum(tensor.data.numel() * tensor.data.element_size() for tensor in tensors)


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_repoints_sharded_tensor_data() -> None:
    root = _create_root()
    initial = ShardedTensor.from_rank_offsets("weight", torch.arange(4, dtype=torch.float32), (0, 0, 1))
    fresh = ShardedTensor.from_rank_offsets("weight", torch.arange(4, dtype=torch.float32) + 10, (0, 0, 1))
    state = {"weight": initial}
    root.register_state_dict(state)
    root.finalize_registry()

    refreshed = {"weight": fresh}
    root.register_state_dict(refreshed)
    assert root.snapshot_size == fresh.data.numel() * fresh.data.element_size()

    assert state["weight"] is initial
    assert refreshed["weight"] is fresh


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_repoints_plain_tensor_data(tmp_path: Path) -> None:
    root = _create_root()
    initial = torch.arange(4, dtype=torch.float32)
    fresh = initial + 10
    root.register_state_dict({"weight": initial})
    root.finalize_registry()

    root.register_state_dict({"weight": fresh})
    checkpoint_dir = tmp_path / "iter_0000001"

    assert root.snapshot_size == fresh.numel() * fresh.element_size()
    root.save(1, checkpoint_dir)
    deadline = time.monotonic() + 30
    while not (checkpoint_dir / ".metadata").is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"checkpoint daemon did not publish {checkpoint_dir}")
        time.sleep(0.05)

    loaded = {"weight": torch.zeros_like(fresh)}
    dcp.load(loaded, checkpoint_id=str(checkpoint_dir))
    torch.testing.assert_close(loaded["weight"], fresh)


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_includes_all_tensor_replicas() -> None:
    def state(offset: float) -> dict:
        def tensor(numel: int) -> torch.Tensor:
            return torch.arange(numel, dtype=torch.float32) + offset

        return {
            "weight": ShardedTensor.from_rank_offsets("weight", tensor(1), replica_id=(0, 0, 0)),
            "bias": ShardedTensor.from_rank_offsets("bias", tensor(2), replica_id=(0, 1, 0)),
            "experts": [ShardedTensor.from_rank_offsets("experts", tensor(4), (0, expert, 3), replica_id=expert) for expert in range(3)],
            "norm": ShardedTensorFactory(
                key="norm",
                data=tensor(8),
                build_fn=lambda key, data, replica_id, _flattened_range: [
                    ShardedTensor.from_rank_offsets(key, data, replica_id=replica_id),
                ],
                merge_fn=None,
                replica_id=(1, 0, 0),
            ),
        }

    expected_size = (1 + 2 + 3 * 4 + 8) * 4
    root = _create_root()
    root.register_state_dict(state(0.0))
    root.finalize_registry()
    assert root.snapshot_size == expected_size

    root.register_state_dict(state(1.0))
    assert root.snapshot_size == expected_size


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_save_releases_retained_python_objects(tmp_path: Path) -> None:
    session_id = next(_SESSION_IDS)
    root = checkpoint.model_state.create_root(session_id, 0, 1, ["localhost"], 1)
    tensor = torch.arange(4, dtype=torch.float32)
    tensor_ref = weakref.ref(tensor)
    state = {"weight": ShardedTensor.from_rank_offsets("weight", tensor, (0, 0, 1))}

    root.register_state_dict(state)
    root.finalize_registry()
    fresh = tensor + 10
    fresh_ref = weakref.ref(fresh)
    root.register_state_dict(
        {"weight": ShardedTensor.from_rank_offsets("weight", fresh, (0, 0, 1))},
    )
    assert root.snapshot_size == 4 * 4
    del state, tensor, fresh
    gc.collect()
    assert tensor_ref() is not None
    assert fresh_ref() is not None

    root.save(1, tmp_path)
    checkpoint.wait_for_ckpt_finalize(session_id, 1)
    gc.collect()
    assert tensor_ref() is None
    assert fresh_ref() is None

    loaded = {"weight": torch.zeros(4)}
    dcp.load(loaded, checkpoint_id=str(tmp_path))
    torch.testing.assert_close(loaded["weight"], torch.arange(4, dtype=torch.float32) + 10)


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_materializes_storage_less_quantized_tensor() -> None:
    _StorageLessQuantizedTensor.dequantized.clear()
    data = _StorageLessQuantizedTensor(torch.arange(8, dtype=torch.bfloat16))
    assert data.data_ptr() == 0
    state = {
        "weight": ShardedTensor.from_rank_offsets("weight", data, (0, 0, 1)),
    }

    root = _create_root()
    root.register_state_dict(state)
    root.finalize_registry()
    assert root.snapshot_size == 16

    first_materializations = list(_StorageLessQuantizedTensor.dequantized)
    assert first_materializations
    gc.collect()
    assert all(ref() is not None for ref in first_materializations)

    fresh_data = _StorageLessQuantizedTensor(torch.arange(8, dtype=torch.bfloat16) + 1)
    root.register_state_dict(
        {"weight": ShardedTensor.from_rank_offsets("weight", fresh_data, (0, 0, 1))},
    )
    assert root.snapshot_size == 16

    refreshed_materializations = _StorageLessQuantizedTensor.dequantized[len(first_materializations) :]
    assert len(refreshed_materializations) == 1
    gc.collect()
    assert all(ref() is not None for ref in first_materializations)
    assert refreshed_materializations[0]() is not None

    del root
    gc.collect()
    assert all(ref() is None for ref in first_materializations + refreshed_materializations)


def test_register_state_dict_materializes_non_mxfp8_float8_tensor() -> None:
    _StorageLessQuantizedTensor.dequantized.clear()
    data = _StorageLessQuantizedTensor(torch.arange(8, dtype=torch.bfloat16))
    data._fp8_dtype = 7  # noqa: SLF001

    root = _create_root()
    root.register_state_dict({"weight": data})
    root.finalize_registry()

    assert root.snapshot_size == 16
    gc.collect()
    assert _StorageLessQuantizedTensor.dequantized
    assert all(ref() is not None for ref in _StorageLessQuantizedTensor.dequantized)
    del root
    gc.collect()
    assert all(ref() is None for ref in _StorageLessQuantizedTensor.dequantized)


def test_register_state_dict_retains_all_factory_shard_materializations() -> None:
    def factory(offset: int) -> ShardedTensorFactory:
        def build(key: str, *_args: object) -> list[ShardedTensor]:
            return [
                ShardedTensor.from_rank_offsets(
                    key,
                    _StorageLessQuantizedTensor(torch.arange(4, dtype=torch.bfloat16) + offset + shard),
                    (0, shard, 2),
                )
                for shard in range(2)
            ]

        return ShardedTensorFactory(key="weight", data=torch.empty(0), build_fn=build, merge_fn=None)

    _StorageLessQuantizedTensor.dequantized.clear()
    root = _create_root()
    root.register_state_dict({"weight": factory(0)})
    root.finalize_registry()
    assert root.snapshot_size == 16
    initial_materializations = list(_StorageLessQuantizedTensor.dequantized)
    first_materializations = initial_materializations[-2:]
    assert len(first_materializations) == 2

    gc.collect()
    assert all(ref() is not None for ref in initial_materializations)

    root.register_state_dict({"weight": factory(10)})
    assert root.snapshot_size == 16
    second_materializations = _StorageLessQuantizedTensor.dequantized[len(initial_materializations) :]
    assert len(first_materializations) == len(second_materializations) == 2

    gc.collect()
    assert all(ref() is not None for ref in initial_materializations)
    assert all(ref() is not None for ref in second_materializations)

    del root
    gc.collect()
    assert all(ref() is None for ref in initial_materializations + second_materializations)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires one CUDA GPU")
@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_save_materializes_storage_less_cuda_tensor(tmp_path: Path) -> None:
    _StorageLessQuantizedTensor.dequantized.clear()
    source = torch.arange(8, dtype=torch.bfloat16, device="cuda")
    data = _StorageLessQuantizedTensor(source)
    assert data.data_ptr() == 0

    root = _create_root()
    root.register_state_dict(
        {"weight": ShardedTensor.from_rank_offsets("weight", data, (0, 0, 1))},
    )
    root.finalize_registry()
    assert root.snapshot_size == 16

    first_materializations = list(_StorageLessQuantizedTensor.dequantized)
    assert first_materializations
    assert all(ref() is not None for ref in first_materializations)
    materialized = first_materializations[-1]()
    assert materialized is not None
    assert materialized.is_cuda

    root.save(1, tmp_path / "iter_0000001")

    torch.testing.assert_close(materialized, source)
    del materialized
    gc.collect()
    assert all(ref() is None for ref in first_materializations)


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_refreshes_when_the_same_dictionary_is_reused() -> None:
    root = _create_root()
    state = {"rng_state": ShardedObject("rng_state", {"iteration": 1}, (1,), (0,))}
    root.register_state_dict(state)
    root.finalize_registry()
    initial_size = root.snapshot_size
    assert initial_size > 0
    state["rng_state"] = ShardedObject("rng_state", {"iteration": 2, "payload": "x" * 4096}, (1,), (0,))

    root.register_state_dict(state)
    assert root.snapshot_size > initial_size


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_accepts_dotted_sharded_object_key() -> None:
    root = _create_root()
    state = {"rng_state": ShardedObject("nested.rng_state", {"iteration": 1}, (1,), (0,))}
    root.register_state_dict(state)
    root.finalize_registry()

    refreshed = {"rng_state": ShardedObject("nested.rng_state", {"iteration": 2}, (1,), (0,))}
    root.register_state_dict(refreshed)
    assert root.snapshot_size > 0

    assert state["rng_state"].data == {"iteration": 1}
    assert refreshed["rng_state"].data == {"iteration": 2}


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_uses_prepared_sharded_object_blob() -> None:
    root = _create_root()
    initial = ShardedObject("rng_state", {"iteration": 1}, (1,), (0,))
    setattr(initial, "_nvrx_serialized_blob", b"a" * 2048)
    root.register_state_dict({"rng_state": initial})
    root.finalize_registry()

    refreshed = ShardedObject("rng_state", {"iteration": 2}, (1,), (0,))
    setattr(refreshed, "_nvrx_serialized_blob", b"b" * 2048)
    root.register_state_dict({"rng_state": refreshed})

    assert root.snapshot_size == 2048


def test_register_state_dict_is_the_only_state_registration_method() -> None:
    root = _create_root()

    assert not hasattr(root, "capture_state")
    assert not hasattr(root, "register")
    assert not hasattr(root, "register_state_dict_async")
    assert not hasattr(root, "register_scalars_in_dict")
    assert not hasattr(root, "register_weight_tensor")
    assert not hasattr(root, "register_immediate_tensor")
    assert not hasattr(root, "add_child")
    assert not hasattr(root, "warmup_for_snapshot")
    assert not hasattr(checkpoint.model_state, "warmup")


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_refreshes_sharded_tensor_factory_outputs() -> None:
    def factory(dtype: torch.dtype) -> ShardedTensorFactory:
        tensor = torch.arange(4, dtype=dtype)
        return ShardedTensorFactory(
            key="weight",
            data=tensor,
            build_fn=lambda key, data, *_args: [ShardedTensor.from_rank_offsets(key, data, (0, 0, 1))],
            merge_fn=None,
        )

    root = _create_root()
    root.register_state_dict({"weight": factory(torch.float32)})
    root.finalize_registry()
    assert root.snapshot_size == 4 * 4

    root.register_state_dict({"weight": factory(torch.float64)})
    with pytest.raises(RuntimeError, match=r"changed tensor metadata"):
        _ = root.snapshot_size


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_state_registration_runs_asynchronously() -> None:
    calls: list[tuple[int, float]] = []

    def factory(value: float) -> ShardedTensorFactory:
        tensor = torch.full((4,), value, dtype=torch.float32)

        def build(key: str, data: torch.Tensor, *_args: object) -> list[ShardedTensor]:
            calls.append((threading.get_ident(), value))
            return [ShardedTensor.from_rank_offsets(key, data, (0, 0, 1))]

        return ShardedTensorFactory(key="weight", data=tensor, build_fn=build, merge_fn=None)

    root = _create_root()
    root.register_state_dict({"weight": factory(1)})
    root.finalize_registry()
    assert root.snapshot_size == 4 * 4
    root.register_state_dict({"weight": factory(2)})
    assert root.snapshot_size == 4 * 4

    assert {value for _, value in calls[:-1]} == {1}
    assert calls[-1][1] == 2
    assert all(thread != threading.get_ident() for thread, _ in calls)


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_rebinds_a_complete_nested_state() -> None:
    root = _create_root()
    initial = ShardedObject("rng_state", {"iteration": 1}, (1,), (0,))
    state = {
        "rng_state": initial,
        "nested": {"step": 1, "untouched": 2, "none": None, "empty": []},
    }
    root.register_state_dict(state)
    root.finalize_registry()

    refreshed = {
        "rng_state": ShardedObject("rng_state", {"iteration": 2}, (1,), (0,)),
        "nested": {"step": 3, "untouched": 2, "none": None, "empty": []},
    }
    root.register_state_dict(refreshed)
    assert root.snapshot_size > 0

    assert state["rng_state"].data == {"iteration": 1}
    assert state["nested"]["step"] == 1
    assert state["nested"]["untouched"] == 2
    assert refreshed["rng_state"].data == {"iteration": 2}
    assert refreshed["nested"]["step"] == 3


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_matches_optimizer_tuple_keys() -> None:
    root = _create_root()
    dtype_pair = (torch.bfloat16, torch.float32)
    state = {"optimizer": {dtype_pair: {"step": 1}}}
    root.register_state_dict(state)
    root.finalize_registry()

    refreshed = {"optimizer": {dtype_pair: {"step": 2}}}
    root.register_state_dict(refreshed)
    assert root.snapshot_size == 0
    assert state["optimizer"][dtype_pair]["step"] == 1
    assert refreshed["optimizer"][dtype_pair]["step"] == 2


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_matches_nested_optimizer_bucket_lists() -> None:
    root = _create_root()
    dtype_pair = (torch.bfloat16, torch.float32)
    initial = {"optimizer": {"param_state": {0: {dtype_pair: [[{"step": 1}]]}}}}
    root.register_state_dict(initial)
    root.finalize_registry()

    refreshed = {"optimizer": {"param_state": {0: {dtype_pair: [[{"step": 2}]]}}}}
    root.register_state_dict(refreshed)
    assert root.snapshot_size == 0
    assert initial["optimizer"]["param_state"][0][dtype_pair][0][0]["step"] == 1
    assert refreshed["optimizer"]["param_state"][0][dtype_pair][0][0]["step"] == 2


def _fp32_master_weight(name: str, data: torch.Tensor) -> ShardedTensor:
    return ShardedTensor.from_rank_offsets(f"optimizer.state.fp32_param.{name}", data, (0, 0, 1))


def _float16_optimizer_state(offset: float) -> dict:
    """Megatron's non-distributed mixed-precision optimizer state after save preprocessing.

    ``fp32_from_fp16_params`` holds one list per parameter group with one
    ShardedTensor per parameter; the Adam moments live under the parameter index.
    """
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3) + offset
    bias = torch.arange(2, dtype=torch.float32) + offset
    return {
        "optimizer": {
            "optimizer": {
                "state": {
                    0: {"exp_avg": ShardedTensor.from_rank_offsets("optimizer.state.exp_avg.decoder.weight", weight.clone(), (0, 0, 1))},
                },
                "param_groups": [{"params": [0, 1], "lr": 0.1}],
            },
            "fp32_from_fp16_params": [
                [_fp32_master_weight("decoder.weight", weight)],
                [_fp32_master_weight("decoder.bias", bias)],
            ],
        },
    }


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_accepts_float16_optimizer_master_weights() -> None:
    # Two 6-element and one 2-element fp32 tensors plus the two int64 parameter indices.
    expected_size = (6 + 6 + 2) * 4 + 2 * 8
    root = _create_root()
    root.register_state_dict(_float16_optimizer_state(0.0))
    root.finalize_registry()
    assert root.snapshot_size == expected_size

    root.register_state_dict(_float16_optimizer_state(1.0))
    assert root.snapshot_size == expected_size


def test_register_state_dict_accepts_factory_shards_inside_nested_lists(tmp_path: Path) -> None:
    fc1_key = "optimizer.state.fp32_param.decoder.mlp.linear_fc1.weight"
    swiglu_halves = [ShardedTensor.from_rank_offsets(fc1_key, torch.arange(4, dtype=torch.float32), (0, half, 2)) for half in range(2)]
    in_proj = ShardedTensorFactory(
        key="optimizer.state.fp32_param.decoder.mixer.in_proj.weight",
        data=torch.arange(4, dtype=torch.float32),
        build_fn=lambda key, data, *_args: [ShardedTensor.from_rank_offsets(f"{key}.z", data, (0, 0, 1))],
        merge_fn=None,
    )
    session_id = next(_SESSION_IDS)
    root = checkpoint.model_state.create_root(session_id, 0, 1, ["localhost"], 1)

    root.register_state_dict({"optimizer": {"fp32_from_fp16_params": [[swiglu_halves, in_proj], [{"step": 1}]]}})
    root.finalize_registry()

    assert root.snapshot_size == 3 * 4 * 4
    root.save_async(1, tmp_path)
    root.wait_for_async_completion()
    checkpoint.wait_for_ckpt_finalize(session_id, 1)

    loaded = {fc1_key: torch.zeros(8), f"{in_proj.key}.z": torch.zeros(4)}
    dcp.load(loaded, checkpoint_id=str(tmp_path))
    torch.testing.assert_close(loaded[fc1_key], torch.cat([half.data for half in swiglu_halves]))
    torch.testing.assert_close(loaded[f"{in_proj.key}.z"], in_proj.data)


def _mixed_optimizer_shards(offset: float) -> tuple[dict, str, torch.Tensor]:
    key = "mimo.images.chained_0.optimizer.state.fp32_param.decoder.mlp.linear_fc1.weight"
    data = torch.arange(16, dtype=torch.float32).reshape(2, 8) + offset
    first_layer = ShardedTensor.from_rank_offsets(key, data[0], (0, 0, 2), prepend_axis_num=1)
    halves = [
        ShardedTensor.from_rank_offsets(key, data[1, half * 4 : (half + 1) * 4], (0, 1, 2), (1, half, 2), prepend_axis_num=1)
        for half in range(2)
    ]
    empty = []
    state = {"optimizer": {"fp32_from_fp16_params": {0: [first_layer, [halves[0], empty, [halves[1]]], empty]}}}
    return state, key, data


def test_register_state_dict_accepts_mixed_nested_optimizer_shards() -> None:
    root = _create_root()
    state, _, data = _mixed_optimizer_shards(0.0)

    root.register_state_dict(state)
    root.finalize_registry()

    assert root.snapshot_size == data.numel() * data.element_size()


def test_register_state_dict_rejects_cyclic_tensor_lists() -> None:
    root = _create_root()
    state = [ShardedTensor.from_rank_offsets("weight", torch.arange(4, dtype=torch.float32))]
    state.append(state)
    root.register_state_dict({"weight": state})

    with pytest.raises(RuntimeError, match="Cyclic list in checkpoint state"):
        _ = root.snapshot_size


def test_mixed_nested_optimizer_shards_roundtrip(tmp_path: Path) -> None:
    session_id = next(_SESSION_IDS)
    root = checkpoint.model_state.create_root(session_id, 0, 1, ["localhost"], 1)
    initial, _, _ = _mixed_optimizer_shards(0.0)
    root.register_state_dict(initial)
    root.finalize_registry()
    refreshed, key, expected = _mixed_optimizer_shards(10.0)
    root.register_state_dict(refreshed)
    checkpoint_dir = tmp_path / "iter_0000001"

    assert root.snapshot_size == expected.numel() * expected.element_size()
    root.save_async(1, checkpoint_dir)
    root.wait_for_async_completion()
    checkpoint.wait_for_ckpt_finalize(session_id, 1)

    loaded = {key: torch.zeros_like(expected)}
    dcp.load(loaded, checkpoint_id=str(checkpoint_dir))
    torch.testing.assert_close(loaded[key], expected)


@pytest.mark.parametrize(
    ("representation", "container_key"),
    [("tensor", "weight"), ("tensor", "weight_alias"), ("list", "weight"), ("factory", "weight"), ("factory", "weight_alias")],
)
def test_nested_shards_use_absolute_checkpoint_keys(tmp_path: Path, representation: str, container_key: str) -> None:
    def state(offset: float) -> tuple[dict, dict[str, torch.Tensor]]:
        weight = torch.arange(8, dtype=torch.float32).reshape(2, 4) + offset
        momentum = weight + 100
        score = torch.tensor([offset])

        def shards(key: str, data: torch.Tensor, *_args: object) -> list[ShardedTensor]:
            return [ShardedTensor.from_rank_offsets(key, data[row : row + 1], (0, row, 2)) for row in range(2)]

        if representation == "tensor":
            value = ShardedTensor.from_rank_offsets("weight", weight)
        elif representation == "list":
            value = shards("weight", weight)
        else:
            value = ShardedTensorFactory(key="weight", data=weight, build_fn=shards, merge_fn=None)
        state_dict = {
            "model": {container_key: value},
            "optimizer": {"state": {0: {"exp_avg": ShardedTensor.from_rank_offsets("optimizer.state.exp_avg.weight", momentum)}}},
            "metrics": {"score": score},
        }
        expected = {"weight": weight, "optimizer.state.exp_avg.weight": momentum, "metrics.score": score}
        return state_dict, expected

    session_id = next(_SESSION_IDS)
    root = checkpoint.model_state.create_root(session_id, 0, 1, ["localhost"], 1)
    initial, _ = state(0.0)
    root.register_state_dict(initial)
    root.finalize_registry()

    for iteration in (1, 2):
        refreshed, expected = state(float(iteration * 10))
        root.register_state_dict(refreshed)
        target = tmp_path / f"iter_{iteration:07d}"
        root.save_async(iteration, target)
        root.wait_for_async_completion()
        checkpoint.wait_for_ckpt_finalize(session_id, iteration)
        metadata = dcp.FileSystemReader(target).read_metadata()
        assert set(metadata.state_dict_metadata) == set(expected)
        loaded = {key: torch.zeros_like(value) for key, value in expected.items()}
        dcp.load(loaded, checkpoint_id=target)
        for key, value in expected.items():
            torch.testing.assert_close(loaded[key], value)


@pytest.mark.parametrize("replica_id", [1, (0, 3, 0)])
def test_register_state_dict_includes_all_object_shards(replica_id: int | tuple[int, ...]) -> None:
    first = ShardedObject("objects", None, (2,), (0,), replica_id=replica_id)
    second = ShardedObject("objects", None, (2,), (1,), replica_id=replica_id)
    vars(first)["_nvrx_serialized_blob"] = b"first"
    vars(second)["_nvrx_serialized_blob"] = b"second payload"
    root = _create_root()

    root.register_state_dict({"first": first, "nested": {"second": second}})
    root.finalize_registry()

    assert root.snapshot_size == len(b"first") + len(b"second payload")


@pytest.mark.parametrize("value", ["", b""])
def test_register_state_dict_accepts_empty_dynamic_blob(value: str | bytes) -> None:
    root = _create_root()
    root.register_state_dict({"value": value})
    root.finalize_registry()

    assert root.snapshot_size == 0


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
@pytest.mark.parametrize("initial", [b"", b"short"])
def test_register_state_dict_refreshes_dynamic_blob_size(initial: bytes) -> None:
    root = _create_root()
    root.register_state_dict({"message": initial})
    root.finalize_registry()
    assert root.snapshot_size == len(initial)
    refreshed = b"a longer serialized value"

    root.register_state_dict({"message": refreshed})

    assert root.snapshot_size == len(refreshed)


def test_register_load_factory_uses_dotted_checkpoint_key() -> None:
    """Accept Megatron's Mamba conv1d state-name compatibility mapping."""
    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    checkpoint_key = "decoder.layers.0.mixer.conv1d.weight"
    factory = ShardedTensorFactory(
        key=checkpoint_key,
        data=tensor,
        build_fn=lambda key, data, replica_id, _flattened_range: [
            ShardedTensor.from_rank_offsets(key, data, replica_id=replica_id),
        ],
        merge_fn=lambda values: values,
    )
    root = _create_root()

    root.register_state_dict({"decoder.layers.0.mixer.conv1d_weight": factory})
    root.finalize_registry()

    assert root.snapshot_size == tensor.numel() * tensor.element_size()


def test_state_registration_accepts_integer_enum_list() -> None:
    root = _create_root()

    root.register_state_dict(
        {
            "args": {
                "cuda_graph_modules": [
                    _CudaGraphModule.MAMBA,
                    _CudaGraphModule.ATTN,
                    _CudaGraphModule.MOE_ROUTER,
                ],
            },
        },
    )
    root.finalize_registry()

    assert root.snapshot_size == 3 * 8
    with pytest.raises(AttributeError):
        root.snapshot_size = 0


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
@pytest.mark.parametrize("async_save", [False, True])
def test_save_roundtrips_sharded_rng_state_with_changing_serialized_size(tmp_path: Path, *, async_save: bool) -> None:
    rng = random.Random(1234)  # noqa: S311
    states = []
    sizes = []
    for _ in range(5):
        state = [{"random_rng_state": rng.getstate()}]
        buffer = io.BytesIO()
        torch.save([state], buffer)
        states.append(state)
        sizes.append(len(buffer.getvalue()))
        for _ in range(624):
            rng.getrandbits(32)
    assert any(first > second for first, second in pairwise(sizes))
    assert any(first < second for first, second in pairwise(sizes))

    session_id = next(_SESSION_IDS)
    root = checkpoint.model_state.create_root(session_id, 0, 1, ["localhost"], 1)
    save = root.save_async if async_save else root.save
    key = "rng_state/shard_0_1"
    for iteration, (state, size) in enumerate(zip(states, sizes, strict=True), 1):
        root.register_state_dict({"rng_state": ShardedObject("rng_state", state, (1,), (0,))})
        if iteration == 1:
            root.finalize_registry()
        assert root.snapshot_size == size
        directory = tmp_path / f"iter_{iteration:07d}"
        save(iteration, directory)
        root.wait_for_async_completion()
        checkpoint.wait_for_ckpt_finalize(session_id, iteration)

        metadata = dcp.FileSystemReader(directory).read_metadata()
        assert set(metadata.state_dict_metadata) == {key}
        entry = next(info for index, info in metadata.storage_data.items() if index.fqn == key)
        assert entry.length == size
        loaded = {key: io.BytesIO()}
        dcp.load(loaded, checkpoint_id=directory)
        value = loaded[key]
        if isinstance(value, io.BytesIO):
            value.seek(0)
            value = torch.load(value, weights_only=False)
        assert value == [state]
        restored = random.Random(0)  # noqa: S311
        restored.setstate(value[0][0]["random_rng_state"])
        expected = random.Random(0)  # noqa: S311
        expected.setstate(state[0]["random_rng_state"])
        assert [restored.getrandbits(32) for _ in range(16)] == [expected.getrandbits(32) for _ in range(16)]


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_accepts_repeated_normalized_paths() -> None:
    root = _create_root()
    initial = ShardedTensor.from_rank_offsets("a.b", torch.arange(4, dtype=torch.float32), (0, 0, 1))
    root.register_state_dict({"a": {"b": initial}})
    root.finalize_registry()
    direct = ShardedTensor.from_rank_offsets("a.b", torch.arange(4, dtype=torch.float32), (0, 0, 1))
    nested = ShardedTensor.from_rank_offsets("a.b", torch.arange(4, dtype=torch.float32), (0, 0, 1))

    root.register_state_dict({"direct": direct, "a": {"b": nested}})
    assert root.snapshot_size == 4 * 4


@pytest.mark.parametrize(
    "fresh",
    [
        {"unknown": 2},
        {"known": {"value": 1}, "unknown": 2},
        {"known": {"value": 1, "unknown": 2}},
        {"unknown": {"value": 2}},
        {"unknown": [{"value": 2}]},
        {"unknown": ShardedTensor.from_rank_offsets("unknown.weight", torch.ones(4))},
    ],
)
@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_ignores_unselected_paths(fresh: dict) -> None:
    root = _create_root()
    state = {"known": {"value": 1}}
    root.register_state_dict(state)
    root.finalize_registry()
    assert root.snapshot_size == 0

    root.register_state_dict(fresh)
    assert root.snapshot_size == 0


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
def test_register_state_dict_allows_missing_registered_path() -> None:
    root = _create_root()
    root.register_state_dict({"known": {"value": 1}})
    root.finalize_registry()
    assert root.snapshot_size == 0

    root.register_state_dict({"known": {}})
    assert root.snapshot_size == 0


@pytest.mark.integration
@_REQUIRES_CHECKPOINT_SERVER
@pytest.mark.parametrize(("initial", "updated"), [(True, False), (1, 2), (1.5, 2.5), (b"", b"")])
def test_save_preserves_omitted_registered_value(tmp_path: Path, initial: float | bytes, updated: float | bytes) -> None:
    session_id = next(_SESSION_IDS)
    root = checkpoint.model_state.create_root(session_id, 0, 1, ["localhost"], 1)

    for iteration, state in enumerate(({"value": initial}, {}, {"value": updated}), 1):
        root.register_state_dict(state)
        if iteration == 1:
            root.finalize_registry()
        root.save(iteration, tmp_path / f"iter_{iteration:07d}")
        checkpoint.wait_for_ckpt_finalize(session_id, iteration)


def test_register_state_dict_rejects_empty_tensor_shard() -> None:
    root = _create_root()
    root.register_state_dict({"value": torch.empty(0)})

    with pytest.raises(RuntimeError, match="non-positive dim"):
        root.wait_for_async_completion()
