# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# ruff: noqa: INP001, S101, SLF001

"""Unit tests for the ordered-peer adapter used by Megatron saves.

Covers the three launch shapes the native checkpoint writer runs under:

- plain srun with one Slurm task per rank (CI jobs and launch scripts),
- ft_launcher/torchrun inside a single allocation, one Slurm task per node,
- Slurm job arrays whose tasks join one ft_launcher rendezvous, where no
  single allocation covers the world and peers come from the launcher's
  cycle-info record (NVRX_CURRENT_CYCLE_INFO).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2] / "src" / "nvidia_resiliency_ext" / "checkpointing" / "native"

_SLURM_ENV_VARS = (
    "SLURM_JOB_NODELIST",
    "SLURM_TASKS_PER_NODE",
    "SLURM_NTASKS",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "NVRX_CURRENT_CYCLE_INFO",
    "RANK",
    "WORLD_SIZE",
)


def _load_peers(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the dependency-free peers adapter in isolation."""
    for name in _SLURM_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    spec = importlib.util.spec_from_file_location("peers_test", REPO_ROOT / "peers.py")
    assert spec is not None
    assert spec.loader is not None
    peers = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, peers)
    spec.loader.exec_module(peers)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    # Most compute containers do not contain scontrol. Keep parser tests
    # deterministic; the scheduler-backed path has its own test below.
    monkeypatch.setattr(peers.shutil, "which", lambda _name: None)
    return peers


def test_expand_slurm_nodelist(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    assert peers._expand_slurm_nodelist("node1") == ["node1"]
    assert peers._expand_slurm_nodelist("node[1-3]") == ["node1", "node2", "node3"]
    assert peers._expand_slurm_nodelist("node[001,003,005-006]") == ["node001", "node003", "node005", "node006"]
    assert peers._expand_slurm_nodelist("node[1-2],other[4-5]") == ["node1", "node2", "other4", "other5"]
    assert peers._expand_slurm_nodelist("rack[1-2]node[01-02]-ib") == [
        "rack1node01-ib",
        "rack1node02-ib",
        "rack2node01-ib",
        "rack2node02-ib",
    ]


def test_expand_slurm_nodelist_prefers_scontrol(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    commands = []
    monkeypatch.setattr(peers.shutil, "which", lambda _name: "/usr/bin/scontrol")
    monkeypatch.setattr(
        peers.subprocess,
        "run",
        lambda command, **_kwargs: commands.append(command) or SimpleNamespace(returncode=0, stdout="scheduler-a\nscheduler-b\n"),
    )

    assert peers._expand_slurm_nodelist("scheduler[1-2]") == ["scheduler-a", "scheduler-b"]
    assert commands == [["/usr/bin/scontrol", "show", "hostnames", "scheduler[1-2]"]]


def test_expand_slurm_nodelist_falls_back_when_scontrol_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    monkeypatch.setattr(peers.shutil, "which", lambda _name: "/usr/bin/scontrol")
    monkeypatch.setattr(
        peers.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout=""),
    )

    assert peers._expand_slurm_nodelist("fallback[01-02]") == ["fallback01", "fallback02"]


def test_expand_rank_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    expand = peers.NvrxCyclePeerResolver._expand_rank_ranges
    assert expand("0-3") == [0, 1, 2, 3]
    assert expand("0-15,48-63,32-47,16-31") == (list(range(16)) + list(range(48, 64)) + list(range(32, 48)) + list(range(16, 32)))
    assert expand("5") == [5]


def test_expand_tasks_per_node(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    assert peers.SlurmPeerResolver("", "4", 0, 0)._tasks_per_node() == [4]
    assert peers.SlurmPeerResolver("", "2(x3),1", 0, 0)._tasks_per_node() == [2, 2, 2, 1]


def _get_slurm_peers(peers: ModuleType, world_size: int) -> object | None:
    resolver = peers.SlurmPeerResolver.from_environment()
    return resolver.resolve(world_size) if resolver else None


def test_get_slurm_peers_one_task_per_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-4]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "4(x4)")
    monkeypatch.setenv("SLURM_NTASKS", "16")
    assert _get_slurm_peers(peers, 16) == peers.OrderedPeers(("node1", "node2", "node3", "node4"), 4)


def test_get_slurm_peers_launcher_one_task_per_node(monkeypatch: pytest.MonkeyPatch) -> None:
    """ft_launcher steps run one Slurm task per node; LOCAL_WORLD_SIZE gives ranks per node."""
    peers = _load_peers(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-4]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "1(x4)")
    monkeypatch.setenv("SLURM_NTASKS", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert _get_slurm_peers(peers, 16) == peers.OrderedPeers(("node1", "node2", "node3", "node4"), 4)


def test_get_slurm_peers_partial_allocation_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """A job-array task sees only its own nodes; that cannot describe a larger world."""
    peers = _load_peers(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-16]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "1(x16)")
    monkeypatch.setenv("SLURM_NTASKS", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert _get_slurm_peers(peers, 256) is None


def test_get_slurm_peers_missing_env_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    assert _get_slurm_peers(peers, 16) is None
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-4]")
    assert _get_slurm_peers(peers, 16) is None


def test_get_slurm_peers_rejects_inconsistent_tasks_per_node(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-4]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "4(x3)")
    monkeypatch.setenv("SLURM_NTASKS", "12")
    with pytest.raises(RuntimeError, match="SLURM_TASKS_PER_NODE"):
        _get_slurm_peers(peers, 12)


def test_get_slurm_peers_rejects_nonuniform_rank_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-4]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "2(x3),1")
    monkeypatch.setenv("SLURM_NTASKS", "7")
    with pytest.raises(RuntimeError, match="non-uniform"):
        _get_slurm_peers(peers, 7)


def _write_cycle_info(tmp_path: Path, nodes: list[str], ranks: list[int], cycle: int = 0) -> Path:
    """Write a cycle-info file the way the launcher's reporter formats it."""
    import json  # noqa: PLC0415

    def compress_nodes(addrs: list[str]) -> str:
        prefixes: dict[str, list[int]] = {}
        for addr in addrs:
            match = __import__("re").match(r"(.*?)(\d+)$", addr)
            prefixes.setdefault(match.group(1), []).append(int(match.group(2)))
        parts = []
        for prefix in sorted(prefixes):
            nums = prefixes[prefix]
            parts.append(f"{prefix}[{nums[0]:02d}-{nums[-1]:02d}]" if len(nums) > 1 else f"{prefix}{nums[0]:02d}")
        return ",".join(parts)

    def compress_ranks(values: list[int]) -> str:
        ranges, start, end = [], values[0], values[0]
        for value in values[1:]:
            if value == end + 1:
                end = value
            else:
                ranges.append(f"{start}-{end}" if start != end else str(start))
                start = end = value
        ranges.append(f"{start}-{end}" if start != end else str(start))
        return ",".join(ranges)

    path = tmp_path / f"cycle_info.100.0.{cycle}"
    path.write_text(
        json.dumps(
            {
                "cycle_number": cycle,
                "active_nodes": compress_nodes(nodes),
                "active_ranks": compress_ranks(ranks),
                "standby_nodes": "",
            },
        ),
    )
    return path


def _environment_peers(peers: ModuleType, monkeypatch: pytest.MonkeyPatch, rank: int, world_size: int) -> object:
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    result = peers.detect_environment_peers()
    if result is None:
        return None
    ordered_peers, actual_rank, actual_world_size = result
    assert (actual_rank, actual_world_size) == (rank, world_size)
    return ordered_peers


def test_detect_peers_from_cycle_info(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A job-array task's allocation covers 16 of 64 nodes; the cycle file holds the world."""
    peers = _load_peers(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "rack005-T[01-16]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "1(x16)")
    monkeypatch.setenv("SLURM_NTASKS", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("GROUP_RANK", "17")
    monkeypatch.setattr(peers.socket, "gethostname", lambda: "rack148-T02")
    nodes = [f"rack005-T{i:02d}" for i in range(1, 17)]
    nodes += [f"rack136-T{i:02d}" for i in range(1, 17)]
    nodes += [f"rack146-T{i:02d}" for i in range(1, 17)]
    nodes += [f"rack148-T{i:02d}" for i in range(1, 17)]
    ranks = list(range(16)) + list(range(48, 64)) + list(range(32, 48)) + list(range(16, 32))
    monkeypatch.setenv("NVRX_CURRENT_CYCLE_INFO", str(_write_cycle_info(tmp_path, nodes, ranks)))

    result = _environment_peers(peers, monkeypatch, 17 * 4, 256)

    expected = [""] * 64
    for node, rank in zip(nodes, ranks):
        expected[rank] = node
    assert result == peers.OrderedPeers(tuple(expected), 4)
    assert result.peers[17] == "rack148-T02"  # group rank 17 maps to this process's host
    assert result.checkpoint_args() == {"peers": expected, "ranks_per_peer": 4}


def test_detect_peers_waits_for_the_current_launcher_cycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    peers = _load_peers(monkeypatch)
    nodes = [f"node{i:02d}" for i in range(4)]
    stale = _write_cycle_info(tmp_path, nodes, list(range(4)), cycle=0)
    current = _write_cycle_info(tmp_path, nodes, list(range(4)), cycle=1)
    link = tmp_path / "cycle_info.100.current"
    link.symlink_to(stale.name)
    monkeypatch.setenv("NVRX_CURRENT_CYCLE_INFO", str(link))
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("GROUP_RANK", "0")
    monkeypatch.setattr(peers.socket, "gethostname", lambda: "node00")

    def publish_current(_seconds: float) -> None:
        link.unlink()
        link.symlink_to(current.name)

    monkeypatch.setattr(peers.time, "sleep", publish_current)

    assert _environment_peers(peers, monkeypatch, 0, 8) == peers.OrderedPeers(tuple(nodes), 2)


def test_detect_peers_cycle_info_requires_matching_world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    peers = _load_peers(monkeypatch)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    nodes = [f"rack005-T{i:02d}" for i in range(1, 17)]
    monkeypatch.setenv("NVRX_CURRENT_CYCLE_INFO", str(_write_cycle_info(tmp_path, nodes, list(range(16)))))
    with pytest.raises(RuntimeError, match="does not match world size 256"):
        _environment_peers(peers, monkeypatch, 0, 256)


def test_detect_peers_cycle_info_flags_rank_host_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    peers = _load_peers(monkeypatch)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("GROUP_RANK", "3")
    monkeypatch.setattr(peers.socket, "gethostname", lambda: "elsewhere-T01")
    nodes = [f"rack005-T{i:02d}" for i in range(1, 17)]
    monkeypatch.setenv("NVRX_CURRENT_CYCLE_INFO", str(_write_cycle_info(tmp_path, nodes, list(range(16)))))
    with pytest.raises(RuntimeError, match="group rank 3"):
        _environment_peers(peers, monkeypatch, 12, 64)


def test_detect_peers_cycle_info_flags_inconsistent_group_rank(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    peers = _load_peers(monkeypatch)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("GROUP_RANK", "3")
    nodes = [f"node{i}" for i in range(16)]
    monkeypatch.setenv("NVRX_CURRENT_CYCLE_INFO", str(_write_cycle_info(tmp_path, nodes, list(range(16)))))
    with pytest.raises(RuntimeError, match="does not match global rank"):
        _environment_peers(peers, monkeypatch, 8, 64)


def test_detect_peers_without_cycle_info_or_covering_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-16]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "1(x16)")
    monkeypatch.setenv("SLURM_NTASKS", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert _environment_peers(peers, monkeypatch, 0, 256) is None


def test_detect_peers_rejects_invalid_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    with pytest.raises(ValueError, match="rank=4, world_size=4"):
        _environment_peers(peers, monkeypatch, 4, 4)


class _ProcessGroup:
    def __init__(self, world_size: int, rank: int = 0) -> None:
        self._world_size = world_size
        self._rank = rank

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._world_size


def _mock_distributed(
    monkeypatch: pytest.MonkeyPatch,
    hostnames: tuple[str, ...],
    *,
    rank: int = 0,
    initialized: bool = True,
    backend: str = "gloo",
) -> SimpleNamespace:
    state = SimpleNamespace(initialized=initialized, hostnames=hostnames, calls=[])
    distributed = ModuleType("torch.distributed")
    distributed.__spec__ = importlib.util.spec_from_loader("torch.distributed", loader=None)
    distributed.group = SimpleNamespace(WORLD=_ProcessGroup(len(hostnames), rank) if initialized else None)
    distributed.is_initialized = lambda: state.initialized
    distributed.get_rank = lambda: rank
    distributed.get_world_size = lambda: len(hostnames)
    distributed.get_backend = lambda: backend

    def gather(output: list[str], hostname: str, *, group: object) -> None:
        state.calls.append((hostname, group))
        output[:] = state.hostnames

    distributed.all_gather_object = gather
    torch = ModuleType("torch")
    torch.__spec__ = importlib.util.spec_from_loader("torch", loader=None)
    torch.distributed = distributed
    torch.cuda = SimpleNamespace(device_count=lambda: 8)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", distributed)
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", str(len(hostnames)))
    state.distributed = distributed
    return state


def test_explicit_peers_bypass_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    topology = peers.OrderedPeers(("custom-z", "custom-a"), 2)

    def forbidden() -> None:
        pytest.fail("explicit peer identity must not trigger discovery")

    monkeypatch.setattr(peers, "detect_environment_peers", forbidden)
    monkeypatch.setattr(peers, "detect_peers_from_process_group", forbidden)
    peers.set_ordered_peers(topology, 3, 4)

    assert peers.detect_peers() == (topology, 3, 4)


def test_explicit_peers_override_world_host_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, ("host",) * 4, rank=3)
    topology = peers.OrderedPeers(("custom-z", "custom-a"), 2)
    peers.set_ordered_peers(topology, 3, 4)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-2]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "2(x2)")
    monkeypatch.setenv("SLURM_NTASKS", "4")

    assert peers.detect_peers() == (topology, 3, 4)
    assert state.calls == []


def test_world_environment_precedes_host_discovery_and_caches_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, ("host",) * 4)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-2]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "2(x2)")
    monkeypatch.setenv("SLURM_NTASKS", "4")
    topology = peers.OrderedPeers(("node1", "node2"), 2)

    assert peers.detect_peers() == (topology, 0, 4)
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "invalid")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert peers.detect_peers() == (topology, 0, 4)
    assert state.calls == []


def test_explicit_configuration_replaces_the_cached_process_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, ("host-a", "host-a", "host-b", "host-b"))
    assert peers.detect_peers() == (peers.OrderedPeers(("host-a", "host-b"), 2), 0, 4)
    replacement = peers.OrderedPeers(("custom-host",), 2)
    peers.set_ordered_peers(replacement, 1, 2)

    assert peers.detect_peers() == (replacement, 1, 2)
    assert len(state.calls) == 1


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_nccl_visible_gpu_count_does_not_determine_world_hosts(monkeypatch: pytest.MonkeyPatch, rank: int) -> None:
    peers = _load_peers(monkeypatch)
    hostnames = ("ray-host-b", "ray-host-b", "ray-host-d", "ray-host-d")
    state = _mock_distributed(monkeypatch, hostnames, rank=rank, backend="nccl")
    group = state.distributed.group.WORLD
    monkeypatch.setattr(peers.socket, "gethostname", lambda: hostnames[rank])
    topology = peers.OrderedPeers(("ray-host-b", "ray-host-d"), 2)

    assert peers.detect_peers() == (topology, rank, 4)
    assert peers.detect_peers() == (topology, rank, 4)
    assert state.calls == [(hostnames[rank], group)]


def test_noncovering_slurm_allocation_falls_back_to_world_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    hostnames = ("ray-host-b",) * 8 + ("ray-host-d",) * 8
    state = _mock_distributed(monkeypatch, hostnames)
    group = state.distributed.group.WORLD
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-8]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "1(x8)")
    monkeypatch.setenv("SLURM_NTASKS", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(peers.socket, "gethostname", lambda: "ray-host-b")

    assert peers.detect_environment_peers() is None
    assert state.calls == []
    assert peers.detect_peers() == (peers.OrderedPeers(("ray-host-b", "ray-host-d"), 8), 0, 16)
    assert state.calls == [("ray-host-b", group)]


@pytest.mark.parametrize("hostnames", [("host-a", "host-a", "host-a", "host-b"), ("host-a", "host-b", "host-a", "host-b")])
def test_host_discovery_rejects_nonuniform_or_interleaved_ranks(monkeypatch: pytest.MonkeyPatch, hostnames: tuple[str, ...]) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, hostnames)
    group = state.distributed.group.WORLD
    monkeypatch.setattr(peers.socket, "gethostname", lambda: "host-a")
    with pytest.raises(RuntimeError, match="contiguous equal-sized host groups"):
        peers.detect_peers()
    state.hostnames = ("host-a", "host-a", "host-b", "host-b")

    assert peers.detect_peers() == (peers.OrderedPeers(("host-a", "host-b"), 2), 0, 4)
    assert state.calls == [("host-a", group), ("host-a", group)]


def test_resolved_process_identity_remains_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, ("host-a", "host-b"))
    topology, rank, world_size = peers.detect_peers()
    state.hostnames = ("host-c", "host-d")

    assert peers.detect_peers() == (topology, rank, world_size)
    assert len(state.calls) == 1


def test_process_group_detection_returns_none_before_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, ("host-a", "host-b"), initialized=False)

    assert peers.detect_peers_from_process_group() is None
    with pytest.raises(RuntimeError, match="Unable to detect peers"):
        peers.detect_peers()
    assert state.calls == []


def test_environment_rank_discovery_falls_back_to_initialized_world(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    _mock_distributed(monkeypatch, ("host-a", "host-b"), rank=1)
    monkeypatch.delenv("RANK")
    monkeypatch.delenv("WORLD_SIZE")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "host-[1-2]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "1(x2)")
    monkeypatch.setenv("SLURM_NTASKS", "2")

    assert peers.detect_environment_peers() == (peers.OrderedPeers(("host-1", "host-2"), 1), 1, 2)


def _distributed_peer_probe(rank: int, rendezvous: str) -> None:
    from datetime import timedelta  # noqa: PLC0415

    import torch.distributed as dist  # noqa: PLC0415

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=10))
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            peers = _load_peers(monkeypatch)
            monkeypatch.setenv("RANK", str(rank))
            monkeypatch.setenv("WORLD_SIZE", "2")
            monkeypatch.setattr(peers.socket, "gethostname", lambda: f"rank-host-{rank}")
            topology = peers.OrderedPeers(("rank-host-0", "rank-host-1"), 1)
            assert peers.detect_peers() == (topology, rank, 2)

            def unexpected_gather(*_args: object, **_kwargs: object) -> None:
                pytest.fail("cached peer identity must not perform another collective")

            monkeypatch.setattr(dist, "all_gather_object", unexpected_gather)
            assert peers.detect_peers() == (topology, rank, 2)
            peers.set_ordered_peers(topology, rank, 2)
            assert peers.detect_peers() == (topology, rank, 2)
    finally:
        dist.destroy_process_group()


def test_process_group_detection_caches_rank_ordered_peers(tmp_path: Path) -> None:
    multiprocessing = pytest.importorskip("torch.multiprocessing")
    multiprocessing.spawn(_distributed_peer_probe, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)


@pytest.mark.parametrize(("task_count", "local_world_size"), [("16", None), ("4", "4")])
def test_covering_slurm_metadata_retains_cardinality_validation(
    monkeypatch: pytest.MonkeyPatch,
    task_count: str,
    local_world_size: str | None,
) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, ("fallback-host",) * 16)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-4]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "1")
    monkeypatch.setenv("SLURM_NTASKS", task_count)
    if local_world_size is not None:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", local_world_size)

    with pytest.raises(RuntimeError, match=r"expands to 4 nodes.*specifies 1 entries"):
        peers.detect_peers()
    assert state.calls == []


@pytest.mark.parametrize(("rank", "world_size"), [(-1, 4), (4, 4), (0, 0)])
def test_world_discovery_requires_a_valid_rank(monkeypatch: pytest.MonkeyPatch, rank: int, world_size: int) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, ("host-a",) * world_size, rank=rank)

    with pytest.raises(ValueError, match="invalid distributed rank/world size"):
        peers.detect_peers_from_process_group()
    assert state.calls == []


def test_resolver_propagates_malformed_scheduler_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, ("fallback-host",) * 4)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-2]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "invalid")

    with pytest.raises(RuntimeError, match="invalid SLURM_TASKS_PER_NODE"):
        peers.detect_peers()
    assert state.calls == []


def test_resolver_propagates_invalid_cycle_metadata(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, ("fallback-host",) * 4)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    nodes = ["node01", "node02"]
    monkeypatch.setenv("NVRX_CURRENT_CYCLE_INFO", str(_write_cycle_info(tmp_path, nodes, [0, 1])))

    with pytest.raises(RuntimeError, match="does not match world size 4"):
        peers.detect_peers()
    assert state.calls == []


def test_explicit_single_rank_peers_work_without_initialized_communication(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    state = _mock_distributed(monkeypatch, ("localhost",), initialized=False)
    topology = peers.OrderedPeers(("localhost",), 1)
    peers.set_ordered_peers(topology, 0, 1)

    assert peers.detect_peers() == (topology, 0, 1)
    assert state.calls == []


def test_ray_step_metadata_uses_world_rank_order(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = _load_peers(monkeypatch)
    hosts = ("nvl72d006-T18", "nvl72d004-T11", "nvl72d006-T17", "nvl72d004-T13")
    state = _mock_distributed(monkeypatch, tuple(host for host in hosts for _ in range(4)))
    group = state.distributed.group.WORLD
    monkeypatch.setenv("SLURM_JOB_NODELIST", "nvl72d004-T[11,13],nvl72d006-T[17-18]")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "1")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setattr(peers.socket, "gethostname", lambda: hosts[0])

    assert peers.detect_peers() == (peers.OrderedPeers(hosts, 4), 0, 16)
    assert peers.detect_peers() == (peers.OrderedPeers(hosts, 4), 0, 16)
    assert state.calls == [(hosts[0], group)]
