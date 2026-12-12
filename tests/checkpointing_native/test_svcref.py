# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# ruff: noqa: INP001, S101
"""Exercise native daemon ownership through client process lifetimes."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("MEGATRON_NATIVE_RUN_SERVER_TESTS") != "1",
        reason="requires checkpoint-server IPC support",
    ),
]

_CLEAN_SHUTDOWN_TIMEOUT_SECONDS = 4

_COMMON = """
import gc
import os
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from nvidia_resiliency_ext.checkpointing.native import checkpoint
def request(path, body=b''):
    with urlopen(Request('http://127.0.0.1:4100' + path, data=body), timeout=2) as response:
        return response.read()
def wait_stopped():
    if os.environ.get('NATIVE_CKPT_SERVER_DISABLE_INPROC') != '1':
        assert request('/api/ping'), 'in-process daemon stopped before its owner exited'
        return
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            request('/api/ping')
        except (URLError, TimeoutError, ConnectionError):
            return
        time.sleep(0.05)
    raise AssertionError('checkpoint service did not stop')
def create():
    root = checkpoint.model_state.create_root(9100, 0, 1, ['localhost'], 1)
    root.register_state_dict({'value': 1})
    root.finalize_registry()
    root.wait_for_async_completion()
    return root
"""


@pytest.fixture(params=["inproc", "outproc"])
def daemon_env(request: pytest.FixtureRequest, tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "NATIVE_CKPT_SERVER_DISABLE_INPROC",
        "CHECKPOINT_SVC_DISABLE_AUTO_LAUNCH",
        "NATIVE_CKPT_OTEL_FILE",
        "NATIVE_CKPT_OTEL_COLLECTOR",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
    ):
        env.pop(name, None)
    env["NATIVE_CKPT_SERVER_DISABLE_INPROC"] = "1" if request.param == "outproc" else "0"
    env.update(
        NATIVE_CKPT_SERVER_LOG=str(tmp_path / "daemon.%p.log"),
        NATIVE_CKPT_SHM_RING_BUFFER_SIZE="8MiB",
        NATIVE_CKPT_SHM_RING_BUFFER_NUM_QUEUES="1",
        NATIVE_CKPT_SHM_RING_BUFFER_SLOTS="2",
        NATIVE_CKPT_SERVER_TCP_ACCEPTORS="1",
        NATIVE_CKPT_SERVER_HANDLER_THREADS="4",
    )
    return env


def _run(env: dict[str, str], script: str) -> tuple[str, str]:
    clean_exit = False
    with subprocess.Popen(
        [sys.executable, "-c", _COMMON + textwrap.dedent(script)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=os.name == "posix",
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=60)
            assert process.returncode == 0, stdout + stderr
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    with urlopen(Request("http://127.0.0.1:4100/api/ping"), timeout=2):
                        pass
                except (URLError, TimeoutError, ConnectionError):
                    clean_exit = True
                    return stdout, stderr
                time.sleep(0.05)
            pytest.fail("checkpoint service outlived its client")
        finally:
            if not clean_exit:
                if os.name == "posix":
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                elif process.poll() is None:
                    process.kill()


def test_clean_release_has_no_shutdown_grace(daemon_env: dict[str, str], tmp_path: Path) -> None:
    stdout, stderr = _run(
        daemon_env,
        """
        from pathlib import Path
        stderr_before = os.fstat(2)
        print('training before daemon', file=sys.stderr, flush=True)
        root = create()
        stderr_after = os.fstat(2)
        assert (stderr_before.st_dev, stderr_before.st_ino) == (stderr_after.st_dev, stderr_after.st_ino)
        print('training after daemon', file=sys.stderr, flush=True)
        own_log = Path(os.environ['NATIVE_CKPT_SERVER_LOG'].replace('%p', str(os.getpid())))
        assert own_log.is_file() == (os.environ.get('NATIVE_CKPT_SERVER_DISABLE_INPROC') != '1')
        print(f'RELEASED_AT={time.monotonic()}', flush=True)
        del root
        gc.collect()
        wait_stopped()
        """,
    )
    released_at = float(stdout.split("RELEASED_AT=", 1)[1].splitlines()[0])
    assert time.monotonic() - released_at < _CLEAN_SHUTDOWN_TIMEOUT_SECONDS, "clean shutdown waited for startup grace"
    assert "training before daemon" in stderr
    assert "training after daemon" in stderr
    assert "[native_ckpt:svr][INFO]" not in stderr
    logs = list(tmp_path.glob("daemon.*.log"))
    assert len(logs) == 1
    assert "[native_ckpt:svr][INFO]" in logs[0].read_text()


def test_global_root_is_closed_at_interpreter_exit(daemon_env: dict[str, str]) -> None:
    _run(daemon_env, "ROOT = create()")


def test_destructor_finishes_async_cpu_save(daemon_env: dict[str, str], tmp_path: Path) -> None:
    destination = tmp_path / "checkpoint"
    _run(
        daemon_env,
        f"""
        import torch
        root = checkpoint.model_state.create_root(9100, 0, 1, ['localhost'], 1)
        root.register_state_dict({{'weight': torch.arange(1_048_576, dtype=torch.float32)}})
        root.finalize_registry()
        root.save_async(1, {str(destination)!r})
        del root
        gc.collect()
        wait_stopped()
        """,
    )
    import torch  # noqa: PLC0415
    import torch.distributed.checkpoint as dcp  # noqa: PLC0415

    loaded = {"weight": torch.zeros(1_048_576)}
    dcp.load(loaded, checkpoint_id=str(destination))
    torch.testing.assert_close(loaded["weight"], torch.arange(1_048_576, dtype=torch.float32))

    logs = "\n".join(path.read_text() for path in tmp_path.glob("daemon.*.log"))
    assert re.search(r"\[PERF\] Snapshot=1 Durable ranks=1 \| Time\(us\): activate_to_durable_us=\d+", logs)


def test_nonzero_local_rank_can_host(daemon_env: dict[str, str]) -> None:
    if daemon_env.get("NATIVE_CKPT_SERVER_DISABLE_INPROC") == "1":
        pytest.skip("checks embedded ownership")
    daemon_env["LOCAL_RANK"] = "1"
    _run(
        daemon_env,
        """
        from pathlib import Path
        root = checkpoint.model_state.create_root(9100, 1, 2, ['localhost'], 2)
        root.register_state_dict({'value': 1})
        root.finalize_registry()
        deadline = time.monotonic() + 10
        while True:
            try:
                request('/api/ping')
                break
            except (URLError, ConnectionError):
                assert time.monotonic() < deadline, 'nonzero rank did not start a daemon'
                time.sleep(0.05)
        assert Path(os.environ['NATIVE_CKPT_SERVER_LOG'].replace('%p', str(os.getpid()))).is_file()
        leader = checkpoint.model_state.create_root(9100, 0, 2, ['localhost'], 2)
        leader.register_state_dict({'value': 1})
        leader.finalize_registry()
        root.wait_for_async_completion()
        leader.wait_for_async_completion()
        del root, leader
        gc.collect()
        wait_stopped()
        """,
    )


@pytest.mark.parametrize("local_collector", [False, True], ids=["file", "local-collector"])
def test_telemetry_is_flushed_before_shutdown(daemon_env: dict[str, str], tmp_path: Path, local_collector: bool) -> None:
    destination = tmp_path / "telemetry.jsonl"
    daemon_env.update(NATIVE_CKPT_OTEL_FILE=str(destination))
    if local_collector:
        daemon_env["OTEL_EXPORTER_OTLP_ENDPOINT"] = "http://127.0.0.1:4100"
        daemon_env["NATIVE_CKPT_OTEL_METRICS"] = "1"
    _run(
        daemon_env,
        f"""
        root = create()
        root.save_async(1, {str(tmp_path / "checkpoint")!r})
        del root
        gc.collect()
        wait_stopped()
        """,
    )
    assert '"ckpt.save"' in destination.read_text()


def _listening(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _kill_standalone_daemons(log_dir: Path) -> None:
    for log in log_dir.glob("daemon.*.log"):
        with contextlib.suppress(OSError, ValueError):
            pid = int(log.name.split(".")[1])
            if b"checkpoint_server" in Path(f"/proc/{pid}/cmdline").read_bytes():
                os.kill(pid, signal.SIGKILL)


def _delaying_proxies(delays: dict[int, tuple[float, float]]) -> dict[int, int]:
    """Serve each daemon port through a proxy that delays its requests and replies, and map it to the proxy port."""
    loop = asyncio.new_event_loop()

    async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, delay: float) -> None:
        try:
            while data := await reader.read(65536):
                await asyncio.sleep(delay)
                writer.write(data)
                await writer.drain()
        except OSError:
            pass
        finally:
            writer.close()

    async def serve(port: int, request_delay: float, reply_delay: float) -> int:
        async def forward(client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
            try:
                daemon_reader, daemon_writer = await asyncio.open_connection("127.0.0.1", port)
            except OSError:
                client_writer.close()
                return
            await asyncio.gather(pipe(client_reader, daemon_writer, request_delay), pipe(daemon_reader, client_writer, reply_delay))

        server = await asyncio.start_server(forward, "127.0.0.1", 0)
        return server.sockets[0].getsockname()[1]

    proxies = {port: loop.run_until_complete(serve(port, *delay)) for port, delay in delays.items()}
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return proxies


def test_relaying_peer_outlives_its_relay(daemon_env: dict[str, str], tmp_path: Path) -> None:
    # Slow coordinator requests let training exit before durability; slow replies from peer 5 hold peer 3's relay open.
    ports = range(4100, 4106)
    proxies = _delaying_proxies({4100: (1.5, 0.0), 4105: (0.0, 0.3)})
    peers = [f"localhost:{proxies.get(port, port)}" for port in ports]
    script = _COMMON + textwrap.dedent(
        f"""
        import torch
        rank = int(sys.argv[1])
        root = checkpoint.model_state.create_root(9100, rank, {len(peers)}, {peers!r}, 1, {len(peers)})
        root.register_state_dict({{'weight': torch.arange(4, dtype=torch.float32) + rank}})
        root.finalize_registry()
        root.save_async(1, {str(tmp_path / "checkpoint")!r})
        root.wait_for_async_completion()
        """,
    )
    children = [
        subprocess.Popen([sys.executable, "-c", script, str(rank)], env=daemon_env, start_new_session=True) for rank in range(len(peers))
    ]
    try:
        deadline = time.monotonic() + 60
        for child in children:
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(timeout=max(0.1, deadline - time.monotonic()))
        while any(_listening(port) for port in ports) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert [child.poll() for child in children] == [0] * len(peers)
        assert not any(_listening(port) for port in ports), "a peer daemon never learned that the checkpoint is durable"
    finally:
        for child in children:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
        if any(_listening(port) for port in ports):
            _kill_standalone_daemons(tmp_path)
