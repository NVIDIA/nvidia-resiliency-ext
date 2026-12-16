"""Test-suite-wide pytest hooks.

Each integration test needs a process of its own, as ctest runs them, because
a process registers each rank with a checkpoint daemon only once. The test
starts once the daemon of the test before it has wound down.

One noisy torch logger is silenced because it otherwise breaks pytest-cmake's
test discovery on macOS.

`torch.distributed.elastic.multiprocessing.redirects` calls `get_libc()` at
module load time (see `libc = get_libc()` at the module body). On macOS that
goes down the `IS_MACOS` branch and logs:

    NOTE: Redirects are currently not supported in Windows or MacOs.

pytest-cmake's discoverer (`PytestAddTests.cmake`) captures both stdout and
stderr from `pytest --collect-only -q` into one buffer, then parses lines as
test IDs. The torch warning ends up smushed into a ctest test name and ctest
later fails with `file or directory not found: W0524 ... NOTE: Redirects ...`.

Pre-creating the logger here and pinning its level above WARNING makes the
subsequent `logger.warning(...)` inside `get_libc()` a no-op. Python's logger
registry is keyed by name, so by the time torch's module does
`logger = logging.getLogger(__name__)`, it gets the already-configured logger.
"""

from __future__ import annotations

import importlib.util
import logging
import time
import urllib.request

import pytest

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001
        return False


# These tests need the native build of the package and Megatron-LM, which defines the sharded tensor types.
if not (
    _importable("nvidia_resiliency_ext.checkpointing.native.checkpoint")
    and _importable("megatron.core.dist_checkpointing.mapping")
):
    collect_ignore_glob = ["test_*.py", "ckpt_stress.py"]

_WIND_DOWN_TIMEOUT_SECONDS = 30
_integration_tests_run: list[str] = []


def _checkpoint_daemon_answers() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:4100/api/ping", timeout=2):
            return True
    except OSError:
        return False


@pytest.fixture(autouse=True)
def _earlier_checkpoint_daemon_wound_down(request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("integration") is None:
        return
    if _integration_tests_run:
        message = f"integration tests need a process each, as ctest runs them; {_integration_tests_run[0]} ran in this one"
        pytest.fail(message, pytrace=False)
    _integration_tests_run.append(request.node.nodeid)
    deadline = time.monotonic() + _WIND_DOWN_TIMEOUT_SECONDS
    while _checkpoint_daemon_answers():
        if time.monotonic() >= deadline:
            raise TimeoutError("the checkpoint daemon of an earlier test did not wind down")
        time.sleep(0.05)
