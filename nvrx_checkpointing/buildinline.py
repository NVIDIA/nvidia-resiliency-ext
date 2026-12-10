# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
CURRENT_HASH = None
SHLIB_NAME = "checkpoint.abi3.so"
SERVER_NAME = "checkpoint_server"


def _try_get_rank() -> int | None:
    rank: int | None = None
    rank = int(os.environ.get("RANK")) if os.environ.get("RANK") else None
    try:
        import torch  # noqa: F401, PLC0415
        import torch.distributed as dist  # noqa: PLC0415

        if dist.is_initialized():
            rank = dist.get_rank()
    except ImportError:
        pass
    return rank


def get_native_build_dir() -> Path:
    if os.environ.get("MEGATRON_NATIVE_BUILD_DIR"):
        return Path(os.environ["MEGATRON_NATIVE_BUILD_DIR"]).resolve()
    return SCRIPT_DIR / "build"


def get_vcpkg_cmake_args() -> list[str]:
    root = os.environ.get("VCPKG_ROOT")
    return [f"-DVCPKG_ROOT={Path(root).expanduser().resolve()}"] if root else []


def _is_git_repo() -> bool:
    return (
        subprocess.run(
            [shutil.which("git") or "git", "rev-parse", "--git-dir"],
            capture_output=True,
            check=False,
            cwd=SCRIPT_DIR,
        ).returncode
        == 0
    )


def _compute_source_hash() -> str:
    ls = subprocess.run(
        [shutil.which("git") or "git", "ls-files"],
        capture_output=True,
        text=True,
        check=True,
        cwd=SCRIPT_DIR,
    )
    files = sorted(ls.stdout.splitlines())
    if not files:
        raise RuntimeError(
            f"No files found in git repository to hash for {SCRIPT_DIR}.",
        )
    h = hashlib.sha256()
    for f in files:
        h.update((SCRIPT_DIR / f).read_bytes())
    return h.hexdigest()


def build_native_extensions() -> None:
    if not hasattr(build_native_extensions, "CURRENT_HASH"):
        build_native_extensions.CURRENT_HASH: str | None = None  # type: ignore[attr-defined]
    if build_native_extensions.CURRENT_HASH is not None:
        return

    native_build_dir = get_native_build_dir()
    rank = _try_get_rank()
    hash_file = native_build_dir / "source.hash"
    build_native_extensions.CURRENT_HASH = _compute_source_hash()
    # A matching hash only counts with the artifacts present, because rebuilding is what restores them.
    if (
        hash_file.is_file()
        and hash_file.read_text().strip() == build_native_extensions.CURRENT_HASH
        and (native_build_dir / SHLIB_NAME).is_file()
        and (native_build_dir / SERVER_NAME).is_file()
    ):
        return

    if rank is not None and rank != 0:
        sys.stderr.write(f"[nvrx_checkpointing] src_hash={CURRENT_HASH} rank={rank}: waiting for rank 0 to complete native build...\n")
        while True:
            if hash_file.is_file() and hash_file.read_text().strip() == build_native_extensions.CURRENT_HASH:
                break
            time.sleep(1)
        sys.stderr.write(f"[nvrx_checkpointing] src_hash={CURRENT_HASH} rank={rank}: native build complete.\n")
        return

    cmake_exe = shutil.which("cmake")
    if cmake_exe is None:
        raise RuntimeError("CMake is not installed or not found in PATH.")
    native_build_dir.mkdir(parents=True, exist_ok=True)
    (native_build_dir / "CMakeCache.txt").unlink(missing_ok=True)
    configure_cmd = [
        cmake_exe,
        "-B",
        native_build_dir.as_posix(),
        "-S",
        SCRIPT_DIR.as_posix(),
        "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
        "--debug-trycompile",
        *get_vcpkg_cmake_args(),
    ]
    sys.stderr.write(f"configure_cmd: {' '.join(configure_cmd)}\n")
    subprocess.run(configure_cmd, check=True)
    subprocess.run([cmake_exe, "--build", str(native_build_dir), "-j16"], check=True)
    sys.stderr.write(f"[nvrx_checkpointing] src_hash={CURRENT_HASH} rank={rank}: native build complete.\n")
    # Write hash file to signal to waiting ranks that the build is complete.
    hash_file.write_text(build_native_extensions.CURRENT_HASH)


def get_path_dir() -> Path:
    """The directory that holds the native extension and the checkpoint server."""
    beside_sources = SCRIPT_DIR / SHLIB_NAME
    if beside_sources.is_file() and not beside_sources.is_symlink():
        return SCRIPT_DIR
    spec = importlib.util.find_spec(f"nvrx_checkpointing.checkpoint")
    if spec is not None and spec.origin is not None:
        return Path(spec.origin).parent.resolve()
    if _is_git_repo():
        build_native_extensions()
        return get_native_build_dir()
    return SCRIPT_DIR
