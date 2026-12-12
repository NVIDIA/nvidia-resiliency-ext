# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import glob
import os
import shutil
import subprocess
import sys


def _compile_protos(proto_dir, proto_filenames):
    """
    Compile multiple .proto files in a single protoc invocation.

    Args:
        proto_dir: Directory containing the .proto files and where output will be generated
        proto_filenames: List of .proto file names (e.g., ['nvhcd.proto', 'nvrx_interface.proto'])

    Returns:
        list: Names of proto files that were successfully compiled

    Raises:
        subprocess.CalledProcessError: If protoc compilation fails
    """
    # Filter to only existing proto files
    existing_protos = []
    for proto_filename in proto_filenames:
        proto_file = os.path.join(proto_dir, proto_filename)
        if os.path.exists(proto_file):
            existing_protos.append(proto_filename)
        else:
            print(f"WARNING: Proto file not found: {proto_file}")

    if not existing_protos:
        return []

    print(f"Compiling {len(existing_protos)} proto file(s): {', '.join(existing_protos)}")

    # The key is to use -I (proto_path) pointing to src directory
    # and specify proto files as paths relative to src
    # This makes protoc generate imports with the full package path
    src_dir = os.path.join(os.path.dirname(proto_dir), "..", "..")  # Go up to src/
    src_dir = os.path.abspath(src_dir)

    # Proto files relative to src directory
    # e.g., nvidia_resiliency_ext/shared_utils/proto/nvhcd.proto
    proto_paths_rel_to_src = [
        os.path.join("nvidia_resiliency_ext", "shared_utils", "proto", f) for f in existing_protos
    ]

    # Compile all proto files in a single protoc invocation
    cmd = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        f"-I{src_dir}",  # Use src as the import path root
        f"--python_out={src_dir}",
        f"--pyi_out={src_dir}",
        f"--grpc_python_out={src_dir}",
        *proto_paths_rel_to_src,  # Pass relative paths
    ]

    subprocess.run(cmd, check=True)

    # Report generated files
    print(f"✓ Successfully compiled {len(existing_protos)} proto file(s)")
    for proto_filename in existing_protos:
        base_name = proto_filename.replace('.proto', '')
        generated_files = [
            f"{base_name}_pb2.py",
            f"{base_name}_pb2.pyi",
            f"{base_name}_pb2_grpc.py",
        ]
        for gen_file in generated_files:
            print(f"  Generated: {os.path.join(proto_dir, gen_file)}")

    return existing_protos


_NATIVE_PACKAGE_DIR = os.path.join("src", "nvidia_resiliency_ext", "checkpointing", "native")


def _env_flag(name, default):
    return os.environ.get(name, default).strip().lower() not in ("0", "off", "false", "no", "")


def _run_logged(command, log_path):
    """Run a command, write its output to a log file and echo it, and fail with the log tail on error."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    tail = []
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("+ " + " ".join(command) + "\n")
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        )
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
            tail.append(line)
            del tail[:-60]
        if process.wait() != 0:
            raise RuntimeError(
                f"Native checkpointing build failed ({command[0]} exit {process.returncode}); "
                f"the full log is {log_path}. Last lines:\n" + "".join(tail)
            )


def _native_files():
    """Return the built native extensions and whether the checkpoint server is present."""
    package_dir = os.path.abspath(_NATIVE_PACKAGE_DIR)
    extensions = glob.glob(os.path.join(package_dir, "checkpoint*.so"))
    return extensions, os.path.exists(os.path.join(package_dir, "checkpoint_server"))


def _compile_native():
    """Compile the native checkpointing extension and checkpoint server into the Python package.

    Needs Python 3.12 or newer, CMake 3.31 or newer, a C++26 compiler and the CUDA toolkit. Any failure
    raises an error.
    """
    if sys.version_info < (3, 12):
        raise RuntimeError("Native checkpointing needs Python 3.12 or newer")
    if not os.path.exists("CMakeLists.txt"):
        raise RuntimeError("Native checkpointing sources (CMakeLists.txt, csrc/, cmake/) are missing")

    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("Native checkpointing needs CMake 3.31 or newer")

    build_dir = os.path.join("build", "native")
    package_dir = os.path.abspath(_NATIVE_PACKAGE_DIR)
    configure = [
        cmake,
        "-S",
        ".",
        "-B",
        build_dir,
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPython3_EXECUTABLE={sys.executable}",
        f"-DNVRX_NATIVE_PKG_DIR={package_dir}",
        "-DBUILD_TESTING=OFF",
        "-DPHOENIX_BUILD_BENCHMARK=OFF",
        "-DPHOENIX_BUILD_PYTHON_BINDINGS=ON",
        f"-DPHOENIX_REQUIRE_CUDA={'ON' if _env_flag('NVRX_NATIVE_REQUIRE_CUDA', '1') else 'OFF'}",
        f"-DNVRX_RELEASE_CPU_BASELINE={'ON' if _env_flag('NVRX_NATIVE_CPU_BASELINE', '1') else 'OFF'}",
    ]
    if shutil.which("ninja"):
        configure[1:1] = ["-G", "Ninja"]
    configure += os.environ.get("NVRX_NATIVE_CMAKE_ARGS", "").split()

    log_path = os.path.join(build_dir, "build.log")
    print(f"Native checkpointing: building, log in {log_path}", flush=True)
    _run_logged(configure, log_path)
    _run_logged(
        [cmake, "--build", build_dir, "--target", "checkpoint", "checkpoint_server", "--parallel"],
        log_path,
    )

    extensions, server = _native_files()
    if not extensions or not server:
        raise RuntimeError(f"Native checkpointing build did not produce its files in {package_dir}")


def _prepare_native():
    """Handle NVRX_BUILD_NATIVE: "0" (the default) packages no native code, "1" compiles it and
    packages it, and "prebuilt" packages the files that an earlier build left in the package."""
    mode = os.environ.get("NVRX_BUILD_NATIVE", "0").strip().lower()
    extensions, server = _native_files()
    if mode in ("0", "off", "false", "no", ""):
        if extensions or server:
            print(
                "WARNING: built native checkpointing files are in the package and will be included "
                "in the wheel; remove them with 'tools/build.sh clean' for a Python-only wheel"
            )
        print("Native checkpointing: not built (NVRX_BUILD_NATIVE=0)")
    elif mode in ("1", "on", "true", "yes"):
        _compile_native()
    elif mode == "prebuilt":
        if sys.version_info < (3, 12):
            raise RuntimeError("Native checkpointing needs Python 3.12 or newer")
        if not extensions or not server:
            raise RuntimeError(
                "NVRX_BUILD_NATIVE=prebuilt found no built native files in "
                f"{_NATIVE_PACKAGE_DIR}; run 'tools/build.sh' first"
            )
        print("Native checkpointing: packaging the prebuilt files")
    else:
        raise RuntimeError(f"NVRX_BUILD_NATIVE must be 0, 1 or prebuilt, not {mode!r}")


def build(setup_kwargs):
    from pybind11.setup_helpers import Pybind11Extension, build_ext

    # Generate gRPC Python files from .proto files
    proto_dir = os.path.join("src", "nvidia_resiliency_ext", "shared_utils", "proto")
    proto_files = [
        "nvhcd.proto",  # Health check service
        "data_records_aggregation.proto",  # gRPC data record (log chunk, end report) streams
        "nvrx_interface.proto",  # NVRx cycle info and the CycleAnalyzer's service
    ]

    try:
        # Compile all proto files in one go (more efficient than one-by-one)
        compiled = _compile_protos(proto_dir, proto_files)

        if not compiled:
            print("WARNING: No proto files found to compile")

    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Failed to compile protobuf files: {e}")
        print("Note: gRPC services require grpcio-tools:")
        print("  pip install grpcio-tools")
        raise
    except Exception as e:
        print(f"\nERROR: Unexpected error during proto compilation: {e}")
        raise

    _prepare_native()

    # Fast writer for checkpoint .metadata files. Needs only a C++ compiler. If it fails to compile, the
    # build continues and the checkpointing code falls back to its pure-Python writer.
    ext_modules = [
        Pybind11Extension(
            'nvidia_resiliency_ext.checkpointing.async_ckpt._metadata_pickler._native',
            [
                'src/nvidia_resiliency_ext/checkpointing/async_ckpt/_metadata_pickler/native_src/native.cpp'
            ],
            extra_compile_args=['-O3'],
            language='c++',
            cxx_std=20,
            optional=True,
        )
    ]
    setup_kwargs.update(
        {
            "ext_modules": ext_modules,
            "cmdclass": {"build_ext": build_ext},
            "zip_safe": False,
        }
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["native"]:
        _compile_native()
    else:
        sys.exit("Usage: python build.py native")
