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

import os
import subprocess
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext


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


def build(setup_kwargs):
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
