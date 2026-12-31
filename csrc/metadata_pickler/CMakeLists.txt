# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module
             OPTIONAL_COMPONENTS Development.SABIModule)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# On CPython 3.11 nanobind falls back to the interpreter-specific ABI.
nanobind_add_module(metadata_pickler STABLE_ABI NOMINSIZE PROTECT_STACK native.cpp)
target_include_directories(metadata_pickler SYSTEM PRIVATE ${Python_INCLUDE_DIRS} "${NB_DIR}/include")
target_compile_features(metadata_pickler PRIVATE cxx_std_20)
set_target_properties(metadata_pickler PROPERTIES OUTPUT_NAME _native)
install(TARGETS metadata_pickler
    LIBRARY DESTINATION nvidia_resiliency_ext/checkpointing/async_ckpt/_metadata_pickler
    COMPONENT metadata-pickler)
