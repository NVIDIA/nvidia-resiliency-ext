# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.26)
project(nvrx LANGUAGES NONE)

option(NVRX_BUILD_METADATA_PICKLER "Build the C++ checkpoint metadata writer" ON)

if(NVRX_BUILD_METADATA_PICKLER)
    enable_language(CXX)
    add_subdirectory(metadata_pickler)
endif()
