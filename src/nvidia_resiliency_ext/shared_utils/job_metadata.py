# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Helpers for job metadata derived from launcher environment variables."""

import os


def job_user_from_env() -> str | None:
    """Read job user from SLURM_JOB_USER or USER env."""
    return os.environ.get("SLURM_JOB_USER") or os.environ.get("USER") or None


def job_id_from_env() -> str | None:
    """Return the job id of the current cluster (Slurm job id, or JobSet UID on Kubernetes)."""
    from nvidia_resiliency_ext.shared_utils.cluster import get_cluster

    return get_cluster().job_id()
