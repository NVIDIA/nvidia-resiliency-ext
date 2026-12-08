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

import random
from unittest.mock import patch

import numpy as np
import torch
import torch.multiprocessing as mp

from nvidia_resiliency_ext.attribution import straggler

from ._utils import multiprocessing_execute_join, multiprocessing_execute_start

#
# Goal of this test module is to check the number of `all_gather_object` calls
# these can be costly, so we want to be sure that there are no unnecessary calls.
#

RANK_DONE_TIMEOUT = 30


def _get_summary(timings):
    stats = {
        straggler.Statistic.MIN: np.min(timings),
        straggler.Statistic.MAX: np.max(timings),
        straggler.Statistic.MED: np.median(timings),
        straggler.Statistic.AVG: np.mean(timings),
        straggler.Statistic.STD: (np.std(timings).item() if len(timings) > 1 else float("nan")),
        straggler.Statistic.NUM: len(timings),
    }
    return stats


def _test_num_of_all_gather_object_calls(*args, **kwargs):

    orig_all_gather_obj = torch.distributed.all_gather_object

    rank = torch.distributed.get_rank()
    random.seed(rank)

    scores_to_compute = ['relative_perf_scores']
    report_gen = straggler.reporting.ReportGenerator(
        scores_to_compute,
        gather_on_rank0=True,
        node_name=f'testnode{rank}',
    )

    # this is just to make the dummy section names longer
    SECTION_POSTFIX = '_' * 32

    # 1. report 32 common sections; each section has its dummy summary
    section_summaries = {
        f'section{k}_{SECTION_POSTFIX}': _get_summary(np.ones(8)) for k in range(32)
    }

    with patch('torch.distributed.all_gather_object', wraps=orig_all_gather_obj) as mock_all_gather:
        _ = report_gen.generate_report(section_summaries=section_summaries)
        assert mock_all_gather.call_count == 2  # initial sync: section names, nodenames

    # 2. next report with same 32 common sections
    with patch('torch.distributed.all_gather_object', wraps=orig_all_gather_obj) as mock_all_gather:
        _ = report_gen.generate_report(section_summaries=section_summaries)
        assert mock_all_gather.call_count == 0  # no all gather object calls this time

    # 3. report with 32 old and 32 new sections
    new_section_summaries = {
        f'new_section{k}_{SECTION_POSTFIX}': _get_summary(np.ones(8)) for k in range(32)
    }
    new_section_summaries.update(section_summaries)

    with patch('torch.distributed.all_gather_object', wraps=orig_all_gather_obj) as mock_all_gather:
        _ = report_gen.generate_report(section_summaries=new_section_summaries)
        assert mock_all_gather.call_count == 1  #  sync: section names

    # 4. next report with same 32 old and 32 new sections
    with patch('torch.distributed.all_gather_object', wraps=orig_all_gather_obj) as mock_all_gather:
        _ = report_gen.generate_report(section_summaries=new_section_summaries)
        assert mock_all_gather.call_count == 0  #  there are no new section names to synchronize

    # 5. old sections for ranks != 0, new section for rank 0
    if rank == 0:
        section_summaries5_rank0 = {'the_latest_section_rank0': _get_summary(np.ones(8))}
    else:
        section_summaries5_rank0 = section_summaries
    with patch('torch.distributed.all_gather_object', wraps=orig_all_gather_obj) as mock_all_gather:
        _ = report_gen.generate_report(section_summaries=section_summaries5_rank0)
        assert mock_all_gather.call_count == 1  #  new section on rank0, so another sync was needed


def test_all_gather_object_calls_num():

    mp_ctx = mp.get_context("spawn")

    rank_processes = multiprocessing_execute_start(
        worker_fn=_test_num_of_all_gather_object_calls,
        mp_ctx=mp_ctx,
        world_size=4,
        backend="gloo",
        dist_store_type="file",
    )

    ret_codes = multiprocessing_execute_join(rank_processes, timeout=RANK_DONE_TIMEOUT)
    assert all(ret_code == 0 for ret_code in ret_codes)
