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

import collections
import dataclasses
import time
from typing import Any, Dict, Mapping, Optional

import torch

from . import dist_utils
from .name_mapper import NameMapper
from .statistics import Statistic

_SummaryType = Mapping[Statistic, float]  # type alias for section statistics


@dataclasses.dataclass(frozen=True)
class StragglerId:
    """
    Straggler identity
    """

    rank: int
    node: str


@dataclasses.dataclass(frozen=True)
class Report:
    """
    There are two types of performance scores provided in this report:
    - Relative performance scores (0...1) that compare the performance of the current rank to the best performing rank.
    - Individual performance scores (0...1) that compare the performance of the current rank to the rank's past performance.

    Relative scores need inter-rank synchronization to be computed, while individual scores can be computed on each rank separately.
    All performance scores can be interpreted as a ratio of: current performance/reference performance.

    For example:
    - If the relative performance score is 0.5, it means that the current rank is 2x slower than the best performing rank.
    - If the individual performance score is 0.5, it means that the current rank is 2x slower than its best performance.

    If `gather_on_rank0=True`: `*_perf_scores` fields contain results for all ranks (only on rank0; otherwise undefined).
    If `gather_on_rank0=False`: `*_perf_scores` fields contain only current rank results.

    Containers can be empty if there are no results.

    Attributes:
    - `section_relative_perf_scores`: Section name -> (Rank -> Section relative performance score).
    - `section_individual_perf_scores`: Section name -> (Rank -> Section individual performance score).
    - `rank_to_node`: Rank -> Node name, an auxiliary mapping useful for results reporting.
    - `local_section_summaries`: Local (e.g., this rank) timing stats for each user-defined section/context.
    - `generate_report_elapsed_time`: How long it took to generate this report.
    - `gather_on_rank0`: Mode for results gathering.
    - `rank`: Rank of the current report. `None` if not corresponding to any rank (i.e., `gather_on_rank0=True`).
    """

    section_relative_perf_scores: Mapping[str, Mapping[int, float]]
    section_individual_perf_scores: Mapping[str, Mapping[int, float]]
    rank_to_node: Mapping[int, str]
    local_section_summaries: Mapping[str, Any]
    generate_report_elapsed_time: float
    gather_on_rank0: bool
    rank: Optional[int]

    def identify_stragglers(
        self,
        *,
        section_rel_threshold: float = 0.75,
        section_indiv_threshold: float = 0.75,
    ) -> Dict[str, Any]:
        """Identify slow ranks for each section using performance score thresholds.

        Args:
            section_rel_threshold (float): The threshold for relative sections performance scores. Default is 0.75
            section_indiv_threshold (float): The threshold for individual section performance scores. Default is 0.75

        Returns:
            Dict with string keys:
                - 'straggler_sections_relative' (Dict[str, Set[StragglerId]]): Sections with ranks having relative performance scores below the threshold
                - 'straggler_sections_individual' (Dict[str, Set[StragglerId]]): Sections with ranks having individual performance scores below the threshold
        """

        stragglers: Dict[str, Any] = {
            'straggler_sections_relative': {},
            'straggler_sections_individual': {},
        }

        if self.section_relative_perf_scores:
            for (
                section,
                perf_scores,
            ) in self.section_relative_perf_scores.items():
                if straggler_ranks := {
                    StragglerId(rank=r, node=self.rank_to_node[r])
                    for r, d in perf_scores.items()
                    if d < section_rel_threshold
                }:
                    stragglers['straggler_sections_relative'][section] = straggler_ranks

        if self.section_individual_perf_scores:
            for (
                section,
                perf_scores,
            ) in self.section_individual_perf_scores.items():
                if straggler_ranks := {
                    StragglerId(rank=r, node=self.rank_to_node[r])
                    for r, d in perf_scores.items()
                    if d < section_indiv_threshold
                }:
                    stragglers['straggler_sections_individual'][section] = straggler_ranks

        return stragglers


class ReportGenerator:
    """This class is responsible for generating the performance report, based
    on the wall-clock timing summaries for each section.

    It is guaranteed that `.generate_report` is called on all ranks,
    so any required data synchronization can be done here.
    """

    def __init__(
        self,
        scores_to_compute,
        gather_on_rank0=True,
        pg=None,
        node_name='<notset>',
    ) -> None:
        """
        Args:
            scores_to_compute (list): List of scores to compute, e.g. ['relative_perf_scores', 'individual_perf_scores']
            gather_on_rank0 (bool): If True, report on rank 0 includes results for all ranks, reports on other ranks are empty
                                    If False, report on any rank contains just the results for that particular rank
            pg: Process group for communication
            node_name: User-friendly name of the current node, that will be used in reports
        """
        self.is_computing_rel_scores = 'relative_perf_scores' in scores_to_compute
        self.is_computing_indiv_scores = 'individual_perf_scores' in scores_to_compute
        self.gather_on_rank0 = gather_on_rank0
        self.group = pg
        self.rank = dist_utils.get_rank(self.group)
        self.node_name = node_name

        # Best median observed on this rank for each section.
        self.min_local_section_times: Dict[str, float] = collections.defaultdict(
            lambda: float('inf')
        )

        self.name_mapper = NameMapper(pg=pg)
        self.rank_to_node: Dict[int, str] = collections.defaultdict(lambda: '<unk>')

    def _compute_sections_perf_scores(
        self,
        sections_summaries: Mapping[str, _SummaryType],
        reference: Mapping[str, float],
    ) -> Mapping[str, float]:
        """Compute local rank performance scores (0...1) for each custom section."""

        # Section scoring algorithm outline:
        # for each section calculate ratio: reference median time / median time on this rank
        # where "reference median time" can be:
        # - min median time across all ranks (aka "workload min")
        # - min median time observed on this rank (aka "rank historical min")
        # I.e. if a rank median time for a section is 2x higher than median on the fastest rank,
        # and the reference is "workload min", the rank will get a score 0.5
        # I.e. if a rank median time for a section is 2x higher that the minimum ever observed
        # on this rank, and the reference is "rank historical min", the rank will get a score 0.5

        section_to_score = {}
        for section, summary in sections_summaries.items():
            score = reference[section] / summary[Statistic.MED]
            section_to_score[section] = score
        return section_to_score

    def _all_reduce_times(self, section_summaries):
        """Find the fastest median per section. A missing rank makes the comparison undefined."""
        num_sections = self.name_mapper.section_counter
        times = torch.full((num_sections,), -1.0, device="cpu")
        for name, summary in section_summaries.items():
            times[self.name_mapper.get_section_id(name)] = summary[Statistic.MED]
        if num_sections:
            times = times.to(dist_utils.get_device_for_backend(self.group))
            dist_utils.all_reduce(times, op=torch.distributed.ReduceOp.MIN, group=self.group)
        return {
            self.name_mapper.get_section_name(i): value if value >= 0 else float("nan")
            for i, value in enumerate(times.tolist())
        }

    def _maybe_gather_rank_to_node(self) -> None:
        """Gather auxiliary rank to node mapping if not gathered yet"""
        if not self.rank_to_node:
            if self.gather_on_rank0:
                gathered_rank_node = dist_utils.all_gather_object(
                    (self.rank, self.node_name), self.group
                )
                self.rank_to_node = dict(gathered_rank_node)
            else:
                # if results are not gathered on rank0,
                # just put the current rank and node into the mapping,
                # in this case each rank deals only with its own results
                self.rank_to_node[self.rank] = self.node_name

    def _gather_results_on_rank0(self, individual_scores, relative_scores):
        num_sections = self.name_mapper.section_counter
        if not num_sections:
            return {}, {}

        # A fixed section order lets each rank send just its scores. Missing samples stay NaN.
        scores = torch.full((2, num_sections), float("nan"), device="cpu")
        for row, section_scores in enumerate((individual_scores, relative_scores)):
            for name, score in section_scores.items():
                scores[row, self.name_mapper.get_section_id(name)] = score
        gathered = dist_utils.gather_on_rank0(scores, group=self.group)
        individual = collections.defaultdict(dict)
        relative = collections.defaultdict(dict)
        if self.rank == 0:
            for rank, rank_scores in enumerate(gathered):
                for i, name in enumerate(self.name_mapper.id_to_section_name):
                    if self.is_computing_indiv_scores:
                        individual[name][rank] = rank_scores[0, i].item()
                    if self.is_computing_rel_scores:
                        relative[name][rank] = rank_scores[1, i].item()
        return dict(individual), dict(relative)

    def generate_report(
        self,
        section_summaries: Mapping[str, _SummaryType],
    ):
        """Generate a performance report based on the given summaries.

        All ranks need to call .generate_report, as there can be synchronization between ranks.

        If `gather_on_rank0` is True:
            - The report on rank 0 includes results for all ranks.
            - On all other ranks the return value is None.

        If `gather_on_rank0` is False:
            - The report on any rank contains just the results for that particular rank.

        Args:
            section_summaries (dict): Timing stats collected for user-defined sections on the current rank.

        Returns:
            A `Report` object containing the performance scores and summaries,
            or None if gather_on_rank0 is True and the current rank is not 0
        """

        report_start = time.perf_counter_ns()

        # The process group may have been initialized after the detector.
        self.rank = dist_utils.get_rank(self.group)

        self._maybe_gather_rank_to_node()
        if self.is_computing_rel_scores or self.gather_on_rank0:
            self.name_mapper.gather_and_assign_ids(list(section_summaries))

        individual = {}
        if self.is_computing_indiv_scores:
            for name, summary in section_summaries.items():
                self.min_local_section_times[name] = min(
                    self.min_local_section_times[name], summary[Statistic.MED]
                )
            individual = self._compute_sections_perf_scores(
                section_summaries, self.min_local_section_times
            )

        relative = {}
        if self.is_computing_rel_scores:
            relative = self._compute_sections_perf_scores(
                section_summaries, self._all_reduce_times(section_summaries)
            )

        if self.gather_on_rank0:
            individual_by_rank, relative_by_rank = self._gather_results_on_rank0(
                individual, relative
            )
            if self.rank != 0:
                return None
        else:
            individual_by_rank = {name: {self.rank: score} for name, score in individual.items()}
            relative_by_rank = {name: {self.rank: score} for name, score in relative.items()}

        return Report(
            section_relative_perf_scores=relative_by_rank,
            section_individual_perf_scores=individual_by_rank,
            local_section_summaries=section_summaries,
            rank_to_node=dict(self.rank_to_node),
            rank=self.rank,
            gather_on_rank0=self.gather_on_rank0,
            generate_report_elapsed_time=(time.perf_counter_ns() - report_start) * 1e-6,
        )
