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

import inspect

import pytest

from nvidia_resiliency_ext.attribution import straggler


@pytest.fixture
def _straggler_init_shutdown():
    straggler.Detector.initialize()
    try:
        yield
    finally:
        straggler.Detector.shutdown()


@pytest.fixture
def _straggler_shutdown_at_exit():
    try:
        yield
    finally:
        straggler.Detector.shutdown()


def test_fail_if_not_initialized():
    with pytest.raises(RuntimeError):
        with straggler.Detector.detection_section("section00"):
            pass


@pytest.mark.skip(reason="does not work with Cython")
def test_unique_name_is_enforced(_straggler_init_shutdown):
    with straggler.Detector.detection_section("section00"):
        pass
    with pytest.raises(ValueError):
        with straggler.Detector.detection_section("section00"):
            pass


@pytest.mark.skip(reason="does not work with Cython")
def test_default_names_are_unique(_straggler_init_shutdown):
    with straggler.Detector.detection_section():
        pass
    with straggler.Detector.detection_section():
        pass
    assert len(straggler.Detector.custom_sections) == 2
    sections = list(straggler.Detector.custom_sections.values())
    assert sections[0].name != sections[1].name


@pytest.mark.skip(reason="does not work with Cython")
def test_with_block_location_is_used(_straggler_init_shutdown):
    # ensure that the location of the "with" block is correctly identified
    section = straggler.Detector.detection_section()
    _ = 1
    _ = 2
    with section:
        pass
    sections = list(straggler.Detector.custom_sections.values())
    frameinfo = inspect.getframeinfo(inspect.currentframe())
    # NOTE assumption: "with" block is 3 lines before the `getframeinfo`
    expected_postfix = f"{frameinfo.filename}:{frameinfo.lineno-3}"
    assert sections[0].location.endswith(expected_postfix)


def test_periodic_capture(_straggler_shutdown_at_exit):
    # check that fraction of section entries is monitored with profiling_interval>1
    straggler.Detector.initialize(profiling_interval=2)
    for _ in range(4):
        with straggler.Detector.detection_section(name="one", profile_cuda=False):
            pass
    report = straggler.Detector.generate_report()
    assert report.local_section_summaries["one"][straggler.Statistic.NUM] == 2


def test_cuda_profiling_removed(_straggler_init_shutdown):
    with pytest.raises(ValueError, match="CUDA kernel profiling has been removed"):
        with straggler.Detector.detection_section("one", profile_cuda=True):
            pass
    with pytest.raises(ValueError, match="CUDA kernel profiling has been removed"):
        straggler.Detector.wrap_callables([], profile_cuda=True)


def test_can_handle_empty_elapseds(_straggler_init_shutdown):
    assert not straggler.Detector.generate_report().local_section_summaries
    with straggler.Detector.detection_section("one"):
        pass
    assert "one" in straggler.Detector.generate_report().local_section_summaries
    assert not straggler.Detector.generate_report().local_section_summaries


def test_section_scores_across_windows(_straggler_init_shutdown, monkeypatch):
    from nvidia_resiliency_ext.attribution.straggler import straggler as detector_module

    now = 0
    monkeypatch.setattr(detector_module.time, "perf_counter_ns", lambda: now)
    for duration in (1_000_000, 2_000_000):
        with straggler.Detector.detection_section("step"):
            now += duration
        report = straggler.Detector.generate_report()
    assert report.section_individual_perf_scores["step"][0] == 0.5
    assert report.section_relative_perf_scores["step"][0] == 1.0
    rank = straggler.StragglerId(0, report.rank_to_node[0])
    assert report.identify_stragglers() == {
        "straggler_sections_individual": {"step": {rank}},
        "straggler_sections_relative": {},
    }
    assert not report.identify_stragglers(section_indiv_threshold=0.5)[
        "straggler_sections_individual"
    ]
