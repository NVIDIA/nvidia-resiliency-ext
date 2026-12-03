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

from typing import Dict, List

from .dist_utils import all_gather_object, is_all_true


class NameMapper:
    """Assign stable section IDs in the same order on every rank."""

    def __init__(self, pg=None):
        self.group = pg
        self.section_name_to_id: Dict[str, int] = {}
        self.id_to_section_name: List[str] = []

    @property
    def section_counter(self) -> int:
        return len(self.id_to_section_name)

    def gather_and_assign_ids(self, section_names: List[str]) -> None:
        known = all(name in self.section_name_to_id for name in section_names)
        if is_all_true(known, self.group):
            return
        for names in all_gather_object(section_names, self.group):
            for name in names:
                if name not in self.section_name_to_id:
                    self.section_name_to_id[name] = self.section_counter
                    self.id_to_section_name.append(name)

    def get_section_name(self, section_id: int) -> str:
        return self.id_to_section_name[section_id]

    def get_section_id(self, section_name: str) -> int:
        return self.section_name_to_id[section_name]
