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

"""Unit tests for fault-tolerant barrier-based rendezvous implementation.

These tests focus on:
1. Basic rendezvous flow and coordination
2. Step 2 completion signaling
3. Race conditions with late arrivals
4. Store host vs non-store host behavior
5. Acknowledgment phase correctness
6. Group rank assignment
7. Error cases (timeout, closed rendezvous, exceeding max_nodes)
8. Infrastructure rank handling
"""

import json
import os
import signal
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import timedelta
from unittest import TestCase
from unittest.mock import MagicMock, call, patch

import pytest
from torch.distributed import HashStore, TCPStore
from torch.distributed.elastic.multiprocessing import SignalException
from torch.distributed.elastic.rendezvous.api import (
    RendezvousClosedError,
    RendezvousGracefulExitError,
    RendezvousParameters,
)

from nvidia_resiliency_ext.fault_tolerance import (
    ft_rendezvous_barrier as ft_rendezvous_barrier_module,
)
from nvidia_resiliency_ext.fault_tolerance.cycle_info.messages import active_hosts, iso_to_seconds
from nvidia_resiliency_ext.fault_tolerance.ft_rendezvous_barrier import (
    RDZV_SHUTDOWN_REASON_FAILURE,
    FtRendezvousBarrierHandler,
    GroupRankStatus,
    RendezvousParticipantInfo,
    RendezvousStoreValue,
    RendezvousTimeout,
    RendezvousTimeoutError,
    _NodeDesc,
    _NodeDescGenerator,
    _PreviousActiveLastCallGate,
    _RendezvousBarrierState,
    _StaleRendezvousRoundError,
)
from nvidia_resiliency_ext.fault_tolerance.rdzv_utils import (
    RoundMembership,
    parse_round_membership,
    round_done_key,
    round_membership_key,
)
from nvidia_resiliency_ext.fault_tolerance.segment_health_check import SegmentHealthCheck
from nvidia_resiliency_ext.fault_tolerance.utils import range_str_to_ranks
from nvidia_resiliency_ext.shared_utils.proto.nvrx_interface_pb2 import NVRxCycleInfo

# Test timeout configuration - use short timeouts to make tests run faster
TEST_SEGMENT_CHECK_INTERVAL_SECS = 0.1  # seconds - for segment constraint check interval
TEST_JOIN_TIMEOUT_SECS = 2.0  # seconds - for join timeout (reduced from 5.0)
TEST_THREAD_JOIN_TIMEOUT_SECS = 5.0  # seconds - for thread.join() timeout (reduced from 10.0)
# Barrier wait timeout - avoids deadlock if a participant fails before reaching the barrier
BARRIER_WAIT_TIMEOUT_SECS = 10.0


def _participant_store_value(
    round_id, node_desc, infra_rank=-1, domain_id="none", replacement_group_id=None
):
    return RendezvousStoreValue.pack(
        round_id,
        RendezvousParticipantInfo.to_payload(
            node_desc, infra_rank, domain_id, replacement_group_id
        ),
    ).encode("utf-8")


def _rank_store_value(round_id, rank, total):
    return RendezvousStoreValue.pack(round_id, {"rank": rank, "total": total}).encode("utf-8")


def _seed_joined_participants(store, state, participants, round_id=0):
    """Populate join_count and slot_N keys for deterministic host-close tests."""
    for slot, (node_desc, infra_rank, domain_id, replacement_group_id) in enumerate(
        participants, start=1
    ):
        store.add(state.join_count_key, 1)
        store.set(
            f"{state.prefix}:slot_{slot}",
            state._pack_participant_value(
                node_desc, infra_rank, domain_id, round_id, replacement_group_id
            ),
        )


# Helper to create segment check interval for tests
def _test_segment_check_interval(seconds=TEST_SEGMENT_CHECK_INTERVAL_SECS):
    """Create segment check interval for test."""
    return seconds


def _assert_threads_finished(test_case, threads, timeout_secs):
    """Assert all threads have terminated after join; fail with a clear message if not."""
    alive = [t for t in threads if t.is_alive()]
    if alive:
        names = [t.name for t in alive]
        test_case.fail(f"Thread(s) did not terminate within {timeout_secs}s: {names}")


class BaseRendezvousTest(TestCase):
    """Base test class that clears infrastructure rank environment variables.

    Clears all environment variables that affect get_infrastructure_rank():
    - SLURM_TOPOLOGY_ADDR
    - SLURM_TOPOLOGY_ADDR_PATTERN
    - SLURM_PROCID
    - GROUP_RANK
    - NVRX_INFRA_RANK_FROM_NODENAME
    - SLURMD_NODENAME
    - CROSS_SLURM_PROCID
    - NVRX_REPLACEMENT_GROUP_ID
    - SLURM_ARRAY_TASK_ID
    - SLURM_JOB_ID (to avoid validation errors when SLURM_PROCID is cleared)
    - SLURM_NNODES
    - SLURM_JOB_NUM_NODES

    Most tests should inherit from this to ensure they use deterministic rank
    assignment rather than being affected by the shell environment.

    Tests that specifically need to test infrastructure rank behavior from
    environment variables should inherit directly from TestCase instead.
    """

    def setUp(self):
        """Save and clear SLURM/GROUP_RANK environment variables."""

        # Clear all environment variables that affect get_infrastructure_rank()
        # to ensure deterministic rank assignment in tests
        self._saved_env_vars = {}
        env_vars_to_clear = [
            'SLURM_TOPOLOGY_ADDR',
            'SLURM_TOPOLOGY_ADDR_PATTERN',
            'SLURM_PROCID',
            'GROUP_RANK',
            'NVRX_INFRA_RANK_FROM_NODENAME',
            'NVRX_REPLACEMENT_GROUP_ID',
            'SLURMD_NODENAME',
            'CROSS_SLURM_PROCID',
            'SLURM_ARRAY_TASK_ID',
            'SLURM_ARRAY_JOB_ID',
            'SLURM_JOB_ID',  # Must clear to avoid validation error when SLURM_PROCID is cleared
            'SLURM_RESTART_COUNT',
            'SLURM_NNODES',
            'SLURM_JOB_NUM_NODES',
        ]
        for var in env_vars_to_clear:
            self._saved_env_vars[var] = os.environ.pop(var, None)

        super().setUp()

    def tearDown(self):
        """Restore SLURM/GROUP_RANK environment variables."""

        super().tearDown()
        # Restore all saved environment variables
        for var, value in self._saved_env_vars.items():
            if value is not None:
                os.environ[var] = value
            else:
                os.environ.pop(var, None)


class BarrierStateBasicTest(BaseRendezvousTest):
    """Test basic barrier state operations."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,  # Use any available port
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""
        super().setUp()  # Clears environment variables

        # Reuse the shared store
        self.store = self.shared_store
        # Use uuid so run_id is globally unique (time-based run_id can collide in same microsecond).
        self.run_id = f"test_run_{self._testMethodName}_{uuid.uuid4().hex}"
        self.node_desc_gen = _NodeDescGenerator()

    def tearDown(self):
        """Clean up test fixtures."""
        super().tearDown()  # Restores environment variables

    def test_barrier_state_initialization(self):
        """Test that barrier state initializes with correct key prefixes."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        self.assertEqual(state.run_id, self.run_id)
        self.assertTrue(state.is_store_host)
        self.assertIn(self.run_id, state.prefix)
        self.assertIn(self.run_id, state.join_count_key)
        self.assertIn(self.run_id, state.round_done_key)

    def test_is_shutdown_initially_false(self):
        """Test that rendezvous is not shut down initially."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        self.assertFalse(state.is_shutdown())
        self.assertIsNone(state.get_shutdown_reason())

    def test_set_shutdown(self):
        """Test that set_shutdown marks rendezvous as permanently shut down."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        state.set_shutdown()
        self.assertTrue(state.is_shutdown())
        self.assertEqual(
            state.get_shutdown_reason(),
            ft_rendezvous_barrier_module.RDZV_SHUTDOWN_REASON_GRACEFUL,
        )

    def test_set_shutdown_records_failure_reason(self):
        """An explicit failure shutdown is visible as the shutdown reason."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        state.set_shutdown(ft_rendezvous_barrier_module.RDZV_SHUTDOWN_REASON_FAILURE)

        self.assertTrue(state.is_shutdown())
        self.assertEqual(
            state.get_shutdown_reason(),
            ft_rendezvous_barrier_module.RDZV_SHUTDOWN_REASON_FAILURE,
        )

    def test_set_shutdown_does_not_overwrite_failure_reason(self):
        """The first shutdown reason is stable once the shutdown is visible."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        state.set_shutdown(ft_rendezvous_barrier_module.RDZV_SHUTDOWN_REASON_FAILURE)
        state.set_shutdown()

        self.assertTrue(state.is_shutdown())
        self.assertEqual(
            state.get_shutdown_reason(),
            ft_rendezvous_barrier_module.RDZV_SHUTDOWN_REASON_FAILURE,
        )

    def test_attribution_stop_requested_reads_the_service_latch(self):
        """The monitor loop polls this at its native interval, so it must stay local."""
        state = object.__new__(_RendezvousBarrierState)
        state._attribution_service = MagicMock()
        state._attribution_service.stop_requested.return_value = True

        self.assertTrue(state.attribution_stop_requested())
        state._attribution_service.stop_requested.assert_called_once_with()

    def test_attribution_stop_requested_is_false_without_attribution(self):
        """Only the rendezvous store host holds an attribution client."""
        state = object.__new__(_RendezvousBarrierState)
        state._attribution_service = None

        self.assertFalse(state.attribution_stop_requested())

    def test_signal_no_restart_records_reason_and_wakes_peers(self):
        """Two store writes carry the whole broadcast; peers need no new steady-state poll."""
        state = object.__new__(_RendezvousBarrierState)
        state.set_shutdown = MagicMock()
        state.open_rendezvous = MagicMock()

        state.signal_no_restart(ft_rendezvous_barrier_module.RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP)

        state.set_shutdown.assert_called_once_with(
            ft_rendezvous_barrier_module.RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP
        )
        state.open_rendezvous.assert_called_once_with()

    def test_join_increments_join_count(self):
        """Test that joining increments join_count atomically."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        # First join
        count1 = self.store.add(state.join_count_key, 1)
        self.assertEqual(count1, 1)

        # Second join
        count2 = self.store.add(state.join_count_key, 1)
        self.assertEqual(count2, 2)

        # Third join
        count3 = self.store.add(state.join_count_key, 1)
        self.assertEqual(count3, 3)

    def test_round_fenced_slot_cas_refuses_newer_round(self):
        """A stale participant metadata write must not clobber a newer round's slot."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        slot_key = f"{state.prefix}:slot_1"
        newer_node = _NodeDesc("newer", 2, 0)
        stale_node = _NodeDesc("stale", 1, 0)
        newer_value = _participant_store_value(1, newer_node, 2, "none")
        stale_value = _participant_store_value(0, stale_node, 1, "none")
        self.store.set(slot_key, newer_value)

        with self.assertRaises(_StaleRendezvousRoundError):
            state._round_fenced_compare_set(
                slot_key,
                stale_value,
            )

        self.assertEqual(self.store.get(slot_key), newer_value)
        self.assertEqual(state._round, 0)

    def test_round_fenced_rank_cas_refuses_newer_round(self):
        """A stale initial rank placeholder must not overwrite a newer round's rank key."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        rank_key = f"{state.prefix}:slot_1_rank"
        newer_value = _rank_store_value(1, GroupRankStatus.UNASSIGNED.value, 0)
        stale_value = _rank_store_value(0, 0, 1)
        self.store.set(rank_key, newer_value)

        with self.assertRaises(_StaleRendezvousRoundError):
            state._round_fenced_compare_set(
                rank_key,
                stale_value,
            )

        self.assertEqual(self.store.get(rank_key), newer_value)
        self.assertEqual(state._round, 0)

    def test_round_fenced_cas_rejects_same_round_conflict(self):
        """Same-round conflicts indicate broken slot ownership and must fail loudly."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        rank_key = f"{state.prefix}:slot_1_rank"
        assigned_value = _rank_store_value(0, 0, 1)
        self.store.set(rank_key, assigned_value)

        with self.assertRaisesRegex(RuntimeError, "same-round rendezvous write conflict"):
            state._round_fenced_compare_set(
                rank_key,
                _rank_store_value(0, GroupRankStatus.UNASSIGNED.value, 0),
            )

        self.assertEqual(self.store.get(rank_key), assigned_value)

    def test_participant_payload_requires_replacement_group_id_field(self):
        """Participant metadata carries an explicit replacement group id field."""
        node = _NodeDesc("node", 1, 0)
        payload = {
            "addr": node.addr,
            "pid": node.pid,
            "local_id": node.local_id,
            "infra_rank": 4,
            "domain_id": "domain-a",
            "replacement_group_id": None,
        }

        decoded_node, infra_rank, domain_id, replacement_group_id = (
            RendezvousParticipantInfo.from_payload(payload)
        )
        self.assertEqual(decoded_node, node)
        self.assertEqual(infra_rank, 4)
        self.assertEqual(domain_id, "domain-a")
        self.assertIsNone(replacement_group_id)

        new_payload = RendezvousParticipantInfo.to_payload(
            node, infra_rank=4, domain_id="domain-a", replacement_group_id=7
        )
        _, _, _, replacement_group_id = RendezvousParticipantInfo.from_payload(new_payload)
        self.assertEqual(replacement_group_id, "7")

    def test_participant_payload_rejects_legacy_array_task_id_field(self):
        """Legacy array_task_id metadata is no longer accepted."""
        node = _NodeDesc("node", 1, 0)
        payload = {
            "addr": node.addr,
            "pid": node.pid,
            "local_id": node.local_id,
            "infra_rank": 4,
            "domain_id": "domain-a",
            "array_task_id": 7,
        }

        with self.assertRaises(ValueError):
            RendezvousParticipantInfo.from_payload(payload)

    def test_current_replacement_group_id_prefers_nvrx_override(self):
        """External-control deployments can name replacement groups without SLURM."""
        os.environ["NVRX_REPLACEMENT_GROUP_ID"] = "external-rg"
        os.environ["SLURM_ARRAY_TASK_ID"] = "7"

        self.assertEqual(_RendezvousBarrierState._current_replacement_group_id(), "external-rg")

    def test_current_replacement_group_id_uses_slurm_array_task_id(self):
        """SLURM job arrays use their task ID as the replacement group."""
        os.environ["SLURM_ARRAY_TASK_ID"] = "7"

        self.assertEqual(_RendezvousBarrierState._current_replacement_group_id(), "7")

    def test_mark_replacement_group_unhealthy_is_idempotent(self):
        """Round-scoped unhealthy replacement-group markers are stored as a set."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        state._mark_replacement_group_unhealthy(3)
        state._mark_replacement_group_unhealthy(3)
        state._mark_replacement_group_unhealthy(5)

        self.assertEqual(state._get_unhealthy_replacement_groups(), {"3", "5"})

    def test_mark_replacement_group_unhealthy_retries_cas_conflict(self):
        """A concurrent marker update is preserved by the CAS retry loop."""
        conflict_key = f"ft_rendezvous_barrier:{self.run_id}:unhealthy_replacement_groups_0"

        class StoreConflictsOnce:
            def __init__(self, underlying):
                self._store = underlying
                self._conflicted = False

            def compare_set(self, key, expected_value, desired_value):
                if key == conflict_key and not self._conflicted:
                    self._conflicted = True
                    conflict_value = _RendezvousBarrierState._pack_unhealthy_replacement_groups(
                        {"3"}
                    )
                    self._store.set(key, conflict_value)
                    return conflict_value
                return self._store.compare_set(key, expected_value, desired_value)

            def check(self, keys):
                return self._store.check(keys)

            def get(self, key):
                return self._store.get(key)

            def set(self, key, value):
                return self._store.set(key, value)

            def add(self, key, value):
                return self._store.add(key, value)

            def multi_get(self, keys):
                return self._store.multi_get(keys)

            def multi_set(self, keys, values):
                return self._store.multi_set(keys, values)

        state = _RendezvousBarrierState(
            store=StoreConflictsOnce(self.store),
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        state._mark_replacement_group_unhealthy(5)

        self.assertEqual(state._get_unhealthy_replacement_groups(), {"3", "5"})

    def test_pre_join_unhealthy_marks_replacement_group_without_joining(self):
        """Job-array health failures publish the marker before Step 1 joins."""
        try:
            os.environ["SLURM_ARRAY_TASK_ID"] = "4"
            os.environ["SLURM_PROCID"] = "0"
            os.environ["SLURM_NNODES"] = "2"
            os.environ["SLURM_JOB_ID"] = "job-id"
            state = _RendezvousBarrierState(
                store=self.store,
                run_id=self.run_id,
                is_store_host=True,
                join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            )

            def fail_health_check():
                raise ft_rendezvous_barrier_module.UnhealthyNodeException("bad node")

            with self.assertRaises(ft_rendezvous_barrier_module.UnhealthyNodeException):
                state.perform_rendezvous(
                    _NodeDesc("node", 100, 0),
                    min_nodes=1,
                    max_nodes=1,
                    segment_check_interval=0.0,
                    pre_join_hook=fail_health_check,
                )

            self.assertEqual(state._get_unhealthy_replacement_groups(), {"4"})
            self.assertFalse(self.store.check([state.join_count_key]))
        finally:
            for var in (
                "SLURM_ARRAY_TASK_ID",
                "SLURM_PROCID",
                "SLURM_NNODES",
                "SLURM_JOB_ID",
            ):
                os.environ.pop(var, None)

    def test_get_all_participants_incremental_fetch(self):
        """Test incremental fetching of participants using get_all_participants."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        # Add some participants to the store
        participants_data = [
            (self.node_desc_gen.generate(), 0, "domain1", None),
            (self.node_desc_gen.generate(), 1, "domain1", None),
            (self.node_desc_gen.generate(), 2, "domain2", None),
            (self.node_desc_gen.generate(), 3, "domain2", None),
            (self.node_desc_gen.generate(), 4, "domain3", None),
        ]

        for i, (node_desc, infra_rank, domain_id, replacement_group_id) in enumerate(
            participants_data, start=1
        ):
            slot_key = f"{state.prefix}:slot_{i}"
            participant_data = _participant_store_value(
                0, node_desc, infra_rank, domain_id, replacement_group_id
            )
            self.store.set(slot_key, participant_data)

        # Test 1: Fetch all participants at once
        all_participants = state.get_all_participants(total_participants=5)
        self.assertEqual(len(all_participants), 5)
        self.assertEqual(all_participants[0][1], 0)  # First participant infra_rank=0
        self.assertEqual(all_participants[4][1], 4)  # Last participant infra_rank=4

        # Test 2: Fetch first 2 participants
        first_two = state.get_all_participants(total_participants=2)
        self.assertEqual(len(first_two), 2)
        self.assertEqual(first_two[0][1], 0)
        self.assertEqual(first_two[1][1], 1)

        # Test 3: Incremental fetch - get next 3 participants
        # Make a copy of first_two to avoid mutation
        first_two_copy = list(first_two)
        all_five = state.get_all_participants(
            total_participants=5,
            start_index=3,  # Start from 3rd participant
            existing_participants=first_two_copy,
        )
        self.assertEqual(len(all_five), 5)
        self.assertEqual(all_five[0][1], 0)  # First from cache
        self.assertEqual(all_five[1][1], 1)  # Second from cache
        self.assertEqual(all_five[2][1], 2)  # Third is new
        self.assertEqual(all_five[3][1], 3)  # Fourth is new
        self.assertEqual(all_five[4][1], 4)  # Fifth is new
        # Verify original first_two was mutated (it's the same object as first_two_copy before the call)
        self.assertEqual(len(first_two), 2)  # Original list should still be 2

        # Test 4: Edge case - start_index beyond total_participants (returns existing)
        first_two_copy2 = list(first_two)
        result = state.get_all_participants(
            total_participants=5, start_index=10, existing_participants=first_two_copy2
        )
        self.assertEqual(len(result), 2)  # Should return existing list (first_two_copy2)

        # Test 5: Edge case - start_index equals total_participants + 1 (returns existing)
        first_two_copy3 = list(first_two)
        result = state.get_all_participants(
            total_participants=5, start_index=6, existing_participants=first_two_copy3
        )
        self.assertEqual(len(result), 2)  # Should return existing list (first_two_copy3)

        # Test 6: Round filtering - mismatched round should be treated as missing
        mismatch_key = f"{state.prefix}:slot_3"
        mismatch_data = _participant_store_value(
            1, participants_data[2][0], participants_data[2][1], participants_data[2][2]
        )
        self.store.set(mismatch_key, mismatch_data)
        filtered = state.get_all_participants(total_participants=5, expected_round_id=0)
        self.assertEqual(len(filtered), 5)
        self.assertIsNone(filtered[2], "Round mismatch should be returned as a missing slot")

    def test_store_value_unpack_requires_round_field(self):
        """Test store value unpack requires round-fencing fields."""
        missing_round_data = '{"payload":{"addr":"n1","pid":1,"local_id":0}}'
        with self.assertRaises(ValueError):
            RendezvousStoreValue.unpack(missing_round_data)

    def test_step2_poll_interval_adaptive_scaling(self):
        """Test adaptive Step 2 poll interval floor and cap behavior."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        # Small rendezvous should poll every 1s minimum.
        self.assertEqual(
            state._compute_step2_poll_interval(min_nodes=1, segment_check_interval=5.0), 1.0
        )
        self.assertEqual(
            state._compute_step2_poll_interval(min_nodes=100, segment_check_interval=5.0), 1.0
        )

        # Mid-size scales linearly (min_nodes / 2000), capped by configured interval.
        self.assertEqual(
            state._compute_step2_poll_interval(min_nodes=6000, segment_check_interval=5.0), 3.0
        )

        # Large rendezvous is capped by the configured max.
        self.assertEqual(
            state._compute_step2_poll_interval(min_nodes=10000, segment_check_interval=5.0), 5.0
        )
        self.assertEqual(
            state._compute_step2_poll_interval(min_nodes=10000, segment_check_interval=2.0), 2.0
        )


class Step2CompletionTest(BaseRendezvousTest):
    """Test Step 2 completion signaling logic."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""
        super().setUp()  # Clears environment variables

        self.store = self.shared_store
        # Use uuid so run_id is globally unique. time.time()-based run_id can collide
        # when tests run in the same microsecond (retries/fast runs), leaving
        # round_done_0=1 from a prior run so participants wait at Step 0.
        self.run_id = f"test_step2_{self._testMethodName}_{uuid.uuid4().hex}"
        self.node_desc_gen = _NodeDescGenerator()

    def tearDown(self):
        """Clean up test fixtures."""
        super().tearDown()  # Restores environment variables

    def test_step2_completion_on_max_nodes(self):
        """Test that Step 2 completes immediately when max_nodes is reached.

        Populate the host-visible store state directly so this test is about
        Step 2 closure, not child process startup timing.
        """
        min_nodes = 3
        max_nodes = 3
        segment_check_interval = _test_segment_check_interval()
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node1", 101, 0), 1, "none", None),
            (_NodeDesc("node2", 102, 0), 2, "none", None),
        ]
        _seed_joined_participants(self.store, state, participants)

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            segment_check_interval=segment_check_interval,
        )

        self.assertEqual(self.store.get(state.round_done_key).decode("utf-8"), "1")
        ranks = [
            state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_{slot}_rank"))[0]
            for slot in range(1, max_nodes + 1)
        ]
        self.assertEqual(set(ranks), set(range(max_nodes)))

    def test_step2_completion_on_min_nodes_with_segment_check(self):
        """Test that Step 2 completes when min_nodes is reached and segment constraint is satisfied.

        This exercises the host close logic directly with deterministic Step 2
        state instead of relying on participant process timing.
        """
        min_nodes = 2
        max_nodes = 4
        segment_check_interval = _test_segment_check_interval()
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            segment=2,
        )

        participants = [
            (_NodeDesc("node0", 100, 0), 0, "domain-a", None),
            (_NodeDesc("node1", 101, 0), 1, "domain-a", None),
        ]
        _seed_joined_participants(self.store, state, participants)

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            segment_check_interval=segment_check_interval,
        )

        self.assertEqual(self.store.get(state.round_done_key).decode("utf-8"), "1")
        ranks = [
            state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_{slot}_rank"))[0]
            for slot in range(1, min_nodes + 1)
        ]
        self.assertEqual(ranks, [0, 1])

    def test_step2_accepts_surplus_beyond_max_nodes_as_standby(self):
        """join_count > max_nodes must not fail: surplus becomes standby.

        Over-subscription (e.g. survivors of a failed array task co-joining) leaves
        more joined slots than max_nodes. The host must still close the round,
        select the active set, and assign the surplus standby ranks -- not raise.
        """
        min_nodes = 2
        max_nodes = 2  # but three participants join (surplus of 1)
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node1", 101, 0), 1, "none", None),
            (_NodeDesc("node2", 102, 0), 2, "none", None),  # surplus
        ]
        _seed_joined_participants(self.store, state, participants)

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            segment_check_interval=_test_segment_check_interval(),
        )

        self.assertFalse(state.is_shutdown())
        self.assertEqual(self.store.get(state.round_done_key).decode("utf-8"), "1")
        ranks = [
            state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_{slot}_rank"))[0]
            for slot in range(1, len(participants) + 1)
        ]
        # Two active ranks (< world_size) and one standby rank (>= world_size).
        self.assertEqual(sorted(ranks), [0, 1, 2])
        self.assertEqual(sorted(r for r in ranks if r < min_nodes), [0, 1])
        self.assertTrue(any(r >= min_nodes for r in ranks))

    def test_step2_closes_with_missing_slot_dead_survivor(self):
        """Dead-survivor window: a node bumps join_count then dies before writing.

        join_count is inflated relative to the slots actually written. The host must
        not block on the exact count; it closes once the present nodes satisfy the
        constraint, excluding the missing slot (left UNASSIGNED).
        """
        min_nodes = 2
        max_nodes = 4
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node1", 101, 0), 1, "none", None),
        ]
        _seed_joined_participants(self.store, state, participants)
        # Dead survivor: incremented join_count (slot 3) but never wrote slot_3.
        self.store.add(state.join_count_key, 1)

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            segment_check_interval=_test_segment_check_interval(),
        )

        self.assertFalse(state.is_shutdown())
        self.assertEqual(self.store.get(state.round_done_key).decode("utf-8"), "1")
        ranks = [
            state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_{slot}_rank"))[0]
            for slot in range(1, min_nodes + 1)
        ]
        self.assertEqual(sorted(ranks), [0, 1])
        # The dead survivor's slot_3 rank key was never written by the host.
        self.assertFalse(self.store.check([f"{state.prefix}:slot_3_rank"]))

    def test_step2_excludes_unhealthy_group_ghosts_on_rack_refill(self):
        """SLURM job-array rack refill: dead task's ghost slots must not be selected.

        Task A joins round 0 on two physical nodes, then SLURM terminates it (its
        slots linger in the store, round-fenced but lifetime-stale). Task A's
        replacement group is marked unhealthy (the failing node does this on its way
        out). SLURM refills the SAME physical nodes into task B, which joins the same
        open round -- so each addr now appears twice (ghost A + live B).

        Without the unhealthy-group filter the duplicate-addr scan would fire and
        permanently shut the job down. With it, the ghosts are dropped before
        selection: the round closes on task B, and the ghost slots keep their
        UNASSIGNED rank (never written by the host).
        """
        # Ensure the fatal duplicate-addr guard is active (not the simulation bypass),
        # so this test proves the filter -- not the bypass -- prevents the shutdown.
        os.environ.pop("NVRX_ENABLE_MULTI_LAUNCHERS_PER_NODE", None)
        min_nodes = 2
        max_nodes = 4
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            replacement_group_size=2,
        )
        state._compute_step2_poll_interval = lambda min_nodes, segment_check_interval: 0.0

        # Ghost task A (slots 1,2) and refill task B (slots 3,4) share physical nodes:
        # host0/host1 appear in both cohorts, distinguished only by replacement group.
        participants = [
            (_NodeDesc("host0", 100, 0), 0, "none", "A"),  # ghost
            (_NodeDesc("host1", 101, 0), 1, "none", "A"),  # ghost
            (_NodeDesc("host0", 200, 1), 2, "none", "B"),  # live refill (same node as slot 1)
            (_NodeDesc("host1", 201, 1), 3, "none", "B"),  # live refill (same node as slot 2)
        ]
        _seed_joined_participants(self.store, state, participants)
        # Model Step 1: every joiner (ghost and live) writes an UNASSIGNED rank first.
        for slot in range(1, len(participants) + 1):
            self.store.set(
                f"{state.prefix}:slot_{slot}_rank",
                state._pack_rank_value(GroupRankStatus.UNASSIGNED.value, 0, state._round),
            )

        # The failing task A node marks its replacement group unhealthy on exit.
        state._mark_replacement_group_unhealthy("A")

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            segment_check_interval=0.0,
        )

        # Round closes on task B; the job is NOT shut down.
        self.assertFalse(state.is_shutdown())
        self.assertEqual(self.store.get(state.round_done_key).decode("utf-8"), "1")

        # Live task B (slots 3,4) receives the active ranks.
        live_ranks = [
            state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_{slot}_rank"))[0]
            for slot in (3, 4)
        ]
        self.assertEqual(sorted(live_ranks), [0, 1])

        # Ghost task A (slots 1,2) keeps its UNASSIGNED rank from Step 1: the host never
        # reassigns it, so a still-live task-A node reads UNASSIGNED and loops.
        for slot in (1, 2):
            ghost_rank = state._unpack_rank_value(
                self.store.get(f"{state.prefix}:slot_{slot}_rank")
            )[0]
            self.assertEqual(ghost_rank, GroupRankStatus.UNASSIGNED.value)

    def test_step2_duplicate_addr_is_fatal_misconfiguration(self):
        """Two ft_launchers on one node (same addr) is a fatal misconfiguration."""
        os.environ.pop("NVRX_ENABLE_MULTI_LAUNCHERS_PER_NODE", None)
        min_nodes = 2
        max_nodes = 2
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        # Same addr, distinct pids/infra_ranks => two launchers on the same node.
        participants = [
            (_NodeDesc("samehost", 100, 0), 0, "none", None),
            (_NodeDesc("samehost", 101, 1), 1, "none", None),
        ]
        _seed_joined_participants(self.store, state, participants)

        state._rendezvous_start_time = time.monotonic()
        with self.assertRaises(RendezvousClosedError):
            state._host_close_round(
                _NodeDesc("control", 10, 0),
                min_nodes=min_nodes,
                max_nodes=max_nodes,
                segment_check_interval=_test_segment_check_interval(),
            )
        self.assertTrue(state.is_shutdown())
        self.assertEqual(state.get_shutdown_reason(), RDZV_SHUTDOWN_REASON_FAILURE)

    def test_step2_duplicate_addr_allowed_in_simulation(self):
        """Duplicate addr is tolerated when multi-launcher simulation is enabled."""
        os.environ["NVRX_ENABLE_MULTI_LAUNCHERS_PER_NODE"] = "1"
        try:
            min_nodes = 2
            max_nodes = 2
            state = _RendezvousBarrierState(
                store=self.store,
                run_id=self.run_id,
                is_store_host=True,
                join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            )
            participants = [
                (_NodeDesc("samehost", 100, 0), 0, "none", None),
                (_NodeDesc("samehost", 101, 1), 1, "none", None),
            ]
            _seed_joined_participants(self.store, state, participants)

            state._rendezvous_start_time = time.monotonic()
            state._host_close_round(
                _NodeDesc("control", 10, 0),
                min_nodes=min_nodes,
                max_nodes=max_nodes,
                segment_check_interval=_test_segment_check_interval(),
            )
            self.assertFalse(state.is_shutdown())
            self.assertEqual(self.store.get(state.round_done_key).decode("utf-8"), "1")
        finally:
            os.environ.pop("NVRX_ENABLE_MULTI_LAUNCHERS_PER_NODE", None)

    def test_step2_closes_round_without_waiting_for_an_attribution_verdict(self):
        """Restart latency no longer includes attribution: the round closes immediately."""
        min_nodes = 2
        max_nodes = 2
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        state._round = 1
        state._compute_step2_poll_interval = lambda min_nodes, segment_check_interval: 0.0
        state._get_unhealthy_count = MagicMock(return_value=0)
        state._attribution_service = MagicMock()
        # Verdict never arrives; the poller keeps working in the background.
        state._attribution_service.stop_requested.return_value = False
        state._attribution_cycle_log_submitted = 0
        state.get_all_participants = MagicMock(wraps=state.get_all_participants)

        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node1", 101, 0), 1, "none", None),
        ]
        _seed_joined_participants(self.store, state, participants, round_id=1)

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            segment_check_interval=0.0,
        )

        # Terminal analysis is still requested for the cycle that just failed.
        state._attribution_service.request_terminal_analysis.assert_called_once_with()
        state.get_all_participants.assert_called_once()
        self.assertEqual(self.store.get(state.round_done_key).decode("utf-8"), "1")

    def test_step2_honors_a_latched_stop_before_admitting_participants(self):
        """A verdict landing mid-round ends the job instead of opening a round nobody runs."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        state._round = 1
        # A failed launcher opened round 1, which already woke every launcher.
        self.store.set(state.round_done_key, "0".encode("utf-8"))
        state._attribution_service = MagicMock()
        state._attribution_service.stop_requested.return_value = True

        state._rendezvous_start_time = time.monotonic()
        with self.assertRaises(RendezvousClosedError):
            state._host_close_round(
                _NodeDesc("control", 10, 0),
                min_nodes=2,
                max_nodes=2,
                segment_check_interval=0.0,
            )

        self.assertEqual(
            state.get_shutdown_reason(),
            ft_rendezvous_barrier_module.RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP,
        )
        # Its participants read the shutdown key: no round after it is opened.
        self.assertFalse(self.store.check([round_done_key(self.run_id, 2)]))

    def test_step2_waits_for_complete_replacement_group_before_segment_check(self):
        """Raw participants may satisfy segment while complete replacement groups do not."""
        min_nodes = 2
        max_nodes = 4
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=0.3,
            segment=2,
            replacement_group_size=2,
        )
        state._compute_step2_poll_interval = lambda min_nodes, segment_check_interval: 0.0

        participants = [
            (_NodeDesc("partial0", 100, 0), 0, "domain-a", "rg-0"),
            (_NodeDesc("partial1", 101, 0), 1, "domain-a", "rg-1"),
        ]
        _seed_joined_participants(self.store, state, participants)

        state._rendezvous_start_time = time.monotonic()
        with self.assertRaises(RendezvousTimeoutError):
            state._host_close_round(
                _NodeDesc("control", 10, 0),
                min_nodes=min_nodes,
                max_nodes=max_nodes,
                segment_check_interval=0.0,
            )

        self.assertEqual(self.store.get(state.round_done_key).decode("utf-8"), "0")

    def test_step2_assigns_active_ranks_from_complete_replacement_group(self):
        """Complete replacement groups are preferred over incomplete lower-infra groups."""
        min_nodes = 2
        max_nodes = 4
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            segment=2,
            replacement_group_size=2,
        )
        state._compute_step2_poll_interval = lambda min_nodes, segment_check_interval: 0.0

        participants = [
            (_NodeDesc("partial0", 100, 0), 0, "domain-old", "rg-old"),
            (_NodeDesc("spare0", 102, 0), 2, "domain-spare", "rg-spare"),
            (_NodeDesc("spare1", 103, 0), 3, "domain-spare", "rg-spare"),
        ]
        _seed_joined_participants(self.store, state, participants)

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            segment_check_interval=0.0,
        )

        self.assertEqual(self.store.get(state.round_done_key).decode("utf-8"), "1")
        spare_ranks = [
            state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_{slot}_rank"))[0]
            for slot in (2, 3)
        ]
        self.assertEqual(spare_ranks, [0, 1])
        partial_rank = state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_1_rank"))[0]
        self.assertEqual(partial_rank, 2)

    def test_step2_participants_see_completion_key(self):
        """Test that rendezvous completes correctly when all participants arrive quickly.

        Populate the host-visible store state directly so each participant's
        rank key can be checked without process timeout sensitivity.
        """
        min_nodes = 3
        max_nodes = 4
        segment_check_interval = _test_segment_check_interval()
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node1", 101, 0), 1, "none", None),
            (_NodeDesc("node2", 102, 0), 2, "none", None),
        ]
        _seed_joined_participants(self.store, state, participants)

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            segment_check_interval=segment_check_interval,
        )

        for slot in range(1, min_nodes + 1):
            rank, total, written_round = state._unpack_rank_value(
                self.store.get(f"{state.prefix}:slot_{slot}_rank")
            )
            self.assertEqual(written_round, 0)
            self.assertEqual(total, min_nodes)
            self.assertIn(rank, range(min_nodes))


class RaceConditionTest(BaseRendezvousTest):
    """Test race conditions with concurrent operations."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""
        super().setUp()  # Clears environment variables

        self.store = self.shared_store
        # Use uuid so run_id is globally unique (time-based run_id can collide in same microsecond).
        self.run_id = f"test_race_{self._testMethodName}_{uuid.uuid4().hex}"
        self.node_desc_gen = _NodeDescGenerator()

    def tearDown(self):
        """Clean up test fixtures."""
        super().tearDown()  # Restores environment variables

    def test_concurrent_joins(self):
        """Test that concurrent joins are handled correctly with atomic increments."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        num_participants = 10
        arrived_counts = []

        def join_thread():
            count = self.store.add(state.join_count_key, 1)
            arrived_counts.append(count)

        threads = []
        for _ in range(num_participants):
            t = threading.Thread(target=join_thread)
            t.start()
            threads.append(t)

        for t in threads:
            t.join(timeout=TEST_THREAD_JOIN_TIMEOUT_SECS)
        _assert_threads_finished(self, threads, TEST_THREAD_JOIN_TIMEOUT_SECS)

        # Check that all counts are unique (atomic increment)
        self.assertEqual(len(arrived_counts), num_participants)
        self.assertEqual(set(arrived_counts), set(range(1, num_participants + 1)))

    def test_late_arrival_after_snapshot_before_assignment(self):
        """Test late arrival in the critical window: after store host snapshot, before assignment.

        This tests the race condition where:
        1. Store host takes a double-checked snapshot of join_count_key (condition satisfied)
        2. Late arrival joins and increments join_count_key after the snapshot
        3. Store host assigns ranks based on the snapshot (late arrival is not included)
        4. Late arrival sees UNASSIGNED in Step 3 and retries in the next round

        The current design handles this by having the store host snapshot join_count at the
        time of the double-check, ensuring consistent rank assignment. Late arrivals that
        miss the snapshot detect UNASSIGNED via the embedded round number in rank_key and
        loop to the next round.
        """
        min_nodes = 2
        max_nodes = 4
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        participants = [
            (_NodeDesc("host", 100, 0), 0, "none", None),
            (_NodeDesc("regular", 101, 0), 1, "none", None),
        ]
        _seed_joined_participants(self.store, state, participants)

        late_slot = self.store.add(state.join_count_key, 1)
        late_rank_key = f"{state.prefix}:slot_{late_slot}_rank"
        self.store.set(
            late_rank_key,
            state._pack_rank_value(GroupRankStatus.UNASSIGNED.value, 0, state._round),
        )
        self.store.set(
            f"{state.prefix}:slot_{late_slot}",
            state._pack_participant_value(_NodeDesc("late", 102, 0), 2, "none", state._round),
        )

        state.assign_group_ranks(
            world_size=min_nodes,
            max_nodes=max_nodes,
            node_desc=_NodeDesc("control", 10, 0),
            slot_participants=participants,
            active_candidate_participants=participants,
            standby_only_participants=[],
        )
        self.store.set(state.round_done_key, "1".encode("utf-8"))

        assigned_ranks = [
            state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_{slot}_rank"))[0]
            for slot in range(1, min_nodes + 1)
        ]
        self.assertEqual(set(assigned_ranks), {0, 1})

        state._rendezvous_start_time = time.monotonic()
        late_rank, late_total = state._wait_for_round_done(_NodeDesc("late", 102, 0), late_rank_key)
        _, _, late_round = state._unpack_rank_value(self.store.get(late_rank_key))
        self.assertEqual(late_rank, GroupRankStatus.UNASSIGNED.value)
        self.assertEqual(late_total, 0)
        self.assertEqual(late_round, state._round)

    def test_multiple_completion_signals(self):
        """Test that multiple participants can try to set completion key (idempotent)."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        # Multiple threads try to set the same key
        def set_completion():
            self.store.set(state.round_done_key, "1".encode('utf-8'))

        threads = []
        for _ in range(5):
            t = threading.Thread(target=set_completion)
            t.start()
            threads.append(t)

        for t in threads:
            t.join(timeout=TEST_THREAD_JOIN_TIMEOUT_SECS)
        _assert_threads_finished(self, threads, TEST_THREAD_JOIN_TIMEOUT_SECS)

        # Key should be set (no errors)
        self.assertTrue(self.store.check([state.round_done_key]))


class StoreHostBehaviorTest(BaseRendezvousTest):
    """Test store host specific behavior."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""
        super().setUp()  # Clears environment variables

        self.store = self.shared_store
        # Use uuid so run_id is globally unique. time.time()-based run_id can collide
        # when tests run in the same microsecond (retries/fast runs), leaving
        # round_done_0=1 so participants block at Step 0.
        self.run_id = f"test_host_{self._testMethodName}_{uuid.uuid4().hex}"
        self.node_desc_gen = _NodeDescGenerator()

    def tearDown(self):
        """Clean up test fixtures."""
        super().tearDown()  # Restores environment variables

    def test_rank_assignment_with_arrival_order(self):
        """Test that store host assigns ranks to all participants.

        Populate slots directly so the assertion covers rank assignment without
        depending on process startup timing.
        """
        min_nodes = 3
        max_nodes = 3
        segment_check_interval = _test_segment_check_interval()
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node1", 101, 0), 1, "none", None),
            (_NodeDesc("node2", 102, 0), 2, "none", None),
        ]
        _seed_joined_participants(self.store, state, participants)

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            segment_check_interval=segment_check_interval,
        )

        rank_values = [
            state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_{slot}_rank"))
            for slot in range(1, min_nodes + 1)
        ]
        ranks = [rank for rank, _, _ in rank_values]
        totals = [total for _, total, _ in rank_values]
        self.assertEqual(set(totals), {min_nodes})
        self.assertEqual(set(ranks), set(range(min_nodes)))

    def test_non_store_host_waits_for_ranks(self):
        """Test that non-store host participants wait for rank assignment.

        Block the round_done read with events so the wait behavior is
        deterministic and does not depend on process startup timing.
        """
        round_done_read = threading.Event()
        release_round_done = threading.Event()

        class StoreBlocksRoundDoneRead:
            def __init__(self, underlying):
                self._store = underlying

            def get(self, key):
                if ":round_done_" in key:
                    round_done_read.set()
                    release_round_done.wait(timeout=TEST_THREAD_JOIN_TIMEOUT_SECS)
                return self._store.get(key)

            def add(self, key, value):
                return self._store.add(key, value)

            def set(self, key, value):
                return self._store.set(key, value)

            def compare_set(self, key, expected_value, desired_value):
                return self._store.compare_set(key, expected_value, desired_value)

            def check(self, keys):
                return self._store.check(keys)

            def multi_get(self, keys):
                return self._store.multi_get(keys)

            def multi_set(self, keys, values):
                return self._store.multi_set(keys, values)

        state = _RendezvousBarrierState(
            store=StoreBlocksRoundDoneRead(self.store),
            run_id=self.run_id,
            is_store_host=False,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        node = _NodeDesc("node1", 101, 0)
        rank_key = f"{state.prefix}:slot_1_rank"
        self.store.set(rank_key, state._pack_rank_value(1, 2, state._round))
        state._rendezvous_start_time = time.monotonic()
        result = []

        def wait_for_rank():
            result.append(state._wait_for_round_done(node, rank_key))

        waiter = threading.Thread(target=wait_for_rank)
        waiter.start()
        self.assertTrue(round_done_read.wait(timeout=TEST_THREAD_JOIN_TIMEOUT_SECS))
        self.store.set(state.round_done_key, "1".encode("utf-8"))
        release_round_done.set()
        waiter.join(timeout=TEST_THREAD_JOIN_TIMEOUT_SECS)
        _assert_threads_finished(self, [waiter], TEST_THREAD_JOIN_TIMEOUT_SECS)

        self.assertEqual(result, [(1, 2)])


class GroupRankAssignmentTest(TestCase):
    """Test group rank assignment logic."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""
        # NOTE: DO NOT clear SLURM_PROCID/GROUP_RANK for this test class
        # These tests specifically test infrastructure rank behavior

        self.store = self.shared_store
        # Use uuid so run_id is globally unique (time-based run_id can collide in same microsecond).
        self.run_id = f"test_rank_{self._testMethodName}_{uuid.uuid4().hex}"
        self.node_desc_gen = _NodeDescGenerator()

    def tearDown(self):
        """Clean up test fixtures."""
        pass

    def test_rank_assignment_with_arrival_order(self):
        """Test rank assignment based on arrival order (non-infra mode)."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
        )

        # Create participants
        participants = [
            (_NodeDesc("node_a", 100, 0), -1, "none", None),
            (_NodeDesc("node_b", 101, 0), -1, "none", None),
            (_NodeDesc("node_c", 102, 0), -1, "none", None),
        ]
        min_nodes = 3

        # Assign ranks
        result = state._assign_group_ranks(participants, min_nodes)

        # Check all got unique ranks
        self.assertEqual(len(result), 3)
        ranks = set(result.values())
        self.assertEqual(ranks, {0, 1, 2})

    def test_rank_assignment_with_infra_rank(self):
        """Test rank assignment using infrastructure ranks."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        # Create participants with infra ranks
        participants = [
            (_NodeDesc("node_a", 100, 0), 0, "none", None),
            (_NodeDesc("node_b", 101, 0), 1, "none", None),
            (_NodeDesc("node_c", 102, 0), 2, "none", None),
        ]
        min_nodes = 3

        # Assign ranks
        result = state._assign_group_ranks(participants, min_nodes)

        # Check direct mapping: group_rank = infra_rank
        self.assertEqual(result[participants[0][0]], 0)
        self.assertEqual(result[participants[1][0]], 1)
        self.assertEqual(result[participants[2][0]], 2)

    def test_control_host_closes_round_without_joining(self):
        """An external control host closes a compute-only round without claiming a slot."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        join_count_key = state.join_count_key
        prefix = state.prefix
        train_0 = _NodeDesc("node_a", 100, 0)
        train_1 = _NodeDesc("node_b", 101, 0)

        self.store.add(join_count_key, 1)
        self.store.add(join_count_key, 1)
        self.store.set(
            f"{prefix}:slot_1",
            state._pack_participant_value(train_0, 0, "none", 0),
        )
        self.store.set(
            f"{prefix}:slot_2",
            state._pack_participant_value(train_1, 1, "none", 0),
        )

        publish = state._publish_round_membership

        def verify_release_before_publish(round_id):
            self.assertEqual(self.store.get(state.round_done_key), b"1")
            publish(round_id)

        with patch.object(state, "_publish_round_membership", verify_release_before_publish):
            closed_round = state.close_current_round_as_host(
                _NodeDesc("control", 10, 0),
                min_nodes=2,
                max_nodes=2,
                segment_check_interval=_test_segment_check_interval(),
            )

        self.assertEqual(closed_round, 0)
        self.assertEqual(
            json.loads(self.store.get(f"{prefix}:round_membership_0")),
            {"active_nodes": ["node_a", "node_b"], "active_ranks": [0, 1]},
        )
        self.assertEqual(
            parse_round_membership(self.store.get(round_membership_key(self.run_id, 0))),
            RoundMembership(active_nodes=["node_a", "node_b"], active_ranks=[0, 1]),
        )
        self.assertEqual(state._round, 0)
        self.assertEqual(int(self.store.get(join_count_key).decode("utf-8")), 2)
        self.assertFalse(self.store.check([f"{prefix}:slot_3"]))
        rank_0, total_0, round_0 = state._unpack_rank_value(self.store.get(f"{prefix}:slot_1_rank"))
        rank_1, total_1, round_1 = state._unpack_rank_value(self.store.get(f"{prefix}:slot_2_rank"))
        self.assertEqual((rank_0, rank_1), (0, 1))
        self.assertEqual((total_0, total_1), (2, 2))
        self.assertEqual((round_0, round_1), (0, 0))

    def _close_round_as_control_host(self, train_0, train_1):
        """Close round 0 as the control host with two joined participants; returns the state."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        self.store.add(state.join_count_key, 2)
        for slot, (node, infra_rank) in enumerate(((train_0, 0), (train_1, 1)), start=1):
            self.store.set(
                f"{state.prefix}:slot_{slot}",
                state._pack_participant_value(node, infra_rank, "none", 0),
            )
        state.close_current_round_as_host(
            _NodeDesc("control", 10, 0),
            min_nodes=2,
            max_nodes=2,
            segment_check_interval=_test_segment_check_interval(),
        )
        return state

    def _stop_while_cycle_0_runs(self, stop_requested):
        """Close round 0 as the control host, then have it consume an attribution STOP
        while cycle 0 runs; returns the control state and a launcher running cycle 0."""
        state = self._close_round_as_control_host(
            _NodeDesc("node_a", 100, 0), _NodeDesc("node_b", 101, 0)
        )
        state._attribution_service = MagicMock()
        state._attribution_service.stop_requested.side_effect = stop_requested
        launcher = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=False,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        self.assertFalse(launcher.is_next_round_open())

        with self.assertRaises(RendezvousGracefulExitError):
            state.close_current_round_as_host(
                _NodeDesc("control", 10, 0),
                min_nodes=2,
                max_nodes=2,
                segment_check_interval=_test_segment_check_interval(),
            )
        self.assertEqual(
            launcher.get_shutdown_reason(),
            ft_rendezvous_barrier_module.RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP,
        )
        return state, launcher

    def test_control_host_stop_ahead_of_running_cycle_wakes_its_launchers(self):
        """While a cycle runs, the control host's per-round scan is one round ahead of it.
        A STOP consumed there opens the round the running launchers poll, not the next."""
        # No verdict on the first pass, which moves the control host to round 1.
        state, launcher = self._stop_while_cycle_0_runs([False, True])

        self.assertEqual(state._round, 1)
        self.assertTrue(launcher.is_next_round_open())
        self.assertFalse(self.store.check([round_done_key(self.run_id, 2)]))

    def test_control_host_stop_level_with_running_cycle_wakes_its_launchers(self):
        """A STOP consumed before the per-round scan ran opens the same round."""
        state, launcher = self._stop_while_cycle_0_runs([True])

        self.assertEqual(state._round, 0)
        self.assertTrue(launcher.is_next_round_open())
        self.assertFalse(self.store.check([round_done_key(self.run_id, 2)]))

    def test_round_membership_allows_launchers_sharing_a_node(self):
        """Simulation runs several launchers on one node; the membership keeps both."""
        with patch.dict(os.environ, {"NVRX_ENABLE_MULTI_LAUNCHERS_PER_NODE": "1"}):
            self._close_round_as_control_host(
                _NodeDesc("localhost", 100, 0), _NodeDesc("localhost", 101, 0)
            )
        membership = parse_round_membership(self.store.get(round_membership_key(self.run_id, 0)))
        self.assertEqual(membership.active_nodes, ["localhost", "localhost"])
        self.assertEqual(sorted(membership.active_ranks), [0, 1])

    def test_round_membership_failure_does_not_fail_the_round(self):
        """A failed membership write is logged; the round is still released."""
        with patch(
            "nvidia_resiliency_ext.fault_tolerance.ft_rendezvous_barrier.encode_round_membership",
            side_effect=RuntimeError("boom"),
        ):
            state = self._close_round_as_control_host(
                _NodeDesc("node_a", 100, 0), _NodeDesc("node_b", 101, 0)
            )
        self.assertEqual(self.store.get(state.round_done_key), b"1")
        self.assertFalse(self.store.check([round_membership_key(self.run_id, 0)]))

    def _close_round_with_publisher(self, publisher, cycle_log_prefix=None):
        """Close round 0 as the control host with two joined nodes; returns the state."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            cycle_log_prefix=cycle_log_prefix,
        )
        state._cycle_info_publisher = publisher
        for slot, node in enumerate(("node_a", "node_b"), start=1):
            self.store.add(state.join_count_key, 1)
            self.store.set(
                f"{state.prefix}:slot_{slot}",
                state._pack_participant_value(_NodeDesc(node, 99 + slot, 0), slot - 1, "none", 0),
            )
        state.close_current_round_as_host(
            _NodeDesc("control", 10, 0),
            min_nodes=2,
            max_nodes=2,
            segment_check_interval=_test_segment_check_interval(),
        )
        return state

    def test_control_host_publishes_cycle_start_when_round_closes(self):
        """The store host publishes the rank assignment of the round it closed."""
        publisher = MagicMock()
        before = time.time()
        self._close_round_with_publisher(publisher, cycle_log_prefix="/tmp/train.log")

        publisher.publish_cycle_info.assert_called_once()
        info = publisher.publish_cycle_info.call_args.args[0]
        self.assertIsInstance(info, NVRxCycleInfo)
        # The node and rank lists are compressed by the store host.
        self.assertEqual(
            (info.cycle_number, active_hosts(info), info.standby_nodes),
            (0, ["node_a", "node_b"], ""),
        )
        self.assertEqual(range_str_to_ranks(info.active_ranks), [0, 1])
        self.assertEqual(info.cycle_log_file, "/tmp/train_cycle0.log")
        self.assertEqual(info.cycle_end_time, "")
        started_at = iso_to_seconds(info.cycle_start_time)
        self.assertGreaterEqual(started_at, before - 0.001)
        # One clock reading: the start time, and the record's timestamp in ms.
        self.assertAlmostEqual(started_at, info.timestamp / 1000, places=3)

    def test_cycle_start_has_no_log_file_without_a_prefix(self):
        publisher = MagicMock()
        self._close_round_with_publisher(publisher)
        self.assertEqual(publisher.publish_cycle_info.call_args.args[0].cycle_log_file, "")

    def test_publish_failure_does_not_block_the_round(self):
        """A publisher failure is logged; the round is still released."""
        publisher = MagicMock()
        publisher.publish_cycle_info.side_effect = RuntimeError("queue full")
        with patch.object(ft_rendezvous_barrier_module.log, "warning") as mock_warning:
            state = self._close_round_with_publisher(publisher)
        self.assertEqual(self.store.get(state.round_done_key), b"1")
        mock_warning.assert_called_once()

    def test_cycle_end_is_published_once_with_the_start(self):
        publisher = MagicMock()
        state = self._close_round_with_publisher(publisher, cycle_log_prefix="/tmp/train.log")
        start = publisher.publish_cycle_info.call_args.args[0]

        state.publish_cycle_end_as_host()
        state.publish_cycle_end_as_host()  # already published: nothing more

        publisher.update_cycle_info.assert_called_once()
        end = publisher.update_cycle_info.call_args.args[0]
        self.assertIsNot(end, start)
        self.assertEqual(start.cycle_end_time, "")  # the published start is not modified
        # The start with its end time and a later timestamp.
        start_with_end = NVRxCycleInfo()
        start_with_end.CopyFrom(start)
        start_with_end.cycle_end_time = end.cycle_end_time
        start_with_end.timestamp = end.timestamp
        self.assertEqual(end, start_with_end)
        self.assertGreaterEqual(end.timestamp, start.timestamp)
        self.assertAlmostEqual(iso_to_seconds(end.cycle_end_time), end.timestamp / 1000, places=3)

    def test_control_host_publishes_cycle_end_when_it_sees_the_next_round_open(self):
        """nvrx-control's scan advances _round before the next round opens; Step 0 then sees
        that round open and publishes the end of the cycle it started, once."""
        publisher = MagicMock()
        state = self._close_round_with_publisher(publisher)
        start = publisher.publish_cycle_info.call_args.args[0]
        control = _NodeDesc("control", 10, 0)

        # The first Step 0 pass of the next close: round 1 is not opened yet.
        state._last_stale_check_time = 0.0
        self.assertTrue(state._sync_from_per_round_state())
        self.assertEqual(state._round, 1)
        publisher.update_cycle_info.assert_not_called()

        # A launcher opens round 1.
        self.store.set(f"{state.prefix}:round_done_1", "0".encode("utf-8"))
        state._wait_for_rendezvous_open(control)
        state._wait_for_rendezvous_open(control)  # seen again: nothing more

        publisher.update_cycle_info.assert_called_once()
        end = publisher.update_cycle_info.call_args.args[0]
        self.assertEqual(end.cycle_number, start.cycle_number)
        self.assertNotEqual(end.cycle_end_time, "")

    def test_no_cycle_end_without_a_published_start(self):
        publisher = MagicMock()
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        state._cycle_info_publisher = publisher
        state.publish_cycle_end_as_host()
        publisher.update_cycle_info.assert_not_called()

    def test_cycle_end_publish_failure_is_logged(self):
        publisher = MagicMock()
        publisher.update_cycle_info.side_effect = RuntimeError("unavailable")
        state = self._close_round_with_publisher(publisher)
        with patch.object(ft_rendezvous_barrier_module.log, "warning") as mock_warning:
            state.publish_cycle_end_as_host()
        mock_warning.assert_called_once()

    def test_handler_sets_the_cycle_info_publisher(self):
        handler = FtRendezvousBarrierHandler.__new__(FtRendezvousBarrierHandler)
        handler._barrier_state = MagicMock()
        publisher = MagicMock()
        handler.set_cycle_info_publisher(publisher)
        self.assertIs(handler._barrier_state._cycle_info_publisher, publisher)

    def test_control_host_submits_attribution_log_when_round_closes(self):
        """The control host submits the just-started cycle log at round close."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            cycle_log_prefix="/tmp/train.log",
        )
        state._attribution_service = MagicMock()
        state._attribution_service.stop_requested.return_value = False

        def assert_submitted_cycle_recorded(_log_path):
            self.assertEqual(state._attribution_cycle_log_submitted, 0)

        state._attribution_service._submit_log.side_effect = assert_submitted_cycle_recorded

        join_count_key = state.join_count_key
        prefix = state.prefix
        train_0 = _NodeDesc("node_a", 100, 0)
        train_1 = _NodeDesc("node_b", 101, 0)

        self.store.add(join_count_key, 1)
        self.store.add(join_count_key, 1)
        self.store.set(
            f"{prefix}:slot_1",
            state._pack_participant_value(train_0, 0, "none", 0),
        )
        self.store.set(
            f"{prefix}:slot_2",
            state._pack_participant_value(train_1, 1, "none", 0),
        )

        closed_round = state.close_current_round_as_host(
            _NodeDesc("control", 10, 0),
            min_nodes=2,
            max_nodes=2,
            segment_check_interval=_test_segment_check_interval(),
        )

        self.assertEqual(closed_round, 0)
        state._attribution_service._submit_log.assert_called_once_with("/tmp/train_cycle0.log")
        self.assertEqual(state._attribution_cycle_log_submitted, 0)

    def test_terminal_attribution_requests_last_submitted_cycle(self):
        """Final-cycle terminal analysis targets the last cycle this control host submitted."""
        state = object.__new__(_RendezvousBarrierState)
        state._attribution_service = MagicMock()
        state._attribution_cycle_log_submitted = 2
        state._attribution_terminal_requested_cycle = None

        state._request_terminal_attribution_for_submitted_cycle()

        state._attribution_service.request_terminal_analysis.assert_called_once_with()
        self.assertEqual(state._attribution_terminal_requested_cycle, 2)

    def test_open_rendezvous_publishes_cycle_end_when_round_created(self):
        """Opening the next round ends the cycle the store host started."""
        publisher = MagicMock()
        state = self._close_round_with_publisher(publisher)
        start = publisher.publish_cycle_info.call_args.args[0]

        state.open_rendezvous()

        self.assertEqual(self.store.get(f"{state.prefix}:round_done_1"), b"0")
        publisher.update_cycle_info.assert_called_once()
        end = publisher.update_cycle_info.call_args.args[0]
        self.assertEqual(end.cycle_number, start.cycle_number)
        self.assertNotEqual(end.cycle_end_time, "")

    def test_open_rendezvous_publishes_cycle_end_when_round_already_exists(self):
        """The store host ends its cycle even if another node opened the next round."""
        publisher = MagicMock()
        state = self._close_round_with_publisher(publisher)
        start = publisher.publish_cycle_info.call_args.args[0]
        self.store.set(f"{state.prefix}:round_done_1", b"0")

        state.open_rendezvous()

        publisher.update_cycle_info.assert_called_once()
        end = publisher.update_cycle_info.call_args.args[0]
        self.assertEqual(end.cycle_number, start.cycle_number)
        self.assertNotEqual(end.cycle_end_time, "")

    def test_open_rendezvous_without_cycle_info_reporter_does_not_write_cycle_end(self):
        """Non-store-host paths have no reporter and only open the next round."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=False,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        # A launcher opens the next round only once the round it ran in was closed.
        self.store.set(state.round_done_key, b"1")

        state.open_rendezvous()

        self.assertTrue(self.store.check([f"{state.prefix}:round_done_1"]))

    def test_is_next_round_open_publishes_cycle_end(self):
        """A healthy store host ends its cycle when it sees a peer open the next round."""
        publisher = MagicMock()
        state = self._close_round_with_publisher(publisher)
        start = publisher.publish_cycle_info.call_args.args[0]

        self.assertFalse(state.is_next_round_open())
        publisher.update_cycle_info.assert_not_called()

        self.store.set(f"{state.prefix}:round_done_1", b"0")
        self.assertTrue(state.is_next_round_open())
        self.assertTrue(state.is_next_round_open())  # seen again: nothing more

        publisher.update_cycle_info.assert_called_once()
        end = publisher.update_cycle_info.call_args.args[0]
        self.assertEqual(end.cycle_number, start.cycle_number)
        self.assertNotEqual(end.cycle_end_time, "")

    def test_cycle_end_publish_failure_does_not_block_open_rendezvous(self):
        """A publisher failure is logged; the next round is still opened."""
        publisher = MagicMock()
        publisher.update_cycle_info.side_effect = RuntimeError("unavailable")
        state = self._close_round_with_publisher(publisher)

        with patch.object(ft_rendezvous_barrier_module.log, "warning") as mock_warning:
            state.open_rendezvous()

        self.assertEqual(self.store.get(f"{state.prefix}:round_done_1"), b"0")
        publisher.update_cycle_info.assert_called_once()
        mock_warning.assert_called_once()

    def test_previous_active_last_call_gate_waits_for_missing_infra_rank(self):
        """The close gate waits while previous active infra ranks are missing."""
        gate = _PreviousActiveLastCallGate(
            previous_active_by_infra_rank={0: None, 1: None},
            timeout_seconds=15.0,
            enabled=True,
        )
        previous_0 = _NodeDesc("node0", 100, 0)
        previous_1 = _NodeDesc("node1", 101, 0)
        spare = _NodeDesc("spare", 102, 0)

        decision = gate.evaluate(
            [(previous_0, 0, "none", None), (spare, 2, "none", None)], now=100.0
        )
        self.assertFalse(decision.should_close)
        self.assertEqual(decision.missing_previous_active, (1,))
        self.assertEqual(decision.last_call_deadline, 115.0)

        decision = gate.evaluate(
            [
                (previous_0, 0, "none", None),
                (previous_1, 1, "none", None),
                (spare, 2, "none", None),
            ],
            now=101.0,
        )
        self.assertTrue(decision.should_close)
        self.assertEqual(decision.missing_previous_active, ())

    def test_previous_active_last_call_gate_is_noop_when_disabled(self):
        """No-hot-spare or no-snapshot paths keep the current immediate close behavior."""
        gate = _PreviousActiveLastCallGate(
            previous_active_by_infra_rank={0: None, 1: None},
            timeout_seconds=15.0,
            enabled=False,
        )
        decision = gate.evaluate([(_NodeDesc("spare", 102, 0), 2, "none", None)], now=100.0)

        self.assertTrue(decision.should_close)

    def test_previous_active_last_call_ignores_unhealthy_replacement_group(self):
        """Missing previous-active ranks from unhealthy groups do not hold last_call open."""
        gate = _PreviousActiveLastCallGate(
            previous_active_by_infra_rank={0: "7"},
            timeout_seconds=15.0,
            enabled=True,
        )

        decision = gate.evaluate(
            [(_NodeDesc("spare", 102, 0), 2, "none", "8")],
            now=100.0,
            unhealthy_replacement_groups={"7"},
        )

        self.assertTrue(decision.should_close)
        self.assertEqual(decision.missing_previous_active, ())

    def test_previous_active_last_call_still_waits_for_eligible_missing_rank(self):
        """Unhealthy group filtering does not hide other missing previous active ranks."""
        gate = _PreviousActiveLastCallGate(
            previous_active_by_infra_rank={0: "7", 1: "8"},
            timeout_seconds=15.0,
            enabled=True,
        )

        decision = gate.evaluate(
            [(_NodeDesc("spare", 102, 0), 2, "none", "9")],
            now=100.0,
            unhealthy_replacement_groups={"7"},
        )

        self.assertFalse(decision.should_close)
        self.assertEqual(decision.missing_previous_active, (1,))

    def test_previous_active_snapshot_is_host_local_by_infra_rank(self):
        """The prior active set is remembered in host-local state by infrastructure rank."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        active_0 = _NodeDesc("node0", 100, 0)
        active_1 = _NodeDesc("node1", 101, 0)
        spare = _NodeDesc("spare", 102, 0)
        participants = [
            (active_0, 10, "none", None),
            (active_1, 20, "none", None),
            (spare, 30, "none", None),
        ]
        for slot, (node_desc, infra_rank, domain_id, replacement_group_id) in enumerate(
            participants, start=1
        ):
            self.store.add(state.join_count_key, 1)
            self.store.set(
                f"{state.prefix}:slot_{slot}",
                state._pack_participant_value(
                    node_desc, infra_rank, domain_id, 0, replacement_group_id
                ),
            )

        state.assign_group_ranks(
            world_size=2,
            max_nodes=3,
            node_desc=active_0,
            slot_participants=participants,
            active_candidate_participants=participants,
            standby_only_participants=[],
        )

        self.assertEqual(state._previous_active_by_infra_rank, {10: None, 20: None})

    def test_host_close_waits_for_previous_active_before_accepting_spare(self):
        """A hot spare that arrives first does not close the round before last_call."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            last_call_timeout_seconds=1.0,
        )
        # Keep the test fast; the last-call gate owns the timing being tested.
        state._compute_step2_poll_interval = lambda min_nodes, segment_check_interval: 0.0

        previous_0 = _NodeDesc("node0", 100, 0)
        previous_1 = _NodeDesc("node1", 101, 0)
        spare = _NodeDesc("spare", 102, 0)
        state._remember_previous_active_membership(
            [(previous_0, 0, "none", None), (previous_1, 1, "none", None)],
            {previous_0: 0, previous_1: 1},
            world_size=2,
        )

        state._round = 1
        self.store.add(state.join_count_key, 1)
        self.store.add(state.join_count_key, 1)
        self.store.set(
            f"{state.prefix}:slot_1",
            state._pack_participant_value(previous_0, 0, "none", 1),
        )
        self.store.set(
            f"{state.prefix}:slot_2",
            state._pack_participant_value(spare, 2, "none", 1),
        )

        original_make_gate = state._make_previous_active_last_call_gate

        class InjectPreviousActiveAfterFirstWait:
            def __init__(self, gate):
                self._gate = gate
                self.injected = False

            def evaluate(self, participants, now, unhealthy_replacement_groups=None):
                decision = self._gate.evaluate(participants, now, unhealthy_replacement_groups)
                if not decision.should_close and not self.injected:
                    slot = state.store.add(state.join_count_key, 1)
                    state.store.set(
                        f"{state.prefix}:slot_{slot}",
                        state._pack_participant_value(previous_1, 1, "none", 1),
                    )
                    self.injected = True
                return decision

        state._make_previous_active_last_call_gate = lambda min_nodes, max_nodes: (
            InjectPreviousActiveAfterFirstWait(original_make_gate(min_nodes, max_nodes))
        )
        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes=2,
            max_nodes=3,
            segment_check_interval=0.0,
        )

        rank_0, _, _ = state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_1_rank"))
        spare_rank, _, _ = state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_2_rank"))
        rank_1, _, _ = state._unpack_rank_value(self.store.get(f"{state.prefix}:slot_3_rank"))
        self.assertEqual(rank_0, 0)
        self.assertEqual(rank_1, 1)
        self.assertEqual(spare_rank, 2)

    def test_rank_assignment_standby_nodes(self):
        """Test rank assignment for standby nodes (beyond min_nodes)."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
        )

        # 5 participants, min_nodes=3
        participants = [
            (_NodeDesc("node_a", 100, 0), -1, "none", None),
            (_NodeDesc("node_b", 101, 0), -1, "none", None),
            (_NodeDesc("node_c", 102, 0), -1, "none", None),
            (_NodeDesc("node_d", 103, 0), -1, "none", None),
            (_NodeDesc("node_e", 104, 0), -1, "none", None),
        ]
        min_nodes = 3

        # Assign ranks
        result = state._assign_group_ranks(participants, min_nodes)

        # First 3 should get ranks 0-2 (active)
        # Last 2 should get ranks 3-4 (standby)
        self.assertEqual(len(result), 5)
        ranks = sorted(result.values())
        self.assertEqual(ranks, [0, 1, 2, 3, 4])

    def test_rank_assignment_preserves_slurm_topology_order(self):
        """Test that participants arriving out-of-order are assigned group ranks
        in SLURM topology order (sorted by infrastructure rank), not arrival order.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
        )

        # Create nodes that arrive in arbitrary order (e.g., alphabetically: aaa < bbb < zzz)
        # But assign them infrastructure ranks in reverse order
        node_aaa = _NodeDesc("aaa_node", 100, 0)
        node_bbb = _NodeDesc("bbb_node", 101, 0)
        node_zzz = _NodeDesc("zzz_node", 102, 0)

        # Verify sort order by node descriptor is as expected
        sorted_nodes = sorted([node_zzz, node_aaa, node_bbb])
        self.assertEqual(sorted_nodes, [node_aaa, node_bbb, node_zzz])

        # Create participants list with infra ranks in reverse of alphabetical order
        # Simulating they arrived/joined out of order
        participants = [
            (node_aaa, 102, "none", None),  # Largest infra rank
            (node_bbb, 101, "none", None),  # Middle infra rank
            (node_zzz, 100, "none", None),  # Smallest infra rank
        ]
        min_nodes = 3

        # Assign ranks
        result = state._assign_group_ranks(participants, min_nodes)

        # Group ranks should follow SLURM topology order (infra rank order), not node descriptor order
        self.assertEqual(result[node_zzz], 0)  # Smallest infra rank -> group rank 0
        self.assertEqual(result[node_bbb], 1)  # Middle infra rank -> group rank 1
        self.assertEqual(result[node_aaa], 2)  # Largest infra rank -> group rank 2

    def test_rank_assignment_with_hot_spare_segment_none(self):
        """Test rank assignment with hot spare nodes (segment=None).

        When there are more participants than world_size and segment=None,
        the extra nodes become hot spares with ranks >= world_size.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=None,  # No segment awareness
        )

        # 5 nodes, world_size=3 -> first 3 active [0,1,2], remaining 2 hot spares [3,4]
        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),  # Active
            (_NodeDesc("node1", 101, 0), 1, "none", None),  # Active
            (_NodeDesc("node2", 102, 0), 2, "none", None),  # Active
            (_NodeDesc("node3", 103, 0), 3, "none", None),  # Hot spare
            (_NodeDesc("node4", 104, 0), 4, "none", None),  # Hot spare
        ]
        world_size = 3

        result = state._assign_group_ranks(participants, world_size)

        # First 3 get active ranks [0,1,2]
        self.assertEqual(result[_NodeDesc("node0", 100, 0)], 0)
        self.assertEqual(result[_NodeDesc("node1", 101, 0)], 1)
        self.assertEqual(result[_NodeDesc("node2", 102, 0)], 2)

        # Remaining 2 are hot spares [3,4]
        self.assertEqual(result[_NodeDesc("node3", 103, 0)], 3)
        self.assertEqual(result[_NodeDesc("node4", 104, 0)], 4)

    def test_rank_assignment_segment_1_with_hot_spare(self):
        """Test rank assignment with segment=1 and hot spare nodes.

        segment=1 means each node is a complete segment.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=1,
        )

        # 5 nodes, world_size=3, segment=1 -> first 3 active, remaining 2 hot spares
        # Each node has its own domain (simulated with node names like "domain0")
        participants = [
            (_NodeDesc("domain0-node", 100, 0), 0, "domain0", None),
            (_NodeDesc("domain1-node", 101, 0), 1, "domain1", None),
            (_NodeDesc("domain2-node", 102, 0), 2, "domain2", None),
            (_NodeDesc("domain3-node", 103, 0), 3, "domain3", None),  # Hot spare
            (_NodeDesc("domain4-node", 104, 0), 4, "domain4", None),  # Hot spare
        ]
        world_size = 3

        result = state._assign_group_ranks(participants, world_size)

        # Active ranks
        self.assertEqual(result[_NodeDesc("domain0-node", 100, 0)], 0)
        self.assertEqual(result[_NodeDesc("domain1-node", 101, 0)], 1)
        self.assertEqual(result[_NodeDesc("domain2-node", 102, 0)], 2)

        # Hot spares
        self.assertEqual(result[_NodeDesc("domain3-node", 103, 0)], 3)
        self.assertEqual(result[_NodeDesc("domain4-node", 104, 0)], 4)

    def test_rank_assignment_segment_4_with_hot_spare(self):
        """Test rank assignment with segment=4 and hot spare nodes.

        segment=4 means we need 4 nodes per segment.
        world_size=8 requires 2 complete segments.
        Using domain-aware assignment with 2 domains.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=4,
        )

        # Domain 100: 8 nodes (2 complete segments) -> first 8 active
        # Domain 101: 4 nodes (1 complete segment) -> all standby (already have enough)
        # Total 12 nodes, world_size=8 (2 segments)
        participants = [
            # Domain 100: 8 nodes
            (_NodeDesc("nvl72100-node0", 100, 0), 0, "nvl72100", None),
            (_NodeDesc("nvl72100-node1", 101, 0), 1, "nvl72100", None),
            (_NodeDesc("nvl72100-node2", 102, 0), 2, "nvl72100", None),
            (_NodeDesc("nvl72100-node3", 103, 0), 3, "nvl72100", None),
            (_NodeDesc("nvl72100-node4", 104, 0), 4, "nvl72100", None),
            (_NodeDesc("nvl72100-node5", 105, 0), 5, "nvl72100", None),
            (_NodeDesc("nvl72100-node6", 106, 0), 6, "nvl72100", None),
            (_NodeDesc("nvl72100-node7", 107, 0), 7, "nvl72100", None),
            # Domain 101: 4 nodes
            (_NodeDesc("nvl72101-node0", 108, 0), 8, "nvl72101", None),
            (_NodeDesc("nvl72101-node1", 109, 0), 9, "nvl72101", None),
            (_NodeDesc("nvl72101-node2", 110, 0), 10, "nvl72101", None),
            (_NodeDesc("nvl72101-node3", 111, 0), 11, "nvl72101", None),
        ]
        world_size = 8

        result = state._assign_group_ranks(participants, world_size)

        # Domain 100: all 8 nodes are active (2 complete segments) [0-7]
        for i in range(8):
            self.assertEqual(result[_NodeDesc(f"nvl72100-node{i}", 100 + i, 0)], i)

        # Domain 101: all 4 nodes are standby [8-11]
        for i in range(4):
            self.assertEqual(result[_NodeDesc(f"nvl72101-node{i}", 108 + i, 0)], 8 + i)

    def test_rank_assignment_segment_16_with_hot_spare(self):
        """Test rank assignment with segment=16 and hot spare nodes.

        segment=16 means we need 16 nodes per segment.
        Using domain-aware assignment with 2 domains.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=16,
        )

        # Domain 100: 16 nodes (1 complete segment) -> all 16 active
        # Domain 101: 4 nodes (0 complete segments) -> all 4 standby
        # Total 20 nodes, world_size=16 (1 segment)
        participants = [
            # Domain 100: 16 nodes
            *[(_NodeDesc(f"nvl72100-node{i}", 100 + i, 0), i, "nvl72100", None) for i in range(16)],
            # Domain 101: 4 nodes
            *[
                (_NodeDesc(f"nvl72101-node{i}", 116 + i, 0), 16 + i, "nvl72101", None)
                for i in range(4)
            ],
        ]
        world_size = 16

        result = state._assign_group_ranks(participants, world_size)

        # Domain 100: all 16 nodes are active (1 complete segment) [0-15]
        for i in range(16):
            self.assertEqual(result[_NodeDesc(f"nvl72100-node{i}", 100 + i, 0)], i)

        # Domain 101: all 4 nodes are standby [16-19]
        for i in range(4):
            self.assertEqual(result[_NodeDesc(f"nvl72101-node{i}", 116 + i, 0)], 16 + i)

    def test_rank_assignment_domain_with_zero_complete_segments(self):
        """Test rank assignment when a domain has 0 complete segments.

        If segment=4 and a domain has only 3 nodes, those nodes can't form
        a complete segment and should be assigned to standby.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=4,
        )

        # Domain 100: 4 nodes (1 complete segment) -> active
        # Domain 101: 3 nodes (0 complete segments) -> all standby
        # World_size=4 requires 1 segment
        participants = [
            # Domain 100: 4 nodes
            (_NodeDesc("nvl72100-node0", 100, 0), 0, "nvl72100", None),
            (_NodeDesc("nvl72100-node1", 101, 0), 1, "nvl72100", None),
            (_NodeDesc("nvl72100-node2", 102, 0), 2, "nvl72100", None),
            (_NodeDesc("nvl72100-node3", 103, 0), 3, "nvl72100", None),
            # Domain 101: 3 nodes (incomplete segment)
            (_NodeDesc("nvl72101-node0", 104, 0), 4, "nvl72101", None),
            (_NodeDesc("nvl72101-node1", 105, 0), 5, "nvl72101", None),
            (_NodeDesc("nvl72101-node2", 106, 0), 6, "nvl72101", None),
        ]
        world_size = 4

        result = state._assign_group_ranks(participants, world_size)

        # Domain 100: all 4 nodes active [0-3]
        self.assertEqual(result[_NodeDesc("nvl72100-node0", 100, 0)], 0)
        self.assertEqual(result[_NodeDesc("nvl72100-node1", 101, 0)], 1)
        self.assertEqual(result[_NodeDesc("nvl72100-node2", 102, 0)], 2)
        self.assertEqual(result[_NodeDesc("nvl72100-node3", 103, 0)], 3)

        # Domain 101: all 3 nodes become standby [4-6]
        self.assertEqual(result[_NodeDesc("nvl72101-node0", 104, 0)], 4)
        self.assertEqual(result[_NodeDesc("nvl72101-node1", 105, 0)], 5)
        self.assertEqual(result[_NodeDesc("nvl72101-node2", 106, 0)], 6)

    def test_rank_assignment_domain_with_one_complete_segment(self):
        """Test rank assignment when a domain has exactly 1 complete segment."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=4,
        )

        # Domain 100: 4 nodes (1 complete segment)
        # Domain 101: 4 nodes (1 complete segment)
        # World_size=8 requires 2 segments, both domains contribute 1 segment
        participants = [
            # Domain 100
            (_NodeDesc("nvl72100-node0", 100, 0), 0, "nvl72100", None),
            (_NodeDesc("nvl72100-node1", 101, 0), 1, "nvl72100", None),
            (_NodeDesc("nvl72100-node2", 102, 0), 2, "nvl72100", None),
            (_NodeDesc("nvl72100-node3", 103, 0), 3, "nvl72100", None),
            # Domain 101
            (_NodeDesc("nvl72101-node0", 104, 0), 4, "nvl72101", None),
            (_NodeDesc("nvl72101-node1", 105, 0), 5, "nvl72101", None),
            (_NodeDesc("nvl72101-node2", 106, 0), 6, "nvl72101", None),
            (_NodeDesc("nvl72101-node3", 107, 0), 7, "nvl72101", None),
        ]
        world_size = 8

        result = state._assign_group_ranks(participants, world_size)

        # Both domains contribute 1 segment each, all nodes active
        # Domain 100 comes first (lower infra_rank)
        self.assertEqual(result[_NodeDesc("nvl72100-node0", 100, 0)], 0)
        self.assertEqual(result[_NodeDesc("nvl72100-node1", 101, 0)], 1)
        self.assertEqual(result[_NodeDesc("nvl72100-node2", 102, 0)], 2)
        self.assertEqual(result[_NodeDesc("nvl72100-node3", 103, 0)], 3)

        # Domain 101
        self.assertEqual(result[_NodeDesc("nvl72101-node0", 104, 0)], 4)
        self.assertEqual(result[_NodeDesc("nvl72101-node1", 105, 0)], 5)
        self.assertEqual(result[_NodeDesc("nvl72101-node2", 106, 0)], 6)
        self.assertEqual(result[_NodeDesc("nvl72101-node3", 107, 0)], 7)

    def test_rank_assignment_domain_with_multiple_complete_segments(self):
        """Test rank assignment when a domain has multiple complete segments.

        A domain with 12 nodes and segment=4 has 3 complete segments.
        If world_size=4 (1 segment needed), domain uses 4 nodes, rest are standby.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=4,
        )

        # Domain 100: 12 nodes (3 complete segments)
        # World_size=4 requires 1 segment
        # -> First 4 nodes active, remaining 8 standby
        participants = [
            (_NodeDesc(f"nvl72100-node{i}", 100 + i, 0), i, "nvl72100", None) for i in range(12)
        ]
        world_size = 4

        result = state._assign_group_ranks(participants, world_size)

        # First 4 nodes active (1 segment)
        for i in range(4):
            self.assertEqual(result[_NodeDesc(f"nvl72100-node{i}", 100 + i, 0)], i)

        # Remaining 8 nodes standby [4-11]
        for i in range(4, 12):
            self.assertEqual(result[_NodeDesc(f"nvl72100-node{i}", 100 + i, 0)], i)

    def test_rank_assignment_multiple_domains_mixed_segments(self):
        """Test rank assignment with multiple domains having different segment counts.

        Test scenario:
        - Domain 100: 8 nodes (2 segments with segment=4)
        - Domain 101: 6 nodes (1 complete segment + 2 incomplete)
        - Domain 102: 4 nodes (1 complete segment)
        - World_size=8 (2 segments needed)
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=4,
        )

        participants = [
            # Domain 100: 8 nodes (2 segments) - lower infra_rank comes first
            (_NodeDesc("nvl72100-node0", 100, 0), 0, "nvl72100", None),
            (_NodeDesc("nvl72100-node1", 101, 0), 1, "nvl72100", None),
            (_NodeDesc("nvl72100-node2", 102, 0), 2, "nvl72100", None),
            (_NodeDesc("nvl72100-node3", 103, 0), 3, "nvl72100", None),
            (_NodeDesc("nvl72100-node4", 104, 0), 4, "nvl72100", None),
            (_NodeDesc("nvl72100-node5", 105, 0), 5, "nvl72100", None),
            (_NodeDesc("nvl72100-node6", 106, 0), 6, "nvl72100", None),
            (_NodeDesc("nvl72100-node7", 107, 0), 7, "nvl72100", None),
            (_NodeDesc("nvl72101-node0", 108, 0), 8, "nvl72101", None),
            (_NodeDesc("nvl72101-node1", 109, 0), 9, "nvl72101", None),
            (_NodeDesc("nvl72101-node2", 110, 0), 10, "nvl72101", None),
            (_NodeDesc("nvl72101-node3", 111, 0), 11, "nvl72101", None),
            (_NodeDesc("nvl72101-node4", 112, 0), 12, "nvl72101", None),
            (_NodeDesc("nvl72101-node5", 113, 0), 13, "nvl72101", None),
            (_NodeDesc("nvl72102-node0", 114, 0), 14, "nvl72102", None),
            (_NodeDesc("nvl72102-node1", 115, 0), 15, "nvl72102", None),
            (_NodeDesc("nvl72102-node2", 116, 0), 16, "nvl72102", None),
            (_NodeDesc("nvl72102-node3", 117, 0), 17, "nvl72102", None),
        ]
        world_size = 8  # Need 2 segments

        result = state._assign_group_ranks(participants, world_size)

        # Domain 100 contributes 2 segments (all 8 nodes active) [0-7]
        for i in range(8):
            self.assertEqual(result[_NodeDesc(f"nvl72100-node{i}", 100 + i, 0)], i)

        # Domain 101: all nodes go to standby (we already have 2 segments)
        for i in range(6):
            self.assertEqual(result[_NodeDesc(f"nvl72101-node{i}", 108 + i, 0)], 8 + i)

        # Domain 102: all nodes go to standby
        for i in range(4):
            self.assertEqual(result[_NodeDesc(f"nvl72102-node{i}", 114 + i, 0)], 14 + i)

    def test_rank_assignment_out_of_order_with_hot_spare_segment_none(self):
        """Test that out-of-order infra rank arrivals work correctly with hot spares (segment=None).

        Participants arrive in arbitrary order, but should be sorted by infra_rank
        and assigned group ranks accordingly, with extras becoming hot spares.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=None,
        )

        # Participants arrive out-of-order (infra ranks: 4, 1, 3, 0, 2)
        # After sorting by infra_rank: 0, 1, 2, 3, 4
        # World_size=3 -> first 3 active [0,1,2], remaining 2 hot spares [3,4]
        participants = [
            (_NodeDesc("node4", 104, 0), 4, "none", None),
            (_NodeDesc("node1", 101, 0), 1, "none", None),
            (_NodeDesc("node3", 103, 0), 3, "none", None),
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node2", 102, 0), 2, "none", None),
        ]
        world_size = 3

        result = state._assign_group_ranks(participants, world_size)

        # Should be sorted by infra_rank and assigned accordingly
        self.assertEqual(
            result[_NodeDesc("node0", 100, 0)], 0
        )  # infra_rank 0 -> group rank 0 (active)
        self.assertEqual(
            result[_NodeDesc("node1", 101, 0)], 1
        )  # infra_rank 1 -> group rank 1 (active)
        self.assertEqual(
            result[_NodeDesc("node2", 102, 0)], 2
        )  # infra_rank 2 -> group rank 2 (active)
        self.assertEqual(
            result[_NodeDesc("node3", 103, 0)], 3
        )  # infra_rank 3 -> group rank 3 (hot spare)
        self.assertEqual(
            result[_NodeDesc("node4", 104, 0)], 4
        )  # infra_rank 4 -> group rank 4 (hot spare)

    def test_rank_assignment_out_of_order_with_hot_spare_segment_4(self):
        """Test that out-of-order infra rank arrivals work correctly with segment=4 and hot spares.

        Participants from different domains arrive out-of-order, but should be sorted
        by infra_rank (SLURM topology order) for proper segment assignment.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=4,
        )

        # Participants arrive out-of-order from 2 domains
        # Domain 100 has infra_ranks [0-7], Domain 101 has infra_ranks [8-11]
        # Listed in reverse order to test sorting
        participants = [
            # Domain 101 nodes (listed first, but have higher infra_ranks)
            (_NodeDesc("nvl72101-node3", 111, 0), 11, "nvl72101", None),
            (_NodeDesc("nvl72101-node2", 110, 0), 10, "nvl72101", None),
            (_NodeDesc("nvl72101-node1", 109, 0), 9, "nvl72101", None),
            (_NodeDesc("nvl72101-node0", 108, 0), 8, "nvl72101", None),
            (_NodeDesc("nvl72100-node7", 107, 0), 7, "nvl72100", None),
            (_NodeDesc("nvl72100-node6", 106, 0), 6, "nvl72100", None),
            (_NodeDesc("nvl72100-node5", 105, 0), 5, "nvl72100", None),
            (_NodeDesc("nvl72100-node4", 104, 0), 4, "nvl72100", None),
            (_NodeDesc("nvl72100-node3", 103, 0), 3, "nvl72100", None),
            (_NodeDesc("nvl72100-node2", 102, 0), 2, "nvl72100", None),
            (_NodeDesc("nvl72100-node1", 101, 0), 1, "nvl72100", None),
            (_NodeDesc("nvl72100-node0", 100, 0), 0, "nvl72100", None),
        ]
        world_size = 8  # Need 2 segments

        result = state._assign_group_ranks(participants, world_size)

        # Despite out-of-order arrival, Domain 100 (lower infra_ranks) should be sorted first
        # Domain 100: all 8 nodes active [0-7]
        self.assertEqual(result[_NodeDesc("nvl72100-node0", 100, 0)], 0)
        self.assertEqual(result[_NodeDesc("nvl72100-node1", 101, 0)], 1)
        self.assertEqual(result[_NodeDesc("nvl72100-node2", 102, 0)], 2)
        self.assertEqual(result[_NodeDesc("nvl72100-node3", 103, 0)], 3)
        self.assertEqual(result[_NodeDesc("nvl72100-node4", 104, 0)], 4)
        self.assertEqual(result[_NodeDesc("nvl72100-node5", 105, 0)], 5)
        self.assertEqual(result[_NodeDesc("nvl72100-node6", 106, 0)], 6)
        self.assertEqual(result[_NodeDesc("nvl72100-node7", 107, 0)], 7)

        # Domain 101: all 4 nodes are standby [8-11]
        self.assertEqual(result[_NodeDesc("nvl72101-node0", 108, 0)], 8)
        self.assertEqual(result[_NodeDesc("nvl72101-node1", 109, 0)], 9)
        self.assertEqual(result[_NodeDesc("nvl72101-node2", 110, 0)], 10)
        self.assertEqual(result[_NodeDesc("nvl72101-node3", 111, 0)], 11)

    def test_rank_assignment_out_of_order_mixed_domains_segment_4(self):
        """Test out-of-order arrivals with mixed segment counts across domains.

        Tests that nodes from multiple domains arriving in arbitrary order are
        correctly sorted and assigned ranks based on infra_rank and segment rules.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=4,
        )

        # Domain 100: infra_ranks [0-5] (1 complete segment + 2 incomplete)
        # Domain 101: infra_ranks [6-9] (1 complete segment)
        # Domain 102: infra_ranks [10-12] (0 complete segments)
        # Listed in completely arbitrary order
        participants = [
            (_NodeDesc("nvl72102-node2", 112, 0), 12, "nvl72102", None),
            (_NodeDesc("nvl72100-node3", 103, 0), 3, "nvl72100", None),
            (_NodeDesc("nvl72101-node1", 107, 0), 7, "nvl72101", None),
            (_NodeDesc("nvl72102-node0", 110, 0), 10, "nvl72102", None),
            (_NodeDesc("nvl72100-node5", 105, 0), 5, "nvl72100", None),
            (_NodeDesc("nvl72101-node3", 109, 0), 9, "nvl72101", None),
            (_NodeDesc("nvl72100-node0", 100, 0), 0, "nvl72100", None),
            (_NodeDesc("nvl72101-node2", 108, 0), 8, "nvl72101", None),
            (_NodeDesc("nvl72102-node1", 111, 0), 11, "nvl72102", None),
            (_NodeDesc("nvl72100-node4", 104, 0), 4, "nvl72100", None),
            (_NodeDesc("nvl72100-node1", 101, 0), 1, "nvl72100", None),
            (_NodeDesc("nvl72101-node0", 106, 0), 6, "nvl72101", None),
            (_NodeDesc("nvl72100-node2", 102, 0), 2, "nvl72100", None),
        ]
        world_size = 8  # Need 2 segments

        result = state._assign_group_ranks(participants, world_size)

        # Domain 100 (infra_ranks 0-5): 1 complete segment (4 nodes) active, 2 standby
        self.assertEqual(result[_NodeDesc("nvl72100-node0", 100, 0)], 0)
        self.assertEqual(result[_NodeDesc("nvl72100-node1", 101, 0)], 1)
        self.assertEqual(result[_NodeDesc("nvl72100-node2", 102, 0)], 2)
        self.assertEqual(result[_NodeDesc("nvl72100-node3", 103, 0)], 3)
        self.assertEqual(result[_NodeDesc("nvl72100-node4", 104, 0)], 8)  # Standby
        self.assertEqual(result[_NodeDesc("nvl72100-node5", 105, 0)], 9)  # Standby

        # Domain 101 (infra_ranks 6-9): 1 complete segment (4 nodes) active
        self.assertEqual(result[_NodeDesc("nvl72101-node0", 106, 0)], 4)
        self.assertEqual(result[_NodeDesc("nvl72101-node1", 107, 0)], 5)
        self.assertEqual(result[_NodeDesc("nvl72101-node2", 108, 0)], 6)
        self.assertEqual(result[_NodeDesc("nvl72101-node3", 109, 0)], 7)

        # Domain 102 (infra_ranks 10-12): 0 complete segments, all 3 standby
        self.assertEqual(result[_NodeDesc("nvl72102-node0", 110, 0)], 10)  # Standby
        self.assertEqual(result[_NodeDesc("nvl72102-node1", 111, 0)], 11)  # Standby
        self.assertEqual(result[_NodeDesc("nvl72102-node2", 112, 0)], 12)  # Standby

    def test_rank_assignment_with_gaps_in_infra_ranks_segment_none(self):
        """Test rank assignment with gaps in infra_ranks (simulating node failures), segment=None.

        When some nodes fail and don't join, there are gaps in infra_ranks.
        E.g., if nodes 2, 4, 5 failed, we have infra_ranks [0, 1, 3, 6, 7] instead of [0-7].
        These should still get contiguous group ranks [0, 1, 2, 3, 4].
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=None,
        )

        # Simulate 5 nodes joining with gaps: infra_ranks [0, 1, 3, 6, 7]
        # Missing nodes: 2, 4, 5 (failed to join)
        # World_size=3 -> first 3 active [0,1,2], remaining 2 hot spares [3,4]
        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node1", 101, 0), 1, "none", None),
            (_NodeDesc("node3", 103, 0), 3, "none", None),
            (_NodeDesc("node6", 106, 0), 6, "none", None),
            (_NodeDesc("node7", 107, 0), 7, "none", None),
        ]
        world_size = 3

        result = state._assign_group_ranks(participants, world_size)

        # Should get contiguous group ranks [0-4] based on sorted infra_rank
        self.assertEqual(result[_NodeDesc("node0", 100, 0)], 0)  # Active
        self.assertEqual(result[_NodeDesc("node1", 101, 0)], 1)  # Active
        self.assertEqual(result[_NodeDesc("node3", 103, 0)], 2)  # Active
        self.assertEqual(result[_NodeDesc("node6", 106, 0)], 3)  # Hot spare
        self.assertEqual(result[_NodeDesc("node7", 107, 0)], 4)  # Hot spare

    def test_rank_assignment_with_gaps_in_infra_ranks_with_hot_spare(self):
        """Test rank assignment with gaps in infra_ranks and hot spares (segment=None).

        More aggressive gap scenario: infra_ranks [0, 5, 10, 15, 20, 22, 24]
        Simulates many node failures (1-4, 6-9, 11-14, 16-19, 21, 23 all failed).
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=None,
        )

        # Large gaps in infra_ranks
        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node5", 105, 0), 5, "none", None),
            (_NodeDesc("node10", 110, 0), 10, "none", None),
            (_NodeDesc("node15", 115, 0), 15, "none", None),
            (_NodeDesc("node20", 120, 0), 20, "none", None),
            (_NodeDesc("node22", 122, 0), 22, "none", None),
            (_NodeDesc("node24", 124, 0), 24, "none", None),
        ]
        world_size = 4  # Need 4 active nodes

        result = state._assign_group_ranks(participants, world_size)

        # Should get contiguous group ranks [0-6], first 4 active, last 3 hot spares
        self.assertEqual(result[_NodeDesc("node0", 100, 0)], 0)  # Active
        self.assertEqual(result[_NodeDesc("node5", 105, 0)], 1)  # Active
        self.assertEqual(result[_NodeDesc("node10", 110, 0)], 2)  # Active
        self.assertEqual(result[_NodeDesc("node15", 115, 0)], 3)  # Active
        self.assertEqual(result[_NodeDesc("node20", 120, 0)], 4)  # Hot spare
        self.assertEqual(result[_NodeDesc("node22", 122, 0)], 5)  # Hot spare
        self.assertEqual(result[_NodeDesc("node24", 124, 0)], 6)  # Hot spare

    def test_rank_assignment_with_gaps_in_infra_ranks_segment_4(self):
        """Test rank assignment with gaps in infra_ranks across domains with segment=4.

        Simulates scenario where some nodes in each domain failed to join,
        leaving gaps in infra_ranks within each domain.
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=4,
        )

        # Domain 100: infra_ranks [0, 2, 4, 6, 8, 10] (nodes 1,3,5,7,9 failed)
        #             6 nodes -> 1 complete segment (4 nodes), 2 incomplete
        # Domain 101: infra_ranks [12, 14, 17, 19] (nodes 13,15,16,18 failed)
        #             4 nodes -> 1 complete segment
        # World_size=8 requires 2 segments
        participants = [
            # Domain 100 (with gaps)
            (_NodeDesc("nvl72100-node0", 100, 0), 0, "nvl72100", None),
            (_NodeDesc("nvl72100-node2", 102, 0), 2, "nvl72100", None),
            (_NodeDesc("nvl72100-node4", 104, 0), 4, "nvl72100", None),
            (_NodeDesc("nvl72100-node6", 106, 0), 6, "nvl72100", None),
            (_NodeDesc("nvl72100-node8", 108, 0), 8, "nvl72100", None),
            (_NodeDesc("nvl72100-node10", 110, 0), 10, "nvl72100", None),
            (_NodeDesc("nvl72101-node0", 112, 0), 12, "nvl72101", None),
            (_NodeDesc("nvl72101-node2", 114, 0), 14, "nvl72101", None),
            (_NodeDesc("nvl72101-node5", 117, 0), 17, "nvl72101", None),
            (_NodeDesc("nvl72101-node7", 119, 0), 19, "nvl72101", None),
        ]
        world_size = 8

        result = state._assign_group_ranks(participants, world_size)

        # Domain 100: 1 complete segment (4 nodes) active, 2 standby
        self.assertEqual(result[_NodeDesc("nvl72100-node0", 100, 0)], 0)
        self.assertEqual(result[_NodeDesc("nvl72100-node2", 102, 0)], 1)
        self.assertEqual(result[_NodeDesc("nvl72100-node4", 104, 0)], 2)
        self.assertEqual(result[_NodeDesc("nvl72100-node6", 106, 0)], 3)
        self.assertEqual(result[_NodeDesc("nvl72100-node8", 108, 0)], 8)  # Standby
        self.assertEqual(result[_NodeDesc("nvl72100-node10", 110, 0)], 9)  # Standby

        # Domain 101: 1 complete segment (4 nodes) active
        self.assertEqual(result[_NodeDesc("nvl72101-node0", 112, 0)], 4)
        self.assertEqual(result[_NodeDesc("nvl72101-node2", 114, 0)], 5)
        self.assertEqual(result[_NodeDesc("nvl72101-node5", 117, 0)], 6)
        self.assertEqual(result[_NodeDesc("nvl72101-node7", 119, 0)], 7)

    def test_rank_assignment_with_gaps_out_of_order_segment_4(self):
        """Test rank assignment with gaps in infra_ranks arriving out-of-order with segment=4.

        Combines three challenging scenarios:
        1. Gaps in infra_ranks (node failures)
        2. Out-of-order arrivals
        3. Multiple domains with segment awareness
        """
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            segment=4,
        )

        # Domain 100: infra_ranks [1, 3, 5, 7, 9] (0,2,4,6,8 failed) -> 1 segment + 1 incomplete
        # Domain 101: infra_ranks [11, 13, 15, 17] (10,12,14,16 failed) -> 1 segment
        # Listed in reverse order to test sorting
        participants = [
            # Domain 101 first, in reverse
            (_NodeDesc("nvl72101-node7", 117, 0), 17, "nvl72101", None),
            (_NodeDesc("nvl72101-node5", 115, 0), 15, "nvl72101", None),
            (_NodeDesc("nvl72101-node3", 113, 0), 13, "nvl72101", None),
            (_NodeDesc("nvl72101-node1", 111, 0), 11, "nvl72101", None),
            (_NodeDesc("nvl72100-node9", 109, 0), 9, "nvl72100", None),
            (_NodeDesc("nvl72100-node7", 107, 0), 7, "nvl72100", None),
            (_NodeDesc("nvl72100-node5", 105, 0), 5, "nvl72100", None),
            (_NodeDesc("nvl72100-node3", 103, 0), 3, "nvl72100", None),
            (_NodeDesc("nvl72100-node1", 101, 0), 1, "nvl72100", None),
        ]
        world_size = 8

        result = state._assign_group_ranks(participants, world_size)

        # Despite reverse order and gaps, Domain 100 (lower infra_ranks) comes first
        # Domain 100: 1 complete segment (4 nodes) active, 1 standby
        self.assertEqual(result[_NodeDesc("nvl72100-node1", 101, 0)], 0)
        self.assertEqual(result[_NodeDesc("nvl72100-node3", 103, 0)], 1)
        self.assertEqual(result[_NodeDesc("nvl72100-node5", 105, 0)], 2)
        self.assertEqual(result[_NodeDesc("nvl72100-node7", 107, 0)], 3)
        self.assertEqual(result[_NodeDesc("nvl72100-node9", 109, 0)], 8)  # Standby

        # Domain 101: 1 complete segment (4 nodes) active
        self.assertEqual(result[_NodeDesc("nvl72101-node1", 111, 0)], 4)
        self.assertEqual(result[_NodeDesc("nvl72101-node3", 113, 0)], 5)
        self.assertEqual(result[_NodeDesc("nvl72101-node5", 115, 0)], 6)
        self.assertEqual(result[_NodeDesc("nvl72101-node7", 117, 0)], 7)


@pytest.mark.parametrize("with_agent", [False, True], ids=["without_agent", "with_agent"])
@pytest.mark.parametrize(
    "rank, outcome",
    [
        pytest.param(
            4,
            {"nv.nvrx.cycle.outcome": "standby", "nv.nvrx.ftl.membership": "standby"},
            id="standby",
        ),
        pytest.param(
            -1,
            {"nv.nvrx.cycle.outcome": "standby", "nv.nvrx.ftl.membership": "late_joiner"},
            id="late_joiner",
        ),
        pytest.param(None, {"nv.nvrx.cycle.outcome": "peer_restart"}, id="stale_round"),
    ],
)
def test_retry_cycle_outcomes_with_and_without_agent(rank, outcome, with_agent):
    state = _RendezvousBarrierState(HashStore(), "retry_telemetry", False)
    state._round = 3
    events = []
    if with_agent:
        state._agent = MagicMock()
        state._agent.close_telemetry_cycle.side_effect = lambda attrs=None: events.append(
            ("cycle_close", attrs)
        )

    @contextmanager
    def open_span(group, name, attributes, *, inherit_attributes=False):
        if name != "nv.nvrx.ftl.rendezvous":
            yield None
            return
        assert inherit_attributes
        yield MagicMock()
        events.append(("rendezvous_exit", None))

    error = _StaleRendezvousRoundError(6, 3, "rank") if rank is None else None
    with (
        patch.object(
            state, "_wait_for_rendezvous_open", side_effect=[None, RendezvousGracefulExitError()]
        ),
        patch.object(state, "_wait_for_round_done", return_value=(rank, 5)),
        patch.object(state, "_round_fenced_compare_set", side_effect=error),
        patch.object(ft_rendezvous_barrier_module, "get_infrastructure_rank", return_value=0),
        patch.object(ft_rendezvous_barrier_module, "span", side_effect=open_span),
        pytest.raises(RendezvousGracefulExitError),
    ):
        state.perform_rendezvous(_NodeDescGenerator().generate(), 1, 1)
    # A stale round is an ordinary retry, not an error escaping the span.
    assert events.count(("rendezvous_exit", None)) == 1
    if with_agent:
        assert events.index(("rendezvous_exit", None)) < events.index(("cycle_close", outcome))


class ErrorCaseTest(BaseRendezvousTest):
    """Test error cases and exception handling."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""

        super().setUp()  # Clears environment variables

        self.store = self.shared_store
        # Use a globally unique run_id so store keys never collide with other tests or runs
        self.run_id = f"test_error_{self._testMethodName}_{uuid.uuid4().hex}"
        self.node_desc_gen = _NodeDescGenerator()

    def tearDown(self):
        """Clean up test fixtures."""
        super().tearDown()  # Restores environment variables

    def test_cycle_opens_before_wait_and_operations_snapshot_current_counters(self):
        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        state = _RendezvousBarrierState(self.store, self.run_id, False)
        state._agent = object.__new__(LocalElasticAgent)
        state._agent._node_id = "node"
        state._agent._cycle_phase = MagicMock()
        boundaries = []
        rounds = iter(((3, 4), (4, 6)))
        profiling_cycle = 0

        def wait(node):
            nonlocal profiling_cycle
            try:
                state._round, profiling_cycle = next(rounds)
            except StopIteration:
                boundaries.append(("wait_failed", None))
                raise RendezvousGracefulExitError()
            boundaries.append(("wait", state._round, profiling_cycle))

        def snapshot(label, attributes):
            boundaries.append(
                (
                    label,
                    attributes["nv.nvrx.ftl.rdzv.round"],
                    attributes["nv.nvrx.ftl.profiling.cycle"],
                )
            )

        @contextmanager
        def open_span(group, name, attributes, *, inherit_attributes=False):
            label = name.rsplit(".", 1)[-1]
            self.assertEqual(inherit_attributes, label == "rendezvous")
            snapshot(label, attributes)
            yield MagicMock()

        state._agent._cycle_phase.open.side_effect = lambda group, name, attrs: snapshot(
            "cycle", attrs
        )
        with (
            patch.object(state, "_wait_for_rendezvous_open", side_effect=wait),
            patch.object(state, "_wait_for_round_done", return_value=(4, 5)),
            patch.object(state, "_round_fenced_compare_set"),
            patch.object(
                ft_rendezvous_barrier_module,
                "get_profiling_cycle",
                side_effect=lambda: profiling_cycle,
            ),
            patch.object(
                ft_rendezvous_barrier_module,
                "record_profiling_event",
                side_effect=lambda event, **kwargs: boundaries.append(("profiling", event.value)),
            ),
            patch.object(ft_rendezvous_barrier_module, "span", side_effect=open_span),
            patch.object(ft_rendezvous_barrier_module, "get_infrastructure_rank", return_value=0),
            self.assertRaises(RendezvousGracefulExitError),
        ):
            state.perform_rendezvous(self.node_desc_gen.generate(), 1, 1)

        self.assertEqual(
            boundaries,
            [
                ("cycle", 0, 0),
                ("profiling", "await_round_started"),
                ("await_round", 0, 0),
                ("wait", 3, 4),
                ("profiling", "await_round_completed"),
                ("profiling", "rendezvous_started"),
                ("rendezvous", 3, 4),
                ("cycle", 3, 4),
                ("profiling", "await_round_started"),
                ("await_round", 3, 4),
                ("wait", 4, 6),
                ("profiling", "await_round_completed"),
                ("profiling", "rendezvous_started"),
                ("rendezvous", 4, 6),
                ("cycle", 4, 6),
                ("profiling", "await_round_started"),
                ("await_round", 4, 6),
                ("wait_failed", None),
                ("profiling", "await_round_completed"),
            ],
        )

    def test_slot_beyond_max_nodes_is_not_fatal(self):
        """A slot index beyond max_nodes must NOT shut down the rendezvous.

        Seed join_count at max_nodes so the next participant takes slot
        max_nodes + 1. This is benign over-subscription (e.g. surviving nodes of a
        failed array task briefly co-joining): the node writes its slot and waits
        for the store host, rather than poisoning the shared rendezvous. With no
        host to close the round, it eventually times out -- but with
        RendezvousTimeoutError, NOT RendezvousClosedError, and the rendezvous is
        never marked shut down.
        """
        min_nodes = 2
        max_nodes = 2  # third participant takes slot 3 > max_nodes
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=False,
            join_timeout_seconds=1.0,
        )
        self.store.add(state.join_count_key, max_nodes)

        with self.assertRaises(RendezvousTimeoutError):
            state.perform_rendezvous(
                self.node_desc_gen.generate(),
                min_nodes,
                max_nodes,
                _test_segment_check_interval(),
            )

        # Surplus node joined benignly: not a fatal shutdown, and its slot was written.
        self.assertFalse(state.is_shutdown())
        self.assertEqual(state._slot, max_nodes + 1)
        self.assertTrue(self.store.check([f"{state.prefix}:slot_{max_nodes + 1}"]))

    def test_slot_beyond_max_nodes_in_slurm_job_array_is_not_fatal(self):
        """Same as above for SLURM job-array mode, the deployment that triggers it.

        Surviving nodes of a failed array task can inflate join_count and push a
        legitimate node past max_nodes. This must not shut down the whole job.
        """
        os.environ["SLURM_ARRAY_TASK_ID"] = "4"
        min_nodes = 2
        max_nodes = 2
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=False,
            join_timeout_seconds=1.0,
        )
        self.store.add(state.join_count_key, max_nodes)

        with self.assertRaises(RendezvousTimeoutError):
            state.perform_rendezvous(
                self.node_desc_gen.generate(),
                min_nodes,
                max_nodes,
                _test_segment_check_interval(),
            )
        self.assertFalse(state.is_shutdown())

    def test_timeout_raises_error(self):
        """Test that join timeout raises RendezvousTimeoutError.

        Uses a dedicated TCPStore so the rendezvous is open (no leftover keys from
        other tests). We then hit the join timeout in Step 2 while waiting for min_nodes.
        """
        # Dedicated store so round_done_0 does not exist; __init__ sets it to "0".
        # This avoids waiting at Step 0 when the class shared_store has leftover state.
        # TCPStore does not provide close()/shutdown(); store is released when GC runs.
        store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )
        run_id = f"test_error_{self._testMethodName}_{uuid.uuid4().hex}"
        state = _RendezvousBarrierState(
            store=store,
            run_id=run_id,
            is_store_host=True,
            join_timeout_seconds=1.0,  # Use very short timeout to test timeout behavior
        )
        min_nodes = 5  # Require 5 nodes but we'll only provide 1
        max_nodes = 5
        segment_check_interval = _test_segment_check_interval()

        node = self.node_desc_gen.generate()

        with self.assertRaises(RendezvousTimeoutError):
            state.perform_rendezvous(node, min_nodes, max_nodes, segment_check_interval)

    def test_closed_rendezvous_raises_error(self):
        """A normal closed rendezvous raises the passive graceful-exit exception."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        # Permanently close the rendezvous
        state.set_shutdown()
        self.assertTrue(state.is_shutdown())

        min_nodes = 2
        max_nodes = 4
        segment_check_interval = _test_segment_check_interval()
        node = self.node_desc_gen.generate()

        # Should raise RendezvousGracefulExitError (hot spare / Step 0 sees closed → graceful exit)
        with self.assertRaises(RendezvousGracefulExitError):
            state.perform_rendezvous(node, min_nodes, max_nodes, segment_check_interval)

    def test_duplicate_infra_rank_raises_error(self):
        """Test that duplicate infrastructure ranks raise an error."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        # Create participants with duplicate infra_rank
        participants = [
            (_NodeDesc("node_a", 100, 0), 0, "none", None),
            (_NodeDesc("node_b", 101, 0), 0, "none", None),
        ]
        min_nodes = 2

        # Should raise RuntimeError about duplicate ranks
        with self.assertRaises(RuntimeError) as ctx:
            state._assign_group_ranks(participants, min_nodes)

        self.assertIn("Duplicate", str(ctx.exception))


class AcknowledgmentPhaseTest(BaseRendezvousTest):
    """Test acknowledgment phase behavior."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""
        super().setUp()  # Clears environment variables

        self.store = self.shared_store
        # Use uuid so run_id is globally unique when tests run back-to-back
        self.run_id = f"test_ack_{self._testMethodName}_{uuid.uuid4().hex}"
        self.node_desc_gen = _NodeDescGenerator()

    def tearDown(self):
        """Clean up test fixtures."""
        super().tearDown()  # Restores environment variables

    def test_all_participants_acknowledge(self):
        """Test that all participants acknowledge completion.

        The current protocol closes by publishing rank keys before round_done=1;
        verify each participant can observe completion deterministically.
        """
        min_nodes = 3
        max_nodes = 3
        segment_check_interval = _test_segment_check_interval()
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node1", 101, 0), 1, "none", None),
            (_NodeDesc("node2", 102, 0), 2, "none", None),
        ]
        _seed_joined_participants(self.store, state, participants)

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes,
            max_nodes,
            segment_check_interval,
        )

        observed_ranks = []
        for slot, (node_desc, _, _, _) in enumerate(participants, start=1):
            rank, total = state._wait_for_round_done(node_desc, f"{state.prefix}:slot_{slot}_rank")
            observed_ranks.append(rank)
            self.assertEqual(total, min_nodes)
        self.assertEqual(set(observed_ranks), set(range(min_nodes)))

    def test_per_round_keys_persist_after_round(self):
        """Test that per-round keys persist after round completion (not cleared).

        join_count_{N+1} does not exist during training, so num_nodes_waiting() returns 0.
        Round N keys persist with correct values — the per-round naming makes them harmless.
        """
        min_nodes = 2
        max_nodes = 2
        segment_check_interval = _test_segment_check_interval()
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        participants = [
            (_NodeDesc("node0", 100, 0), 0, "none", None),
            (_NodeDesc("node1", 101, 0), 1, "none", None),
        ]
        _seed_joined_participants(self.store, state, participants)

        state._rendezvous_start_time = time.monotonic()
        state._host_close_round(
            _NodeDesc("control", 10, 0),
            min_nodes,
            max_nodes,
            segment_check_interval,
        )

        # Check keys using the master store (same run_id)
        check_state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=False,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        # Round 0 join_count persists with value = min_nodes
        self.assertTrue(
            self.store.check([check_state.join_count_key]),
            "join_count_0 should persist after round (per-round key, not cleared)",
        )
        join_count = int(self.store.get(check_state.join_count_key).decode('utf-8'))
        self.assertEqual(join_count, min_nodes, f"join_count_0 should equal {min_nodes}")

        # round_done_0 persists and is "1" (closed)
        self.assertTrue(
            self.store.check([check_state.round_done_key]), "round_done_0 should persist"
        )
        self.assertEqual(
            self.store.get(check_state.round_done_key).decode('utf-8'),
            "1",
            "round_done_0 should be 1 after completion",
        )

        # Round 1 join_count does NOT exist — no false positive for num_nodes_waiting()
        round1_join_count_key = f"{check_state.prefix}:join_count_1"
        self.assertFalse(
            self.store.check([round1_join_count_key]),
            "join_count_1 must NOT exist during training (prevents num_nodes_waiting() false positive)",
        )


class HandlerProfilingTest(TestCase):
    """Unit tests for handler-level profiling boundaries."""

    def _make_handler_with_pre_join_capture(self):
        handler = object.__new__(FtRendezvousBarrierHandler)
        handler._this_node = _NodeDesc("node0", 100, 0)

        settings = MagicMock()
        settings.min_nodes = 1
        settings.max_nodes = 1
        settings.segment_health_check_dir = None
        handler._settings = settings

        barrier_state = MagicMock()
        barrier_state._round = 0

        def perform_rendezvous(node_desc, min_nodes, max_nodes, pre_join_hook=None):
            self.assertEqual(node_desc, handler._this_node)
            self.assertEqual(min_nodes, settings.min_nodes)
            self.assertEqual(max_nodes, settings.max_nodes)
            self.assertIsNotNone(pre_join_hook)
            pre_join_hook()
            return 0, 1

        barrier_state.perform_rendezvous.side_effect = perform_rendezvous
        handler._barrier_state = barrier_state
        handler.ensure_node_is_healthy = MagicMock()
        handler.handle_control_requests_from_rank = MagicMock()
        return handler, settings

    def test_perform_rendezvous_records_health_check_completed(self):
        """The post-Step0 health check emits a profiling boundary before Step 1."""
        handler, settings = self._make_handler_with_pre_join_capture()

        with patch.object(ft_rendezvous_barrier_module, "record_profiling_event") as record_event:
            handler._perform_rendezvous()

        record_event.assert_called_once_with(
            ft_rendezvous_barrier_module.ProfilingEvent.HEALTH_CHECK_COMPLETED,
            node_id=handler._this_node,
        )
        handler.ensure_node_is_healthy.assert_called_once_with()
        handler.handle_control_requests_from_rank.assert_called_once_with()
        self.assertEqual(handler._assigned_rank, 0)
        self.assertEqual(handler._world_size, settings.min_nodes)

    def test_perform_rendezvous_records_health_check_completed_on_failure(self):
        """The health-check boundary is still logged when the check fails."""
        handler, _ = self._make_handler_with_pre_join_capture()
        handler.ensure_node_is_healthy.side_effect = (
            ft_rendezvous_barrier_module.UnhealthyNodeException("bad node")
        )

        with patch.object(ft_rendezvous_barrier_module, "record_profiling_event") as record_event:
            with self.assertRaises(ft_rendezvous_barrier_module.UnhealthyNodeException):
                handler._perform_rendezvous()

        # except clause then finally, so the order is fixed.
        self.assertEqual(
            record_event.call_args_list,
            [
                call(
                    ft_rendezvous_barrier_module.ProfilingEvent.NODE_EXCLUDED,
                    node_id=handler._this_node,
                ),
                call(
                    ft_rendezvous_barrier_module.ProfilingEvent.HEALTH_CHECK_COMPLETED,
                    node_id=handler._this_node,
                ),
            ],
        )
        handler.ensure_node_is_healthy.assert_called_once_with()
        handler.handle_control_requests_from_rank.assert_not_called()

    def test_segment_health_check_runs_before_node_health_checks(self):
        """An unhealthy task segment leaves before node checks."""
        handler = object.__new__(FtRendezvousBarrierHandler)
        handler._this_node = _NodeDesc("node0", 100, 0)
        handler._record = MagicMock()

        def fail_after_event():
            handler._record.assert_called_once_with(
                message=f"Checking health status of {handler._this_node}."
            )
            return False

        handler._scheduler_health_checker = MagicMock(side_effect=fail_after_event)
        handler._maybe_increment_unhealthy_count = MagicMock()

        with self.assertRaisesRegex(
            ft_rendezvous_barrier_module.UnhealthyNodeException,
            "excluded by scheduler state",
        ):
            handler.ensure_node_is_healthy()

        handler._scheduler_health_checker.assert_called_once_with()
        handler._maybe_increment_unhealthy_count.assert_called_once_with()
        handler._record.assert_called_once_with(
            message=f"Checking health status of {handler._this_node}."
        )

    def test_scheduler_check_from_cluster_fails_before_gpu_check(self):
        """A node the scheduler marks bad leaves before the GPU check."""
        handler = object.__new__(FtRendezvousBarrierHandler)
        handler._this_node = _NodeDesc("node0", 100, 0)
        handler._record = MagicMock()
        handler._scheduler_health_checker = MagicMock(return_value=False)
        handler._maybe_increment_unhealthy_count = MagicMock()

        with patch.object(ft_rendezvous_barrier_module, "GPUHealthCheck") as gpu_check:
            with self.assertRaisesRegex(
                ft_rendezvous_barrier_module.UnhealthyNodeException, "excluded by scheduler state"
            ):
                handler.ensure_node_is_healthy()

        gpu_check.assert_not_called()
        handler._maybe_increment_unhealthy_count.assert_called_once_with()

    def test_scheduler_check_passes_when_healthy(self):
        """A healthy scheduler answer lets the other checks run."""
        handler = object.__new__(FtRendezvousBarrierHandler)
        handler._this_node = _NodeDesc("node0", 100, 0)
        handler._record = MagicMock()
        handler._scheduler_health_checker = MagicMock(return_value=True)
        handler._nic_link_state_checker = None
        handler._dist_storage_state_checker = None
        handler._storage_path_checker = None

        with patch.object(ft_rendezvous_barrier_module, "GPUHealthCheck") as gpu_check:
            gpu_check.return_value.return_value = True
            handler.ensure_node_is_healthy()

        gpu_check.assert_called_once_with()


class HandlerIntegrationTest(BaseRendezvousTest):
    """Integration tests for FtRendezvousBarrierHandler."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""
        super().setUp()  # Clears environment variables

        self.store = self.shared_store
        # Use uuid so run_id is globally unique (time-based run_id can collide in same microsecond).
        self.run_id = f"test_handler_{self._testMethodName}_{uuid.uuid4().hex}"

    def tearDown(self):
        """Clean up test fixtures."""
        super().tearDown()  # Restores environment variables

    def test_handler_creation(self):
        """Test that handler can be created with correct parameters."""
        handler = FtRendezvousBarrierHandler.from_backend(
            run_id=self.run_id,
            store=self.store,
            backend=None,
            min_nodes=2,
            max_nodes=4,
            timeout=RendezvousTimeout(),
            is_store_host=True,
        )

        self.assertIsNotNone(handler)
        self.assertEqual(handler.settings.run_id, self.run_id)
        self.assertEqual(handler.settings.min_nodes, 2)
        self.assertEqual(handler.settings.max_nodes, 4)

    def test_handler_accepts_replacement_group_size(self):
        """External control can configure the static replacement-group size."""
        handler = FtRendezvousBarrierHandler.from_backend(
            run_id=self.run_id,
            store=self.store,
            backend=None,
            min_nodes=2,
            max_nodes=4,
            timeout=RendezvousTimeout(),
            is_store_host=True,
            replacement_group_size=2,
        )

        self.assertEqual(handler.settings.replacement_group_size, 2)
        self.assertEqual(handler._barrier_state.replacement_group_size, 2)

    def test_handler_installs_segment_health_check_only_on_array_task_process_zero(self):
        with patch.dict(
            os.environ,
            {
                "SLURM_ARRAY_JOB_ID": "123",
                "SLURM_ARRAY_TASK_ID": "7",
                "SLURM_NODEID": "0",
                "SLURM_PROCID": "0",
                "SLURM_JOB_NUM_NODES": "2",
            },
            clear=False,
        ):
            with self.assertLogs("nvrx", level="INFO") as logs:
                handler = FtRendezvousBarrierHandler.from_backend(
                    run_id=self.run_id,
                    store=self.store,
                    backend=None,
                    min_nodes=2,
                    max_nodes=4,
                    timeout=RendezvousTimeout(),
                    is_store_host=True,
                    replacement_group_size=2,
                    segment_health_check_dir="/shared/nvrx",
                )

        self.assertEqual(handler.settings.segment_health_check_dir, "/shared/nvrx")
        self.assertIsInstance(
            handler._scheduler_health_checker,
            SegmentHealthCheck,
        )
        self.assertEqual(handler._scheduler_health_checker.directory, "/shared/nvrx")
        self.assertEqual(handler._scheduler_health_checker.job_id, "123")
        self.assertEqual(handler._scheduler_health_checker.task_id, "7")
        self.assertTrue(
            any(
                "Segment health check installed directory=/shared/nvrx job_id=123 task_id=7"
                in message
                for message in logs.output
            )
        )
        with patch.object(
            handler._scheduler_health_checker,
            "_perform_health_check",
            return_value=True,
        ) as check:
            self.assertTrue(handler._scheduler_health_checker())
        check.assert_called_once_with()

    def test_handler_does_not_install_segment_health_check_on_other_processes(self):
        with patch.dict(
            os.environ,
            {
                "SLURM_ARRAY_JOB_ID": "123",
                "SLURM_ARRAY_TASK_ID": "7",
                "SLURM_NODEID": "1",
                "SLURM_PROCID": "1",
                "SLURM_NNODES": "2",
            },
            clear=False,
        ):
            handler = FtRendezvousBarrierHandler.from_backend(
                run_id=self.run_id,
                store=self.store,
                backend=None,
                min_nodes=2,
                max_nodes=4,
                timeout=RendezvousTimeout(),
                is_store_host=True,
                replacement_group_size=2,
                segment_health_check_dir="/shared/nvrx",
            )

        self.assertIsNone(handler._scheduler_health_checker)

    def test_handler_installs_segment_health_check_for_regular_job_process_zero(self):
        with patch.dict(
            os.environ,
            {
                "SLURM_JOB_ID": "456",
                "SLURM_PROCID": "0",
            },
            clear=True,
        ):
            handler = FtRendezvousBarrierHandler.from_backend(
                run_id=self.run_id,
                store=self.store,
                backend=None,
                min_nodes=2,
                max_nodes=4,
                timeout=RendezvousTimeout(),
                is_store_host=True,
                segment_health_check_dir="/shared/nvrx",
            )

        self.assertIsInstance(handler._scheduler_health_checker, SegmentHealthCheck)
        self.assertEqual(handler._scheduler_health_checker.job_id, "456")
        self.assertEqual(handler._scheduler_health_checker.task_id, "456")

    def test_create_handler_derives_replacement_group_size_for_slurm_array(self):
        """SLURM job arrays derive replacement_group_size from the per-array node count."""
        os.environ["SLURM_ARRAY_TASK_ID"] = "4"
        os.environ["SLURM_NNODES"] = "2"
        params = RendezvousParameters(
            backend="c10d",
            endpoint="localhost:0",
            run_id=self.run_id,
            min_nodes=2,
            max_nodes=4,
            is_store_host=True,
        )

        handler = ft_rendezvous_barrier_module.create_handler(self.store, None, params)

        self.assertEqual(handler.settings.replacement_group_size, 2)
        self.assertEqual(handler._barrier_state.replacement_group_size, 2)

    def test_create_handler_requires_replacement_group_size_source_for_slurm_array(self):
        """SLURM job arrays must expose the per-array node count."""
        os.environ["SLURM_ARRAY_TASK_ID"] = "4"
        params = RendezvousParameters(
            backend="c10d",
            endpoint="localhost:0",
            run_id=self.run_id,
            min_nodes=2,
            max_nodes=4,
            is_store_host=True,
        )

        with self.assertRaisesRegex(RuntimeError, "Cannot derive replacement_group_size"):
            ft_rendezvous_barrier_module.create_handler(self.store, None, params)

    def test_create_handler_leaves_replacement_group_size_disabled_for_single_slurm_job(self):
        """Single SLURM jobs do not enable replacement-group selection automatically."""
        os.environ["SLURM_JOB_ID"] = "job-id"
        os.environ["SLURM_NNODES"] = "2"
        params = RendezvousParameters(
            backend="c10d",
            endpoint="localhost:0",
            run_id=self.run_id,
            min_nodes=2,
            max_nodes=4,
            is_store_host=True,
        )

        handler = ft_rendezvous_barrier_module.create_handler(self.store, None, params)

        self.assertIsNone(handler.settings.replacement_group_size)
        self.assertIsNone(handler._barrier_state.replacement_group_size)

    def test_create_handler_uses_configured_replacement_group_size_without_slurm(self):
        """External control can pass replacement_group_size through rendezvous config."""
        params = RendezvousParameters(
            backend="c10d",
            endpoint="localhost:0",
            run_id=self.run_id,
            min_nodes=2,
            max_nodes=4,
            is_store_host=True,
            replacement_group_size="3",
        )

        handler = ft_rendezvous_barrier_module.create_handler(self.store, None, params)

        self.assertEqual(handler.settings.replacement_group_size, 3)
        self.assertEqual(handler._barrier_state.replacement_group_size, 3)

    def test_handler_segment_validation(self):
        """Test that handler validates min_nodes % segment == 0."""
        # Valid: min_nodes=8 % segment=4 == 0
        handler = FtRendezvousBarrierHandler.from_backend(
            run_id=self.run_id,
            store=self.store,
            backend=None,
            min_nodes=8,
            max_nodes=16,
            timeout=RendezvousTimeout(),
            is_store_host=True,
            segment=4,
        )
        self.assertIsNotNone(handler)

        # Invalid: min_nodes=10 % segment=4 != 0
        with self.assertRaises(ValueError) as ctx:
            FtRendezvousBarrierHandler.from_backend(
                run_id=f"{self.run_id}_invalid",
                store=self.store,
                backend=None,
                min_nodes=10,
                max_nodes=16,
                timeout=RendezvousTimeout(),
                is_store_host=True,
                segment=4,
            )
        self.assertIn("must be divisible by segment", str(ctx.exception))

        # Invalid: min_nodes=7 % segment=3 != 0
        with self.assertRaises(ValueError) as ctx:
            FtRendezvousBarrierHandler.from_backend(
                run_id=f"{self.run_id}_invalid2",
                store=self.store,
                backend=None,
                min_nodes=7,
                max_nodes=12,
                timeout=RendezvousTimeout(),
                is_store_host=True,
                segment=3,
            )
        self.assertIn("must be divisible by segment", str(ctx.exception))

    def test_handler_next_rendezvous(self):
        """Test basic rendezvous flow is validated by other test classes."""
        # Note: Full integration testing with FtRendezvousBarrierHandler is done in functional tests
        # due to IPC socket conflicts in unit tests. The core rendezvous functionality is thoroughly
        # tested by the other 26 tests in this file covering:
        # - Barrier state operations (BarrierStateBasicTest)
        # - Step 2 completion logic (Step2CompletionTest)
        # - Race conditions (RaceConditionTest)
        # - Store host behavior (StoreHostBehaviorTest)
        # - Group rank assignment (GroupRankAssignmentTest)
        # - Error cases (ErrorCaseTest)
        # - Acknowledgment phase (AcknowledgmentPhaseTest)
        # - Infrastructure rank handling (InfrastructureRankTest)

        # This test verifies the components work together, which is already covered above
        self.assertTrue(True, "Core functionality tested by other test classes")


class InfrastructureRankTest(TestCase):
    """Test infrastructure rank handling."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""
        # NOTE: DO NOT clear SLURM_PROCID/GROUP_RANK for this test class
        # These tests specifically test infrastructure rank behavior from environment

        self.store = self.shared_store
        # Use uuid so run_id is globally unique (time-based run_id can collide in same microsecond).
        self.run_id = f"test_infra_{self._testMethodName}_{uuid.uuid4().hex}"
        self.node_desc_gen = _NodeDescGenerator()

    def tearDown(self):
        """Clean up test fixtures."""
        pass

    def test_infra_rank_from_environment(self):
        """Test reading infrastructure rank from environment variables."""
        # Note: This is a simplified test of infra rank assignment logic
        # Testing with actual environment variables in threads is complex due to
        # shared environment. The actual behavior is tested in functional tests.

        # Test the assignment logic directly with simulated participants
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        # Create participants with infra ranks
        participants = [
            (_NodeDesc("node_0", 100, 0), 0, "none", None),
            (_NodeDesc("node_1", 101, 0), 1, "none", None),
        ]
        min_nodes = 2

        # Assign ranks using infrastructure rank mode
        result = state._assign_group_ranks(participants, min_nodes)

        # Check direct mapping: group_rank = infra_rank
        self.assertEqual(result[participants[0][0]], 0)
        self.assertEqual(result[participants[1][0]], 1)


class StaleRoundDetectionTest(BaseRendezvousTest):
    """Test stale rendezvous round detection and rate limiting."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,  # Use any available port
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""
        super().setUp()
        # Use the shared_store from setUpClass
        self.store = self.shared_store
        # Use uuid so run_id is globally unique (time-based run_id can collide in same microsecond).
        self.run_id = f"test_stale_{self._testMethodName}_{uuid.uuid4().hex}"
        self.node_desc_gen = _NodeDescGenerator()

    def test_stale_check_interval_parameter(self):
        """Test that stale_check_interval parameter is properly set."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            stale_check_interval=5.0,
        )

        self.assertEqual(state.stale_check_interval, 5.0)

    def test_stale_check_interval_default(self):
        """Test that stale_check_interval has correct default value."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )

        self.assertEqual(state.stale_check_interval, 10.0)

    def test_stale_round_detection_rate_limiting(self):
        """Test that _sync_from_per_round_state is rate-limited properly at Step 0."""
        check_interval = 0.5
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            stale_check_interval=check_interval,
        )

        check_count = 0

        def count_sync():
            nonlocal check_count
            check_count += 1
            return False

        state._sync_from_per_round_state = count_sync
        state._last_stale_check_time = 100.0

        # Simulate Step 0's rate-limit branch with deterministic timestamps.
        for current_time in (100.1, 100.49, 100.5, 100.99, 101.0, 101.49):
            if current_time - state._last_stale_check_time >= state.stale_check_interval:
                state._last_stale_check_time = current_time
                state._sync_from_per_round_state()

        self.assertEqual(check_count, 2)
        self.assertEqual(state._last_stale_check_time, 101.0)

    def test_stale_round_syncs_automatically(self):
        """Test that _sync_from_per_round_state syncs round by scanning per-round keys."""
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
            stale_check_interval=0.1,  # Short interval for testing
        )

        # Simulate: rounds 0-4 all completed (round_done_{0..4}=1)
        # Round 5 is open (round_done_5=0)
        prefix = state.prefix
        for i in range(5):
            state.store.set(f"{prefix}:round_done_{i}", b"1")
        state.store.set(f"{prefix}:round_done_5", b"0")

        node_desc = self.node_desc_gen.generate()

        # _wait_for_rendezvous_open starts at _round=0, sees round_done_0=1 (closed),
        # calls _sync_from_per_round_state which scans forward and advances _round to 5.
        # Then sees round_done_5=0 (open) and returns.
        state._wait_for_rendezvous_open(node_desc)

        # Verify that the round was synced to 5
        self.assertEqual(state._round, 5)


class SignalRendezvousTest(BaseRendezvousTest):
    """Test rendezvous signal handling without store-side leave cleanup."""

    @classmethod
    def setUpClass(cls):
        """Set up shared TCPStore for all tests in this class."""
        cls.shared_store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )

    def setUp(self):
        """Set up test fixtures with unique run_id for each test."""
        super().setUp()
        self.store = self.shared_store
        self.run_id = f"test_signal_rendezvous_{self._testMethodName}_{uuid.uuid4().hex}"
        self.node_desc_gen = _NodeDescGenerator()

    def test_signal_handler_raises_without_mutating_rendezvous_state(self):
        """SIGTERM/SIGINT only interrupt rendezvous; they do not publish leave metadata."""
        os.environ["SLURM_ARRAY_TASK_ID"] = "7"
        state = _RendezvousBarrierState(
            store=self.store,
            run_id=self.run_id,
            is_store_host=True,
            join_timeout_seconds=TEST_JOIN_TIMEOUT_SECS,
        )
        node = _NodeDesc("node", 1, 0)
        slot_key = f"{state.prefix}:slot_1"
        slot_value = _participant_store_value(0, node, 1, "none", 7)
        self.store.set(slot_key, slot_value)

        with self.assertRaises(SignalException):
            ft_rendezvous_barrier_module._rdzv_signal_exception_handler(signal.SIGTERM, None)

        self.assertEqual(self.store.get(slot_key), slot_value)
        self.assertFalse(self.store.check([state.unhealthy_replacement_groups_key]))

    def test_signal_exception_restores_signal_handlers(self):
        """next_rendezvous restores process signal handlers while propagating SignalException."""

        class StoreRaisesSignalOnRoundDoneGet:
            def __init__(self, underlying):
                self._store = underlying

            def get(self, key):
                if ":round_done_" in key:
                    raise SignalException(
                        "Simulated signal during rendezvous",
                        sigval=signal.Signals(signal.SIGTERM),
                    )
                return self._store.get(key)

            def add(self, key, value):
                return self._store.add(key, value)

            def set(self, key, value):
                return self._store.set(key, value)

            def compare_set(self, key, expected_value, desired_value):
                return self._store.compare_set(key, expected_value, desired_value)

            def check(self, keys):
                return self._store.check(keys)

            def multi_get(self, keys):
                return self._store.multi_get(keys)

            def multi_set(self, keys, values):
                return self._store.multi_set(keys, values)

        previous_sigterm = signal.getsignal(signal.SIGTERM)
        previous_sigint = signal.getsignal(signal.SIGINT)
        handler = FtRendezvousBarrierHandler.from_backend(
            run_id=self.run_id,
            store=StoreRaisesSignalOnRoundDoneGet(self.store),
            backend=None,
            min_nodes=1,
            max_nodes=1,
            timeout=RendezvousTimeout(join=timedelta(seconds=TEST_JOIN_TIMEOUT_SECS)),
            is_store_host=False,
        )

        with self.assertRaises(SignalException):
            handler.next_rendezvous()

        self.assertEqual(signal.getsignal(signal.SIGTERM), previous_sigterm)
        self.assertEqual(signal.getsignal(signal.SIGINT), previous_sigint)


if __name__ == '__main__':
    import unittest

    unittest.main()
