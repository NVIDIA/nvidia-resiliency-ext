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

import asyncio
import contextlib
import json
import logging
import os
import pickle
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import pytest
from torch.distributed.elastic.agent.server.api import RunResult, WorkerState
from torch.distributed.elastic.rendezvous.api import RendezvousGracefulExitError

from nvidia_resiliency_ext.fault_tolerance import launcher, log_funnel
from nvidia_resiliency_ext.fault_tolerance.config import FaultToleranceConfig
from nvidia_resiliency_ext.fault_tolerance.data import (
    LauncherChannelMsg,
    RankTimeout,
    TimeoutKind,
    TimeoutStopMsg,
)
from nvidia_resiliency_ext.fault_tolerance.launcher import UnhealthyNodeException
from nvidia_resiliency_ext.fault_tolerance.utils import (
    DEFAULT_NO_RESTART_EXIT_CODE,
    RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP,
    RDZV_SHUTDOWN_REASON_NO_PROGRESS,
    encode_ipc_frame,
)
from nvidia_resiliency_ext.shared_utils import semconv, telemetry
from nvidia_resiliency_ext.shared_utils.os_utils import resolve_under_allowed_roots
from nvidia_resiliency_ext.shared_utils.proto import nvrx_interface_pb2 as pb

WORLD_SIZE = 4
DEFAULT_TIMEOUT = 90


@pytest.fixture
def tmp_dir():
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


def _get_func_name():
    return sys._getframe(1).f_code.co_name


def _run_launcher(cmd_to_run, timeout):
    try:
        proc = subprocess.Popen(
            shlex.split(cmd_to_run),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        stdout, _ = proc.communicate(timeout=timeout)
        return proc.returncode, stdout
    except subprocess.TimeoutExpired as exc:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        output = exc.output or ""
        assert False, f"ft_launcher was still running after {timeout} seconds\n{output}"


# These subprocess scenarios use CPU/Gloo and allocate no GPU memory.
FT_ARGS = (
    "--ft-initial-rank-heartbeat-timeout=3.0 --ft-rank-heartbeat-timeout=3.0"
    " --ft-workload-check-interval=1.0 --ft-gpu-memory-reclaim-timeout=0"
)


def _get_util_script_path():
    return os.path.join(os.path.dirname(__file__), "_launcher_test_util.py")


def _config_from_launcher_cli(cli_args):
    from nvidia_resiliency_ext.fault_tolerance import launcher

    parser = launcher.get_args_parser()
    args = parser.parse_args(cli_args)
    with patch.object(
        launcher.LocalElasticAgent,
        "setup_rank_monitors_early",
        return_value={},
    ) as setup_rank_monitors_early:
        config, cmd, cmd_args = launcher.config_from_args(args)
    return config, cmd, cmd_args, setup_rank_monitors_early


def test_register_barrier_rdzv_handler_applies_c10d_patch():
    from torch.distributed.elastic.rendezvous import rendezvous_handler_registry

    from nvidia_resiliency_ext.fault_tolerance import c10d_monkey_patch, launcher

    with (
        patch.object(c10d_monkey_patch, "apply_c10d_patch") as apply_c10d_patch,
        patch.object(rendezvous_handler_registry, "_registry", {"c10d": object()}),
        patch.object(rendezvous_handler_registry, "register") as register,
    ):
        launcher._register_ft_rdzv_handler()

    apply_c10d_patch.assert_called_once()
    register.assert_called_once()
    assert register.call_args.args[0] == "c10d"


@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [
        ([], "barrier"),
        (["--ft-rdzv-impl", "barrier"], "barrier"),
    ],
)
def test_ft_rdzv_impl_accepts_barrier(extra_args, expected):
    from nvidia_resiliency_ext.fault_tolerance import launcher

    parser = launcher.get_args_parser()
    args = parser.parse_args(
        [
            "--nnodes",
            "1",
            "--nproc-per-node",
            "1",
            "--rdzv-endpoint",
            "127.0.0.1:29500",
            *extra_args,
            "train.py",
        ]
    )

    assert args.ft_rdzv_impl == expected


def test_ft_rdzv_impl_rejects_legacy():
    from nvidia_resiliency_ext.fault_tolerance import launcher

    parser = launcher.get_args_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--ft-rdzv-impl", "legacy", "train.py"])


def test_rank_not_send_initial_hb(tmp_dir):
    # If one rank does not send initial heartbeat,
    # FT should terminate the rank, and launcher should kill all other ranks
    cmd_to_run = f"{_get_util_script_path()} --scenario={_get_func_name()} --which_rank=1"
    launcher_cmd = (
        f"ft_launcher --monitor-interval=1 {FT_ARGS} --nproc-per-node={WORLD_SIZE} {cmd_to_run}"
    )
    ret_code, output = _run_launcher(launcher_cmd, DEFAULT_TIMEOUT)
    assert "ALL RANKS STARTED" in output
    assert "RANK IS SKIPPING INITIAL HB" in output
    assert ret_code == 1


def test_rank_failed(tmp_dir):
    # If one rank failed (returns non-zero exit code),
    # launcher should kill other ranks
    cmd_to_run = f"{_get_util_script_path()} --scenario={_get_func_name()} --which_rank=1"
    launcher_cmd = (
        f"ft_launcher --monitor-interval=1 {FT_ARGS} --nproc-per-node={WORLD_SIZE} {cmd_to_run}"
    )
    ret_code, output = _run_launcher(launcher_cmd, DEFAULT_TIMEOUT)
    assert "ALL RANKS STARTED" in output
    assert "RANK FAILED" in output
    assert ret_code == 1


def test_ranks_exit_gracefully(tmp_dir):
    # All ranks exit gracefully, there should be no error
    cmd_to_run = f"{_get_util_script_path()} --scenario={_get_func_name()}"
    launcher_cmd = (
        f"ft_launcher --monitor-interval=1 {FT_ARGS} --nproc-per-node={WORLD_SIZE} {cmd_to_run}"
    )
    ret_code, output = _run_launcher(launcher_cmd, DEFAULT_TIMEOUT)
    assert "ALL RANKS STARTED" in output
    assert "RANK EXITS GRACEFULLY" in output
    assert ret_code == 0


def test_launcher_sigterm_graceful_exit(tmp_dir):
    # The control-host agent receives SIGTERM and workers exit zero. This does
    # not prove training completed, so the supervisor must fail the generation.
    cmd_to_run = f"{_get_util_script_path()} --scenario={_get_func_name()} --term_handler=return0"
    launcher_cmd = (
        f"ft_launcher --monitor-interval=1 {FT_ARGS} --nproc-per-node={WORLD_SIZE} {cmd_to_run}"
    )
    ret_code, output = _run_launcher(launcher_cmd, DEFAULT_TIMEOUT)
    assert "ALL RANKS STARTED" in output
    assert "SIGTERM SENT TO LAUNCHER" in output
    assert "RANK GOT SIGTERM: RETURN0" in output
    assert ret_code == 128 + signal.SIGTERM


def test_launcher_sigterm_ignored(tmp_dir):
    # Simulated preemption:
    # Launcher get SIGTERM, ranks do not exit
    # FT launcher should forcefuly kill all ranks after `--term-timeout`
    cmd_to_run = f"{_get_util_script_path()} --scenario={_get_func_name()} --term_handler=ignore"
    launcher_cmd = f"ft_launcher --term-timeout=5 --monitor-interval=1 {FT_ARGS} --nproc-per-node={WORLD_SIZE} {cmd_to_run}"
    ret_code, output = _run_launcher(launcher_cmd, DEFAULT_TIMEOUT)
    assert "ALL RANKS STARTED" in output
    assert "SIGTERM SENT TO LAUNCHER" in output
    assert "RANK GOT SIGTERM: IGNORED" in output
    assert ret_code == 128 + signal.SIGTERM


def test_ranks_restart(tmp_dir):
    # Run 0 is `test_rank_not_send_initial_hb`
    # Run 1 is `test_rank_failed`
    # Run 2 is `test_ranks_exit_gracefully`
    cmd_to_run = f"{_get_util_script_path()} --scenario={_get_func_name()} --tmp_dir={tmp_dir}"
    launcher_cmd = f"ft_launcher --max-restarts=2 --monitor-interval=1 {FT_ARGS} --nproc-per-node={WORLD_SIZE} {cmd_to_run}"
    ret_code, output = _run_launcher(launcher_cmd, DEFAULT_TIMEOUT)
    assert "ALL RANKS STARTED" in output
    assert "RESTART #0" in output
    assert "RANK IS SKIPPING INITIAL HB" in output
    assert "RESTART #1" in output
    assert "RANK FAILED" in output
    assert "RESTART #2" in output
    assert "RANK EXITS GRACEFULLY" in output
    assert ret_code == 0


def test_config_provided_via_cli():
    # Check if FT args passed via CLI were propagated to the FT monitor process
    config, _, _, setup_rank_monitors = _config_from_launcher_cli(
        [
            "--ft-workload-check-interval=321.0",
            "--ft-initial-rank-heartbeat-timeout=1.0",
            "--ft-rank-heartbeat-timeout=2.0",
            "--ft-rank-termination-signal=SIGUSR2",
            "--ft-log-level=WARNING",
            f"--nproc-per-node={WORLD_SIZE}",
            _get_util_script_path(),
            "--scenario=test_ranks_exit_gracefully",
        ]
    )

    assert config.fault_tol_cfg.workload_check_interval == 321.0
    assert config.fault_tol_cfg.initial_rank_heartbeat_timeout == 1.0
    assert config.fault_tol_cfg.rank_heartbeat_timeout == 2.0
    assert config.fault_tol_cfg.rank_termination_signal == signal.SIGUSR2
    assert config.fault_tol_cfg.log_level == logging.WARNING
    assert setup_rank_monitors.call_args.kwargs["ft_cfg"] is config.fault_tol_cfg


def _make_agent_spec(rdzv_round=1):
    """Minimal WorkerSpec-like object for testing launcher cycle-info env interaction."""
    spec = MagicMock()
    spec.rdzv_handler = MagicMock()
    spec.rdzv_handler.round.return_value = rdzv_round
    spec.rdzv_handler.get_active_node_addrs.return_value = ["node001", "node002"]
    spec.rdzv_handler.get_standby_node_addrs.return_value = ["node003"]
    spec.rdzv_handler.get_active_ranks.return_value = [0, 1]
    spec.rdzv_handler._attribution_service = None
    # Only the rendezvous store host holds an attribution client, and a stop is the
    # exception rather than the rule, so default both attribution probes to "no stop".
    spec.rdzv_handler.attribution_stop_requested.return_value = False
    spec.rdzv_handler.no_restart_reason.return_value = None
    spec.max_restarts = 3
    return spec


class TestLauncherCycleInfoEnvPath(unittest.TestCase):
    """Unit tests for launcher's read-only cycle-info worker env plumbing."""

    def setUp(self):
        """Set up test fixtures."""
        self.spec = _make_agent_spec(rdzv_round=1)
        self.fault_tol_cfg = FaultToleranceConfig()
        self.logs_specs = MagicMock()
        self.logs_specs.get_cycle_log_file.return_value = "/path/to/cycle_0.log"

    def test_remaining_restarts_corrected_in_run(self):
        """run() re-syncs _remaining_restarts before delegating to _invoke_run.

        At __init__ time _round=0, so _remaining_restarts = max_restarts provisionally.
        run() re-computes using the post-sync cycle number before the monitor loop starts.
        """
        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        # rdzv_round=2: replacement node synced to cycle 2, max_restarts=3 -> remaining=1
        spec = _make_agent_spec(rdzv_round=2)
        agent = LocalElasticAgent(
            spec=spec,
            fault_tol_cfg=self.fault_tol_cfg,
            logs_specs=self.logs_specs,
        )

        captured = {}

        def fake_invoke_run(role):
            captured['remaining'] = agent._remaining_restarts
            return MagicMock()

        with (
            patch.object(agent, '_invoke_run', side_effect=fake_invoke_run),
            patch.object(agent, '_shutdown'),
            patch.object(agent, '_record_metrics'),
            patch.object(agent, '_record_worker_events'),
        ):
            agent.run()

        # At __init__ time round()=2, so provisional value is already 1 in this mock.
        # In production, round()=0 at init and round()=2 after _complete_initialization();
        # run() always re-computes so the value is guaranteed correct regardless.
        self.assertEqual(captured['remaining'], 1)  # max_restarts(3) - round()(2) = 1

    def test_current_cycle_info_path_returns_none_when_disabled(self):
        """No cycle-info env path is set when cycle info is disabled."""
        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        agent = LocalElasticAgent(
            spec=self.spec,
            fault_tol_cfg=self.fault_tol_cfg,
            logs_specs=self.logs_specs,
        )
        result = agent._current_cycle_info_path()
        self.assertIsNone(result)

    def test_current_cycle_info_path_uses_slurm_job_id(self):
        """Launchers compute the current symlink path without writing cycle info."""
        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        fault_tol_cfg = FaultToleranceConfig(cycle_info_dir="/nvrx")
        with patch.dict(os.environ, {"SLURM_JOB_ID": "job1"}, clear=False):
            agent = LocalElasticAgent(
                spec=self.spec,
                fault_tol_cfg=fault_tol_cfg,
                logs_specs=self.logs_specs,
            )
            result = agent._current_cycle_info_path()

        self.assertEqual(result, "/nvrx/cycle_info.job1.current")

    def test_current_cycle_info_path_prefers_slurm_array_job_id(self):
        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        fault_tol_cfg = FaultToleranceConfig(cycle_info_dir="/nvrx")
        with patch.dict(
            os.environ,
            {"SLURM_ARRAY_JOB_ID": "array1", "SLURM_JOB_ID": "job1"},
            clear=False,
        ):
            agent = LocalElasticAgent(
                spec=self.spec,
                fault_tol_cfg=fault_tol_cfg,
                logs_specs=self.logs_specs,
            )
            result = agent._current_cycle_info_path()

        self.assertEqual(result, "/nvrx/cycle_info.array1.current")


class TestLauncherRunBehavior(unittest.TestCase):
    """Unit tests for run() exception handling paths."""

    def setUp(self):
        self.spec = _make_agent_spec(rdzv_round=1)
        self.fault_tol_cfg = FaultToleranceConfig()
        self.logs_specs = MagicMock()
        self.logs_specs.get_cycle_log_file.return_value = "/path/to/cycle_0.log"

    def test_run_graceful_exit_returns_none_without_cycle_info_update(self):
        """RendezvousGracefulExitError is not a launcher-owned cycle-info path."""
        from torch.distributed.elastic.rendezvous.api import RendezvousGracefulExitError

        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        spec = _make_agent_spec(rdzv_round=3)
        spec.rdzv_handler.is_shutdown_due_to_failure.return_value = False
        agent = LocalElasticAgent(
            spec=spec,
            fault_tol_cfg=self.fault_tol_cfg,
            logs_specs=self.logs_specs,
        )

        with (
            patch.object(
                agent, '_invoke_run', side_effect=RendezvousGracefulExitError("round closed")
            ),
            patch.object(agent, '_shutdown'),
        ):
            result = agent.run()

        self.assertIsNone(result)
        spec.rdzv_handler.is_shutdown_due_to_failure.assert_called_once_with()

    def test_run_reports_the_cycle_end_when_the_rendezvous_store_is_lost(self):
        """The store host ended the job while this launcher's workers still ran: its
        monitor loop's store read fails, and it reports the cycle as following the peer."""
        import torch

        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        agent = LocalElasticAgent(
            spec=_make_agent_spec(rdzv_round=3),
            fault_tol_cfg=self.fault_tol_cfg,
            logs_specs=self.logs_specs,
        )
        lost = torch.distributed.DistNetworkError("Failed to recv, got 0 bytes.")

        with (
            patch.object(agent, '_invoke_run', side_effect=lost),
            patch.object(agent, '_shutdown'),
            patch.object(agent, '_report_cycle_end_on_exit') as report,
        ):
            with self.assertRaises(torch.distributed.DistNetworkError):
                agent.run()

        report.assert_called_once_with(pb.CycleEndReasonWorkerTerminatedDueToPeer)

    def test_run_failure_shutdown_raises_terminal_worker_group_failure(self):
        """A graceful rendezvous exception becomes failure when the store says why."""
        from torch.distributed.elastic.rendezvous.api import RendezvousGracefulExitError

        from nvidia_resiliency_ext.fault_tolerance import launcher
        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        spec = _make_agent_spec(rdzv_round=3)
        spec.rdzv_handler.is_shutdown_due_to_failure.return_value = True
        agent = LocalElasticAgent(
            spec=spec,
            fault_tol_cfg=self.fault_tol_cfg,
            logs_specs=self.logs_specs,
        )

        with (
            patch.object(
                agent, '_invoke_run', side_effect=RendezvousGracefulExitError("round closed")
            ),
            patch.object(agent, '_shutdown'),
        ):
            with self.assertRaises(launcher.TerminalWorkerGroupFailure):
                agent.run()

    def test_invoke_run_preserves_failures_when_restarts_exhausted(self):
        """The terminal failed result keeps the local child failure map."""
        from torch.distributed.elastic.agent.server.api import RunResult, WorkerState

        from nvidia_resiliency_ext.fault_tolerance import launcher
        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        spec = _make_agent_spec(rdzv_round=3)
        spec.role = "trainer"
        spec.monitor_interval = 0
        agent = LocalElasticAgent(
            spec=spec,
            fault_tol_cfg=self.fault_tol_cfg,
            logs_specs=self.logs_specs,
        )
        agent._worker_group.state = WorkerState.HEALTHY
        agent._worker_group.group_rank = 0
        agent._worker_group.group_world_size = 2
        failure = MagicMock()
        failures = {7: failure}

        with (
            patch.object(agent, '_initialize_workers'),
            patch.object(
                agent,
                '_monitor_workers',
                return_value=RunResult(state=WorkerState.FAILED, failures=failures),
            ),
            patch.object(agent, '_handle_restart_decision', return_value=False),
            patch.object(agent, '_stop_workers'),
            patch.object(launcher, 'record_profiling_event'),
            patch.object(launcher, 'get_profiling_cycle', return_value=4),
            patch.object(launcher.telemetry, 'mark') as mark,
            patch.object(launcher, 'put_metric'),
            patch.object(launcher.time, 'sleep'),
        ):
            result = agent._invoke_run_with_any_failed_policy()

        self.assertEqual(result.state, WorkerState.FAILED)
        self.assertEqual(result.failures, failures)
        mark.assert_called_once_with(
            semconv.SPAN_GROUP_FT,
            "nv.nvrx.ftl.fault",
            {
                "nv.nvrx.ftl.rdzv.round": 3,
                "nv.nvrx.ftl.profiling.cycle": 4,
                "nv.nvrx.ftl.cycle.failures": 1,
                "nv.nvrx.ftl.node": agent._node_id,
                "nv.nvrx.ftl.group.rank": 0,
                "nv.nvrx.ftl.group.world_size": 2,
                "nv.nvrx.ftl.membership": "active",
            },
        )


class TestHandleRestartDecision(unittest.TestCase):
    """Unit tests for _handle_restart_decision() and _open_rendezvous_for_restart()."""

    def setUp(self):
        self.spec = _make_agent_spec(rdzv_round=1)
        self.fault_tol_cfg = FaultToleranceConfig()
        self.logs_specs = MagicMock()
        self.logs_specs.get_cycle_log_file.return_value = "/path/to/cycle_0.log"

    def _make_agent(self):
        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        return LocalElasticAgent(
            spec=self.spec,
            fault_tol_cfg=self.fault_tol_cfg,
            logs_specs=self.logs_specs,
        )

    def test_handle_restart_decision_progress_terminate(self):
        """No-progress is a no-restart decision, reported like an attribution STOP.

        Both mean "NVRx decided, do not requeue", so they must be indistinguishable to
        downstream tooling rather than this one looking like an ordinary crash.
        """
        from nvidia_resiliency_ext.fault_tolerance.launcher import NoRestartRequested

        agent = self._make_agent()
        agent._is_store_host = True
        agent._progress_tracker = MagicMock()
        agent._progress_tracker.should_terminate_early.return_value = True
        agent._remaining_restarts = 2
        agent._rdzv_handler._attribution_service = MagicMock()

        with (
            patch.object(agent, '_restart_workers') as mock_restart,
            patch.object(agent, '_open_rendezvous_for_restart') as mock_open,
            patch.object(agent, '_stop_workers') as mock_stop,
        ):
            with self.assertRaises(NoRestartRequested) as ctx:
                agent._handle_restart_decision(
                    role="test", spec=self.spec, log_msg="[%s] restarting"
                )

        self.assertEqual(ctx.exception.reason, RDZV_SHUTDOWN_REASON_NO_PROGRESS)
        agent._rdzv_handler.signal_no_restart.assert_called_once_with(
            RDZV_SHUTDOWN_REASON_NO_PROGRESS
        )
        mock_stop.assert_called_once_with(agent._worker_group)
        agent._rdzv_handler._attribution_service.request_terminal_analysis.assert_not_called()
        mock_restart.assert_not_called()
        mock_open.assert_not_called()
        # The restart budget is untouched: this is a stop, not a consumed retry.
        self.assertEqual(agent._remaining_restarts, 2)

    def test_missing_checkpoint_stops_before_restart_budget_is_exhausted(self):
        """The real tracker must stop a startup crash loop through the no-restart path."""
        from nvidia_resiliency_ext.fault_tolerance.launcher import NoRestartRequested

        with tempfile.TemporaryDirectory() as directory:
            self.fault_tol_cfg.checkpoint_iteration_file = os.path.join(directory, "missing.txt")
            agent = self._make_agent()
            agent._remaining_restarts = 100

            with (
                patch.object(agent, '_restart_workers') as restart,
                patch.object(agent, '_stop_workers') as stop,
            ):
                for _ in range(2):
                    self.assertTrue(
                        agent._handle_restart_decision("test", self.spec, "[%s] restarting")
                    )
                with self.assertRaises(NoRestartRequested) as ctx:
                    agent._handle_restart_decision("test", self.spec, "[%s] restarting")

            self.assertEqual(ctx.exception.reason, RDZV_SHUTDOWN_REASON_NO_PROGRESS)
            agent._rdzv_handler.signal_no_restart.assert_called_once_with(
                RDZV_SHUTDOWN_REASON_NO_PROGRESS
            )
            self.assertEqual(restart.call_count, 2)
            self.assertEqual(agent._remaining_restarts, 98)
            self.assertEqual(agent._worker_group.state, WorkerState.FAILED)
            stop.assert_called_once_with(agent._worker_group)

    def test_handle_restart_decision_restarts_remaining(self):
        """Returns True and decrements _remaining_restarts when restarts are available."""
        agent = self._make_agent()
        agent._progress_tracker = MagicMock()
        agent._progress_tracker.should_terminate_early.return_value = False
        agent._remaining_restarts = 2

        with (
            patch.object(agent, '_restart_workers') as mock_restart,
            patch.object(agent, '_open_rendezvous_for_restart') as mock_open,
        ):
            result = agent._handle_restart_decision(
                role="test", spec=self.spec, log_msg="[%s] restarting", open_rendezvous=False
            )

        self.assertTrue(result)
        self.assertEqual(agent._remaining_restarts, 1)
        mock_restart.assert_called_once()
        mock_open.assert_not_called()

    def test_handle_restart_decision_leaves_terminal_attribution_to_rendezvous_close(self):
        """Terminal attribution is owned by the rendezvous control-host close path."""
        agent = self._make_agent()
        agent._is_store_host = True
        agent._progress_tracker = MagicMock()
        agent._remaining_restarts = 2
        agent._rdzv_handler._attribution_service = MagicMock()
        calls = []
        agent._progress_tracker.analyze_previous_cycle.side_effect = lambda: calls.append("analyze")
        agent._progress_tracker.should_terminate_early.side_effect = (
            lambda: calls.append("progress-check") or False
        )

        with patch.object(
            agent, '_restart_workers', side_effect=lambda _wg: calls.append("restart")
        ):
            result = agent._handle_restart_decision(
                role="test", spec=self.spec, log_msg="[%s] restarting"
            )

        self.assertTrue(result)
        self.assertEqual(calls, ["analyze", "progress-check", "restart"])
        agent._rdzv_handler._attribution_service.request_terminal_analysis.assert_not_called()
        agent._rdzv_handler._attribution_service.get_last_result.assert_not_called()

    def test_handle_restart_decision_no_restarts_left(self):
        """Returns False when _remaining_restarts is 0."""
        agent = self._make_agent()
        agent._is_store_host = True
        agent._progress_tracker = MagicMock()
        agent._progress_tracker.should_terminate_early.return_value = False
        agent._remaining_restarts = 0
        agent._rdzv_handler._attribution_service = MagicMock()

        with patch.object(agent, '_restart_workers') as mock_restart:
            result = agent._handle_restart_decision(
                role="test", spec=self.spec, log_msg="[%s] restarting"
            )

        self.assertFalse(result)
        agent._rdzv_handler._attribution_service.request_terminal_analysis.assert_not_called()
        mock_restart.assert_not_called()

    def test_request_terminal_attribution_uses_barrier_state_helper(self):
        """Final-cycle terminal requests share the barrier attribution helper."""
        agent = self._make_agent()
        agent._is_store_host = True
        agent._rdzv_handler._barrier_state = MagicMock()

        agent._request_terminal_attribution()

        helper = (
            agent._rdzv_handler._barrier_state._request_terminal_attribution_for_submitted_cycle
        )
        helper.assert_called_once_with()

    def test_handle_restart_decision_open_rendezvous_called_when_requested(self):
        """Calls _open_rendezvous_for_restart() when open_rendezvous=True."""
        agent = self._make_agent()
        agent._progress_tracker = MagicMock()
        agent._progress_tracker.should_terminate_early.return_value = False
        agent._remaining_restarts = 1

        with (
            patch.object(agent, '_restart_workers'),
            patch.object(agent, '_open_rendezvous_for_restart') as mock_open,
        ):
            agent._handle_restart_decision(
                role="test", spec=self.spec, log_msg="[%s] restarting", open_rendezvous=True
            )

        mock_open.assert_called_once()

    def test_open_rendezvous_for_restart_barrier_handler(self):
        """Calls _barrier_state.open_rendezvous() when handler has _barrier_state."""
        from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

        barrier_state = MagicMock()
        self.spec.rdzv_handler._barrier_state = barrier_state
        agent = LocalElasticAgent(
            spec=self.spec,
            fault_tol_cfg=self.fault_tol_cfg,
            logs_specs=self.logs_specs,
        )
        agent._open_rendezvous_for_restart()

        barrier_state.open_rendezvous.assert_called_once()


def _healthy_agent(fault_tol_cfg, logs_specs, **rdzv_overrides):
    """Agent wired so one monitor-loop pass runs against a HEALTHY worker group."""
    from nvidia_resiliency_ext.fault_tolerance.launcher import LocalElasticAgent

    spec = _make_agent_spec(rdzv_round=1)
    spec.role = "trainer"
    spec.monitor_interval = 0
    for name, value in rdzv_overrides.items():
        getattr(spec.rdzv_handler, name).return_value = value
    agent = LocalElasticAgent(
        spec=spec,
        fault_tol_cfg=fault_tol_cfg,
        logs_specs=logs_specs,
    )
    agent._worker_group.state = WorkerState.HEALTHY
    agent._worker_group.group_rank = 0
    return agent


class TestCycleEndReportPublishedBeforeTheJobEnds(unittest.TestCase):
    """When the job ends, each launcher publishes its end report before the shutdown key.

    The shutdown key ends nvrx-control and its CycleAnalyzer, so an end report published
    after it can be lost.
    """

    def setUp(self):
        self.fault_tol_cfg = FaultToleranceConfig()
        self.logs_specs = MagicMock()
        self.logs_specs.get_cycle_log_file.return_value = "/path/to/cycle_0.log"

    def _run(self, agent, monitor_state, **agent_patches):
        """Run the monitor loop once; return the order of the calls that end the job."""
        from nvidia_resiliency_ext.fault_tolerance import launcher

        calls = MagicMock()
        agent._nico_manager = calls.nico
        agent._publish_cycle_end_report = calls.publish
        calls.attach_mock(agent._worker_group.spec.rdzv_handler.signal_no_restart, "signal")
        with contextlib.ExitStack() as stack:
            for name in ("_stop_workers", "_exit_barrier"):
                stack.enter_context(patch.object(agent, name, getattr(calls, name)))
            for name, value in agent_patches.items():
                stack.enter_context(patch.object(agent, name, value))
            stack.enter_context(patch.object(agent, '_initialize_workers'))
            stack.enter_context(
                patch.object(agent, '_monitor_workers', return_value=RunResult(state=monitor_state))
            )
            for name in ("record_profiling_event", "put_metric"):
                stack.enter_context(patch.object(launcher, name))
            stack.enter_context(patch.object(launcher.telemetry, 'mark'))
            stack.enter_context(patch.object(launcher.time, 'sleep'))
            with contextlib.suppress(launcher.NoRestartRequested):
                agent._invoke_run_with_any_failed_policy()
        return [name for name, _, _ in calls.mock_calls]

    def test_completed_publishes_before_the_exit_barrier(self):
        agent = _healthy_agent(self.fault_tol_cfg, self.logs_specs)
        order = self._run(agent, WorkerState.SUCCEEDED)
        self.assertEqual(order, ["nico.request_shutdown", "publish", "_exit_barrier"])

    def test_attribution_stop_publishes_before_signalling_no_restart(self):
        agent = _healthy_agent(self.fault_tol_cfg, self.logs_specs, attribution_stop_requested=True)
        order = self._run(agent, WorkerState.HEALTHY)
        self.assertEqual(order, ["nico.request_shutdown", "publish", "signal", "_stop_workers"])

    def test_no_progress_stop_publishes_before_signalling_no_restart(self):
        agent = _healthy_agent(self.fault_tol_cfg, self.logs_specs)
        agent._progress_tracker = MagicMock()
        agent._progress_tracker.should_terminate_early.return_value = True
        order = self._run(agent, WorkerState.FAILED)
        self.assertEqual(order, ["nico.request_shutdown", "publish", "signal", "_stop_workers"])

    def test_no_progress_stop_publishes_its_end_reason_with_what_was_detected(self):
        agent = _healthy_agent(self.fault_tol_cfg, self.logs_specs)
        agent._progress_tracker = MagicMock()
        agent._progress_tracker.should_terminate_early.return_value = True

        def record(end_reason, failures=None):
            agent._cycle_end_report = pb.NodeCycleEndReport(
                end_reason=end_reason, detected_timestamp=123, exit_details='[{"rank":5}]'
            )

        published = []
        self._run(
            agent,
            WorkerState.FAILED,
            _record_cycle_end_report=record,
            # A copy: the report as it was when published.
            _publish_cycle_end_report=lambda wait=False: published.append(
                pb.NodeCycleEndReport.FromString(agent._cycle_end_report.SerializeToString())
            ),
        )
        (report,) = published
        self.assertEqual(report.end_reason, pb.CycleEndReasonWorkerTerminatedDueToNoProgress)
        self.assertEqual((report.detected_timestamp, report.exit_details), (123, '[{"rank":5}]'))

    def test_no_progress_stop_keeps_due_to_peer_of_a_follower(self):
        """A launcher that only followed a peer's restart is not reported as an observer."""
        agent = _healthy_agent(self.fault_tol_cfg, self.logs_specs)
        agent._progress_tracker = MagicMock()
        agent._progress_tracker.should_terminate_early.return_value = True

        def record(end_reason, failures=None):
            agent._cycle_end_report = pb.NodeCycleEndReport(
                end_reason=pb.CycleEndReasonWorkerTerminatedDueToPeer, detected_timestamp=123
            )

        published = []
        self._run(
            agent,
            WorkerState.FAILED,
            _record_cycle_end_report=record,
            _publish_cycle_end_report=lambda wait=False: published.append(
                agent._cycle_end_report.end_reason
            ),
        )
        self.assertEqual(published, [pb.CycleEndReasonWorkerTerminatedDueToPeer])

    def test_exhausted_restarts_publish_before_stopping_the_workers(self):
        """launch_agent writes the shutdown key after this returns."""
        agent = _healthy_agent(self.fault_tol_cfg, self.logs_specs)
        order = self._run(
            agent, WorkerState.FAILED, _handle_restart_decision=MagicMock(return_value=False)
        )
        self.assertEqual(order, ["nico.request_shutdown", "publish", "_stop_workers"])

    def test_peer_restart_without_restarts_left_publishes_before_stopping_the_workers(self):
        agent = _healthy_agent(self.fault_tol_cfg, self.logs_specs, is_next_round_open=True)
        order = self._run(
            agent, WorkerState.HEALTHY, _handle_restart_decision=MagicMock(return_value=False)
        )
        self.assertEqual(order, ["nico.request_shutdown", "publish", "_stop_workers"])

    def test_peer_no_restart_publishes_before_stopping_the_workers(self):
        agent = _healthy_agent(
            self.fault_tol_cfg,
            self.logs_specs,
            is_next_round_open=True,
            no_restart_reason=RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP,
        )
        order = self._run(agent, WorkerState.HEALTHY)
        self.assertEqual(order, ["nico.request_shutdown", "publish", "_stop_workers"])

    def _published_end_reason(self, no_restart_reason):
        """The end reason of the end report a healthy launcher publishes when a peer, or
        the job-controller, opened the next round with `no_restart_reason`."""
        agent = _healthy_agent(
            self.fault_tol_cfg,
            self.logs_specs,
            is_next_round_open=True,
            no_restart_reason=no_restart_reason,
        )

        def record(end_reason, failures=None):
            agent._cycle_end_report = pb.NodeCycleEndReport(
                end_reason=end_reason, detected_timestamp=123
            )

        published = []
        self._run(
            agent,
            WorkerState.HEALTHY,
            _record_cycle_end_report=record,
            # A copy: the report as it was when published.
            _publish_cycle_end_report=lambda wait=False: published.append(
                pb.NodeCycleEndReport.FromString(agent._cycle_end_report.SerializeToString())
            ),
        )
        (report,) = published
        self.assertEqual(report.detected_timestamp, 123)  # kept from the recording
        return report.end_reason

    def test_an_attribution_stop_is_published_as_its_cause(self):
        """Under supervised control the job-controller latches the STOP, so no launcher
        records it itself: the launchers that follow it report the cause."""
        self.assertEqual(
            self._published_end_reason(RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP),
            pb.CycleEndReasonWorkerTerminatedByAttribution,
        )

    def test_a_peer_no_progress_stop_is_published_as_following_the_peer(self):
        """The launcher that found no progress reports it; the others follow it."""
        self.assertEqual(
            self._published_end_reason(RDZV_SHUTDOWN_REASON_NO_PROGRESS),
            pb.CycleEndReasonWorkerTerminatedDueToPeer,
        )


class TestNoRestartTermination(unittest.TestCase):
    """The monitor loop consumes a latched STOP verdict and ends the job."""

    def setUp(self):
        self.fault_tol_cfg = FaultToleranceConfig()
        self.logs_specs = MagicMock()
        self.logs_specs.get_cycle_log_file.return_value = "/path/to/cycle_0.log"

    def _run_one_monitor_pass(self, agent):
        from nvidia_resiliency_ext.fault_tolerance import launcher

        with (
            patch.object(agent, '_initialize_workers'),
            patch.object(
                agent, '_monitor_workers', return_value=RunResult(state=WorkerState.HEALTHY)
            ),
            patch.object(agent, '_stop_workers') as stop_workers,
            patch.object(launcher, 'record_profiling_event'),
            patch.object(launcher, 'put_metric'),
            patch.object(launcher.time, 'sleep'),
        ):
            try:
                return agent._invoke_run_with_any_failed_policy(), stop_workers, None
            except Exception as exc:  # noqa: BLE001 - the raised type is the assertion
                return None, stop_workers, exc

    def test_store_host_terminates_job_when_attribution_latches_stop(self):
        """The latch is local, so acting on it needs no extra TCPStore poll."""
        from nvidia_resiliency_ext.fault_tolerance.launcher import NoRestartRequested

        agent = _healthy_agent(self.fault_tol_cfg, self.logs_specs, attribution_stop_requested=True)
        rdzv_handler = agent._worker_group.spec.rdzv_handler

        _, stop_workers, exc = self._run_one_monitor_pass(agent)

        self.assertIsInstance(exc, NoRestartRequested)
        rdzv_handler.signal_no_restart.assert_called_once_with(
            RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP
        )
        stop_workers.assert_called_once_with(agent._worker_group)
        # The latch is checked first, so the stopping node skips the round-open store read.
        rdzv_handler.is_next_round_open.assert_not_called()

    def test_store_host_terminates_job_when_latch_set_during_a_failed_cycle(self):
        """The latch preempts the restart decision, not just the healthy path.

        A verdict often lands while the group is FAILED rather than HEALTHY, especially in
        a crash loop. Without preemption the node would spend a restart and a rendezvous
        round trip before noticing.
        """
        from nvidia_resiliency_ext.fault_tolerance import launcher
        from nvidia_resiliency_ext.fault_tolerance.launcher import NoRestartRequested

        agent = _healthy_agent(self.fault_tol_cfg, self.logs_specs, attribution_stop_requested=True)
        rdzv_handler = agent._worker_group.spec.rdzv_handler

        with (
            patch.object(agent, '_initialize_workers'),
            patch.object(
                agent, '_monitor_workers', return_value=RunResult(state=WorkerState.FAILED)
            ),
            patch.object(agent, '_stop_workers') as stop_workers,
            patch.object(agent, '_handle_restart_decision') as restart_decision,
            patch.object(launcher, 'record_profiling_event'),
            patch.object(launcher, 'put_metric'),
            patch.object(launcher.time, 'sleep'),
        ):
            with self.assertRaises(NoRestartRequested) as ctx:
                agent._invoke_run_with_any_failed_policy()

        self.assertEqual(ctx.exception.reason, RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP)
        rdzv_handler.signal_no_restart.assert_called_once_with(
            RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP
        )
        stop_workers.assert_called_once_with(agent._worker_group)
        restart_decision.assert_not_called()

    def test_successful_workers_are_not_killed_by_a_latched_stop(self):
        """A workload that finished is not killed because an earlier cycle was fatal."""
        from nvidia_resiliency_ext.fault_tolerance import launcher

        agent = _healthy_agent(self.fault_tol_cfg, self.logs_specs, attribution_stop_requested=True)
        rdzv_handler = agent._worker_group.spec.rdzv_handler
        succeeded = RunResult(state=WorkerState.SUCCEEDED)

        with (
            patch.object(agent, '_initialize_workers'),
            patch.object(agent, '_monitor_workers', return_value=succeeded),
            patch.object(agent, '_exit_barrier'),
            patch.object(agent, '_stop_workers') as stop_workers,
            patch.object(launcher, 'record_profiling_event'),
            patch.object(launcher, 'put_metric'),
            patch.object(launcher.time, 'sleep'),
        ):
            result = agent._invoke_run_with_any_failed_policy()

        self.assertEqual(result.state, WorkerState.SUCCEEDED)
        rdzv_handler.signal_no_restart.assert_not_called()
        stop_workers.assert_not_called()

    def test_peer_terminates_job_when_round_opens_for_attribution_stop(self):
        """Peers hold no attribution client; they learn about the stop from the store."""
        from nvidia_resiliency_ext.fault_tolerance.launcher import NoRestartRequested

        agent = _healthy_agent(
            self.fault_tol_cfg,
            self.logs_specs,
            attribution_stop_requested=False,
            is_next_round_open=True,
            no_restart_reason=RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP,
        )

        with patch.object(agent, '_handle_restart_decision') as restart_decision:
            _, stop_workers, exc = self._run_one_monitor_pass(agent)

        self.assertIsInstance(exc, NoRestartRequested)
        stop_workers.assert_called_once_with(agent._worker_group)
        # A stop is not a restart: the restart budget must not be consumed.
        restart_decision.assert_not_called()

    def test_peer_restarts_normally_when_round_opens_without_attribution_stop(self):
        """An ordinary peer failure keeps the existing restart path."""
        agent = _healthy_agent(
            self.fault_tol_cfg,
            self.logs_specs,
            attribution_stop_requested=False,
            is_next_round_open=True,
            no_restart_reason=None,
        )

        with patch.object(agent, '_handle_restart_decision', return_value=False) as decision:
            result, _, exc = self._run_one_monitor_pass(agent)

        self.assertIsNone(exc)
        self.assertEqual(result.state, WorkerState.FAILED)
        decision.assert_called_once()

    def test_graceful_rendezvous_exit_maps_no_restart_to_dedicated_exception(self):
        """Hot spares exit via rendezvous, not the monitor loop, and must not report success."""
        from torch.distributed.elastic.rendezvous.api import RendezvousGracefulExitError

        from nvidia_resiliency_ext.fault_tolerance.launcher import (
            LocalElasticAgent,
            NoRestartRequested,
        )

        spec = _make_agent_spec(rdzv_round=3)
        spec.rdzv_handler.no_restart_reason.return_value = RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP
        agent = LocalElasticAgent(
            spec=spec,
            fault_tol_cfg=self.fault_tol_cfg,
            logs_specs=self.logs_specs,
        )

        with (
            patch.object(
                agent, '_invoke_run', side_effect=RendezvousGracefulExitError("round closed")
            ),
            patch.object(agent, '_shutdown'),
        ):
            with self.assertRaises(NoRestartRequested):
                agent.run()


def test_no_restart_exit_code_default_is_outside_reserved_ranges():
    """Distinguish a terminal decision for this generation from an ordinary failure."""
    assert DEFAULT_NO_RESTART_EXIT_CODE == 93
    assert DEFAULT_NO_RESTART_EXIT_CODE not in (0, 1, 2, 255)
    assert not 64 <= DEFAULT_NO_RESTART_EXIT_CODE <= 78
    assert not 126 <= DEFAULT_NO_RESTART_EXIT_CODE <= 165


def test_main_reports_same_exit_code_for_both_no_restart_reasons():
    """Attribution STOP and no-progress are one binary signal to the scheduler."""
    from nvidia_resiliency_ext.fault_tolerance.launcher import NoRestartRequested, main

    codes = []
    for reason in (RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP, RDZV_SHUTDOWN_REASON_NO_PROGRESS):
        with (
            patch(
                "nvidia_resiliency_ext.fault_tolerance.launcher.run",
                side_effect=NoRestartRequested(reason),
            ),
            pytest.raises(SystemExit) as excinfo,
        ):
            main(['train.py'])
        codes.append(excinfo.value.code)

    assert codes == [DEFAULT_NO_RESTART_EXIT_CODE, DEFAULT_NO_RESTART_EXIT_CODE]


def test_main_honors_no_restart_exit_code_override():
    from nvidia_resiliency_ext.fault_tolerance.launcher import NoRestartRequested, main

    with (
        patch(
            "nvidia_resiliency_ext.fault_tolerance.launcher.run",
            side_effect=NoRestartRequested(RDZV_SHUTDOWN_REASON_ATTRIBUTION_STOP),
        ),
        pytest.raises(SystemExit) as excinfo,
    ):
        main(['--ft-no-restart-exit-code', '17', 'train.py'])

    assert excinfo.value.code == 17


def test_ft_log_aggregator_count_rejects_negative():
    from nvidia_resiliency_ext.fault_tolerance.launcher import _validate_args, get_args_parser

    parser = get_args_parser()
    args = parser.parse_args(['--ft-log-aggregator-count', '-1', 'train.py'])
    with pytest.raises(ValueError, match='--ft-log-aggregator-count'):
        _validate_args(args)


def test_cli_cycle_info_dir_does_not_require_per_cycle_applog():
    from nvidia_resiliency_ext.fault_tolerance.launcher import _validate_args, get_args_parser

    parser = get_args_parser()
    args = parser.parse_args(['--ft-cycle-info-dir', '/nvrx', 'train.py'])

    _validate_args(args)


def test_segment_health_check_dir_is_passed_to_rendezvous(tmp_path):
    from nvidia_resiliency_ext.fault_tolerance.launcher import config_from_args, get_args_parser

    parser = get_args_parser()
    args = parser.parse_args(["--ft-segment-health-check-dir", str(tmp_path), "train.py"])

    with patch(
        "nvidia_resiliency_ext.fault_tolerance.launcher.LocalElasticAgent.setup_rank_monitors_early",
        return_value={},
    ):
        config, _, _ = config_from_args(args)

    assert config.fault_tol_cfg.segment_health_check_dir == str(tmp_path)
    assert config.rdzv_configs["segment_health_check_dir"] == str(tmp_path)


def test_end_reports_without_log_server_warns(caplog, capture_nvrx_logs):
    """End reports are on with cycle info, but travel only on the gRPC data record stream."""
    from nvidia_resiliency_ext.fault_tolerance import launcher

    args = launcher.get_args_parser().parse_args(["--ft-cycle-info-dir", "/nvrx", "train.py"])

    with (
        patch.object(launcher.LocalElasticAgent, "setup_rank_monitors_early", return_value={}),
        caplog.at_level(logging.WARNING, logger=launcher.logger.name),
    ):
        launcher.config_from_args(args)

    assert "Cycle end reports are not gathered" in caplog.text


def test_standalone_ignores_cycle_info_dir(caplog, capture_nvrx_logs):
    """Standalone starts no control process, so no CycleAnalyzer writes the cycle info."""
    from nvidia_resiliency_ext.fault_tolerance import launcher

    args = launcher.get_args_parser().parse_args(
        ["--standalone", "--ft-cycle-info-dir", "/nvrx", "train.py"]
    )

    with (
        patch.object(launcher.LocalElasticAgent, "setup_rank_monitors_early", return_value={}),
        caplog.at_level(logging.WARNING, logger=launcher.logger.name),
    ):
        config, _, _ = launcher.config_from_args(args)

    assert config.fault_tol_cfg.cycle_info_dir is None
    assert not config.fault_tol_cfg.is_cycle_info_enabled
    assert "--ft-cycle-info-dir is ignored with --standalone" in caplog.text
    # Disabled, so the end-reports warning does not fire as well.
    assert "Cycle end reports are not gathered" not in caplog.text


def test_segment_health_check_dir_must_be_absolute():
    from nvidia_resiliency_ext.fault_tolerance.launcher import config_from_args, get_args_parser

    parser = get_args_parser()
    args = parser.parse_args(["--ft-segment-health-check-dir", "relative/path", "train.py"])

    with pytest.raises(ValueError, match="must be an absolute path"):
        config_from_args(args)


def test_cli_attribution_endpoint_requires_per_cycle_applog():
    from nvidia_resiliency_ext.fault_tolerance.launcher import (
        _validate_attribution_requires_per_cycle_applog,
        get_args_parser,
    )

    parser = get_args_parser()
    args = parser.parse_args(['--ft-attribution-endpoint', 'localhost', 'train.py'])

    with pytest.raises(ValueError, match='--ft-attribution-endpoint requires'):
        _validate_attribution_requires_per_cycle_applog(args, FaultToleranceConfig.from_args(args))


def test_per_cycle_applog_without_attribution_is_valid():
    from types import SimpleNamespace

    from nvidia_resiliency_ext.fault_tolerance.launcher import (
        _validate_attribution_requires_per_cycle_applog,
    )

    args = SimpleNamespace(
        ft_attribution_endpoint=None,
        ft_per_cycle_applog_prefix='/tmp/train.log',
    )

    _validate_attribution_requires_per_cycle_applog(args, FaultToleranceConfig())


def test_attribution_endpoint_with_per_cycle_applog_is_valid():
    from nvidia_resiliency_ext.fault_tolerance.launcher import (
        _validate_attribution_requires_per_cycle_applog,
        get_args_parser,
    )

    parser = get_args_parser()
    args = parser.parse_args(
        [
            '--ft-per-cycle-applog-prefix',
            '/tmp/train.log',
            '--ft-attribution-endpoint',
            'localhost',
            'train.py',
        ]
    )

    _validate_attribution_requires_per_cycle_applog(args, FaultToleranceConfig.from_args(args))


def test_log_funnel_ports_from_launcher_args_auto():
    from types import SimpleNamespace

    from nvidia_resiliency_ext.fault_tolerance.launcher import LogFunnelPorts

    # 0 = auto: single-level for small jobs, two-level for large jobs
    cases = [
        ("1", 1),
        ("1536", 1),
        ("1537", 2),
        ("3072", 2),
        ("3073", 3),
        ("4608", 3),
    ]
    for nnodes, expected_n in cases:
        ports = LogFunnelPorts.from_launcher_args(
            SimpleNamespace(ft_log_server_port=50051, ft_log_aggregator_count=0, nnodes=nnodes)
        )
        assert (
            ports.first_level_count == expected_n
        ), f"nnodes={nnodes}: expected n={expected_n}, got {ports.first_level_count}"


def test_log_funnel_ports_from_launcher_args_rejects_negative():
    from types import SimpleNamespace

    from nvidia_resiliency_ext.fault_tolerance.launcher import LogFunnelPorts

    with pytest.raises(ValueError):
        LogFunnelPorts.from_launcher_args(
            SimpleNamespace(ft_log_server_port=50051, ft_log_aggregator_count=-1, nnodes="100")
        )


@pytest.mark.parametrize("option", ["--ft-log-server-log-prefix", "--ft_log_server_log_prefix"])
def test_removed_grpc_process_log_prefix_is_rejected(option, tmp_path):
    from nvidia_resiliency_ext.fault_tolerance import launcher

    with pytest.raises(SystemExit) as exc:
        launcher.parse_args([f"{option}={tmp_path}/grpc", "train.py"])
    assert exc.value.code == 2


@pytest.mark.parametrize("levels", [1, 2])
def test_start_grpc_log_servers_captures_root_and_leaf_pipes(tmp_path, levels):
    from types import SimpleNamespace

    from nvidia_resiliency_ext.fault_tolerance import log_funnel

    class FakePopen:
        next_pid = 1000

        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.pid = FakePopen.next_pid
            FakePopen.next_pid += 1
            self.stdout = object()

        def kill(self):
            pass

        def wait(self):
            pass

    applog_dir = tmp_path / "applogs"
    applog_dir.mkdir()
    args = SimpleNamespace(
        nnodes="2",
        ft_log_server_graceful_shutdown_timeout=60.0,
        ft_log_leaf_max_queue_chunks=-1,
        ft_per_cycle_applog_prefix=str(applog_dir / "train.log"),
        ft_nvrx_logfile=None,
    )
    ports = log_funnel.LogFunnelPorts(base_port=50051, first_level_count=levels)
    capture = MagicMock()

    with patch.object(log_funnel.subprocess, "Popen", FakePopen):
        procs = log_funnel._start_grpc_log_servers(args, ports, capture=capture)

    assert len(procs) == (1 if levels == 1 else 3)
    assert [call.args[0] for call in capture.attach.call_args_list] == [p.stdout for p in procs]
    assert not list(tmp_path.rglob("*_root.log"))
    assert not list(tmp_path.rglob("*_leaf_*.log"))

    # Every spawned server must be confined to the configured log directory: these bind
    # unauthenticated ports and write to a path chosen by the client on each chunk.
    for proc in procs:
        assert proc.kwargs["stdout"] == subprocess.PIPE
        assert proc.kwargs["stderr"] == subprocess.STDOUT
        cmd = proc.args[0]
        roots = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--allowed-root"]
        assert roots == [os.path.realpath(str(applog_dir))], cmd
    # No analyzer address given: no server forwards cycle records.
    assert all("--cycle-analyzer-address" not in proc.args[0] for proc in procs)


@pytest.mark.parametrize("first_level_count", [1, 2], ids=["root_only", "root_and_leaves"])
def test_start_grpc_log_servers_gives_the_analyzer_address_to_the_root_only(
    tmp_path, first_level_count
):
    from types import SimpleNamespace

    from nvidia_resiliency_ext.fault_tolerance import log_funnel

    applog_dir = tmp_path / "applogs"
    applog_dir.mkdir()
    args = SimpleNamespace(
        nnodes="2",
        ft_log_server_graceful_shutdown_timeout=60.0,
        ft_log_leaf_max_queue_chunks=-1,
        ft_per_cycle_applog_prefix=str(applog_dir / "train.log"),
        ft_nvrx_logfile=None,
    )
    ports = log_funnel.LogFunnelPorts(base_port=50051, first_level_count=first_level_count)

    with patch.object(log_funnel.subprocess, "Popen") as popen:
        log_funnel._start_grpc_log_servers(
            args, ports, capture=MagicMock(), cycle_analyzer_address="unix:/tmp/a.sock"
        )

    commands = [c.args[0] for c in popen.call_args_list]
    with_address = [cmd for cmd in commands if "--cycle-analyzer-address" in cmd]
    assert len(with_address) == 1  # the root
    assert "grpc_log_server" in " ".join(with_address[0])
    assert "grpc_log_leaf_server" not in " ".join(with_address[0])
    index = with_address[0].index("--cycle-analyzer-address")
    assert with_address[0][index + 1] == "unix:/tmp/a.sock"


def test_start_grpc_log_servers_requires_resolvable_allowed_roots(tmp_path):
    """Refuse to start unconfined rather than accept client-chosen write destinations."""
    from types import SimpleNamespace

    from nvidia_resiliency_ext.fault_tolerance import log_funnel

    class FakePopen:
        def __init__(self, *args, **kwargs):
            raise AssertionError("no server should be spawned without allowed roots")

    args = SimpleNamespace(
        nnodes="2",
        ft_log_server_graceful_shutdown_timeout=60.0,
        ft_log_leaf_max_queue_chunks=-1,
        ft_per_cycle_applog_prefix=None,
        ft_nvrx_logfile=None,
    )
    ports = log_funnel.LogFunnelPorts(base_port=50051, first_level_count=1)

    with patch.object(log_funnel.subprocess, "Popen", FakePopen):
        assert log_funnel._start_grpc_log_servers(args, ports, capture=MagicMock()) == []


def test_managed_attribution_listen_port_rejects_log_funnel_overlap():
    from nvidia_resiliency_ext.fault_tolerance.launcher import (
        LogFunnelPorts,
        _validate_managed_attribution_listen_port_not_in_log_funnel,
    )

    funnel_ports = LogFunnelPorts(base_port=50051, first_level_count=3)

    with pytest.raises(ValueError, match="overlaps"):
        _validate_managed_attribution_listen_port_not_in_log_funnel(50053, funnel_ports)

    _validate_managed_attribution_listen_port_not_in_log_funnel(50050, funnel_ports)


def test_non_host_launcher_routes_logs_to_rendezvous_host_and_skips_host_services(tmp_path):
    from nvidia_resiliency_ext.fault_tolerance import launcher

    class FakePipeBasedLogsSpecs:
        def __init__(
            self,
            base_log_file,
            launcher_pipe_fd=None,
            launcher_log_file=None,
            grpc_server_address=None,
            node_id=None,
        ):
            self.base_log_file = base_log_file
            self.grpc_server_address = grpc_server_address
            self.node_id = node_id

    parser = launcher.get_args_parser()
    args = parser.parse_args(
        [
            "--nnodes",
            "2",
            "--rdzv-endpoint",
            "control.host:29500",
            "--ft-per-cycle-applog-prefix",
            str(tmp_path / "train.log"),
            "--ft-enable-log-server",
            "true",
            "--ft-attribution-endpoint",
            "localhost",
            "train.py",
        ]
    )

    with (
        patch.object(launcher, "_matches_machine_hostname", return_value=False),
        patch.object(launcher, "PipeBasedLogsSpecs", FakePipeBasedLogsSpecs),
        patch.object(launcher.LocalElasticAgent, "setup_rank_monitors_early", return_value={}),
        patch.object(
            log_funnel,
            "_start_grpc_log_servers",
            side_effect=AssertionError("compute launcher must not start gRPC servers"),
        ),
        patch.object(
            launcher.AttributionManager,
            "start_if_needed",
            return_value=None,
        ),
    ):
        config, _, _ = launcher.config_from_args(args)

    assert "is_host" not in config.rdzv_configs
    assert "attribution_endpoint" not in config.rdzv_configs
    assert config.logs_specs.grpc_server_address == "control.host:50051"
    assert config.nico_manager is None


def test_same_node_external_control_honors_is_host_false(tmp_path):
    from nvidia_resiliency_ext.fault_tolerance import launcher

    class FakePipeBasedLogsSpecs:
        def __init__(
            self,
            base_log_file,
            launcher_pipe_fd=None,
            launcher_log_file=None,
            grpc_server_address=None,
            node_id=None,
        ):
            self.grpc_server_address = grpc_server_address

    parser = launcher.get_args_parser()
    args = parser.parse_args(
        [
            "--nnodes",
            "2",
            "--rdzv-endpoint",
            "127.0.0.1:29500",
            "--rdzv-conf",
            "is_host=false",
            "--ft-per-cycle-applog-prefix",
            str(tmp_path / "train.log"),
            "--ft-enable-log-server",
            "true",
            "--ft-attribution-endpoint",
            "localhost",
            "train.py",
        ]
    )
    attribution_manager = MagicMock()
    attribution_manager.start_if_needed.return_value = None

    with (
        patch.object(launcher, "_matches_machine_hostname", return_value=True),
        patch.object(launcher, "PipeBasedLogsSpecs", FakePipeBasedLogsSpecs),
        patch.object(launcher.LocalElasticAgent, "setup_rank_monitors_early", return_value={}),
        patch.object(
            log_funnel,
            "_start_grpc_log_servers",
            side_effect=AssertionError("compute launcher must not start gRPC servers"),
        ),
        patch.object(
            launcher,
            "AttributionManager",
            return_value=attribution_manager,
        ) as attribution_manager_cls,
    ):
        config, _, _ = launcher.config_from_args(args)

    attribution_manager_cls.assert_called_once()
    assert attribution_manager_cls.call_args.kwargs["is_store_host"] is False
    assert config.rdzv_configs["is_host"] == "false"
    assert "attribution_endpoint" not in config.rdzv_configs
    assert config.logs_specs.grpc_server_address == "127.0.0.1:50051"


@pytest.mark.parametrize("is_control_host_agent", [False, True])
def test_nvrx_logfile_auto_enables_grpc_routing_to_rendezvous_host(tmp_path, is_control_host_agent):
    from nvidia_resiliency_ext.fault_tolerance import launcher

    class FakePipeBasedLogsSpecs:
        def __init__(
            self,
            base_log_file,
            launcher_pipe_fd=None,
            launcher_log_file=None,
            grpc_server_address=None,
            node_id=None,
        ):
            self.grpc_server_address = grpc_server_address
            self.launcher_log_file = launcher_log_file

    parser = launcher.get_args_parser()
    args = parser.parse_args(
        [
            "--nnodes",
            "2",
            "--rdzv-endpoint",
            "control.host:29500",
            "--ft-per-cycle-applog-prefix",
            str(tmp_path / "train.log"),
            "--ft-nvrx-logfile",
            str(tmp_path / "nvrx.log"),
            "train.py",
        ]
    )
    args._is_control_host_agent = is_control_host_agent
    assert args.ft_enable_log_server is None

    with (
        patch.object(launcher, "_matches_machine_hostname", return_value=False),
        patch.object(launcher, "PipeBasedLogsSpecs", FakePipeBasedLogsSpecs),
        patch.object(launcher.LocalElasticAgent, "setup_rank_monitors_early", return_value={}),
        patch.object(
            log_funnel,
            "_start_grpc_log_servers",
            side_effect=AssertionError("compute launcher must not start gRPC servers"),
        ),
    ):
        config, _, _ = launcher.config_from_args(args)

    assert args.ft_enable_log_server is True
    assert config.logs_specs.grpc_server_address == "control.host:50051"
    assert config.logs_specs.launcher_log_file == str(tmp_path / "nvrx_agent.log")
    assert args.ft_nvrx_logfile == str(tmp_path / "nvrx.log")


def _managed_attribution_args(launcher, tmp_path):
    return launcher.get_args_parser().parse_args(
        [
            "--nnodes",
            "1",
            "--nproc-per-node",
            "1",
            "--rdzv-endpoint",
            "localhost:29500",
            "--ft-per-cycle-applog-prefix",
            str(tmp_path / "train.log"),
            "--ft-nvrx-logfile",
            str(tmp_path / "nvrx.log"),
            "--ft-attribution-endpoint",
            "localhost",
            "--ft-attribution-llm-api-key-file",
            "/no/such/missing_key",
            "train.py",
        ]
    )


def test_store_host_writes_attribution_startup_failure_to_agent_log(tmp_path):
    from nvidia_resiliency_ext.fault_tolerance import launcher

    args = _managed_attribution_args(launcher, tmp_path)
    with (
        patch.object(launcher, "_ATTRIBUTION_MANAGER", None),
        patch.object(launcher, "_matches_machine_hostname", return_value=True),
        pytest.raises(ValueError, match="is not a file"),
    ):
        launcher.config_from_args(args)

    record = (tmp_path / "nvrx_agent.log").read_text(encoding="utf-8")
    assert "managed attribution service LLM API key file is not a file" in record
    assert "Agent's exit code = 1" in record
    assert not (tmp_path / "nvrx.log").exists()


def test_non_store_host_does_not_write_attribution_startup_failure(tmp_path):
    from nvidia_resiliency_ext.fault_tolerance import launcher

    args = _managed_attribution_args(launcher, tmp_path)
    with (
        patch.object(launcher, "_matches_machine_hostname", return_value=False),
        patch.object(
            launcher.AttributionConfig,
            "from_args",
            side_effect=ValueError("bad attribution config"),
        ),
        pytest.raises(ValueError, match="bad attribution config"),
    ):
        launcher.config_from_args(args)

    assert not (tmp_path / "nvrx.log").exists()
    assert not (tmp_path / "nvrx_agent.log").exists()


def test_attribution_startup_log_failure_does_not_mask_original_error(tmp_path):
    from nvidia_resiliency_ext.fault_tolerance import launcher

    args = _managed_attribution_args(launcher, tmp_path)
    original_error = ValueError("bad attribution config")
    with (
        patch.object(launcher, "_ATTRIBUTION_MANAGER", None),
        patch.object(launcher, "_matches_machine_hostname", return_value=True),
        patch.object(
            launcher.AttributionManager,
            "start_if_needed",
            side_effect=original_error,
        ),
        patch("builtins.open", side_effect=OSError("network filesystem unavailable")),
        pytest.raises(ValueError) as exc_info,
    ):
        launcher.config_from_args(args)

    assert exc_info.value is original_error


def _make_launch_agent_config(**overrides):
    from types import SimpleNamespace

    values = dict(
        run_id="run-a",
        rdzv_configs={},
        min_nodes=1,
        max_nodes=1,
        nproc_per_node=1,
        rdzv_backend="c10d",
        rdzv_endpoint="host:29500",
        local_addr=None,
        fault_tol_cfg=FaultToleranceConfig(cycle_info_dir="/nvrx"),
        role="trainer",
        max_restarts=1,
        monitor_interval=1,
        logs_specs=SimpleNamespace(root_log_dir="/tmp/logs"),
        nico_manager=None,
        metrics_cfg={},
        start_method="spawn",
        log_line_prefix_template=None,
        term_timeout=1,
        workers_stop_timeout=1,
        restart_policy="any-failed",
        rank_monitors={},
        log_server_address=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _pipe_logs_specs():
    """A PipeBasedLogsSpecs stand-in: only the methods the end report publisher uses."""
    from nvidia_resiliency_ext.fault_tolerance.per_cycle_logs import PipeBasedLogsSpecs

    return MagicMock(spec=PipeBasedLogsSpecs)


@pytest.mark.parametrize(
    ("cycle_info_dir", "log_server_address", "pipe_logs"),
    [
        (None, "localhost:50051", True),
        ("/nvrx", None, True),
        ("/nvrx", "localhost:50051", False),
    ],
    ids=["no_cycle_info_dir", "no_log_server", "no_pipe_based_logs"],
)
def test_no_cycle_info_publisher_without_cycle_info_and_the_log_stream(
    cycle_info_dir, log_server_address, pipe_logs
):
    from nvidia_resiliency_ext.fault_tolerance import launcher

    config = _make_launch_agent_config(
        fault_tol_cfg=FaultToleranceConfig(cycle_info_dir=cycle_info_dir),
        log_server_address=log_server_address,
    )
    if pipe_logs:
        config.logs_specs = _pipe_logs_specs()
    assert launcher._create_cycle_info_publisher(config) is None


def test_cycle_info_publisher_publishes_on_the_log_stream():
    """No channel of its own: the end reports are records of the launcher's data record stream."""
    from nvidia_resiliency_ext.fault_tolerance import launcher

    logs_specs = _pipe_logs_specs()
    logs_specs.publish_record.return_value = True
    logs_specs.wait_for_records.return_value = True
    config = _make_launch_agent_config(
        fault_tol_cfg=FaultToleranceConfig(cycle_info_dir="/nvrx"),
        log_server_address="head:50051",
        logs_specs=logs_specs,
    )

    publisher = launcher._create_cycle_info_publisher(config)

    assert isinstance(publisher, launcher.LogStreamEndReportPublisher)
    report = pb.NodeCycleEndReport(cycle_number=3, node_id="node0")
    assert publisher.publish_end_report(report)
    (record,) = logs_specs.publish_record.call_args.args
    assert record.node_cycle_end_report == report
    assert publisher.flush(1.5)
    logs_specs.wait_for_records.assert_called_once_with(1.5)


@pytest.mark.parametrize("is_job_array", [False, True])
def test_launch_agent_unhealthy_node_exits_failure_without_rdzv_shutdown(is_job_array):
    from types import SimpleNamespace

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    rdzv_handler._attribution_service = None
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.side_effect = launcher.UnhealthyNodeException("node unhealthy")
    agent._rdzv_handler = rdzv_handler

    config = _make_launch_agent_config()

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=True),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record"),
        patch.object(launcher, "is_slurm_job_array", return_value=is_job_array),
        patch.object(launcher.time, "sleep", return_value=None),
    ):
        with pytest.raises(launcher.UnhealthyNodeException):
            launcher.launch_agent(config, "train.py", [])

    rdzv_handler.shutdown.assert_not_called()
    rdzv_handler.shutdown_due_to_failure.assert_not_called()


def test_launch_agent_standby_exit_does_not_shutdown_rendezvous():
    from types import SimpleNamespace

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.return_value = None
    agent._rdzv_handler = rdzv_handler

    config = _make_launch_agent_config()

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=False),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record"),
    ):
        result = launcher.launch_agent(config, "train.py", [])

    assert result is None
    rdzv_handler.shutdown.assert_not_called()
    rdzv_handler.shutdown_due_to_failure.assert_not_called()


def test_launch_agent_unexpected_exception_does_not_shutdown_rendezvous():
    from types import SimpleNamespace

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.side_effect = RuntimeError("local launcher failure")
    agent._rdzv_handler = rdzv_handler

    config = _make_launch_agent_config()

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=False),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record"),
    ):
        with pytest.raises(RuntimeError, match="local launcher failure"):
            launcher.launch_agent(config, "train.py", [])

    rdzv_handler.shutdown.assert_not_called()
    rdzv_handler.shutdown_due_to_failure.assert_not_called()


def test_launch_agent_failed_result_marks_rendezvous_shutdown_failure():
    from types import SimpleNamespace

    from torch.distributed.elastic.agent.server.api import RunResult, WorkerState

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    rdzv_handler._attribution_service = None
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.return_value = RunResult(state=WorkerState.FAILED)
    agent._rdzv_handler = rdzv_handler

    config = _make_launch_agent_config()

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=True),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record"),
        patch.object(launcher.time, "sleep", return_value=None),
    ):
        with pytest.raises(launcher.TerminalWorkerGroupFailure):
            launcher.launch_agent(config, "train.py", [])

    rdzv_handler.shutdown_due_to_failure.assert_called_once_with()
    rdzv_handler.shutdown.assert_not_called()


def test_launch_agent_child_failed_error_marks_rendezvous_shutdown_failure():
    from types import SimpleNamespace

    from torch.distributed.elastic.agent.server.api import RunResult, WorkerState
    from torch.distributed.elastic.multiprocessing.errors import ChildFailedError, ProcessFailure

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    rdzv_handler._attribution_service = None
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    failure = ProcessFailure(local_rank=0, pid=1234, exitcode=1, error_file="/tmp/missing.json")
    agent = MagicMock()
    agent.run.return_value = RunResult(state=WorkerState.FAILED, failures={0: failure})
    agent._rdzv_handler = rdzv_handler

    config = _make_launch_agent_config()

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=True),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record"),
        patch.object(launcher.time, "sleep", return_value=None),
    ):
        with pytest.raises(ChildFailedError):
            launcher.launch_agent(config, "train.py", [])

    rdzv_handler.shutdown_due_to_failure.assert_called_once_with()
    rdzv_handler.shutdown.assert_not_called()


def test_launch_agent_success_result_returns_values_and_gracefully_shuts_down():
    from types import SimpleNamespace

    from torch.distributed.elastic.agent.server.api import RunResult, WorkerState

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    rdzv_handler._attribution_service = None
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.return_value = RunResult(
        state=WorkerState.SUCCEEDED,
        return_values={0: "ok"},
    )
    agent._rdzv_handler = rdzv_handler

    config = _make_launch_agent_config()

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=False),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record"),
    ):
        result = launcher.launch_agent(config, "train.py", [])

    assert result == {0: "ok"}
    rdzv_handler.shutdown.assert_called_once_with()
    rdzv_handler.shutdown_due_to_failure.assert_not_called()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_nico_shutdown_precedes_worker_shutdown_on_signal(sig):
    agent = MagicMock()
    agent._invoke_run.side_effect = launcher.SignalException("shutdown", sigval=sig)
    order = []
    agent._nico_manager.request_shutdown.side_effect = lambda: order.append("nico")
    agent._shutdown.side_effect = lambda *args, **kwargs: order.append("workers")
    with patch.object(launcher, "telemetry"), pytest.raises(launcher.SignalException):
        launcher.LocalElasticAgent.run(agent)
    assert order == ["nico", "workers"]
    agent._shutdown.assert_called_once_with(sig, timeout=agent._term_timeout)


@pytest.mark.parametrize("control_host_agent", [False, True])
def test_nico_stays_open_during_existing_final_store_wait(control_host_agent):
    from types import SimpleNamespace

    from torch.distributed.elastic.agent.server.api import RunResult, WorkerState

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    rdzv_handler._attribution_service = None
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.return_value = RunResult(state=WorkerState.SUCCEEDED, return_values={0: "ok"})
    agent._rdzv_handler = rdzv_handler
    logs = _pipe_logs_specs()
    logs.root_log_dir = "/tmp/logs"
    manager = MagicMock()
    config = _make_launch_agent_config(
        logs_specs=logs, is_control_host_agent=control_host_agent, nico_manager=manager
    )
    order = []
    manager.request_shutdown.side_effect = lambda: order.append("shutdown")
    logs.cleanup.side_effect = lambda: order.append("cleanup")

    def existing_wait(seconds):
        assert seconds == 3.0
        manager.request_shutdown.assert_not_called()
        order.append("existing_wait")

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=True),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent) as create_agent,
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record"),
        patch.object(launcher.time, "sleep", side_effect=existing_wait),
    ):
        assert launcher.launch_agent(config, "train.py", []) == {0: "ok"}

    expected = ["existing_wait", "shutdown"] + ([] if control_host_agent else ["cleanup"])
    assert order == expected
    manager.request_shutdown.assert_called_once_with()
    assert create_agent.call_args.kwargs["nico_manager"] is manager


def test_launch_agent_success_result_shuts_down_when_event_construction_fails():
    from types import SimpleNamespace

    from torch.distributed.elastic.agent.server.api import RunResult, WorkerState

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.return_value = RunResult(state=WorkerState.SUCCEEDED, return_values={0: "ok"})
    agent.get_event_succeeded.side_effect = RuntimeError("event construction failed")
    agent._rdzv_handler = rdzv_handler

    config = _make_launch_agent_config()

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=False),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record"),
    ):
        with pytest.raises(RuntimeError, match="event construction failed"):
            launcher.launch_agent(config, "train.py", [])

    rdzv_handler.shutdown.assert_called_once_with()
    rdzv_handler.shutdown_due_to_failure.assert_not_called()


def test_launch_agent_failed_result_shuts_down_when_event_recording_fails():
    from types import SimpleNamespace

    from torch.distributed.elastic.agent.server.api import RunResult, WorkerState

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.return_value = RunResult(state=WorkerState.FAILED)
    agent._rdzv_handler = rdzv_handler

    config = _make_launch_agent_config()

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=False),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(
            launcher.events,
            "record",
            side_effect=[RuntimeError("event recording failed"), None],
        ),
    ):
        with pytest.raises(RuntimeError, match="event recording failed"):
            launcher.launch_agent(config, "train.py", [])

    rdzv_handler.shutdown_due_to_failure.assert_called_once_with()
    rdzv_handler.shutdown.assert_not_called()


@pytest.mark.parametrize("is_control_host_agent", [False, True])
def test_launch_agent_signal_exception_without_rank_failure(is_control_host_agent):
    from types import SimpleNamespace

    from torch.distributed.elastic.multiprocessing import SignalException

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    rdzv_handler._attribution_service = None
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.side_effect = SignalException(
        "simulated signal",
        sigval=signal.Signals(signal.SIGTERM),
    )
    agent._rdzv_handler = rdzv_handler
    agent.any_rank_failed.return_value = False

    config = _make_launch_agent_config(
        fault_tol_cfg=FaultToleranceConfig(), is_control_host_agent=is_control_host_agent
    )

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=False),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record") as record_event,
    ):
        if is_control_host_agent:
            with pytest.raises(SignalException):
                launcher.launch_agent(config, "train.py", [])
        else:
            result = launcher.launch_agent(config, "train.py", [])
            assert result is None

    if not is_control_host_agent:
        agent.any_rank_failed.assert_called_once_with()
    record_event.assert_called_once_with(agent.get_event_failed.return_value)
    rdzv_handler.shutdown.assert_not_called()
    rdzv_handler.shutdown_due_to_failure.assert_not_called()


def test_launch_agent_signal_exception_with_rank_failure_re_raises():
    from types import SimpleNamespace

    from torch.distributed.elastic.multiprocessing import SignalException

    from nvidia_resiliency_ext.fault_tolerance import launcher

    rdzv_handler = MagicMock()
    rdzv_handler._attribution_service = None
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.side_effect = SignalException(
        "simulated signal",
        sigval=signal.Signals(signal.SIGTERM),
    )
    agent._rdzv_handler = rdzv_handler
    agent.any_rank_failed.return_value = True

    config = _make_launch_agent_config(fault_tol_cfg=FaultToleranceConfig())

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=False),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record") as record_event,
    ):
        with pytest.raises(SignalException):
            launcher.launch_agent(config, "train.py", [])

    agent.any_rank_failed.assert_called_once_with()
    record_event.assert_called_once_with(agent.get_event_failed.return_value)
    rdzv_handler.shutdown.assert_not_called()
    rdzv_handler.shutdown_due_to_failure.assert_not_called()


class TestLauncherAllowedRoots:
    """The launcher must derive roots covering every path its clients legitimately write."""

    def _args(self, **kwargs):
        from argparse import Namespace

        base = dict(
            ft_per_cycle_applog_prefix=None,
            ft_nvrx_logfile=None,
        )
        base.update(kwargs)
        return Namespace(**base)

    def test_roots_are_dirnames_of_configured_log_paths(self, tmp_path):
        from nvidia_resiliency_ext.fault_tolerance.launcher import _resolve_grpc_log_allowed_roots

        applog = tmp_path / "app" / "train.log"
        nvrx = tmp_path / "launcher" / "nvrx.log"
        applog.parent.mkdir()
        nvrx.parent.mkdir()
        roots = _resolve_grpc_log_allowed_roots(
            self._args(
                ft_per_cycle_applog_prefix=str(applog),
                ft_nvrx_logfile=str(nvrx),
            )
        )
        assert roots == [
            os.path.realpath(str(applog.parent)),
            os.path.realpath(str(nvrx.parent)),
        ]

    def test_root_covers_every_per_cycle_log(self, tmp_path):
        """Per-cycle files are <prefix>_cycleN.log in the prefix dir, so one root suffices."""
        from nvidia_resiliency_ext.fault_tolerance.launcher import _resolve_grpc_log_allowed_roots

        applog = tmp_path / "app" / "train.log"
        applog.parent.mkdir()
        (roots,) = _resolve_grpc_log_allowed_roots(
            self._args(ft_per_cycle_applog_prefix=str(applog))
        )
        for cycle in (0, 1, 42):
            cycle_log = str(applog).replace(".log", f"_cycle{cycle}.log")
            assert resolve_under_allowed_roots(cycle_log, [roots]) == cycle_log

    def test_duplicate_directories_collapse(self, tmp_path):
        from nvidia_resiliency_ext.fault_tolerance.launcher import _resolve_grpc_log_allowed_roots

        roots = _resolve_grpc_log_allowed_roots(
            self._args(
                ft_per_cycle_applog_prefix=str(tmp_path / "train.log"),
                ft_nvrx_logfile=str(tmp_path / "nvrx.log"),
            )
        )
        assert roots == [os.path.realpath(str(tmp_path))]

    def test_roots_are_pinned_against_later_symlink_creation(self, tmp_path):
        """realpath of a non-existent dir returns it unchanged, so a dir that only later
        appears as a symlink would resolve elsewhere at write time and the job's own logs
        would be rejected. Roots must be created before being resolved."""
        from nvidia_resiliency_ext.fault_tolerance.launcher import _resolve_grpc_log_allowed_roots

        logdir = tmp_path / "logs"
        assert not logdir.exists()
        (roots,) = _resolve_grpc_log_allowed_roots(
            self._args(ft_per_cycle_applog_prefix=str(logdir / "train.log"))
        )
        assert logdir.is_dir(), "root directory must exist so its resolution is stable"
        # The job's own log path still validates.
        cycle_log = str(logdir / "train_cycle0.log")
        assert resolve_under_allowed_roots(cycle_log, [roots]) == cycle_log

    def test_unrelated_directory_is_not_an_allowed_root(self, tmp_path):
        from nvidia_resiliency_ext.fault_tolerance.launcher import _resolve_grpc_log_allowed_roots

        applog_dir = tmp_path / "applogs"
        srv_dir = tmp_path / "serverlogs"
        roots = _resolve_grpc_log_allowed_roots(
            self._args(
                ft_per_cycle_applog_prefix=str(applog_dir / "train.log"),
            )
        )
        assert roots == [os.path.realpath(str(applog_dir))]
        assert os.path.realpath(str(srv_dir)) not in roots

    def test_no_configured_paths_yields_no_roots(self):
        from nvidia_resiliency_ext.fault_tolerance.launcher import _resolve_grpc_log_allowed_roots

        assert _resolve_grpc_log_allowed_roots(self._args()) == []


class TestCycleTelemetry:
    @pytest.mark.parametrize("failure", ["shutdown", "phase_close"])
    def test_cleanup_continues_after_shutdown_or_phase_close_failure(self, failure):
        agent = MagicMock()
        agent._node_id = "node"
        agent._worker_group.spec.max_restarts = 5
        agent._get_global_cycle_number.return_value = 3
        events = MagicMock()
        agent._run_phase = events.run
        agent._cycle_phase = events.cycle
        failing_call = agent._shutdown if failure == "shutdown" else events.run.close
        failing_call.side_effect = RuntimeError("cleanup failed")
        with (
            patch.object(telemetry, "setup_telemetry") as setup,
            patch.object(telemetry, "record_process_startup"),
            patch.object(telemetry, "shutdown", events.shutdown),
            pytest.raises(RuntimeError, match="cleanup failed"),
        ):
            launcher.LocalElasticAgent.run(agent)
        assert events.mock_calls == [
            unittest.mock.call.run.close(),
            unittest.mock.call.cycle.close(),
            unittest.mock.call.shutdown(setup.return_value),
        ]

    def test_run_phase_receives_rendezvous_and_profiling_counters(self):
        agent = launcher.LocalElasticAgent.__new__(launcher.LocalElasticAgent)
        agent._run_phase = MagicMock()
        worker_group = MagicMock(group_rank=1, group_world_size=2)
        with (
            patch.object(launcher.SimpleElasticAgent, "_initialize_workers"),
            patch.object(agent, "_get_global_cycle_number", return_value=3),
            patch.object(launcher, "get_profiling_cycle", return_value=4),
        ):
            launcher.LocalElasticAgent._initialize_workers(agent, worker_group)

        agent._run_phase.open.assert_called_once_with(
            semconv.SPAN_GROUP_FT,
            "nv.nvrx.ftl.run",
            {
                "nv.nvrx.ftl.rdzv.round": 3,
                "nv.nvrx.ftl.profiling.cycle": 4,
                "nv.nvrx.ftl.group.rank": 1,
                "nv.nvrx.ftl.group.world_size": 2,
                "nv.nvrx.ftl.membership": "active",
            },
        )

    @pytest.mark.parametrize(
        ("error", "outcome"),
        [
            pytest.param(
                UnhealthyNodeException("unhealthy"),
                {"nv.nvrx.cycle.outcome": "excluded"},
                id="unhealthy",
            ),
            pytest.param(
                RendezvousGracefulExitError("closed"),
                {
                    "nv.nvrx.cycle.outcome": "standby",
                    "nv.nvrx.ftl.membership": "standby",
                },
                id="closed",
            ),
        ],
    )
    def test_rendezvous_failure_closes_the_cycle_opened_for_the_wait(self, error, outcome):
        agent = launcher.LocalElasticAgent.__new__(launcher.LocalElasticAgent)
        agent._cycle_phase = MagicMock()
        worker_group = MagicMock()
        with (
            patch.object(launcher.SimpleElasticAgent, "_rendezvous", side_effect=error),
            pytest.raises(type(error)),
        ):
            launcher.LocalElasticAgent._rendezvous(agent, worker_group)
        agent._cycle_phase.close.assert_called_once_with(outcome)

    def _make_worker_agent(self):
        agent = MagicMock()
        agent._node_id = "node"
        agent._infra_placement_attrs.return_value = {}
        agent._launch_budget_attrs.return_value = {}
        agent._current_cycle_info_path.return_value = None
        agent._log_line_prefix_template = None
        group = agent._worker_group
        group.spec.rdzv_handler.get_run_id.return_value = "rdzv"
        group.spec.role = "trainer"
        group.spec.args = ()
        group.spec.entrypoint = lambda: None
        group.workers = [MagicMock(local_rank=0)]
        return agent, group

    @pytest.mark.skipif(not telemetry._AVAILABLE, reason="requires nemo-lens")
    @pytest.mark.parametrize("round_number", [0, 3], ids=["initial", "restart"])
    def test_worker_environment_uses_generic_carrier_and_current_round(self, round_number):
        from nemo.lens.resources.attributes import parse_otel_resource_attributes

        agent, group = self._make_worker_agent()
        agent._get_global_cycle_number.return_value = round_number
        with (
            patch.object(launcher, "start_processes") as start,
            patch.object(launcher, "record_profiling_event"),
            patch.object(
                telemetry,
                "_INHERITED_RESOURCE_ATTRIBUTES",
                "example.attribute=imported",
            ),
            patch.dict(
                os.environ,
                {
                    "OTEL_RESOURCE_ATTRIBUTES": "example.attribute=live,live.only=true",
                },
            ),
        ):
            start.return_value.pids.return_value = {}
            launcher.LocalElasticAgent._start_workers(agent, group)
            env = start.call_args.kwargs["envs"][0]
            attrs = parse_otel_resource_attributes(env["OTEL_RESOURCE_ATTRIBUTES"])
            assert attrs["example.attribute"] == "imported"
            assert "live.only" not in attrs
            assert attrs["nv.nvrx.cycle.index"] == str(round_number)
            assert env["TORCHELASTIC_RESTART_COUNT"] == str(round_number)

    def test_worker_restart_values_do_not_depend_on_telemetry(self):
        agent, group = self._make_worker_agent()
        agent._get_global_cycle_number.return_value = 4
        with (
            patch.object(launcher, "start_processes") as start,
            patch.object(launcher, "record_profiling_event"),
            patch.object(telemetry, "_AVAILABLE", False),
            patch.object(telemetry, "get_inherited_resource_attributes", return_value=""),
            patch.object(telemetry, "extend_otel_resource_attributes", return_value=""),
        ):
            start.return_value.pids.return_value = {}
            launcher.LocalElasticAgent._start_workers(agent, group)

        env = start.call_args.kwargs["envs"][0]
        assert env["TORCHELASTIC_RESTART_COUNT"] == "4"
        agent._send_cycle_to_rank_monitors.assert_called_once_with(4)
        # The launcher runs workers in cycle 4, so it reports how cycle 4 ends.
        assert agent._workers_cycle == 4


def test_launch_agent_signal_exception_on_k8s_re_raises():
    """On k8s a SIGTERM means the pod is lost: exit non-zero even if no rank failed."""
    from types import SimpleNamespace

    from torch.distributed.elastic.multiprocessing import SignalException

    from nvidia_resiliency_ext.fault_tolerance import launcher
    from nvidia_resiliency_ext.shared_utils.cluster import K8sCluster

    rdzv_handler = MagicMock()
    rdzv_handler._attribution_service = None
    spec = SimpleNamespace(rdzv_handler=rdzv_handler)
    agent = MagicMock()
    agent.run.side_effect = SignalException(
        "simulated signal",
        sigval=signal.Signals(signal.SIGTERM),
    )
    agent._rdzv_handler = rdzv_handler
    agent.any_rank_failed.return_value = False

    config = _make_launch_agent_config(fault_tol_cfg=FaultToleranceConfig())

    with (
        patch.object(launcher, "_get_addr_and_port", return_value=("host", 29500)),
        patch.object(launcher, "_is_store_host", return_value=False),
        patch.object(launcher, "WorkerSpec", return_value=spec),
        patch.object(launcher.rdzv_registry, "get_rendezvous_handler", return_value=rdzv_handler),
        patch.object(launcher, "LocalElasticAgent", return_value=agent),
        patch.object(launcher.metrics, "initialize_metrics"),
        patch.object(launcher.events, "record") as record_event,
    ):
        with patch.object(launcher, "get_cluster", return_value=K8sCluster()):
            with pytest.raises(SignalException):
                launcher.launch_agent(config, "train.py", [])

    record_event.assert_called_once_with(agent.get_event_failed.return_value)
    rdzv_handler.shutdown.assert_not_called()
    rdzv_handler.shutdown_due_to_failure.assert_not_called()


def _end_report_agent(cycle_info_dir="/cycle_infos"):
    """Agent with just the state _record_cycle_end_report reads; two workers, global ranks 4
    and 5."""
    agent = launcher.LocalElasticAgent.__new__(launcher.LocalElasticAgent)
    agent._ft_cfg = FaultToleranceConfig(cycle_info_dir=cycle_info_dir)
    agent._node_id = "node0"
    agent._worker_group = MagicMock()
    agent._worker_group.workers = [
        MagicMock(global_rank=4 + i, local_rank=i, id=100 + i) for i in range(2)
    ]
    agent._cycle_end_report = None
    agent._cycle_end_report_published = False
    agent._cycle_info_publisher = None
    agent._workers_cycle = 3  # it runs workers in the current cycle
    agent._timeout_stops_lock = threading.Lock()
    agent._get_global_cycle_number = MagicMock(return_value=3)
    agent._collect_rank_monitor_timeouts = MagicMock(return_value={})
    return agent


class TestReportCycleEndOnExit:
    """A launcher that loses the rendezvous store (its host ended the job while this
    launcher's workers still ran) still reports how its last cycle ended."""

    @pytest.fixture(autouse=True)
    def _job_env(self, monkeypatch):
        monkeypatch.setenv("SLURM_JOB_ID", "1234")
        monkeypatch.setenv("SLURM_RESTART_COUNT", "2")

    @staticmethod
    def _agent():
        agent = _end_report_agent()
        agent._cycle_info_publisher = MagicMock()
        agent._cycle_info_publisher.publish_end_report.return_value = True
        return agent

    def _published(self, agent):
        return [c.args[0] for c in agent._cycle_info_publisher.publish_end_report.call_args_list]

    def test_without_a_report_one_following_the_peer_is_recorded_and_queued(self):
        agent = self._agent()
        agent._report_cycle_end_on_exit(pb.CycleEndReasonWorkerTerminatedDueToPeer)

        (report,) = self._published(agent)
        assert report.cycle_number == 3
        assert report.end_reason == pb.CycleEndReasonWorkerTerminatedDueToPeer
        # Queued, not waited for: the data record stream is drained at exit.
        agent._cycle_info_publisher.flush.assert_not_called()

    def test_a_recorded_report_not_yet_published_is_published_as_recorded(self):
        agent = self._agent()
        agent._record_cycle_end_report(pb.CycleEndReasonWorkerFailed)
        agent._report_cycle_end_on_exit(pb.CycleEndReasonWorkerTerminatedDueToPeer)

        (report,) = self._published(agent)
        assert report.end_reason == pb.CycleEndReasonWorkerFailed

    def test_a_published_report_is_not_sent_again(self):
        agent = self._agent()
        agent._record_cycle_end_report(pb.CycleEndReasonWorkerFailed)
        agent._publish_cycle_end_report()
        agent._report_cycle_end_on_exit(pb.CycleEndReasonWorkerTerminatedDueToPeer)

        assert len(self._published(agent)) == 1

    def test_a_report_of_an_earlier_cycle_is_replaced(self):
        agent = self._agent()
        agent._get_global_cycle_number.return_value = 2
        agent._record_cycle_end_report(pb.CycleEndReasonWorkerFailed)
        agent._publish_cycle_end_report()
        agent._get_global_cycle_number.return_value = 3

        agent._report_cycle_end_on_exit(pb.CycleEndReasonWorkerTerminatedDueToPeer)

        assert [(r.cycle_number, r.end_reason) for r in self._published(agent)] == [
            (2, pb.CycleEndReasonWorkerFailed),
            (3, pb.CycleEndReasonWorkerTerminatedDueToPeer),
        ]

    def test_a_launcher_that_never_ran_workers_reports_nothing(self):
        """A hot spare whose round is still the running cycle: its report would count
        toward the cycle's active launchers at the analyzer."""
        agent = self._agent()
        agent._workers_cycle = None

        agent._report_cycle_end_on_exit(pb.CycleEndReasonWorkerTerminatedDueToPeer)

        assert self._published(agent) == []
        assert agent._cycle_end_report is None

    def test_a_launcher_that_ran_workers_only_in_an_earlier_cycle_reports_nothing(self):
        """E.g. it was active in cycle 2, then standby in cycle 3."""
        agent = self._agent()
        agent._workers_cycle = 2

        agent._report_cycle_end_on_exit(pb.CycleEndReasonWorkerTerminatedDueToPeer)

        assert self._published(agent) == []


class TestRecordCycleEndReport:
    @pytest.fixture(autouse=True)
    def _job_env(self, monkeypatch):
        monkeypatch.setenv("SLURM_JOB_ID", "1234")
        monkeypatch.setenv("SLURM_RESTART_COUNT", "2")

    def test_without_cycle_info_records_nothing(self):
        agent = _end_report_agent(cycle_info_dir=None)
        agent._record_cycle_end_report(pb.CycleEndReasonWorkerFailed, {5: MagicMock(exitcode=1)})
        assert agent._cycle_end_report is None
        agent._collect_rank_monitor_timeouts.assert_not_called()

    def test_completed_cycle_does_not_collect_monitor_timeouts(self):
        agent = _end_report_agent()
        with patch.object(launcher, "now_ms", return_value=1_700_000_000_123):
            agent._record_cycle_end_report(pb.CycleEndReasonWorkerCompleted)

        report = agent._cycle_end_report
        # From the Slurm environment, like the cycle info file names.
        assert (report.job_id, report.attempt_index) == (
            launcher._cycle_info_job_id_from_env(),
            2,
        )
        assert (report.cycle_number, report.node_id, report.end_reason) == (
            3,
            "node0",
            pb.CycleEndReasonWorkerCompleted,
        )
        assert (report.detected_timestamp, report.exit_details) == (1_700_000_000_123, "")
        agent._collect_rank_monitor_timeouts.assert_not_called()

    def test_launchers_that_may_share_a_host_report_with_their_pid(self, monkeypatch):
        monkeypatch.setenv("NVRX_ENABLE_MULTI_LAUNCHERS_PER_NODE", "1")
        agent = _end_report_agent()
        agent._record_cycle_end_report(pb.CycleEndReasonWorkerCompleted)
        assert agent._cycle_end_report.node_id == f"node0_{os.getpid()}"

    def test_failures_are_described_with_monitor_timeouts(self):
        agent = _end_report_agent()
        failures = {5: MagicMock(exitcode=-9)}
        agent._collect_rank_monitor_timeouts.return_value = {
            5: RankTimeout(TimeoutKind.SECTION, ("step",))
        }
        agent._record_cycle_end_report(pb.CycleEndReasonWorkerFailed, failures)

        agent._collect_rank_monitor_timeouts.assert_called_once_with(3, failures)
        report = agent._cycle_end_report
        assert report.end_reason == pb.CycleEndReasonWorkerTerminatedByRankMonitor
        assert json.loads(report.exit_details) == [
            {
                "rank": 5,
                "local_rank": 1,
                "pid": 101,
                "end": "stopped_by_rank_monitor",
                "exitcode": -9,
                "timeout": "section",
                "sections": ["step"],
            }
        ]

    def test_failure_does_not_interrupt_the_caller(self):
        agent = _end_report_agent()
        agent._cycle_end_report = MagicMock()  # stale record from an earlier cycle
        agent._collect_rank_monitor_timeouts.side_effect = RuntimeError("boom")
        with patch.object(launcher, "logger"):
            agent._record_cycle_end_report(
                pb.CycleEndReasonWorkerFailed, {5: MagicMock(exitcode=1)}
            )
        assert agent._cycle_end_report is None

    def test_termination_signal_propagates(self):
        agent = _end_report_agent()
        agent._collect_rank_monitor_timeouts.side_effect = launcher.SignalException(
            "terminated", signal.SIGTERM
        )
        with pytest.raises(launcher.SignalException):
            agent._record_cycle_end_report(
                pb.CycleEndReasonWorkerFailed, {5: MagicMock(exitcode=1)}
            )


class TestCollectRankMonitorTimeouts:
    """The main thread reads the timeout stops the listener thread received."""

    TIMEOUT = RankTimeout(TimeoutKind.SECTION, ("step",))

    @pytest.fixture
    def agent(self):
        """End report agent; workers 4 and 5 run as pids 100 and 101 on local ranks 0 and 1."""
        agent = _end_report_agent()
        del agent._collect_rank_monitor_timeouts  # the real method, not _end_report_agent's mock
        agent._timeout_stops = {}
        return agent

    def test_timeout_stop_of_an_exited_worker_is_collected(self, agent):
        agent._handle_rank_monitor_msg(1, TimeoutStopMsg(3, 101, self.TIMEOUT))
        failures = {4: MagicMock(exitcode=1), 5: MagicMock(exitcode=-9)}
        assert agent._collect_rank_monitor_timeouts(3, failures) == {5: self.TIMEOUT}

    def test_nothing_received_collects_nothing(self, agent):
        assert agent._collect_rank_monitor_timeouts(3, {5: MagicMock()}) == {}

    @pytest.mark.parametrize(
        ("cycle", "pid", "failed_rank"),
        [(2, 101, 5), (3, 999, 5), (3, 101, 4)],
        ids=["earlier_cycle", "other_worker", "worker_did_not_exit"],
    )
    def test_timeout_stop_of_another_worker_or_cycle_is_ignored(
        self, agent, cycle, pid, failed_rank
    ):
        agent._handle_rank_monitor_msg(1, TimeoutStopMsg(cycle, pid, self.TIMEOUT))
        assert agent._collect_rank_monitor_timeouts(3, {failed_rank: MagicMock()}) == {}

    def test_first_timeout_stop_of_a_cycle_is_kept(self, agent):
        for timeout in (self.TIMEOUT, RankTimeout(TimeoutKind.HEARTBEAT)):
            agent._handle_rank_monitor_msg(1, TimeoutStopMsg(3, 101, timeout))
        assert agent._collect_rank_monitor_timeouts(3, {5: MagicMock()}) == {5: self.TIMEOUT}

    def test_cycle_start_drops_the_stops_of_earlier_cycles(self, agent):
        agent._rank_monitors = {}
        agent._handle_rank_monitor_msg(1, TimeoutStopMsg(3, 101, self.TIMEOUT))
        agent._send_cycle_to_rank_monitors(4)  # no monitors: sends nothing
        assert agent._timeout_stops == {}

    def test_connect_records_the_socket_path(self):
        agent = _end_report_agent()
        agent._rank_monitors = {0: launcher.RankMonitorState(process=MagicMock(pid=77))}
        agent._connect_to_rank_monitor(0, agent._rank_monitors[0].process)
        assert agent._rank_monitors[0].socket_path.endswith("_ft_launcher77_to_rmon.socket")


class TestRankMonitorListener:
    """A background thread listens to the monitors' channels and records their timeout stops."""

    TIMEOUT = RankTimeout(TimeoutKind.SECTION, ("step",))

    @pytest.fixture
    def agent(self):
        """Agent with two monitors; connecting to monitor N connects to `agent.monitor_ends[N]`.

        The listener opens the monitors' sockets by path; here each path names one end of a
        socket pair, whose other end stands for the monitor.
        """
        agent = _end_report_agent()
        agent._timeout_stops = {}
        agent._rank_monitor_listener = None
        agent._rank_monitor_loop = None
        agent._rank_monitor_listen_task = None
        agent._rank_monitors = {}
        agent.monitor_ends = []
        launcher_ends = {}
        for local_rank in range(2):
            monitor_end, launcher_end = socket.socketpair()
            path = f"/monitor{local_rank}.socket"
            launcher_ends[path] = launcher_end
            agent._rank_monitors[local_rank] = launcher.RankMonitorState(
                process=MagicMock(), socket_path=path
            )
            agent.monitor_ends.append(monitor_end)
        real_open = asyncio.open_unix_connection

        async def open_by_path(path):
            return await real_open(sock=launcher_ends[path])

        with (
            patch.object(launcher.asyncio, "open_unix_connection", open_by_path),
            patch.object(agent, "_connect_to_rank_monitor"),  # keep the test paths
        ):
            yield agent
        if agent._rank_monitor_listener is not None:
            agent._stop_rank_monitor_listener()
        for end in agent.monitor_ends:
            end.close()

    @staticmethod
    def _wait_for(condition, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, "timed out"
            time.sleep(0.01)

    @staticmethod
    def _received(monitor_end):
        """The first message the launcher sent on this channel (the LauncherChannelMsg marker)."""
        data = monitor_end.recv(65536)
        size = int.from_bytes(data[:4], "big")
        return pickle.loads(data[4 : 4 + size])

    def test_listener_marks_the_channel_and_records_timeout_stops(self, agent):
        agent._setup_rank_monitor_connections()
        for monitor_end in agent.monitor_ends:
            assert isinstance(self._received(monitor_end), LauncherChannelMsg)

        frame = encode_ipc_frame(TimeoutStopMsg(3, 101, self.TIMEOUT))
        agent.monitor_ends[1].sendall(frame[:7])  # split across reads
        agent.monitor_ends[1].sendall(frame[7:])
        self._wait_for(lambda: 1 in agent._timeout_stops)
        assert (agent._timeout_stops[1].cycle, agent._timeout_stops[1].timeout) == (3, self.TIMEOUT)

    def test_closed_channel_is_logged_and_the_others_keep_listening(self, agent):
        with patch.object(launcher, "logger") as logger:
            agent._setup_rank_monitor_connections()
            agent.monitor_ends[1].close()
            self._wait_for(lambda: logger.warning.called)
            agent.monitor_ends[0].sendall(encode_ipc_frame(TimeoutStopMsg(3, 100, self.TIMEOUT)))
            self._wait_for(lambda: 0 in agent._timeout_stops)
        assert "Lost the channel from rank monitor 1" in logger.warning.call_args.args[0]

    def test_undecodable_message_stops_listening_to_that_monitor_and_is_logged(self, agent):
        with patch.object(launcher, "logger") as logger:
            agent._setup_rank_monitor_connections()
            agent.monitor_ends[1].sendall(len(b"junk").to_bytes(4, "big") + b"junk")
            self._wait_for(lambda: logger.error.called)
        assert "Stopped listening to rank monitor 1" in logger.error.call_args.args[0]

    def test_failed_connect_is_logged(self, agent):
        async def refuse(path):
            raise ConnectionRefusedError(path)

        with patch.object(launcher.asyncio, "open_unix_connection", refuse):
            with patch.object(launcher, "logger") as logger:
                agent._setup_rank_monitor_connections()
                agent._rank_monitor_listener.join(timeout=5)
        assert logger.warning.call_count == 2  # one per monitor
        assert not agent._rank_monitor_listener.is_alive()

    def test_stop_ends_the_listener_thread(self, agent):
        agent._setup_rank_monitor_connections()
        thread = agent._rank_monitor_listener
        assert thread.is_alive()
        agent._stop_rank_monitor_listener()
        assert not thread.is_alive()
        assert agent._rank_monitor_loop.is_closed()


class TestPublishCycleEndReport:
    """The main thread queues the end report on the data record stream; it waits only when asked."""

    @pytest.fixture
    def agent(self):
        agent = _end_report_agent()
        agent._cycle_info_publisher = MagicMock()
        agent._cycle_info_publisher.publish_end_report.return_value = True
        agent._cycle_info_publisher.flush.return_value = True
        agent._record_cycle_end_report(pb.CycleEndReasonWorkerFailed, {5: MagicMock(exitcode=1)})
        return agent

    def test_end_report_is_queued_without_waiting(self, agent):
        agent._publish_cycle_end_report()  # the restart path
        agent._cycle_info_publisher.publish_end_report.assert_called_once_with(
            agent._cycle_end_report
        )
        agent._cycle_info_publisher.flush.assert_not_called()

    def test_wait_flushes_with_a_bound(self, agent):
        agent._publish_cycle_end_report(wait=True)
        agent._cycle_info_publisher.flush.assert_called_once_with(
            launcher.CYCLE_END_REPORT_PUBLISH_WAIT_TIMEOUT
        )

    def test_report_not_sent_in_time_is_logged(self, agent):
        agent._cycle_info_publisher.flush.return_value = False
        with patch.object(launcher, "logger") as logger:
            agent._publish_cycle_end_report(wait=True)
        logger.warning.assert_called_once()

    def test_no_wait_for_a_report_that_was_not_queued(self, agent):
        agent._cycle_info_publisher.publish_end_report.return_value = False
        agent._publish_cycle_end_report(wait=True)
        agent._cycle_info_publisher.flush.assert_not_called()

    def test_nothing_is_published_without_an_end_report_of_this_cycle(self, agent):
        agent._get_global_cycle_number.return_value = 4  # recorded report is of cycle 3
        agent._publish_cycle_end_report(wait=True)
        agent._cycle_end_report = None  # end reports disabled, or recording failed
        agent._publish_cycle_end_report(wait=True)
        agent._cycle_info_publisher.publish_end_report.assert_not_called()

    def test_nothing_is_published_without_a_publisher(self):
        agent = _end_report_agent()
        agent._cycle_info_publisher = None
        agent._record_cycle_end_report(pb.CycleEndReasonWorkerFailed, {5: MagicMock(exitcode=1)})
        agent._publish_cycle_end_report(wait=True)  # must not raise

    @pytest.mark.parametrize("failing", ["publish_end_report", "flush"])
    def test_a_termination_signal_while_publishing_reaches_run(self, agent, failing):
        """A SIGTERM during the bounded wait (or the queueing) must not be taken for a
        publishing failure: run() shuts the workers down on it."""
        getattr(agent._cycle_info_publisher, failing).side_effect = launcher.SignalException(
            "Process 1 got signal: 15", sigval=signal.SIGTERM
        )
        with pytest.raises(launcher.SignalException):
            agent._publish_cycle_end_report(wait=True)

    @pytest.mark.parametrize("failing", ["publish_end_report", "flush"])
    def test_other_publishing_failures_are_logged_without_raising(self, agent, failing):
        getattr(agent._cycle_info_publisher, failing).side_effect = RuntimeError("boom")
        with patch.object(launcher, "logger") as logger:
            agent._publish_cycle_end_report(wait=True)
        logger.warning.assert_called_once()

    @pytest.mark.parametrize("open_rendezvous", [True, False], ids=["failed", "peer_restart"])
    def test_restart_publishes_after_opening_the_round_and_before_rejoining(self, open_rendezvous):
        agent = launcher.LocalElasticAgent.__new__(launcher.LocalElasticAgent)
        agent._progress_tracker = MagicMock()
        agent._progress_tracker.should_terminate_early.return_value = False
        agent._remaining_restarts = 1
        agent._worker_group = MagicMock()
        calls = MagicMock()
        agent._nico_manager = calls.nico
        agent._open_rendezvous_for_restart = calls.open_rendezvous
        agent._publish_cycle_end_report = calls.publish
        agent._restart_workers = calls.restart

        assert agent._handle_restart_decision(
            "trainer", MagicMock(), "[%s] restarting", open_rendezvous=open_rendezvous
        )

        expected = [unittest.mock.call.publish(), unittest.mock.call.restart(agent._worker_group)]
        if open_rendezvous:
            expected.insert(0, unittest.mock.call.open_rendezvous())
        assert calls.mock_calls == expected

    def test_no_publish_when_there_is_no_restart(self):
        agent = launcher.LocalElasticAgent.__new__(launcher.LocalElasticAgent)
        agent._progress_tracker = MagicMock()
        agent._progress_tracker.should_terminate_early.return_value = False
        agent._remaining_restarts = 0
        agent._publish_cycle_end_report = MagicMock()

        assert not agent._handle_restart_decision("trainer", MagicMock(), "[%s] restarting")
        agent._publish_cycle_end_report.assert_not_called()
