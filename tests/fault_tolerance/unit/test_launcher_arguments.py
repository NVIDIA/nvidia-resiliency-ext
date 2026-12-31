# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Boolean CLI values must be explicit and consistent before services start."""

import pytest

from nvidia_resiliency_ext.fault_tolerance import cluster_setup, launcher

BOOLEAN_OPTIONS = (
    "--ft-enable-log-server",
    "--ft-enable-nic-monitor",
    "--ft-enable-nic-healthcheck",
    "--ft-enable-dist-storage-healthcheck",
    "--ft-skip-section-response",
    "--ft-numa-bind-strict",
    "--ft-check-remaining-processes",
    "--ft-install-exception-hook",
)


def test_nico_is_explicit_opt_in():
    args = launcher.parse_args(["train.py"])
    assert args.ft_enable_node_collector is False
    assert not hasattr(args, "ft_node_collector_poll_interval")
    assert not hasattr(args, "ft_kernel_log_reader")
    args = launcher.parse_args(["--ft-enable-node-collector=true", "train.py"])
    assert args.ft_enable_node_collector is True


@pytest.mark.parametrize("reader", ["auto", "polling", "invalid"])
def test_kernel_log_reader_selection_is_not_public(reader):
    with pytest.raises(SystemExit):
        launcher.parse_args([f"--ft-kernel-log-reader={reader}", "train.py"])


@pytest.mark.parametrize("value", ["typo", "2", ""])
def test_nico_rejects_invalid_boolean(value):
    with pytest.raises(SystemExit):
        launcher.parse_args([f"--ft-enable-node-collector={value}", "train.py"])


def test_nico_error_mentions_standalone_alternative():
    args = launcher.parse_args(
        [
            "--ft-enable-node-collector=true",
            "--ft-per-cycle-applog-prefix=/tmp/app.log",
            "--ft-nvrx-logfile=/tmp/launcher/nvrx.log",
            "--ft-enable-log-server=false",
            "train.py",
        ]
    )
    with pytest.raises(ValueError, match="or --standalone"):
        launcher._validate_args(args)


def test_nico_standalone_still_requires_application_prefix():
    args = launcher.parse_args(
        [
            "--ft-enable-node-collector=true",
            "--ft-nvrx-logfile=/tmp/launcher/nvrx.log",
            "--standalone",
            "train.py",
        ]
    )
    with pytest.raises(ValueError, match="requires --ft-per-cycle-applog-prefix"):
        launcher._validate_args(args)


@pytest.mark.parametrize("standalone", [False, True])
def test_node_collector_requires_launcher_log_destination(standalone):
    options = ["--ft-enable-node-collector=true", "--ft-per-cycle-applog-prefix=/tmp/app.log"]
    if standalone:
        options.append("--standalone")
    args = launcher.parse_args([*options, "train.py"])
    with pytest.raises(ValueError, match="requires --ft-nvrx-logfile"):
        launcher._validate_args(args)


def test_node_collector_environment_and_cli_override(monkeypatch):
    monkeypatch.setenv("PET_FT_ENABLE_NODE_COLLECTOR", "true")
    monkeypatch.setenv("PET_FT_KERNEL_LOG_READER", "polling")
    monkeypatch.setenv("PET_FT_NODE_COLLECTOR_POLL_INTERVAL", "0.5")
    args = launcher.parse_args(["train.py"])
    assert args.ft_enable_node_collector is True
    assert not hasattr(args, "ft_kernel_log_reader")
    assert not hasattr(args, "ft_node_collector_poll_interval")
    args = launcher.parse_args(["--ft-enable-node-collector=false", "train.py"])
    assert args.ft_enable_node_collector is False


@pytest.mark.parametrize(
    "option",
    [
        "--ft-enable-nico=true",
        "--ft-nico-reader=auto",
        "--ft-nico-poll-interval=2",
        "--ft-node-collector-poll-interval=0.1",
    ],
)
def test_removed_collector_options_are_rejected(option):
    with pytest.raises(SystemExit) as exc:
        launcher.parse_args([option, "train.py"])
    assert exc.value.code == 2


def test_collector_help_uses_descriptive_public_options():
    help_text = launcher.get_args_parser().format_help()
    assert "--ft-enable-node-collector" in help_text
    assert "--ft-kernel-log-reader" not in help_text
    assert "--ft-node-collector-poll-interval" not in help_text
    assert "--ft-enable-nico" not in help_text
    assert "--ft-nico-" not in help_text


@pytest.mark.parametrize("option", BOOLEAN_OPTIONS)
@pytest.mark.parametrize(
    "value,expected",
    [("true", True), ("FALSE", False), ("1", True), ("0", False), ("yes", True), ("no", False)],
)
def test_boolean_options_accept_consistent_explicit_values(option, value, expected):
    args = launcher.parse_args([f"{option}={value}", "train.py"])
    assert getattr(args, option[2:].replace("-", "_")) is expected


@pytest.mark.parametrize("option", BOOLEAN_OPTIONS)
@pytest.mark.parametrize("value", ["typo", "2", ""])
def test_invalid_boolean_values_fail_before_launch(option, value, capsys):
    with pytest.raises(SystemExit) as exc:
        launcher.parse_args([f"{option}={value}", "train.py"])
    assert exc.value.code == 2
    assert "expected a boolean value" in capsys.readouterr().err


@pytest.mark.parametrize("option", BOOLEAN_OPTIONS)
def test_omitted_boolean_options_keep_configuration_defaults(option):
    args = launcher.parse_args(["train.py"])
    assert getattr(args, option[2:].replace("-", "_")) is None


@pytest.mark.parametrize("value,expected", [("yes", True), ("0", False)])
def test_log_server_environment_default_uses_boolean_validation(monkeypatch, value, expected):
    monkeypatch.setenv("PET_FT_ENABLE_LOG_SERVER", value)
    assert launcher.parse_args(["train.py"]).ft_enable_log_server is expected


def test_invalid_log_server_environment_default_is_rejected_unless_overridden(monkeypatch):
    monkeypatch.setenv("PET_FT_ENABLE_LOG_SERVER", "typo")
    with pytest.raises(SystemExit) as exc:
        launcher.parse_args(["train.py"])
    assert exc.value.code == 2
    assert (
        launcher.parse_args(["--ft-enable-log-server=false", "train.py"]).ft_enable_log_server
        is False
    )


def test_cluster_defaults_to_slurm_with_no_options():
    args = launcher.parse_args(["train.py"])
    assert args.ft_cluster == "slurm"
    assert cluster_setup.cluster_options(args) == {}


def test_k8s_topology_levels_use_default_labels():
    args = launcher.parse_args(
        ["--ft-cluster=k8s", "--ft-topology-levels=3", "--ft-segment=4", "train.py"]
    )
    assert cluster_setup.cluster_options(args) == {
        "topology_labels": [
            "fabric.topograph.run/tier-2",
            "fabric.topograph.run/tier-1",
            "fabric.topograph.run/tier-0",
        ],
        "domain_label": "nvidia.com/gpu.clique",
        "pods_per_job": 4,
    }


def test_k8s_explicit_labels_win_over_levels():
    args = launcher.parse_args(
        [
            "--ft-cluster=k8s",
            "--ft-topology-levels=3",
            "--ft-topology-labels=a/b, c/d",
            "--ft-domain-label=x/y",
            "train.py",
        ]
    )
    options = cluster_setup.cluster_options(args)
    assert options["topology_labels"] == ["a/b", "c/d"]
    assert options["domain_label"] == "x/y"
    assert options["pods_per_job"] is None


def test_k8s_without_topology_has_no_labels():
    args = launcher.parse_args(["--ft-cluster=k8s", "train.py"])
    assert cluster_setup.cluster_options(args)["topology_labels"] == []


@pytest.mark.parametrize(
    "option", ["--ft-topology-levels=2", "--ft-topology-labels=a/b", "--ft-domain-label=x/y"]
)
def test_topology_options_need_the_k8s_cluster(option):
    args = launcher.parse_args([option, "train.py"])
    with pytest.raises(ValueError, match="--ft-cluster k8s"):
        cluster_setup.cluster_options(args)


def test_unknown_cluster_is_rejected(capsys):
    with pytest.raises(SystemExit):
        launcher.parse_args(["--ft-cluster=nope", "train.py"])
    assert "invalid choice" in capsys.readouterr().err
