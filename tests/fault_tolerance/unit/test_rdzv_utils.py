# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from nvidia_resiliency_ext.fault_tolerance.rdzv_utils import (
    RoundMembership,
    encode_round_membership,
    parse_round_membership,
    rdzv_config_get_as_bool,
    rdzv_config_get_as_float,
    rdzv_config_get_as_int,
    rendezvous_store_prefix,
    round_done_key,
    round_membership_key,
    shutdown_key,
)


@pytest.mark.parametrize("value", [True, 1, "1", "true", "t", "yes", "y"])
def test_rdzv_config_get_as_bool_accepts_true_values(value):
    assert rdzv_config_get_as_bool({"is_host": value}, "is_host") is True


@pytest.mark.parametrize("value", [False, 0, "0", "false", "f", "no", "n"])
def test_rdzv_config_get_as_bool_accepts_false_values(value):
    assert rdzv_config_get_as_bool({"is_host": value}, "is_host") is False


def test_rdzv_config_get_as_bool_uses_default_for_absent_key():
    assert rdzv_config_get_as_bool({}, "is_host") is None
    assert rdzv_config_get_as_bool({}, "is_host", default=True) is True


def test_rdzv_config_get_as_bool_rejects_invalid_values():
    with pytest.raises(ValueError, match="valid boolean"):
        rdzv_config_get_as_bool({"is_host": "maybe"}, "is_host")


def test_rdzv_config_get_as_int_casts_values_and_uses_default():
    assert rdzv_config_get_as_int({"read_timeout": "60"}, "read_timeout") == 60
    assert rdzv_config_get_as_int({}, "read_timeout", default=30) == 30
    assert rdzv_config_get_as_int({}, "read_timeout") is None


def test_rdzv_config_get_as_int_rejects_invalid_values():
    with pytest.raises(ValueError, match="valid integer"):
        rdzv_config_get_as_int({"read_timeout": "slow"}, "read_timeout")


def test_rdzv_config_get_as_float_casts_values_and_uses_default():
    assert rdzv_config_get_as_float({"join_timeout": "12.5"}, "join_timeout") == 12.5
    assert rdzv_config_get_as_float({}, "join_timeout", default=5.0) == 5.0
    assert rdzv_config_get_as_float({}, "join_timeout") is None


def test_rdzv_config_get_as_float_rejects_invalid_values():
    with pytest.raises(ValueError, match="valid float"):
        rdzv_config_get_as_float({"join_timeout": "slow"}, "join_timeout")


def test_store_keys_share_the_rendezvous_prefix():
    assert rendezvous_store_prefix("run") == "ft_rendezvous_barrier:run"
    assert shutdown_key("run") == "ft_rendezvous_barrier:run:shutdown"
    assert round_done_key("run", 3) == "ft_rendezvous_barrier:run:round_done_3"
    assert round_membership_key("run", 3) == "ft_rendezvous_barrier:run:round_membership_3"


def test_round_membership_round_trips_with_repeated_nodes():
    membership = RoundMembership(active_nodes=["host", "host"], active_ranks=[1, 0])
    assert parse_round_membership(encode_round_membership(membership)) == membership


def test_round_membership_ignores_added_fields():
    value = '{"active_nodes":["a"],"active_ranks":[0],"later_field":1}'
    assert parse_round_membership(value) == RoundMembership(["a"], [0])


def test_round_membership_rejects_lists_of_different_lengths():
    with pytest.raises(ValueError, match="same length"):
        parse_round_membership('{"active_nodes":["a","b"],"active_ranks":[0]}')
