# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for rendezvous configuration dictionaries and rendezvous TCPStore keys.

External clients, such as a coordinator that attaches to InJob trainer ranks without
joining the rendezvous, build store keys and parse store values only through the
helpers in this module, so a change here reaches them together with the barrier.
"""

from __future__ import annotations

import json
from typing import Any, List, Mapping, NamedTuple, Optional, Union


def rendezvous_store_prefix(run_id: str) -> str:
    """Return the TCPStore namespace for a rendezvous."""
    return f"ft_rendezvous_barrier:{run_id}"


def shutdown_key(run_id: str) -> str:
    """Return the key that holds the shutdown reason; an empty value means still open."""
    return f"{rendezvous_store_prefix(run_id)}:shutdown"


def round_done_key(run_id: str, round_id: int) -> str:
    """Return the key that opens (value 0) and releases (value 1) a round."""
    return f"{rendezvous_store_prefix(run_id)}:round_done_{round_id}"


def round_membership_key(run_id: str, round_id: int) -> str:
    """Return the key the store host writes after it releases a round."""
    return f"{rendezvous_store_prefix(run_id)}:round_membership_{round_id}"


class RoundMembership(NamedTuple):
    """The active nodes of one released round, as two parallel lists.

    ``active_nodes[i]`` is the address of the node that holds group rank
    ``active_ranks[i]``. The lists are in join order, not rank order. Addresses can
    repeat when several launchers share a node.

    This differs from the cycle-info files. There, ``active_nodes`` is a SLURM node list
    (for example ``node[001-004]``) of short host names, sorted, with each host once, and
    ``active_ranks`` is a rank range string in that host order. To compare the two, expand
    the node list with ``slurm_nodelist_to_hostnames`` and shorten each address with
    ``short_hostname``.
    """

    active_nodes: List[str]
    active_ranks: List[int]


def encode_round_membership(membership: RoundMembership) -> bytes:
    """Encode a round membership for ``round_membership_key``.

    Format rule: a field can be added without changing readers. Removing or
    changing a field must keep ``parse_round_membership`` able to read the value.
    """
    value = {
        "active_nodes": list(membership.active_nodes),
        "active_ranks": list(membership.active_ranks),
    }
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


def parse_round_membership(value: Union[bytes, str]) -> RoundMembership:
    """Parse a ``round_membership_key`` value written by ``encode_round_membership``."""
    data = json.loads(value)
    nodes, ranks = data["active_nodes"], data["active_ranks"]
    if len(nodes) != len(ranks):
        raise ValueError("Round membership lists must have the same length")
    return RoundMembership(active_nodes=nodes, active_ranks=ranks)


def rdzv_config_get_as_bool(
    configs: Mapping[str, Any], key: str, default: Optional[bool] = None
) -> Optional[bool]:
    """Return a raw rendezvous config value as a bool.

    This mirrors ``torch.distributed.elastic.rendezvous.RendezvousParameters.get_as_bool``
    for call sites that only have the parsed rendezvous config dictionary.
    """
    value = configs.get(key, default)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value == 1:
            return True
        if value == 0:
            return False
    elif isinstance(value, str):
        if value.lower() in ["1", "true", "t", "yes", "y"]:
            return True
        if value.lower() in ["0", "false", "f", "no", "n"]:
            return False
    raise ValueError(
        f"The rendezvous configuration option '{key}' does not represent a valid boolean value."
    )


def rdzv_config_get_as_int(
    configs: Mapping[str, Any], key: str, default: Optional[int] = None
) -> Optional[int]:
    """Return a raw rendezvous config value as an int."""
    value = configs.get(key, default)
    if value is None:
        return value
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"The rendezvous configuration option '{key}' does not represent a valid integer value."
        ) from exc


def rdzv_config_get_as_float(
    configs: Mapping[str, Any], key: str, default: Optional[float] = None
) -> Optional[float]:
    """Return a raw rendezvous config value as a float."""
    value = configs.get(key, default)
    if value is None:
        return value
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"The rendezvous configuration option '{key}' does not represent a valid float value."
        ) from exc
