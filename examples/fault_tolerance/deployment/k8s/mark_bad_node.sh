#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Mark nodes as bad (or good again) for NVRx. For operators and health-check tools, not
# for workload pods: it needs write access to nodes (see rbac-operator.yaml).
#
# NVRx launchers treat a node as bad when it is cordoned, or has a NoSchedule or
# NoExecute taint that was not there when the launcher started. This script:
#   default      adds the taint nvrx-bad=true:NoExecute. The pods on the node are
#                evicted at once, so the JobSet replaces the affected segment.
#   --cordon-only  cordons the node. Running pods stay; launchers notice at their next
#                rendezvous join, and nothing new is scheduled there.
#   --undo       removes the taint, or uncordons with --cordon-only.
set -euo pipefail

TAINT_KEY="nvrx-bad"
MODE="taint"
UNDO=0
CONTEXT_ARGS=()
NODES=()

usage() {
  cat <<USAGE
Usage: $(basename "$0") [options] NODE [NODE...]

Options:
  --cordon-only     Cordon instead of tainting (running pods are not evicted).
  --undo            Reverse a previous mark.
  --taint-key KEY   Taint key to use (default: ${TAINT_KEY}).
  --context NAME    kubectl context.
  -h, --help        Show this help.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cordon-only) MODE="cordon"; shift ;;
    --undo) UNDO=1; shift ;;
    --taint-key) TAINT_KEY="${2:?--taint-key needs a value}"; shift 2 ;;
    --context) CONTEXT_ARGS=(--context "${2:?--context needs a value}"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) NODES+=("$1"); shift ;;
  esac
done

if [[ ${#NODES[@]} -eq 0 ]]; then
  echo "give at least one node name" >&2
  usage >&2
  exit 2
fi

kc() { kubectl "${CONTEXT_ARGS[@]}" "$@"; }

status=0
for node in "${NODES[@]}"; do
  if ! kc get node "$node" >/dev/null 2>&1; then
    echo "$node: not found" >&2
    status=1
    continue
  fi
  if [[ "$MODE" == "cordon" ]]; then
    if (( UNDO )); then
      kc uncordon "$node"
    else
      kc cordon "$node"
    fi
  else
    if (( UNDO )); then
      # The trailing dash removes the taint. No error if it is not there.
      kc taint node "$node" "${TAINT_KEY}-" 2>/dev/null || echo "$node: no ${TAINT_KEY} taint to remove"
    else
      kc taint node "$node" "${TAINT_KEY}=true:NoExecute" --overwrite
    fi
  fi
done
exit "$status"
