#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Create the local NVRx test cluster: kind + fake GPU operator + KAI Scheduler + JobSet.
# Safe to run again: each step upgrades in place or is skipped if already done.
# Needs: docker, kind, kubectl, helm (v3).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
# shellcheck disable=SC1091
source versions.env

CTX="kind-${KIND_CLUSTER_NAME}"
kc() { kubectl --context "$CTX" "$@"; }
hm() { helm --kube-context "$CTX" "$@"; }

for tool in docker kind kubectl helm; do
  command -v "$tool" >/dev/null || { echo "missing tool: $tool" >&2; exit 1; }
done

echo "== 1/6 kind cluster ${KIND_CLUSTER_NAME}"
if kind get clusters | grep -qx "$KIND_CLUSTER_NAME"; then
  echo "cluster exists; keeping it"
else
  # The workers share one host directory, which stands in for a shared filesystem.
  SHARED_DIR="${NVRX_SHARED_DIR:-$PWD/shared}"
  mkdir -p "$SHARED_DIR"
  # Not world-writable: the pods run as root, which can write here, and other local users cannot.
  chmod 0755 "$SHARED_DIR"
  sed "s#__SHARED_DIR__#$(cd "$SHARED_DIR" && pwd)#" kind-config.yaml > .kind-config.rendered.yaml
  kind create cluster --config .kind-config.rendered.yaml
  rm -f .kind-config.rendered.yaml
fi
kc wait --for=condition=Ready nodes --all --timeout=300s

echo "== 2/6 fake GPU operator ${FAKE_GPU_OPERATOR_VERSION}"
hm upgrade -i gpu-operator oci://ghcr.io/run-ai/fake-gpu-operator/fake-gpu-operator \
  --version "$FAKE_GPU_OPERATOR_VERSION" -n gpu-operator --create-namespace \
  -f fake-gpu-values.yaml --wait --timeout 10m

echo "== 3/6 KAI Scheduler ${KAI_SCHEDULER_VERSION}"
hm upgrade -i kai-scheduler oci://ghcr.io/kai-scheduler/kai-scheduler/kai-scheduler \
  --version "$KAI_SCHEDULER_VERSION" -n kai-scheduler --create-namespace \
  --wait --timeout 10m

echo "== 4/6 JobSet ${JOBSET_VERSION} with the RestartJob feature gate"
# The chart's default image is a development build; pin the release image.
hm upgrade -i jobset oci://registry.k8s.io/jobset/charts/jobset \
  --version "${JOBSET_VERSION#v}" -n jobset-system --create-namespace \
  --set image.repository=registry.k8s.io/jobset/jobset \
  --set image.tag="$JOBSET_VERSION" \
  --set image.pullPolicy=IfNotPresent \
  --set controller.featureGates.RestartJob=true \
  --wait --timeout 10m

echo "== 5/6 KAI topology and queues, shared storage"
kc apply -f kai-topology.yaml
kc apply -f kai-queues.yaml
kc apply -f shared-storage.yaml

echo "== 6/6 checks"
kc get nodes -L nvidia.com/gpu.clique,fabric.topograph.run/tier-0
kc get nodes -o custom-columns=NAME:.metadata.name,GPUS:.status.allocatable.nvidia\\.com/gpu
kc -n jobset-system get deploy -o jsonpath='{.items[0].spec.template.spec.containers[0].image}{"\n"}'
kc -n jobset-system get deploy -o jsonpath='{.items[0].spec.template.spec.containers[0].args}{"\n"}'
echo "done. Use: kubectl --context ${CTX} ..."
