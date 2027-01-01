# Local Kubernetes test cluster for NVRx

This directory builds a small cluster on one machine, using
[kind](https://kind.sigs.k8s.io/) (Kubernetes in Docker). It has fake GPUs, so
it tests scheduling and restarts, not training speed.

## What you get

| Part | Version | Role |
|---|---|---|
| kind cluster `nvrx-dev` | kind v0.33.0 | 1 control plane and 8 workers |
| fake GPU operator | 0.0.63 | 4 fake GPUs on each worker |
| KAI Scheduler | v0.19.3 | Places pods by topology |
| JobSet | v0.13.1 | Runs one child Job per segment; `RestartJob` gate on |

Every worker also mounts the host directory `shared/` at `/shared`, which stands in
for a shared filesystem (`shared-storage.yaml` exposes it as a `ReadWriteMany` claim).

The workers carry made-up labels. Workers 1–2, 3–4, 5–6 and 7–8 are four "cliques",
which stand in for NVLink domains (`nvidia.com/gpu.clique`). They also carry three
fake switch levels (`fabric.topograph.run/tier-0` is the leaf switch, `tier-2`
the core switch). `kai-topology.yaml` lists these levels for KAI.

Versions are pinned in `versions.env`.

## Requirements

`docker`, `kind`, `kubectl` and `helm` v3, about 4 GB of free memory (the idle
cluster uses about 2.7 GB), and 8 or more CPU cores. On Linux, kind needs enough inotify
instances; if cluster creation stalls, run
`sudo sysctl fs.inotify.max_user_instances=512`.

Helm v4 is not tested.

## Create the cluster

```bash
./setup.sh
```

The script runs these steps and can be run again safely:

1. Create the kind cluster from `kind-config.yaml`.
2. Install the fake GPU operator (`fake-gpu-values.yaml`).
3. Install KAI Scheduler.
4. Install JobSet with the `RestartJob` feature gate on. The gate is alpha and
   off by default. The chart's default image is a development build, so the
   script pins the release image.
5. Create the KAI topology and queues (`kai-topology.yaml`, `kai-queues.yaml`).
6. Print checks: node labels, GPUs per node, the JobSet image and its config.

Always pass the context: `kubectl --context kind-nvrx-dev ...`.

## Check that it works

```bash
kubectl --context kind-nvrx-dev apply -f smoke-jobset.yaml
kubectl --context kind-nvrx-dev get pods -o wide -L jobset.sigs.k8s.io/job-global-index
```

Expected: 6 pods running, and the two pods of each child Job are on two workers
that share a `nvidia.com/gpu.clique` value. Then delete one pod:

```bash
kubectl --context kind-nvrx-dev delete pod <one-of-the-smoke-pods>
```

Expected: only that pod's child Job is recreated, within seconds. The other
child Jobs keep their pods. Clean up with
`kubectl --context kind-nvrx-dev delete jobset smoke`.

## Node loss and replacement (tested on this cluster)

- A `NoExecute` taint on a node (`kubectl taint node <node> nvrx-bad=true:NoExecute`)
  stands in for node loss. Its pod is evicted, the Job controller ends the other
  pods of that child Job, and JobSet recreates only that child Job. KAI places it
  in a clique with two healthy free nodes, usually within seconds.
- KAI does not count tainted or cordoned nodes as free. If no clique has enough
  healthy nodes, the recreated child Job stays `Pending`, and KAI never splits it
  across cliques. It starts when a clique has room again.
- A JobSet is one KAI pod group. By default KAI calls the group "stale" when a
  child Job is pending for 60 seconds, and then evicts the pods of the healthy
  child Jobs too. The annotation `kai.scheduler/staleness-grace-period: "-1s"` on
  the JobSet turns this off. Keep it on every NVRx JobSet.

## Known limits

- Fake GPUs have no NVLink domain id (`ClusterUUID`). NVRx reads the domain id from
  the node label `nvidia.com/gpu.clique` instead, which this cluster sets.
- There is no IMEX or DRA, so multi-node NVLink is not covered.
- The cluster tests placement and restart behaviour only.

## Remove the cluster

```bash
./teardown.sh
```
