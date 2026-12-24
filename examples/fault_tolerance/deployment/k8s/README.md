# NVRx InJob restart on Kubernetes

This example runs NVRx InJob restart on Kubernetes. A JobSet runs one child Job per
segment (an NVLink domain). When a pod or node fails, JobSet replaces only that child
Job, and a standby segment keeps training going in the meantime.

The example uses a local [kind](https://kind.sigs.k8s.io/) cluster with fake GPUs and a
CPU stand-in for training. It tests scheduling, restarts and logging, not training
speed. For the concepts and the rules behind it, read
[Kubernetes integration](../../../../docs/source/fault_tolerance/integration/kubernetes.rst).

## Files

| File | Purpose |
|---|---|
| `kind/` | Creates the test cluster: kind, fake GPU operator, KAI Scheduler, JobSet, shared storage. See `kind/README.md`. |
| `Dockerfile` | CPU-only test image: NVRx source plus PyTorch (CPU). |
| `train_stub.py` | Stand-in for training: an all-reduce loop that keeps a checkpoint iteration file. |
| `rbac.yaml` | Service account `nvrx` with read-only `get` on `nodes`. |
| `jobset-colocated.yaml` | The JobSet: 3 child Jobs of 2 pods, 2 active and 1 standby. |
| `mark_bad_node.sh` | For operators: marks a node bad (taint or cordon) or good again. |
| `rbac-operator.yaml` | Rights that `mark_bad_node.sh` needs (`patch` on nodes). Separate from the workload `rbac.yaml`. |

## Requirements

`docker`, `kind`, `kubectl` and `helm` v3 on one machine, about 4 GB of free memory,
and 8 or more CPU cores. See `kind/README.md` for versions and the Linux inotify
setting.

## Run it

Run these commands from this directory, except the image build, which runs from the
repository root.

```bash
# 1. Create the cluster (5 to 10 minutes the first time).
(cd kind && ./setup.sh)

# 2. Build the test image and load it into the cluster. Run from the repository root.
docker build -f examples/fault_tolerance/deployment/k8s/Dockerfile -t nvrx-k8s-test:dev .
kind load docker-image nvrx-k8s-test:dev --name nvrx-dev

# 3. Deploy.
kubectl --context kind-nvrx-dev apply -f rbac.yaml
kubectl --context kind-nvrx-dev apply -f jobset-colocated.yaml

# 4. Watch.
kubectl --context kind-nvrx-dev get pods -o wide -w
```

After about a minute, 6 pods run: `nvrx-demo-control-0-*`, `nvrx-demo-seg-0-*` and
`nvrx-demo-seg-1-*`. Two of the three segments are active, and the third waits as
standby. The `control` job is a segment like the others. Its first pod hosts the
rendezvous.

The pods print little. Look at the shared directory instead. The rendezvous host is the
only writer:

```bash
ls kind/shared/nvrx/*/                  # checkpoints, and gen-0, gen-1, ... after a restart
ls kind/shared/nvrx/*/gen-0/            # logs, cycle_infos
tail -f kind/shared/nvrx/*/gen-0/logs/*_cycle0.log
cat kind/shared/nvrx/*/gen-0/cycle_infos/*.current
```

The directory name is the JobSet name and UID, so a second run never reuses it.

## Try failures

Each test starts from the running JobSet above.

**Lose a node.** Taint the node of an active pod. A `NoExecute` taint evicts the pod.

```bash
NODE=$(kubectl --context kind-nvrx-dev get pod -o wide --no-headers | grep seg-1-0 | awk '{print $7}')
kubectl --context kind-nvrx-dev taint node $NODE nvrx-bad=true:NoExecute
```

Expected, within about a minute: the standby segment joins the next round and training
continues. JobSet recreates only that child Job, and KAI places it on a free clique
(the cluster has four cliques). The new child Job becomes the standby. Remove the
taint afterwards: `kubectl taint node $NODE nvrx-bad-`.

**Crash a worker.** Kill the worker process in one active pod. The image has no
`pkill`, so find the process in `/proc`:

```bash
kubectl --context kind-nvrx-dev exec <active-pod> -- python3 -c '
import os, signal
for d in os.listdir("/proc"):
    if d.isdigit():
        try:
            c = open(f"/proc/{d}/cmdline").read()
        except OSError:
            continue
        if "train_stub.py" in c and "launcher" not in c:
            os.kill(int(d), signal.SIGKILL)
'
```

Expected: the launcher restarts the worker group in place (a new `cycle1` log and cycle
info file), and every worker resumes from the iteration saved in the checkpoint file.
No pod changes.

**Stop the job (exit 93).** In `jobset-colocated.yaml`, set `NVRX_STUB_PROGRESS` to
`stuck` and use a new JobSet name. Then crash a worker three or four times. The progress
tracker sees no progress, NVRx exits with code 93, and the whole JobSet fails
(`kubectl get jobset` shows `Failed`).

## What the manifest sets

- `--ft-cluster=k8s`, `--ft-segment=2` (pods per child Job) and `--nnodes=4:6`
  (active pods : all pods).
- `--ft-topology-levels=3`: ranks group nodes by the `fabric.topograph.run/tier-*`
  labels.
- The rendezvous endpoint: the first pod of the `control` child Job, through the JobSet
  headless Service.
- The logging flags: `--ft-per-cycle-applog-prefix`, `--ft-nvrx-logfile` (turns on the
  gRPC log server), `--ft-cycle-info-dir` and `--ft-checkpoint-iteration-file`, all on
  the shared volume.
- Env vars from the downward API: `NVRX_JOB_INDEX` (the `job-global-index` label),
  `NVRX_NODE_NAME`, `NVRX_JOBSET_UID`, `NVRX_JOB_RESTART_ATTEMPT` (the `job-restart-attempt`
  label) and `NVRX_GENERATION` (the JobSet `restart-attempt`
  label).
- `failurePolicy` with three rules: exit code 93 fails the JobSet; a failure of the
  `control` child Job restarts every child Job as a new generation; any other failure
  recreates that child Job only. A `podFailurePolicy` fails the child Job on exit code 93.
- Two limits: NVRx `--max-restarts` for restarts inside a generation, and JobSet
  `maxRestarts: 3` for the number of generations. When the NVRx budget runs out, the
  launchers exit with code 1, the `control` rule fires, and after 3 generations JobSet
  fails the whole JobSet.
- The annotation `kai.scheduler/staleness-grace-period: "-1s"`. Keep it on every NVRx
  JobSet, or KAI evicts healthy pods when a child Job stays pending.

## Use it on a real cluster

Change these parts. Everything else stays.

1. **Image:** use your training image with NVRx installed. Replace `train_stub.py` with
   your training command. Write the latest checkpoint iteration to the file named by
   `--ft-checkpoint-iteration-file`.
2. **Storage:** replace the `nvrx-shared` claim with a `ReadWriteMany` claim on your
   shared filesystem. Only the rendezvous host writes logs and cycle info.
3. **Shape:** set `replicas` (child Jobs), `parallelism` and `completions` (pods per
   child Job), `--ft-segment` and `--nnodes` together. `--nnodes` is the active pod
   count, then the total pod count.
4. **GPUs:** request your real GPU count, and set `--nproc-per-node`.
5. **Scheduler and queue:** the example uses KAI Scheduler with the queue
   `nvrx-queue`. Change `schedulerName`, the queue label and the topology annotations
   for your scheduler. Keep each child Job inside one NVLink domain.
6. **RBAC:** keep `rbac.yaml`. It grants only `get` on `nodes`. Ask your platform team
   if cluster-wide read access to nodes needs approval.
7. **JobSet:** you need the `RestartJob` feature gate (alpha) for
   `RestartJobAndIgnoreMaxRestarts`. See `kind/README.md` for how `setup.sh` turns it on.
8. **GB200 and IMEX:** see the untested notes in the Kubernetes integration page.

## Mark a node bad

The launcher treats a node as bad when it is cordoned, or has a new `NoSchedule` or
`NoExecute` taint. Operators and health-check tools use `mark_bad_node.sh`:

```bash
./mark_bad_node.sh --context kind-nvrx-dev <node>                 # taint: pods are evicted at once
./mark_bad_node.sh --context kind-nvrx-dev --cordon-only <node>   # cordon: pods stay
./mark_bad_node.sh --context kind-nvrx-dev --undo <node>          # reverse (add --cordon-only for a cordon)
```

- The default taint is `nvrx-bad=true:NoExecute`. It stops the pods on the node, so
  JobSet replaces the affected segment within seconds.
- A cordon does not evict running pods. The launcher sees it at its next rendezvous
  join, for example after a worker restart, and then exits so that the child Job is
  replaced. Nothing new is scheduled on the node.
- The script needs write access to nodes. `rbac-operator.yaml` grants `get` and `patch`
  on `nodes` to the group `nvrx-operators`. Change the subject for your cluster. Never
  bind it to the workload's service account.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `invalid failure policy rule name` | Rule names cannot contain hyphens. Use `noRestart`, not `no-restart`. |
| The JobSet is created, but no pods start | Check that the JobSet `RestartJob` gate is on (`kind/setup.sh` does this) and that the image is loaded. |
| All pods are evicted when one child Job stays pending | The `kai.scheduler/staleness-grace-period` annotation is missing. |
| A recreated child Job stays `Pending` | No clique has enough free healthy nodes. KAI never splits a segment across cliques. |
| The launcher exits with `NVRX_JOB_INDEX is set, so the node index needs ...` | Pass `--ft-segment` (pods per child Job). |
| `Could not read node ... from the Kubernetes API` (403) | The pod's service account lacks `get nodes`. Apply `rbac.yaml` and set `serviceAccountName: nvrx`. |

## Remove

```bash
kubectl --context kind-nvrx-dev delete jobset nvrx-demo
(cd kind && ./teardown.sh)
rm -rf kind/shared    # optional: logs and checkpoints from the runs
```
