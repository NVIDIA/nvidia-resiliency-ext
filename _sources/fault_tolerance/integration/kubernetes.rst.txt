Kubernetes
==========

NVRx InJob restart runs on Kubernetes with the same launcher as on Slurm. Use
``--ft-cluster k8s`` and deploy the workload as a
`JobSet <https://jobset.sigs.k8s.io/>`_. The tested example is in
``examples/fault_tolerance/deployment/k8s``. It runs on a local
`kind <https://kind.sigs.k8s.io/>`_ cluster with fake GPUs.

How it maps to Slurm
--------------------

.. list-table::
   :header-rows: 1

   * - Slurm
     - Kubernetes
   * - Job array task (one segment)
     - Child Job of a JobSet (one segment)
   * - Hot spare task
     - Extra child Job. Its pods join the rendezvous and wait as standby.
   * - ``--kill-on-bad-exit``
     - The Job controller ends the other pods of a child Job when one pod fails.
   * - Scheduler requeues or chains the next job
     - JobSet recreates only the failed child Job.
   * - Segment health file
     - Node check: the node is cordoned or has a new taint.
   * - Shared Lustre path
     - A ``ReadWriteMany`` volume that every pod mounts.

Run the rendezvous host on the first pod of a child Job named ``control``. Make
``control`` its own replicated job, listed first in the JobSet, with the same pod
template as the other segments (use a YAML anchor to avoid copying it). It is a
segment like the others. It has its own name only so that a failure policy rule can
match it, because a rule cannot pick one child Job inside a replicated job. Point
``--rdzv-endpoint`` at it through the JobSet headless Service, for example
``<jobset>-control-0-0.<jobset>:29400``. Set ``--ft-segment`` to the number of pods
in one child Job, and ``--nnodes`` to ``<active pods>:<all pods>``.

Required pod settings
---------------------

The launcher reads these environment variables.

.. list-table::
   :header-rows: 1

   * - Variable
     - Source
   * - ``JOB_COMPLETION_INDEX``
     - Set by Kubernetes for Indexed Jobs.
   * - ``NVRX_JOB_INDEX``
     - Downward API: label ``jobset.sigs.k8s.io/job-global-index``. This index counts
       child Jobs across all replicated jobs. The label ``job-index`` restarts at 0
       in each replicated job, so it would repeat.
   * - ``NVRX_JOB_RESTART_ATTEMPT``
     - Downward API: label ``jobset.sigs.k8s.io/job-restart-attempt``. It counts how
       often this child Job was recreated. NVRx joins it to the job index to form the
       replacement group id, so the pods that replace a failed child Job are not
       dropped with the group that failed a health check.
   * - ``NVRX_NODE_NAME``
     - Downward API: ``spec.nodeName``.
   * - ``NVRX_JOBSET_UID``
     - Downward API: label ``jobset.sigs.k8s.io/jobset-uid``. NVRx uses it as the
       job id. It differs between runs, even when the JobSet name is reused.

The node index is ``NVRX_JOB_INDEX * <pods per child Job> + JOB_COMPLETION_INDEX``.

Failure handling
----------------

.. list-table::
   :header-rows: 1

   * - Event
     - What happens
   * - A worker process fails
     - The launcher restarts the worker group in place. No pod changes.
   * - A pod of a segment exits with a non-zero code, or its node is lost
     - The child Job fails. JobSet recreates that child Job only, and the scheduler
       places it on a healthy segment. A standby segment replaces it in the
       meantime. The other segments keep running.
   * - A pod of the ``control`` job exits with a non-zero code, or its node is lost
     - The rendezvous host is gone, so every launcher exits. JobSet recreates all
       child Jobs together and increments the JobSet counter
       ``jobset.sigs.k8s.io/restart-attempt``. This is a new generation. On Slurm
       the same event ends the job array and the next job in the chain starts.
   * - A launcher receives SIGTERM (eviction or delete)
     - It exits with code ``128 + 15``, so the pod counts as failed. On Slurm a
       signal after a clean stop exits 0; on Kubernetes that would hide the lost
       node.
   * - NVRx decides not to restart (exit code 93)
     - The pod failure policy fails the child Job, and the JobSet failure policy
       fails the whole JobSet.

Set these on the JobSet:

* ``failurePolicy`` with three rules, in this order. The first match wins.

  #. ``FailJobSet`` for the pod failure policy reason (exit code 93).
  #. ``RestartJobSet`` with ``targetReplicatedJobs: [control]``.
  #. ``RestartJobAndIgnoreMaxRestarts`` for everything else.

  Rule 3 matches every failure, so JobSet never falls back to its default action,
  which restarts the whole JobSet. The ``RestartJob`` action in rule 3 needs the
  JobSet ``RestartJob`` feature gate (alpha).
* Set ``maxRestarts`` to the number of generations you allow. Two limits apply, like
  a Slurm job plus the length of its chain:

  * The NVRx ``--max-restarts`` option limits restarts inside one generation. A new
    generation has a new rendezvous store and starts with a fresh budget. When the
    budget runs out, every launcher exits with code 1. This is not exit code 93,
    because NVRx leaves the retry policy to the scheduler.
  * The JobSet ``maxRestarts`` limits the generations. Rule 2 counts toward it. Without
    it, a job that keeps failing would restart forever. When it is reached, JobSet fails
    the whole JobSet. Replacing one segment (rule 3) does not count toward it.
* On the child Job, ``backoffLimit: 0`` and a ``podFailurePolicy`` that fails the
  Job on exit code 93.
* ``restartPolicy: Never`` and a short ``terminationGracePeriodSeconds``.

KAI Scheduler needs the JobSet annotation
``kai.scheduler/staleness-grace-period: "-1s"``. Without it, KAI evicts every pod of
the JobSet when one child Job stays pending for more than 60 seconds.

Node health check
-----------------

Before each rendezvous join, the launcher checks its node. The node is bad if it is
cordoned, or if it has a ``NoSchedule`` or ``NoExecute`` taint that it did not have
when the launcher started. Permanent taints that the pod tolerates, such as a GPU
taint, are ignored. If the Kubernetes API is not reachable, the node counts as
healthy.

The check always runs on Kubernetes. The option ``--ft-segment-health-check-dir``
applies to Slurm only and has no effect here.

An operator or health-check tool marks a node bad by cordoning it or adding a taint.
Workload pods need no permission to do this.

Permissions
-----------

The launcher reads its own node through the pod's service account. It needs one
read-only permission, ``get`` on ``nodes``. Nodes are cluster-scoped, so this is a
``ClusterRole``. See ``rbac.yaml`` in the example. The pods need no other rights: no
``delete pods``, no taint rights, no write access.

The call uses the standard in-cluster settings: the service account token and CA file
under ``/var/run/secrets/kubernetes.io/serviceaccount/`` and the
``KUBERNETES_SERVICE_HOST`` and ``KUBERNETES_SERVICE_PORT`` variables. Do not set
``automountServiceAccountToken: false``.

Topology-aware ranks
--------------------

Pass ``--ft-topology-levels N`` to group neighbouring nodes under the same switches.
The launcher reads the labels ``fabric.topograph.run/tier-<N-1>`` to
``fabric.topograph.run/tier-0`` from its node (``tier-0`` is the level nearest the
node) and puts a hash of each value in the high bits of the node rank. Use
``--ft-topology-labels`` to name other labels. If you pass labels, every node must
have all of them. The NVLink domain id comes from the label
``nvidia.com/gpu.clique`` (change it with ``--ft-domain-label``).

Logs, cycle info and progress
-----------------------------

Use the same logging options as on Slurm, with paths on the shared volume:

.. code-block:: text

   --ft-per-cycle-applog-prefix=/shared/nvrx/<run>/gen-<n>/logs/<name>.log
   --ft-nvrx-logfile=/shared/nvrx/<run>/gen-<n>/logs/nvrx.log
   --ft-cycle-info-dir=/shared/nvrx/<run>/gen-<n>/cycle_infos
   --ft-checkpoint-iteration-file=/shared/nvrx/<run>/checkpoints/latest_checkpointed_iteration.txt

``--ft-nvrx-logfile`` turns on the gRPC log server. Every pod streams its logs to the
rendezvous host, which is the only writer of these files.

Build the paths from two values that JobSet puts on every pod as labels. Pass them to
the container with the downward API (no extra permissions needed). Both are the same
in every pod:

* ``<run>`` is the JobSet name plus the JobSet UID. The UID keeps a new run, even with
  the same JobSet name, out of an old directory.
* ``<n>`` is the label ``jobset.sigs.k8s.io/restart-attempt``, the JobSet restart
  counter. It grows only when the ``control`` job fails and JobSet recreates every
  child Job inside the same JobSet. The UID does not change, so ``<n>`` separates the
  generations. This plays the role of the next job array in a Slurm chain. Do not use
  the label ``job-restart-attempt``: it counts restarts of one child Job, so it differs
  between pods.

Logs and cycle info go in ``gen-<n>``. The checkpoint files stay in ``<run>``, so a new
generation resumes from them. The checkpoint iteration file feeds the progress tracker, which stops the job with exit code 93 when restarts
make no progress.

Multi-node NVLink (IMEX), not yet tested
----------------------------------------

.. warning::

   This section comes from reading the NVIDIA DRA driver and KAI Scheduler sources
   and documentation. Nobody has run it on a GB200 cluster with NVRx. The kind example
   does not cover it, because fake GPUs have no IMEX.

On GB200 NVL72 systems, pods that talk over NVLink need an IMEX domain. On Kubernetes
the NVIDIA DRA driver for GPUs provides it through the ``ComputeDomain`` resource
(``resource.nvidia.com/v1beta1``). DRA is Dynamic Resource Allocation, the Kubernetes
API for requesting devices through resource claims.

What the driver documents:

* A ``ComputeDomain`` makes the controller start IMEX daemons on the nodes that run
  the claiming pods, and create a ``ResourceClaimTemplate``. With ``spec.numNodes: 0``
  (the recommended value), each pod starts as soon as its own node's daemon is up.
* A pod claims the IMEX channel with ``resourceClaims`` (``resourceClaimTemplateName``)
  and ``resources.claims`` on the container.
* The driver does not pin pods to one NVLink clique. Pods of one ``ComputeDomain``
  that land in different cliques get separate IMEX domains. Constrain the placement
  yourself, for example with a KAI topology level on ``nvidia.com/gpu.clique``.
* KAI needs its ``DynamicResourceAllocation`` feature gate on, for the scheduler and
  the binder.
* A ``ComputeDomain`` outlives its pods. The daemon stays on a node until the last
  claim is released.

Open questions for NVRx. Test each one before relying on it:

* Whether to create one ``ComputeDomain`` per child Job, so that each segment has its
  own IMEX domain. JobSet does not create ``ComputeDomain`` objects, so a Helm chart or
  an operator would have to.
* Whether a replaced child Job can reuse the previous ``ComputeDomain``, or needs a
  new one.
* Whether KAI topology constraints work together with DRA resource claims.
* What the default elastic mode does when a node of the domain fails.
* The daemon start-up time. The driver allows up to 20 minutes, so size
  ``--rdzv-conf join_timeout`` and ``store_connect_wait_seconds`` to fit.
