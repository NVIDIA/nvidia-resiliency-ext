Operations and troubleshooting
==============================

Cycle records and checkpoint progress
-------------------------------------

Pass ``--ft-cycle-info-dir`` to retain per-cycle records and the current-cycle
symlink. Workers receive ``NVRX_CURRENT_CYCLE_INFO``. Keep each launch attempt
or singleton generation in its own namespace so cycle numbers starting at zero
do not overwrite an older attempt. Correlate cycle, hostname, worker rank, and
PID rather than reading the latest cycle's placement as an earlier map.

Each cycle is recorded in a JSON file, ``cycle_info.<job_id>.<attempt>.<cycle>``,
and ``cycle_info.<job_id>.current`` links to the latest one. Colocated control
takes the job ID and attempt from the Slurm environment (``SLURM_ARRAY_JOB_ID`` or
``SLURM_JOB_ID``, and ``SLURM_RESTART_COUNT``); external control uses
``--ft-cycle-info-job-id`` and attempt ``0`` (see :doc:`deployment`).

The files have one writer, the cycle analyzer, a process on the control host.
The job-controller sends it each cycle's start and end: the file is written when
the cycle starts and rewritten with ``cycle_end_time`` when it ends. A record holds
the job ID, attempt, cycle number, start and end times, the cycle's log file, the
active and standby nodes, the active launchers' group ranks, and ``end_report``.
A cycle whose end the cycle analyzer did not receive from the job-controller (for
example, the job-controller was killed) keeps an empty ``cycle_end_time``, except
the last cycle: the cycle analyzer writes its own stop time there.
``cycle_end_time`` stays empty when the whole control host is killed.
``--standalone`` runs no cycle analyzer and writes no records.

Cycle end reports
^^^^^^^^^^^^^^^^^

With ``--ft-cycle-info-dir``, each launcher also reports how the cycle ended on its
node, and the cycle analyzer writes the job-wide summary to the record's
``end_report``:

* ``end_reason``: ``CycleEndReasonWorkerCompleted`` when every launcher that reported
  completed, otherwise the end reason of the first launcher that observed the end (its
  workers failed or were stopped). It is concluded from every report received, including
  those ``launcher_end_reports`` leaves out.
* ``first_detected_timestamp`` and ``first_detected_nodes``: when, and by which
  launchers, the end was first observed. ``first_detected_nodes`` lists their
  ``node_id`` values in Slurm range format (e.g. ``node[001-002]``). When
  ``NVRX_ENABLE_MULTI_LAUNCHERS_PER_NODE`` is set they keep the ``_<pid>`` suffix
  (e.g. ``node001_[1234,5678]``), so they name launchers rather than the hosts of
  ``active_nodes``.
* ``launcher_end_reports``: the reports of the 256 earliest launchers, sorted by
  detection time, leaving out launchers that only followed a peer's restart. Each has
  ``node_id`` (the short host name, as in ``active_nodes``, with ``_<pid>`` appended when
  ``NVRX_ENABLE_MULTI_LAUNCHERS_PER_NODE`` is set), ``end_reason``, ``detected_timestamp``,
  and ``exit_details`` (the failed or stopped workers, with rank monitor timeouts and
  sections). In a cycle where some launchers completed before the end
  was observed elsewhere, ``first_detected_nodes`` come after them in the list, and on
  jobs with more than 256 launchers can be left out of it.
  A launcher that followed a peer's restart but then found no progress itself, and so
  stopped recovery, is listed with ``CycleEndReasonWorkerTerminatedDueToNoProgress``.
  This can only happen in the last cycle, as that decision ends recovery. Its detection
  time is when it saw the peer's restart.

The end reasons are ``CycleEndReasonWorkerCompleted``, ``CycleEndReasonWorkerFailed``,
``CycleEndReasonWorkerTerminatedDueToPeer``,
``CycleEndReasonWorkerTerminatedByRankMonitor``,
``CycleEndReasonWorkerTerminatedByAttribution``, and
``CycleEndReasonWorkerTerminatedDueToNoProgress``.

Launchers send their end reports on their gRPC data record streams, so end reports also
need ``--ft-per-cycle-applog-prefix`` and either ``--ft-enable-log-server`` or
``--ft-nvrx-logfile``. ``--ft-nvrx-logfile`` without ``--ft-per-cycle-applog-prefix``
raises an error at startup. Without these flags no end reports are sent. The summary is best effort: it
is written at the first of: every active launcher has reported, 3 minutes after the
next cycle starts, 1 minute without a new report, or the control host stopping.
Later reports are dropped with a warning. It stays ``{}`` when no report arrived.
Detection times are comparable across nodes only up to their clock skew.

A launcher sends its end report ahead of its own queued logs, but on the same gRPC
log stream, so the report still waits behind the logs already sent: in transit, and
queued at the leaf and root log servers. Heavy worker logging therefore delays it.
While the log servers receive less than the workers write, the delay grows with
each cycle and can exceed the 3 minutes. The affected cycles are then written with
some or all of their reports missing, and reports still queued when the job ends
are lost. A cycle's ``end_report`` can also appear only minutes after the next
cycle started.

The last cycle's reports are the most exposed, because the log servers stop
shortly after the job ends: the control host keeps the rendezvous store for 3
seconds, then stops its node-agent and the log servers. With leaf log servers
(``--ft-log-aggregator-count`` greater than 1, which its automatic default selects
for large jobs), a leaf stops reading the launchers' streams as soon as it is told
to stop. What a launcher had already sent and its leaf had not read yet is
dropped: its last end report and the end of its logs. The leaf still forwards what
it had queued to the root, for up to 5 seconds more than
``--ft-log-server-graceful-shutdown-timeout``. So the last cycle's ``end_report``
lacks the reports of the launchers whose logs were more than those few seconds
behind, and stays ``{}`` when all of them were. Without leaf servers, the root
keeps reading the open streams until the launchers close them or
``--ft-log-server-graceful-shutdown-timeout`` passes.

Checkpoint progress
^^^^^^^^^^^^^^^^^^^

``--ft-checkpoint-iteration-file`` should point at the workload's **completed**
checkpoint marker, for Megatron ``latest_checkpointed_iteration.txt``. It does
not measure live optimizer iterations or async save requests. No new completed
checkpoint across several failing cycles can trigger a no-progress stop even
when workers repeatedly reach later training iterations.

The tracker seeds its baseline from a readable marker at startup. When tracking
is enabled, a missing configured marker counts as no progress for each failed
cycle, including before the first checkpoint. A readable marker containing zero
also counts as no progress. With the default threshold of three, failed cycles
0, 1, and 2 without a checkpoint cause termination before cycle 3 starts.
If a marker disappears after a checkpoint, the tracker preserves the last known
iteration while counting the failed cycle as no progress. An empty, malformed,
or otherwise unreadable marker instead skips that cycle's check without changing
the count or baseline. ``--ft-min-progress-iterations`` defaults to 1.

For recovery qualification, record detection, cleanup, rendezvous, initialization,
checkpoint restoration, and first committed optimizer-step timestamps. Process
startup alone is not recovered training. No fixed restart latency is guaranteed.

.. _ft-no-restart:

No restart: distinguishing a terminal decision from a failure
--------------------------------------------------------------

Two built-in policies report a dedicated no-restart verdict:

* an attribution ``STOP`` verdict, when ``--ft-attribution-stop-action no-restart`` is
  set (see :doc:`services`; the default ``log`` never terminates), and
* the progress tracker finding no progress across restarts
  (``--ft-max-no-progress-cycles`` / ``max_no_progress_cycles``, default ``3``).

The progress tracker reads the iteration from ``--ft-checkpoint-iteration-file``;
if no path is configured and no iterations are otherwise reported, it stays
inactive and logs a one-time warning. A configured but missing file counts as
no progress. Raise the cycle threshold, or set it to ``0`` to disable tracking,
for workloads that deliberately replay an iteration
without advancing the checkpoint -- for example Megatron-LM's rerun state machine
re-running a suspect result on different hardware to tell silent data corruption apart from
a genuine data issue. Those replays look identical to a stuck job from the outside.

Both end further InJob recovery in the current generation and report the same
``--ft-no-restart-exit-code`` (default ``93``), rather than the generic failure
code ``1``. Peers that observe the shutdown reason also use that code; delayed
peers may instead lose their store connection and exit ``1``, as described below.
The code does not itself cancel queued jobs or configure Slurm requeue behavior.
The intended singleton policy is to cancel only the current array on control-host
exit and leave queued successors eligible to start, including after ``93`` or
successful completion with ``0``. The repository's example currently also uses
``control/no_restart`` to cancel queued successors. Correcting that existing
example policy is separate from this control-host refactor.

The specific cause is recorded in the rendezvous store shutdown key as ``attribution_stop``
or ``no_progress``, and is named in the launcher logs, so the two remain distinguishable
for diagnosis without complicating the scheduler contract. With cycle end reports
enabled, the last cycle's record also names it. After an attribution stop, every
launcher reports ``CycleEndReasonWorkerTerminatedByAttribution``, including when the
job-controller latched the verdict. After a no-progress stop, the launchers that
found no progress report ``CycleEndReasonWorkerTerminatedDueToNoProgress``, whether
they observed the failure or followed a peer's restart, and those that only followed
another launcher's no-progress stop report ``CycleEndReasonWorkerTerminatedDueToPeer``.
Each launcher counts only the cycles it ran workers in, so a hot spare that took over
after a failure has a lower count. When it observes the next failure it can request a
restart, and a peer that reaches the limit while following that restart stops recovery
instead: the record then lists the peer's no-progress report alongside the failure (see
``launcher_end_reports`` above).

Running out of restarts is deliberately *not* one of these cases. Exhausting
``--max-restarts`` means this launcher used up its retry budget, not that the job is
unrecoverable, so it still exits ``1`` and leaves requeueing to your scheduler policy.
The distinction is the cause: ``93`` identifies an explicit attribution or
no-progress decision, while ``1`` identifies exhaustion of the ordinary retry
budget. Both stop InJob recovery in the current generation.

* CLI:

  - ``--ft-no-restart-exit-code <CODE>`` (alias: ``--ft_no_restart_exit_code``),
    default ``93``

Note that SLURM reports the maximum exit code across tasks and that ``sacct`` derived exit
codes are lossy, so treat this as a best-effort signal.

Nodes other than the one that made the decision read the reason from the rendezvous store,
so the store must outlive them. Both the store-host launcher and ``job-controller`` hold it
open for a few seconds after shutting down, but a node that has not read the key by then
exits ``1`` rather than the no-restart code. The job still stops either way.

The separate job-controller also continues enforcing attribution STOP while a
node-agent waits in the success exit barrier. Until graceful rendezvous shutdown
is recorded, a STOP can produce ``93`` after local workers have succeeded and
can stop peers that are still finishing. This accepted change from embedded
control, together with differing peer exit codes, is described in
:doc:`deployment`. Cycle end reports give each launcher's end reason when peer exit
codes differ. A STOP during the exit barrier is not shown in the end reports of
launchers already in the barrier, which have reported completion; peers still
running workers report it.


GPU Memory Reclaim
------------------

When ``--max-restarts`` is specified, ``ft_launcher`` can optionally wait for GPU memory to be
released before starting new workers after a restart. This helps ensure that GPU memory from
terminated workers has been fully reclaimed before starting new processes.

This feature is controlled by three parameters:

* ``--ft-gpu-memory-reclaim-timeout`` (default: 50.0 seconds)
  Timeout for waiting for GPU memory to drop below the tolerance threshold. Set to 0 to disable the feature.

* ``--ft-gpu-memory-tolerance-mb`` (default: 512.0 MB)
  Maximum allowed GPU memory usage. The launcher waits until GPU memory drops below this threshold.

* ``--ft-gpu-memory-poll-interval`` (default: 2.0 seconds)
  Poll interval for checking GPU memory usage during the reclaim process.

On restarts, the launcher periodically checks GPU memory usage and waits until it drops below
the tolerance threshold or the timeout is reached. Memory statistics for each GPU are collected
and logged after the reclaim process completes. If the timeout is reached, an error is logged but the
restart proceeds as a best effort.

Per-cycle logging and gRPC log aggregation
--------------------------------------------

When using consolidated per-cycle application logs (for example via ``--ft-per-cycle-applog-prefix``)
with optional gRPC log funneling (``--ft-enable-log-server``), worker and launcher output can be
merged through pipes and streamed to one or more aggregators on the rendezvous host before a single
writer appends to shared storage (for example Lustre).

Two write paths are possible:

* **With log funneling** (``--ft-enable-log-server``, enabled automatically when
  ``--ft-nvrx-logfile`` is set): every node streams to an aggregator on the rendezvous host and
  a *single* process writes the shared file. No cross-client write guarantees are needed, so
  this works on any shared filesystem and is the recommended deployment for multi-node jobs.
* **Without log funneling** (direct write): every node opens the same
  ``<prefix>_cycleN.log`` and appends to it with ``O_APPEND``. This is a multi-writer
  deployment and is not recommended on any filesystem. On Lustre the appends are atomic, but
  all nodes serialise on the same extent lock, so it does not scale. On NFS- and VAST-style
  storage the append is not atomic across clients at all, so concurrent appends can interleave
  or be lost and nothing reports an error.

.. important::

   **Use log funneling for multi-node jobs.** The recommended configuration is to pass
   ``--ft-nvrx-logfile`` alongside ``--ft-per-cycle-applog-prefix``; that enables
   ``--ft-enable-log-server`` automatically. Setting ``--ft-per-cycle-applog-prefix`` on its own
   leaves the log server off and selects multi-writer direct append, which is not a supported
   multi-node deployment. If you use neither option, worker and launcher output go to
   stdout/stderr and are captured by ``srun --output`` / ``--error`` as usual.

.. important::

   **Best-effort semantics.** Per-cycle gRPC log aggregation is best-effort. Logs around failure
   and restart may be incomplete; crash stack traces are not guaranteed to appear there. For
   critical diagnostics, use rank monitor logs (launcher log) for failure/timeout correlation and
   OS-level core dumps for reliable crash post-mortem. Do not assume aggregated logs are complete
   or reliable.

Control-host process logs
-------------------------

The control-host supervisor writes its own logs and the stdout/stderr of
``job-controller``, managed attribution, and the gRPC root/leaf processes into one
control log. For example, ``--ft-nvrx-logfile /lustre/job/nvrx.log`` produces:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Contents
   * - ``nvrx.log``
     - Supervisor, control, managed attribution, and gRPC servers' own logs;
       written locally by one writer, independently of the gRPC path.
   * - ``nvrx_agent.log``
     - Node-agents and rank monitors on all nodes, including the control-host agent;
       uses the existing compute gRPC path.

The configured path is used exactly for the control log. No extra launcher
option is required. For the shared agent log, a trailing ``.log`` is replaced
with ``_agent.log``; otherwise ``_agent.log`` is appended. Without
``--ft-nvrx-logfile``, these process logs go to the original console stream.
Existing file-name headers are retained, with no extra component field.
The supervisor does not create separate attribution, root, or leaf log files.
This also applies to an external CPU host using ``--ft-control-only``; compute
logs still arrive through gRPC from the GPU nodes. Aggregators' own logs always
use the supervisor's local capture; there is no separate root/leaf file path or
process-log prefix option. ``--standalone`` is for single-node development and
does not start gRPC aggregation. Its configured application and launcher logs
are written locally; the embedded agent uses the derived ``*_agent.log`` and
there is no separate supervisor control log. Tools that previously read
node-agent or rank-monitor messages from the configured path should now read
the derived agent file.

A reader thread drains each process pipe and a separate writer appends to the
control log. Process exit codes determine completion and failure; no lifecycle
channel or log parsing is used for supervision. During cleanup, the node agent
has its worker termination allowance plus 15 seconds for cleanup and log draining
before the gRPC servers stop. The local writer remains
alive until control-service and aggregator logs have drained.
Capture is best effort: the implementation limits pending log memory and falls
back to original stderr on write failure. Overflow uses stderr when it supports
nonblocking writes; otherwise excess chunks are dropped. A blocked console can
also lose fallback data. File writes never run in the supervision loop; shutdown
has a finite drain deadline.

Workload control and diagnosis
------------------------------

``RankMonitorClient.send_workload_control_request()`` lets a workload request
that the launcher stop restarting or exclude a node from subsequent attempts.
It does not release or cancel scheduler allocations. Coordinate the application
error path rather than continuing with potentially corrupted optimizer state.

When diagnosing a failed cycle:

* Inspect its application log, launcher/monitor log, and cycle rank map together.
* Distinguish an original timeout/crash from NCCL/TCPStore shutdown cascades.
* Check completed checkpoint progress and restored iteration, not just process
  liveness. Before the first checkpoint, progress can legitimately be unknown.
* For suspected host OOM or hardware failure, collect compute-node kernel/Xid/ECC
  evidence where available. Passing a later health check does not establish that
  the original node was healthy.
* Use :doc:`timeout_dump` for optional bounded stack capture on selected
  section timeouts. Heartbeat/out-of-section timeouts do not trigger those captures.

For shared multi-node logs, configure both the application prefix and launcher
log path so funneling is enabled. The standalone examples in :doc:`services`
include the application and launcher log routes alongside attribution options.
