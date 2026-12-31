# NVRx Node Collector

NICO (Node Information Collector) collects new kernel messages from each participating
node into one collated log file per cycle. It is **disabled by default**.
It does not invoke HC, run attribution, or exclude nodes.
The collector is owned by attribution (`nvidia_resiliency_ext.attribution.nico`);
the launcher supplies cycle notifications. NICO shares the node's existing log FIFO
and writer with app and launcher logs.

```bash
ft_launcher ... \
  --ft-per-cycle-applog-prefix=/shared/app/train.log \
  --ft-nvrx-logfile=/shared/launcher/nvrx.log \
  --ft-enable-node-collector=true \
  train.py
```

Set `PET_FT_ENABLE_NODE_COLLECTOR=true` to enable collection via the environment.
The command-line flag overrides this environment setting.

Only kernel messages go to `/shared/launcher/nvrx_collector_cycle<N>.log`.
A quiet cycle may have no collector file. Set `NVRX_LOG_DEBUG=1` to include
clean `NICO cycle_stats` in `/shared/launcher/nvrx_agent.log`. Application logs
stay in `/shared/app`.
Collection requires `--ft-nvrx-logfile`; it never falls back to the app directory.
That launcher-log option also enables the existing gRPC funnel unless explicitly
disabled. HC and AttrSvc do not implicitly enable collection.
NICO polls every two seconds. Multi-node collection requires the
existing gRPC log funnel. Standalone development uses the existing local file writer.

## Container access to /dev/kmsg

The workload container must expose the host's `/dev/kmsg` and allow the launcher
user to open it read-only. If the host sets
[`kernel.dmesg_restrict=1`](https://docs.kernel.org/admin-guide/sysctl/kernel.html#dmesg-restrict),
the process also needs `CAP_SYSLOG` in the host's initial user namespace.

Run this check on a compute node inside the workload container as the same user
that runs `ft_launcher`. It opens a private cursor and seeks to the end, just as
NICO does at startup, without reading or printing kernel messages.

```bash
python3 - <<'PY'
import os

fd = os.open("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK)
try:
    os.lseek(fd, 0, os.SEEK_END)
finally:
    os.close(fd)
print("NICO access OK")
PY
```

If the check fails, ask the cluster administrator to verify device visibility
and permissions for the workload.
If the device is missing, denied, or fails during collection, NICO reports
`collection_unavailable` and exits normally. It never falls back to `dmesg` snapshots or
changes host permissions. Training and recovery continue.

## Test-only polling

On dev nodes without `/dev/kmsg`, run
`python tests/fault_tolerance/func/nico_sigterm_smoke.py --test-polling --output <new-directory>`
from a source checkout. Only the test harness selects the
[dmesg reader](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/tests/attribution/unit/kernel_polling.py); there is no production
launcher flag or environment switch for it.

## Logging Architecture

```text
Control records --------------------------+
App and launcher pipes -> shared FIFO ----+--> gRPC writer --> existing leaf/root
NICO UDS -> NicoManager ------^
```

Control records keep their existing priority. All log chunks use FIFO order,
with separate destination paths. There is no NICO-specific scheduler, writer,
connection, stream, server or worker budget. A stalled writer, transport or
storage path can delay all logs, including in standalone mode.

## Lifecycle and Evidence

**Cycle boundary:** The launcher notifies NICO just before starting local workers,
not when the previous workers exit. On a restart, the cycle N log therefore
includes kernel messages from cycle N teardown and from health checks (HC) and
rendezvous for cycle N+1. Look in the cycle N file when investigating a failure
that prevented cycle N+1 from starting.

- One separate collector process per enabled launcher, started asynchronously;
  streaming reuses one file descriptor across cycles, without a follower process.
  No collector process or collector file when disabled.
- At startup the collector skips existing history by seeking its private cursor
  to the end of the kernel ring. It does not clear the ring or block workers.
- On a new cycle notification, NICO performs one final poll for the old
  cycle and sends its stats before tagging new batches with the new ID.
  The launcher routes each batch by that ID, including delayed batches.
  This boundary reflects collection order, not the exact time of the kernel event.
- **Standby limitation:** Only launchers starting workers notify NICO. If a
  previously active node goes on standby, its collector can keep writing to
  the last active cycle's file until the node rejoins or the launcher exits.
  For attribution, check node membership and event times against the cycle
  timeline. The filename alone does not establish when the node was active.
- On a terminal decision, the launcher requests NICO shutdown before publishing
  the final cycle report and stopping workers or entering the exit barrier.
  Regular restarts keep NICO running. A termination signal also requests shutdown
  before worker teardown. In either case, SIGTERM starts the collector's
  three-second grace period. No shutdown IPC command or
  three-second launcher wait is needed. Direct SIGTERM starts the same deadline;
  a signal wakeup interrupts even a long poll interval. Repeated signals
  do not extend the deadline.
- NICO does not acknowledge cycle starts. When the next cycle starts, it sends
  a standalone `cycle_stats` for the previous cycle, even if it was quiet.
  SIGTERM grace expiry or permanent reader failure triggers the same report
  for the final cycle.
- Final launcher cleanup repeats the shutdown request as an idempotent fallback.
  The receiver manages collector cleanup independently
  of the shared log writer. The launcher does not wait for either the final
  poll or stats before closing its logs.

## Log format

Kernel messages are text, one line per message. NICO prepends its hostname
and estimated UTC to the original timestamped line. NICO converts
boot-relative kernel timestamps to UTC using the node's wall-clock minus monotonic
offset sampled at cycle start. Timestamps represent event time, not collection time.
The kernel message clock can drift from the monotonic clock. Wall-clock steps during a
cycle can also skew UTC. Use the preserved kernel timestamp for local analysis.

```text
[nvl72d001-T01] [2026-12-17T18:42:31.678000Z] [1234567.123456] [seq=101] [error] NVRM: Xid ...
[nvl72d001-T02] [2026-12-17T18:42:31.789000Z] [1234567.234456] [seq=856] [warning] mlx5_core ...
```

`seq` is the original `/dev/kmsg` sequence number. Compare lines from the same
node within a single collector run. Sequence numbers reset on reboot.
A jump from 101 to 105 means records 102 through 104 are missing between those
lines, but does not identify where they were lost.

The collector file contains no JSON, lifecycle markers, or diagnostics.
Collection starts asynchronously; workers do not wait for the baseline.

## Local socket protocol

NICO and the launcher use a Unix datagram socket (`SOCK_DGRAM`). Each send
is one complete packet, at most 8 KiB in total. No length prefix
is needed. **Data is plain text; control messages are JSON.**

### Data: NICO to launcher

Each data packet starts with one ASCII cycle header followed by one or more
newline-terminated UTF-8 kernel lines. Example:

```text
cycleid=42
[nvl72d001-T01] [2026-12-17T18:42:31.678000Z] [1234567.123456] [seq=101] [error] NVRM: Xid ...
[nvl72d001-T01] [2026-12-17T18:42:31.789000Z] [1234567.234456] [seq=105] [warning] mlx5_core ...
```

The receiver uses the header to select `nvrx_collector_cycle42.log` and
account for this batch in cycle 42. The header is stripped before enqueueing
and excluded from line and byte counts. Routing never waits for stats.

### Control and diagnostics

The launcher sends only the operation and cycle number:

```json
{"operation":"start","cycle":42}
```

Only `start` advances the collector cycle. There is no end command. Shutdown uses SIGTERM.

In the reverse direction, the receiver treats a packet beginning with `{`
as a flat JSON stats object. Only stats use JSON in this direction.
These are internal socket messages. The receiver consumes them locally and
reports the previous cycle in the launcher log, never in the collector file.
There is no separate shutdown packet. The receiver observes process exit
and drains queued datagrams until the socket is empty, subject to the shutdown
deadline. Permanent reader failure triggers immediate final stats with
`collection_unavailable=1`.

Collector diagnostics never use separate datagrams. When cycle 43 starts,
the stats packet for cycle 42 might look like this:

```json
{"cycle":42,"messages_sent":128,"messages_dropped":3,"kernel_overrun":2}
```

`cycle`, `messages_sent` and `messages_dropped` are always present, even on quiet cycles.
`messages_sent` counts kernel lines accepted by the local socket, not disk writes.
`messages_dropped` is a **lower bound**: it counts the record consumed by a
boundary probe and unsent lines still buffered when the cycle closes. If `boundary_drain_limited` is set
at rollover or shutdown, NICO may also have skipped unread records in the
kernel ring. Those records are not counted, even when `messages_dropped` is zero.
Temporary deferrals and missing stats packets do not count as dropped lines.
Other counters appear only when nonzero. `kernel_overrun` and
`kernel_sequence_gap` report reader observations, not a count of lost lines;
both may describe the same loss. `boundary_drain_limited` means unread records were
found after the final poll. `stream_interrupted` marks an interrupted stream and
`collection_unavailable` indicates that collection stopped.
Launcher-generated failures (such as a failed start notification
or an absent collector) are warnings in the launcher log.

All other packets must match the data format. The receiver drops malformed
batches and rejects future or stale cycle IDs in data and stats. It warns
at most once per active cycle. `uds.invalid_packets` counts rejections since
the previous summary; a malformed packet cannot reliably identify its own cycle.

## Limits

### When evidence can be lost

NICO is **best effort**. During normal streaming, backpressure pauses reads
and leaves unread messages in the kernel ring. Delivery is not guaranteed:

- **Next cycle start:** NICO attempts a bounded final drain. If the probe finds
  unread records, it discards the remaining tail and attempts to report
  `boundary_drain_limited`. Batches already in the socket keep their cycle ID.
- **Shutdown:** Final delivery is best effort. FIFO congestion, launcher exit
  or writer closure can prevent the last batch from reaching the file.
  If the launcher closes its socket during a send, NICO exits quietly on
  `ECONNREFUSED`. Other unexpected send errors still reach stderr.
- **Kernel ring overrun:** Sustained backpressure can let the kernel overwrite
  unread messages. NICO reports a detected overrun as `kernel_overrun`.

Stats delivery is best effort. **No reported gap does not prove
complete coverage.**

### Reader and buffer limits

Each encoded line is limited to 2 KiB including hostname, timestamps, sequence,
severity and newline. Truncated lines include a `[truncated]` suffix within
that limit. The formatter counts actual bytes of the header and formatted lines.
It requests another record while the packet is below 6 KiB (8 KiB minus one maximum line),
so the next complete line always fits. An empty source ends the batch early.

Each scheduled poll sends at most one data packet. The fixed two-second interval
limits scheduled traffic to 4 KiB/s per node (about 11.7 MiB/s across 3,000 nodes).
Unused capacity does not accumulate. Stats and final polls are separate.

If the socket is full, NICO retains the packet. Retrying it uses the next
poll's data slot without reading ahead. Remaining records stay in the kernel
ring and can be overwritten. Rollover and shutdown each allow one final poll.
After that poll, NICO probes the kernel ring with one nonblocking read before
sending stats. An empty ring needs no seek. If the probe reads a record, NICO
sets `boundary_drain_limited`, counts that record in `messages_dropped` and
seeks to the tail. The seek cannot count additional skipped records.
An overrun during the probe triggers a seek and increments `kernel_overrun`.
A blocked data packet alone counts as dropped, not as unread kernel data.
Missing access, collector loss and failed notification
sends are recorded as coverage gaps, never health verdicts.
If startup fails, the receiver logs a warning and exits.
An unexpected launcher hook failure disables NICO and logs one warning directly.
An unexpected collector exit, even with status zero, marks collection unavailable
if the final failure report was lost. Uncaught child tracebacks go to the
launcher's stderr. The receiver checks for collector exit even when FIFO
congestion pauses socket reads. It reports an unexpected exit once and
keeps buffered packets for delivery when space returns, subject to shutdown.
A failed stream read records `stream_interrupted` followed by
`collection_unavailable` in the final stats. NICO does not reopen the device or
spawn a replacement collector for later cycles. The receiver drains the socket
and exits. Later cycle notifications are ignored without repeating the warning.

Streaming includes the severity name decoded from the kernel priority.
Streaming reports kernel overruns (`kernel_overrun`) and discontinuities
(`kernel_sequence_gap`). After an overrun, NICO retries immediately up to
three times to read the oldest surviving record before it is overwritten.
Each successful read resets the retry count. Four consecutive overruns end
the poll and NICO sends any lines already collected. The boundary probe never
retries. The message text uses the kernel record's first line, excluding device metadata.

Cycle start is a one-way, best-effort notification. A failed send
produces at most one notification warning per node per
cycle. A missed start is not replayed; the next cycle tries again.
If a start is missed, NICO keeps tagging batches with the last cycle it received.
A successful send does not prove the collector processed it. At DEBUG level,
a missing cycle summary means coverage is unconfirmed.

NICO retains **one serialized datagram** and its kernel line count. The slot
holds either text data (one or more lines) or JSON stats (zero lines).
The line count is local metadata, not part of the wire format. At rollover,
NICO makes a final drain attempt and counts any unsent lines as dropped
before reusing the slot for stats. The next poll retries the exact pending
bytes before reading more data. If the next boundary supersedes undelivered
stats, they do not count as dropped kernel messages.
The launcher reports `uds.stats_missing=true` for observed cycles without stats.
A quiet cycle whose stats packet is lost leaves no receiver record. This retry covers only the local socket, not
loss after the receiver accepts a packet.

Before each socket read, the NICO receiver checks the shared FIFO depth.
At 32 or more queued chunks it leaves data and stats in the socket and
rechecks every 100 ms until the FIFO drains below 32 or shutdown expires.
A full socket defers collector sends. Congestion alone does not reject a
batch. The threshold is not a capacity limit: app and launcher producers
can enqueue at any time, including between the check and the NICO enqueue.
Sustained pressure can still cause ring overruns or loss at rollover or exit.

### Launcher stats

The launcher keeps `cycle` at the top level and groups the other fields under
`nico` alongside the UDS and writer-queue counts. The receiver sets `collected_at`
at receipt, not at packet creation. Example payload after the `NICO cycle_stats` prefix (abridged):

```json
{
  "node": "nvl72d001-T01",
  "cycle": 42,
  "nico": {"messages_sent": 128, "messages_dropped": 3},
  "uds": {"messages_received": 128},
  "writer_queue": {"messages_enqueued": 126, "messages_dropped": 2, "bytes_enqueued": 32768}
}
```

- **NICO** dropped 3 lines before sending. The launcher received all 128 sent lines.
- **UDS** counts valid, routable text lines, not packets. Missing stats for observed
  cycles set `stats_missing`. Invalid packets are counted separately.
- `writer_queue` counts NICO handoffs to the shared FIFO only. In this
  example it accepted 126 lines and rejected 2 during shutdown.
  Bytes count enqueued UTF-8 text. Enqueue is not confirmation of a disk write.

The launcher logs one summary per observed cycle. If stats never arrive, the
next cycle or receiver shutdown closes the summary in the launcher log only,
with `nico: null` and `uds.stats_missing: true`.
Clean summaries use DEBUG. Missing stats, drops, coverage gaps and mismatched
sent/received counts use INFO. Zero error counters in `uds` and `writer_queue` are omitted.

If the background grace/exit wait expires,
shutdown completion is explicitly logged as unconfirmed; cleanup still proceeds.

With collection enabled, `ft_launcher` manages one `NicoManager` per node.
`PipeBasedLogsSpecs` exposes FIFO depth and enqueue operations; it does not manage NICO.
Both normal cleanup and signal-driven shutdown call its idempotent `request_shutdown()`.
The first `start_cycle()` creates a Unix datagram socket pair and starts one daemon
receiver thread. The launcher sends each cycle notification directly on its
non-blocking endpoint. The socket buffers early notifications while the receiver
spawns the collector. There is no Python command queue or control thread.
The receiver handles publication, diagnostics, draining and process cleanup.
The receiver keeps one summary, not a queue of pending cycles. If a newer
batch arrives before the old summary has stats, it reports the old stats as
missing. Job and attempt identity come from the launcher log.
The launcher sends SIGTERM directly without waiting for the receiver. If shutdown
arrives before spawn, startup is skipped. If it races with process creation,
the receiver forwards the pending signal as soon as it has a PID. Only one
forwarding attempt is made. The launcher never waits for the child or joins
the receiver. Ordinary hook errors disable NICO;
launcher `SignalException` and other control-flow exceptions still propagate.
Application-reader cleanup runs independently in `finally`.

A full socket drops the notification without retrying. Hook, notification and
SIGTERM forwarding failures log synchronously where they occur. A slow log
handler can delay these failure paths.
Reusing a cycle number under the same launcher prefix shares a file. Kernel
lines do not distinguish attempts with the same cycle number.

At the end of the three-second grace NICO attempts one final poll and sends
stats once. The receiver allows another 200 ms for delivery before bounded
process cleanup. Neither step holds up the launcher. If the shared writer
closes, the launcher exits, or the socket remains congested, final data and
stats may be lost. The collector stops if its launcher disappears.

This feature only collects evidence. Existing HC, AttrSvc lifecycle, attribution
policy and decision enforcement remain unchanged; downstream attribution can
consume the collector file separately.
