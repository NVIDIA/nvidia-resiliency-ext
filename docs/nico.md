# NVRx Node Collector

NICO (Node Information Collector) collects new kernel messages from each participating
node into one collated log file per cycle. It is **disabled by default**.
It does not invoke HC, run attribution, or exclude nodes.
The collector is owned by attribution (`nvidia_resiliency_ext.attribution.nico`);
the launcher supplies cycle notifications. NICO has a separate bounded queue
and shares the node's existing gRPC writer with app and launcher logs.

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
A quiet cycle may have no collector file. Look for `NICO cycle_stats` and
collection warnings in `/shared/launcher/nvrx_agent.log`. Application logs
stay in `/shared/app`.
Collection requires `--ft-nvrx-logfile`; it never falls back to the app directory.
That launcher-log option also enables the existing gRPC funnel unless explicitly
disabled. HC and AttrSvc do not implicitly enable collection.
Collection opens a persistent read-only, nonblocking `/dev/kmsg` cursor.
If the device is missing, denied, or fails during collection, NICO reports
`collection_unavailable` and exits normally. It never switches to polling or
changes host permissions. Training and recovery continue.
NICO polls every two seconds. Multi-node collection requires the
existing gRPC log funnel. Standalone development uses a dedicated local collector log writer.

### Test-only polling

On dev nodes without `/dev/kmsg`, run
`python tests/fault_tolerance/func/nico_sigterm_smoke.py --test-polling --output <new-directory>`
from a source checkout. Only the test harness selects the
[dmesg reader](../tests/attribution/unit/kernel_polling.py); there is no production
launcher flag or environment switch for it.

## Logging Architecture

```text
Control records ------------------+
App and launcher pipes -> queue --+--> one gRPC writer --> existing leaf/root
NICO UDS -> nico_to_writer_queue -+
```

Control records have first priority. App and launcher chunks normally go next.
When both queues stay busy, the writer allows one NICO chunk after 64 regular
chunks. It never waits for a NICO item, though a dequeue can briefly contend
for the standard queue mutex. It ignores NICO backlog during app shutdown.
An idle writer can take up to one queue poll to notice kernel data.

There is no extra gRPC connection, stream, server or worker budget for NICO.
Once submitted, a NICO chunk cannot be preempted: transport, server and storage
stalls can delay both kinds of logs. Standalone mode keeps a separate local
NICO writer so file opens and writes stay off the application writer.

## Lifecycle and Evidence

- One separate collector process per enabled launcher, started asynchronously;
  streaming reuses one file descriptor across cycles, without a follower process.
  No collector process or collector file when disabled.
- At startup the collector skips existing history by seeking its private cursor
  to the end of the kernel ring. It does not clear the ring. The boundary is
  local to the collector, not an exact launcher or wall-clock timestamp.
  Workers do not wait for the baseline. The collector adds estimated UTC,
  but record order, not timestamp or text equality, determines cycle membership.
- Teardown and recovery messages stay in the current file
  until the next cycle start or shutdown. Only a new start rotates files:
  NICO attempts one final poll for the old cycle and sends its stats. The next
  cycle continues from the same open descriptor, without replaying history.
- Any signal that triggers worker shutdown makes the launcher send SIGTERM
  to the collector PID. This starts a three-second grace period for collection
  during worker teardown. No shutdown IPC command or
  three-second launcher wait is needed. Direct SIGTERM starts the same deadline;
  a signal wakeup interrupts even a long poll interval. Repeated signals
  do not extend the deadline.
- NICO does not acknowledge cycle starts. When the next cycle starts, it sends
  a standalone `cycle_stats` for the previous cycle, even if it was quiet.
  SIGTERM grace expiry or permanent reader failure triggers the same report
  for the final cycle.
- On normal exit the collector stays alive through
  existing launcher finalization, including the store-host wait, until the log
  writer's cleanup owns collector closure. This adds no blocking drain wait and
  cannot guarantee a full grace on nodes whose existing cleanup finishes sooner.
  Normal completion and exhausted restart limits use this same finalization;
  no externally delivered signal is required to close NICO. The launcher
  sends SIGTERM to the collector PID as well; there is no separate stop command.
  The receiver thread allows the remaining three-second grace plus a bounded
  exit allowance, then terminates only the collector process if needed. An
  earlier SIGTERM deadline is reused, not extended. The launcher never joins
  this cleanup; its own exit/writer closure can still cut evidence delivery short.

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
node and boot (see the launcher summary's `boot_id`), not adjacent lines from different nodes.
A jump from 101 to 105 means records 102 through 104 are missing between those
lines, but does not identify where they were lost.

The collector file contains no JSON, lifecycle markers, or diagnostics.
Collection starts asynchronously; workers do not wait for the baseline.

## Local socket protocol

NICO and the launcher use a Unix datagram socket (`SOCK_DGRAM`). Each send
is one complete packet, at most 8 KiB including the header. No length prefix
is needed. **Data is plain text; control messages are JSON.**

### Data: NICO to launcher

Each data packet starts with `cycleid=<n>\n` followed by one
or more newline-terminated UTF-8 lines. The cycle ID is unsigned decimal
(1 to 20 digits, no leading zeros except `0`). Example of one datagram:

```text
cycleid=42
[nvl72d001-T01] [2026-12-17T18:42:31.678000Z] [1234567.123456] [seq=101] [error] NVRM: Xid ...
[nvl72d001-T01] [2026-12-17T18:42:31.789000Z] [1234567.234456] [seq=105] [warning] mlx5_core ...
```

The line breaks are literal LF bytes, not JSON escapes. The receiver strips
the first line, looks up the current or immediately previous cycle's file,
and queues the remaining text unchanged. Only the two hostname-prefixed
lines in this example reach `nvrx_collector_cycle42.log`.

### Control and diagnostics

The launcher sends only the operation and cycle number:

```json
{"operation":"start","cycle":42}
```

Only `start` rotates files. There is no end command. Shutdown uses SIGTERM.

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
data and unknown or stale cycle IDs without guessing a destination. It warns
at most once per active cycle. `uds.invalid_packets` counts rejections since
the previous summary; a malformed packet cannot reliably identify its own cycle.

## Limits

### When evidence can be lost

NICO is **best effort**. During normal streaming, backpressure pauses reads
and leaves unread messages in the kernel ring. Delivery is not guaranteed:

- **Next cycle start:** NICO attempts a bounded final drain. If the probe finds
  unread records, it discards the remaining tail and attempts to report
  `boundary_drain_limited`. The receiver no longer waits for queue space for
  the previous cycle, so late batches can be dropped if the queue is full.
- **Shutdown:** Final delivery is best effort. A full queue, launcher exit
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
that limit. The formatter counts actual bytes starting with the cycle header.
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
launcher's stderr. A stuck publisher can prevent gap delivery.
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
A failed start send also invalidates the previous file at the receiver.
A successful send does not prove the collector processed it. Treat a missing
cycle summary as incomplete evidence, not as a quiet kernel.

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

At 32 queued NICO chunks (at most 256 KiB of payload), the receiver holds the current
batch and waits for writer space instead of draining the socket.
A full socket pauses data reads until the next poll without
blocking launcher notifications or app logs. The wait ends on cycle replacement or shutdown grace expiry.
Every `nico_to_writer_queue` item is capped
at 8 KiB. Only kernel data enters this queue. Application logs use their
own queue. These limits do not include gRPC buffering.

### Launcher stats

The launcher keeps `cycle` at the top level and groups the other fields under
`nico` alongside the UDS and writer-queue counts. The receiver adds `boot_id`
from the local host and `collected_at` at receipt, not at packet creation. Example payload after the `NICO cycle_stats` prefix (abridged):

```json
{
  "node": "nvl72d001-T01",
  "cycle": 42,
  "nico": {"messages_sent": 128, "messages_dropped": 3},
  "uds": {"messages_received": 128},
  "nico_to_writer_queue": {"messages_enqueued": 126, "messages_dropped": 2, "bytes_enqueued": 32768}
}
```

- **NICO** dropped 3 lines before sending. The launcher received all 128 sent lines.
- **UDS** counts valid, routable text lines, not packets. Missing stats for observed
  cycles set `stats_missing`. Invalid packets are counted separately.
- `nico_to_writer_queue` accepted 126 lines and dropped 2 on rejection or shutdown.
  Bytes count enqueued UTF-8 text without the routing header. Enqueue is not confirmation of a disk write.

The launcher logs one summary per observed cycle. If stats never arrive, the
next cycle or receiver shutdown closes the summary in the launcher log only,
with `nico: null` and `uds.stats_missing: true`.
Clean summaries use INFO; missing markers, drops, coverage gaps and mismatched
sent/received counts use WARNING. Zero error counters in `uds` and `nico_to_writer_queue` are omitted.

If the background grace/exit wait expires,
shutdown completion is explicitly logged as unconfirmed; cleanup still proceeds.

With collection enabled, `ft_launcher` manages one `NicoManager` per node.
`PipeBasedLogsSpecs` only supplies the writer factory; it does not manage NICO.
Both normal cleanup and signal-driven shutdown call its idempotent `request_shutdown()`.
The first `start_cycle()` creates a Unix datagram socket pair and starts one daemon
receiver thread. The launcher sends each cycle notification directly on its
non-blocking endpoint. The socket buffers early notifications while the receiver
spawns the collector. There is no Python command queue or control thread.
The receiver handles publication, diagnostics, draining and process cleanup.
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
During fast restarts the immediately preceding cycle can still publish its tail
to its own file. Older cycles are rejected. Reusing a cycle
number under the same launcher prefix shares a file; the data stream does not
distinguish attempts with the same cycle number. Final shutdown keeps the publisher open
while the background collector drains, but process exit can still cut it short.
Shutdown skips count as dropped lines, not confirmed handoffs.
Three seconds after SIGTERM, NICO attempts a final bounded drain, sends
stats once, and exits. There is no separate retry window. The receiver
can accept final data during its 200 ms cleanup allowance if queue space
is already available. Neither step holds up the launcher.

The three-second grace is a best-effort background window, not an exit barrier or a
disk-flush guarantee. The writer belongs to the launcher process: if it closes
the transport or exits before grace expires, collection is cut short and any
known backlog is reported in the final stats. SIGKILL can end it abruptly.
Final cleanup only requests background closure; it does not wait for NICO.
Even a final marker may be lost; absence means partial evidence, not health.
Keeping collection alive after launcher exit would
require separate writer ownership, which this feature does not add.

The collector stops if its launcher
disappears. Missing cycle stats mean partial evidence.

This feature only collects evidence. Existing HC, AttrSvc lifecycle, attribution
policy and decision enforcement remain unchanged; downstream attribution can
consume the collector file separately.
