# Invariants

Single source of truth for invariants. Design files cite IDs and do not redefine them.
Do not redefine on design notes, cite them by their IDs instead.

## Legend
- `IMPLY`: inferred from the current design. Treat as a hypothesis until verified.
- `CONFLICT`: two recorded statements disagree, or one statement is ambiguous in a way that changes behavior. Details in [open-issues.md](open-issues.md).

## Index
MEM (arena, node metadata) · SYNC (lock-free structures, threading) · RCL (reclamation) · VEC (vectors, index) · SYS (process, boundary) · CTL (control plane)

## MEM: Arena and node metadata

| ID | Statement | Why |
| -- | --------- | --- |
| MEM-01 | Each node has one 64-bit control block: node state (2 bits), seqlock version (4), eviction state (1), payload length (21), virtual offset (36). | Keeps the metadata that must be observed together inside one atomically accessible word. |
| MEM-02 | Node state, version and virtual offset are read from one atomic load of the node control word. | Separate loads could combine fields from different node generations. |
| MEM-03 | A payload is at most 2^21 - 1 bytes (2,097,151). | A longer length cannot be encoded in the 21-bit field; truncation would silently corrupt the entry. Rejection must happen before the write. |
| MEM-04 | A payload write requires a bounds-checked node ID and a node in PENDING before any byte is committed. | Prevents out-of-bounds writes and writes into a node the writer does not own. |
| MEM-05 | The cache set path is acquire, commit payload, publish. A node is never visible before its payload is complete. | A visible node with a partial payload would serve corrupted responses. |
| MEM-06 | Publication uses at least release ordering, and the reader's snapshot load uses at least acquire. | MEM-05 is a source-order statement; without a happens-before edge the compiler or CPU doesn't have to preserve it across threads. |
| MEM-07 | A payload may cross the end of the ring buffer. Every reader and writer uses a two-phase copy (tail chunk, then head chunk). | The buffer is not contiguous at the wrap point; a linear copy runs past the end. |

## SYNC: Lock-free structures and threading

| ID | Statement | Why |
| -- | --------- | --- |
| SYNC-01 | Shared concurrent data structures are lock-free: Treiber-stack free-list, MPSC ring buffer, seqlock-based torn-read detection. | Avoids lock contention and lock-holder preemption. |
| SYNC-02 | Treiber-stack free-list uses tagged pointers | A pop/push/pop interleaving could otherwise make a stale CAS succeed and corrupt the list. |
| SYNC-04 | L0 has multiple producers (workers that missed and hold an acquired node) and exactly one consumer (the compaction job). | The MPSC protocol is only correct with a single consumer. |
| SYNC-05 | The seqlock version changes only when a node is acquired. It is the sole signal of torn or stale reads. | Gives readers one unambiguous generation marker. |
| SYNC-06 | One background worker thread runs compaction, reassignment and shadow recalibration one at a time, in a fixed, closed cyclic order. | Removes cross-layer races between maintenance jobs. |
| SYNC-07 | The gRPC sync server has a fixed number of worker threads (min pollers = max pollers); each obtains a unique ID from a Treiber-stack free-list and uses it for hazard-table indexing. | The hazard table is indexed directly by per-thread ID; two threads sharing a slot could overwrite each other's protection. |
| SYNC-09 | Any thread that reads payloads must own a hazard slot. | GC only consults the hazard table; an unregistered reader is invisible to it. |

## RCL: Reclamation

| ID | Statement | Why |
| -- | --------- | --- |
| RCL-01 | GC may CAS a node to DEAD at any time. | Marking DEAD is logical deletion; physical reuse is guarded separately (RCL-02). |
| RCL-02 | Releasing the node ID to the free-list and advancing the ring read tail form one atomic-in-effect step, gated by a hazard-table check, never split across GC iterations. | Splitting them let a reader's payload region be reclaimed while the node ID was already recycled. |
| RCL-03 | A node ID is never back in circulation while its payload region is still readable. | A new owner would mutate metadata that an in-flight read still depends on. |
| RCL-04 | A blocked hazard-guarded reclaim is retried as exactly one of: offset mismatch (rescue orphan; no node ID release) or state DEAD (deferred eviction; always releases the node ID). This holds for COLD eviction, forced eviction and rescue. | Releasing an ID for a rescue orphan would free a node that is still live. |
| RCL-05 | The GC traversal cursor never revisits a physical slot after its node ID has been recycled. | A revisit would apply stale eviction logic to a new owner. |
| RCL-06 | The payload read performs publish hazard, revalidate, copy, post-check, clear, all internally. | One owner for the protocol means no caller can skip or reorder a step. |
| RCL-07 | Post-copy validation compares the version only, never node state. | A CAS to DEAD by GC can land mid-read and does not indicate corruption. |
| RCL-09 | Stale PENDING nodes are swept across the full arena, not only to any tier. |
| RCL-10 | A successful payload read promotes eviction state from COLD to HOT using CAS. | Approximates LRU / CLOCK. |

## VEC: Vectors and index

| ID | Statement | Why |
| -- | --------- | --- |
| VEC-01 | Every stored and query vector is L2-normalized. | Cosine similarity is a bare dot product. |
| VEC-02 | Compaction never blocks the search path. | Maintenance must not add stalls to lookups. |
| VEC-03 | New centroids are built in the background and published by an atomic pointer swap. | Searches must never see a half-updated centroid set. |
| VEC-04 | The previous centroid buffer is not reused while any search may still read it. | An atomic swap gives safe publication, not safe reclamation. The mechanism (grace period?) needs verification: OI-04. |

## SYS: Process and trust boundary

| ID | Statement | Why |
| -- | --------- | --- |
| SYS-01 | Engine re-validates every semantic invariant of its inputs, regardless of Gateway-side validation. | No trust across the process boundary; avoid gRPC edge cases. |
| SYS-02 | Star topology: Supervisor forks Gateway and Engine as siblings. |
| SYS-03 | Graceful shutdown and unexpected child death tear down the data plane in deterministic order (Gateway before Engine) with bounded timeouts and no zombies; abrupt daemon death (SIGKILL/OOM) triggers unordered child self-termination via Death Pipes so no child outlives the daemon. | Orphaned or zombie children leak resources and block restart; draining Gateway before stopping Engine prevents aborting in-flight RPCs on the graceful path. |
| SYS-04 | At most one daemon runs per runtime directory, enforced by a kernel flock on strix.lock inherited by child processes; strix.lock is never unlinked while active, and children must not bulk-close inherited FDs (e.g., closefrom). | Prevents split-brain instances and ensures a restarted daemon cannot start until all children of a killed daemon have exited. |
| SYS-05 | Child processes run in their own process group (Setpgid), isolating them from terminal-broadcast signals so shutdown ordering is strictly controlled by Supervisor. | Terminal SIGINT would otherwise hit children directly and bypass ordered shutdown (SYS-03). |

## CTL: Control plane

| ID | Statement | Why |
| -- | --------- | --- |
| CTL-01 | Concurrent identical misses trigger one LLM call (singleflight plus pub/sub). | Prevents thundering herd and duplicated upstream cost. |
| CTL-02 | Each of the 256 limiter shards has a hard entry cap. | Bounds memory under an IP flood. |
