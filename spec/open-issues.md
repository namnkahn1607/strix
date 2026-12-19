# Open Issues

## Conflicts

## Known races (deferred)

| ID | Name | Statement |
| -- | ---- | --------- |
| OI-01 | Physical buffer reuse | Deferred until a refcounted buffer pool exists. The interleaving is not recorded: write it down. |

## Suspected races (verify first)

| ID | Name | Statement |
| -- | ---- | --------- |
| OI-02 | **Rescue without a version bump** | If rescue rewrites the offset without acquiring the node, the version does not change (SYNC-05), so the post-check (RCL-07) cannot see the relocation. Safety then rests entirely on the hazard keeping the old region intact (RCL-02, RCL-08). Also check the CAS between rescue, HOT promotion and DEAD on the same word. |
| OI-03 | **4-bit version wrap** | 16 acquisitions of one node return the same version. Safe only if the node ID cannot recycle during a protected read (RCL-03). Check every reader that relies on the version without a hazard. |
| OI-04 | **Vector and centroid lifetime during search** | Hazard Offsets cover payload reads. What stops a searcher from reading a vector slot or old centroid buffer while it is being reused (VEC-04)? |
| OI-05 | **DEAD landing on a PENDING node** | DEAD is unguarded (RCL-01) and writes require PENDING (MEM-04). Check-then-write is not atomic. Can GC or the zombie sweep kill and recycle a node while its writer is still copying? |
| OI-06 | **Byte threshold does not bound tokens** | With a subword tokenizer, N bytes can yield close to N tokens. Mitigation decided: Gateway enforces only a byte-size DoS/framing cap, while Engine runs untruncated `tokenizer.onnx` and rejects overflow before transformer inference (SYS-01; see [inference.md](design/inference.md)). Remains open until Engine overflow status/handling is implemented and ORT-EXT non-truncation is verified. |
| OI-09 | **StoreLoad ordering** |  The hazard publish must come before the revalidating load, and the GC's hazard scan is ordered against the state that revalidation observes. But `acquire`/`release` alone allows store-load reordering: reader and GC can each miss the other. |

## Undecided design

| ID | Name | Statement |
| -- | ---- | --------- |
| OI-07 | **CLI lifecycle** | Single-instance guarantee without the PID lockfile (candidate: in-memory flag set by a cobra pre-run hook); stop/quit mechanism; whether five commands suffice. `IMPLY` A flag in process memory is invisible to a second process, so it cannot enforce single instance across invocations by itself. |
| OI-08 | **EBR beneath Snowplow GC** | Systemic barrier versus per-operation patches. |
| OI-10 | **Undefined PENDING timeout** | Since acquisition happens in Check and publication in Set, PENDING spans an upstream LLM call. The zombie sweep then needs a timeout longer than that call, and a late Set may target a recycled node. |

## Planned, not part of the status quo
- Weighted pooling: sum(e_i * w_i) / sum(w_i), with a domain vocabulary; no fine-tuning.
- Entity-extraction gate: reject a hit when entity sets differ, regardless of score.
- Under consideration: opt-in GPTCache-style evaluators.
- Observability: to be designed separately.

## Gaps (not recorded)

| ID | Statement |
| -- | --------- |
| G-01 | Node state enumeration values and transition table. |
| G-02 | Virtual offset unit, mapping, wrap behavior; ring capacity. |
| G-03 | Similarity threshold for a hit. |
| G-04 | Which thread runs Snowplow GC, and how it relates to the three background jobs. |
| G-05 | Staleness criterion for PENDING zombies. |
| G-07 | Shutdown order among processes. |
| G-08 | L0 capacity, behavior when L0 or the ring is full. |
