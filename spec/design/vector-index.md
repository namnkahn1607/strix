# Vector Index

## L0: staging buffer
Un-indexed MPSC ring buffer, scanned with AVX2. Absorbs writes. Roles: SYNC-04. Claim rule: SYNC-03.

## L1: IVF index
Double-buffered IVF. Compaction drains L0 and reassigns/builds vectors into L1 (VEC-02).

## Search
- Dot product (VEC-01); the kernel computes no norms.
- Dual-stage pipelined AVX2 scan with prefetch lookahead.
- Top-K candidates, K configurable.
- Hit acceptance threshold: not recorded (G-03).

## Background worker
Three jobs, one at a time, fixed cyclic order (SYNC-06): compaction, reassignment, Shadow Recalibration.

## Shadow Recalibration
Mini-batch K-means as a resumable state machine: idle -> gathering -> seeding -> mini-batch -> publish. Publication: VEC-03, VEC-04.

Parameters (sample size, trigger count, mini-batch size, max Lloyd iterations, convergence epsilon, grace period) are best-effort in-source defaults, overridable by a sysadmin. They are not validated against production traffic.
