# Reclamation

## Snowplow GC
CLOCK-based GC over the payload ring. Replaced Copy-Forward GC, abandoned for fundamental concurrency issues.
Which thread runs it: not recorded (G-04).

## Eviction
1. CAS to DEAD (RCL-01).
2. Hazard-gated reclaim of node ID and ring tail (RCL-02, RCL-03).
3. Blocked reclaims retry (RCL-04).

`IMPLY` "Rescue" relocates a payload that earns a second chance, leaving an orphaned old region. See OI-02.

## Hazard Offsets
Table with one slot per RPC thread (SYNC-07, SYNC-08). Read protocol: RCL-06, RCL-07, RCL-08.
Chosen over EBR because ring-buffer reclaim needs per-range precision.

## Zombies
RCL-09. Staleness criterion: not recorded (G-05).

## Known gaps
See [open-issues.md](../open-issues.md).
