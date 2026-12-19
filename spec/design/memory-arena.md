# Unified Memory Arena

SoA layout on anonymous mmap with pre-populated pages:
1. Metadata node array (control block: MEM-01)
2. Vector arena
3. Payload ring buffer

Enforces invariants from MEM-01 to MEM-07.

## Node states
2-bit NodeState; PENDING and DEAD are the states named in the records.
2-bit field allows up to four states (`IMPLY`). Full state set and transition table: not recorded (G-01).
EvictState: COLD / HOT (RCL-10).

## Addressing
`IMPLY` The 36-bit virtual offset is a logical position mapped onto the physical ring; an offset mismatch identifies a relocated payload. Unit of the offset (byte or aligned block), mapping and wrap behavior: not recorded (G-02).

## Allocation
Node IDs come from the Treiber-stack freelist (SYNC-02).
