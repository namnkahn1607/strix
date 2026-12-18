# Strix

Strix is a high-performance semantic cache: control plane (supervisor + gateway, Golang) at `controlplane/`
and data plane (lock-free vector engine, C++) at `engine/` running on independent processes talking gRPC
over Unix Domain Socket - see [cache.proto](proto/strix/ipc/cache.proto) for the contract.

The full specification lies at `spec/`.

## Workflow

- Before editing a concurrency protocol, name the invariant ID it affects.
- A change in design behavior updates `spec/` in the same change set.
- Changing an invariant's statement need explicit approval.

## Conventions (when writting code)

- Comments explain why, or state a non-obvious invariant or memory ordering justification.
- Auto code-formatting is triggered after file writes/modification.
