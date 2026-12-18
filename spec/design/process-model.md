# Process Model

This is a system application, no consumer public API.

Enforces invariants from SYS-01 to SYS-03.

## Processes
| Process | Role |
| ------- | ---- |
| Supervisor | CLI and process management; forks the other two |
| HTTP Gateway | Control plane, request entry |
| Vector Engine | Data plane: vector storage and embedding inference |

## Lifecycle
- Death Pipes (pipe FDs) plus goroutine `Wait()` give graceful shutdown ordering and zombie-free cleanup.
- The Engine handles signals through a signalfd/epoll loop.

## IPC
Between Gateway to Engine: gRPC over a Unix Domain Socket.
