# Gateway

- Developed using `net/http`; use `buger/jsonparser` instead of `encoding/json` for request prompt extraction to limit GC pressure on P99.
- Prompt-size pre-filter acts as a cheap byte-size DoS / UDS-framing cap only; exact token-limit enforcement happens in Engine after tokenization and before transformer inference (see [inference.md](inference.md), OI-06).

## Thundering Herd controller
Singleflight + Pub/Sub (CTL-01).

## IP rate limiter
- Sliding Window Counter.
- 256 shards; per-shard RWMutex plus a micro-lock per entry.
- Approximate LFU eviction: 5-entry random sample, hard per-shard cap (CTL-02).
- Incremental background TTL sweeper.
- Defaults: 1000 ms window, 200 req/s per client, 5 min TTL.

## Accepted limitations
- Sampled LFU can evict a legitimate first-time IP under a full-shard DDoS.
