# Request Flow

User request -> HTTP Gateway -> gRPC/UDS -> Gateway Engine. Two RPCs: cache check, cache set.

## Check
1. Gateway pre-filter rejects prompts above a byte threshold.
2. Embed the prompt (ONNX Runtime).
3. SIMD similarity search over L0 and L1.
4. On hit, fetch the payload (RCL-06).
5. On miss, fill in the new vector after a successful node acquisition.
6. If the node acquistion failed (saturated cache), return `-1` as node ID for the Gateway to not invoking the respective cache set RPC.

## Set
2. Commit the payload (MEM-04, MEM-07) of the node ID returned by the previous cache check (except for `-1`).
3. Publish the node (MEM-05). The vector enters L0 at publication.

## Miss handling
Semantically identical concurrent misses are collapsed (CTL-01).
