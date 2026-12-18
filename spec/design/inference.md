# Inference

- Runtime: ONNX Runtime, built from source (see [ci-toolchain.md](ci-toolchain.md)).
- Recorded embedding model candidates are:
   - Latest: `mdbr-leaf-mt` (512-token limit), byte threshold not measured.
   - Previous: `all-MiniLM-L6-v2` (256-token limit), 1536-byte threshold.
- Tokenizer: ONNX graph generated offline using Python script.
- Threading: 1 intra-op thread per worker, recorded as optimal at 3 workers : 4 vCPUs (inspected on `all-MiniLM-L6-v2`, not guaranteed holding on `mdbr-leaf-mt`).
- Inferencing runs synchronously on the RPC worker/thread that handles the request (SYNC-07).
- Output must satisfy VEC-01. Normalization happens right after receiving the embedding vector from the model.
