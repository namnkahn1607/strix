# Inference

- Runtime: ONNX Runtime, built from source with `--use_extensions` (see [ci-toolchain.md](ci-toolchain.md)).
- Standard embedding output: 384-dim `float32` (1536 bytes), L2-normalized (VEC-01).
- Recorded embedding model candidates:
  - Latest: `mdbr-leaf-mt` (512-token limit, 1024-dim raw output, MRL-sliced to 384-dim).
  - Previous: `all-MiniLM-L6-v2` (256-token limit, 384-dim native output).
- Threading: 1 intra-op thread per worker, recorded as optimal at 3 workers : 4 vCPUs (inspected on `all-MiniLM-L6-v2`, not guaranteed holding on `mdbr-leaf-mt`).
- Inferencing runs synchronously on the RPC worker/thread that handles the request (SYNC-07).

## Tokenization and overflow
- Tokenizer is a standalone ORT-EXT ONNX graph (`tokenizer.onnx`), deliberately kept separate from the transformer graph so tokenizer parity can be tested independently and token overflow can be rejected before running the encoder.
- `tokenizer.onnx` must not silently truncate past the model's max token limit; Engine checks the exact token count and rejects overflow before transformer inference (SYS-01, addresses OI-06).
- Golden corpus parity: reference `input_ids` and `attention_mask` are generated offline via HuggingFace `tokenizers` (Rust) and verified against `tokenizer.onnx` in a C++ test linked against the custom-built `libonnxruntime.so`.

## Graph surgery and local quantization
- Upstream fetch pulls canonical full-precision (FP32) HuggingFace artifacts only; all graph surgery and quantization are performed locally for reproducibility across models.
- MRL slicing (`mdbr-leaf-mt`): baked into the FP32 transformer graph before quantization (slicing the projection Dense weight/bias to 384 output dims, pending verification of the fetched graph's Pooling/Dense/Normalize topology). Slicing must precede L2 normalization to preserve VEC-01.
- Quantized variants are built per hardware target:
  - Local dev/testing (non-VNNI AVX2): dynamic INT8 with 7-bit reduced weight range (`reduce_range=True`) to avoid `vpmaddubsw` 16-bit saturation overflow.
  - Benchmark target (`c7i.xlarge`, AVX512-VNNI): dynamic INT8 with full 8-bit weights (`reduce_range=False`, native `vpdpbusd` 32-bit accumulation).
- Offline graph inspection checks I/O tensor schemas, op/quantization patterns, and quantized weight ranges; actual runtime MLAS SIMD kernel dispatch must be verified empirically on target hardware.

## Model artifact layout
- Artifacts live at top-level `models/` (plane-agnostic so Control Plane, Engine, and offline tooling stay decoupled). Neither Engine nor Control Plane hardcodes repo paths; runtime bundle paths are injected via config or `STRIX_MODEL_DIR`.
- Git-tracked:
  - `models/manifest.toml` (pinned HF repo, 40-char commit SHA, per-file SHA-256, model contract metadata).
  - `models/golden/` (shared adversarial `corpus.jsonl` and per-model `<model-name>.expected.jsonl`).
  - `models/scripts/` (fetch, inspect, graph surgery, quantization, tokenizer export, golden generation).
- Gitignored materialized bundle per full model name (`models/artifacts/<model-name>/`, e.g., `all-MiniLM-L6-v2`, `mdbr-leaf-mt`):
  - `upstream/`: verbatim HF files fetched via `curl` + SHA-256 verification (atomic move, idempotent skip on hash match). Filenames stay verbatim to preserve `.onnx_data` external weight references and 1:1 hash mapping.
  - `derived/`: locally generated `tokenizer.onnx` and target-specific `transformer.<target>.onnx` (e.g., `transformer.avx2.onnx`, `transformer.avx512-vnni.onnx`).
  - `.model-stamp`: manifest/pin digest for staleness detection.
