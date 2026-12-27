#!/usr/bin/env python3
"""Slice an FP32 embedding model's final Dense MatMul to MRL dimension and quantize to INT8.

Strictly verifies against the upstream SHA256 checksums before producing two single-file artifacts:
  - `models/<model>/model_mrl.onnx`       (FP32, sliced dense projection)
  - `models/<model>/model_int8_mrl.onnx`  (dynamic U8S8 INT8, VNNI-friendly)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

MODELS_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = MODELS_DIR / "manifest.json"
OUTPUT_NAME = "sentence_embedding"
REQUIRED_FILES = ("model.onnx", "model.onnx_data")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest() -> list[dict[str, Any]]:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        entries = json.load(f)
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Manifest must be a non-empty JSON array: {MANIFEST_PATH}")
    return entries


def verify_manifest_inputs(model_name: str) -> Path:
    entries = _load_manifest()
    matched: dict[str, Any] | None = None
    for entry in entries:
        repo = str(entry.get("repo", ""))
        dir_name = repo.rsplit("/", 1)[-1]
        if model_name in (dir_name, repo):
            matched = entry
            break

    if matched is None:
        raise KeyError(f"Model '{model_name}' not found in {MANIFEST_PATH}")

    model_dir_name = str(matched["repo"]).rsplit("/", 1)[-1]
    model_dir = MODELS_DIR / model_dir_name

    files_by_local: dict[str, dict[str, Any]] = {}
    for file_entry in matched.get("files", []):
        local = file_entry.get("local")
        if isinstance(local, str):
            files_by_local[local] = file_entry

    for req in REQUIRED_FILES:
        if req not in files_by_local:
            raise ValueError(
                f"Manifest entry for '{model_dir_name}' is missing required file '{req}'"
            )
        file_path = model_dir / req
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required upstream artifact missing: {file_path} (run models/fetch.sh first)"
            )
        expected_sha = str(files_by_local[req].get("sha256", "")).lower()
        actual_sha = _sha256_file(file_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA256 mismatch for {file_path}\n"
                f"  expected: {expected_sha}\n"
                f"  actual:   {actual_sha}"
            )
        print(f"[OK] Verified {model_dir_name}/{req} (sha256 match)")

    return model_dir


def slice_dense_mrl(model_path: Path, out_path: Path, mrl_dim: int) -> tuple[int, int]:
    model = onnx.load(str(model_path), load_external_data=True)
    graph = model.graph

    out_vi = next((o for o in graph.output if o.name == OUTPUT_NAME), None)
    if out_vi is None:
        raise ValueError(f"Output '{OUTPUT_NAME}' not found in {model_path}")

    producer_by_output: dict[str, Any] = {}
    for node in graph.node:
        for out_name in node.output:
            producer_by_output[out_name] = node

    # Walk backward through any trailing Identity nodes to find the dense MatMul.
    cursor = OUTPUT_NAME
    chain_tensors: set[str] = set()
    node = producer_by_output.get(cursor)
    while node is not None and node.op_type == "Identity":
        chain_tensors.add(cursor)
        cursor = node.input[0]
        node = producer_by_output.get(cursor)

    if node is None or node.op_type != "MatMul":
        op = node.op_type if node is not None else "<none>"
        raise ValueError(f"Expected final producer of '{OUTPUT_NAME}' to be MatMul, got '{op}'")
    chain_tensors.add(cursor)

    weight_name = node.input[1]
    chain_tensors.add(weight_name)
    init_idx = next(
        (i for i, init in enumerate(graph.initializer) if init.name == weight_name),
        None,
    )
    if init_idx is None:
        raise ValueError(f"Dense MatMul input B ('{weight_name}') is not a constant initializer")

    init = graph.initializer[init_idx]
    if init.data_type != onnx.TensorProto.FLOAT:
        raise ValueError(
            f"Expected FLOAT initializer for '{weight_name}', got data_type={init.data_type}"
        )

    w = onnx.numpy_helper.to_array(init)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix for '{weight_name}', got shape {w.shape}")
    in_dim, orig_dim = int(w.shape[0]), int(w.shape[1])
    if mrl_dim > orig_dim:
        raise ValueError(
            f"Requested --dim {mrl_dim} exceeds original output dim {orig_dim} of '{weight_name}'"
        )

    w_sliced = np.ascontiguousarray(w[:, :mrl_dim], dtype=np.float32)
    graph.initializer[init_idx].CopyFrom(onnx.numpy_helper.from_array(w_sliced, name=weight_name))

    # Update graph output static last dim and drop stale shape entries on the chain
    # so ORT's shape inference during quantization never sees a 1024 vs 384 conflict.
    dims = out_vi.type.tensor_type.shape.dim
    if len(dims) != 2:
        raise ValueError(f"Expected rank-2 output '{OUTPUT_NAME}', got rank {len(dims)}")
    dims[1].ClearField("dim_param")
    dims[1].dim_value = mrl_dim

    for inp in graph.input:
        if inp.name == weight_name:
            inp_dims = inp.type.tensor_type.shape.dim
            if len(inp_dims) == 2:
                inp_dims[1].ClearField("dim_param")
                inp_dims[1].dim_value = mrl_dim

    kept_vi = [vi for vi in graph.value_info if vi.name not in chain_tensors]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)

    onnx.checker.check_model(model)

    tmp_path = out_path.with_suffix(".onnx.part")
    try:
        onnx.save_model(model, str(tmp_path), save_as_external_data=False)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    print(f"[OK] Sliced {weight_name}: [{in_dim}, {orig_dim}] -> [{in_dim}, {mrl_dim}]")
    return orig_dim, mrl_dim


def quantize_model_int8(fp32_mrl_path: Path, out_path: Path) -> None:
    tmp_path = out_path.with_suffix(".onnx.part")
    try:
        quantize_dynamic(
            model_input=str(fp32_mrl_path),
            model_output=str(tmp_path),
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            reduce_range=False,
            weight_type=QuantType.QInt8,
            use_external_data_format=False,
            extra_options={
                "WeightSymmetric": True,
                "MatMulConstBOnly": True,
            },
        )
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def summarize_artifact(path: Path, expected_dim: int) -> None:
    model = onnx.load(str(path), load_external_data=False)

    ext_inits = [
        init.name
        for init in model.graph.initializer
        if init.data_location == onnx.TensorProto.EXTERNAL
    ]
    if ext_inits:
        raise ValueError(
            f"{path.name} unexpectedly references external data for {len(ext_inits)} initializers"
        )

    out_vi = next((o for o in model.graph.output if o.name == OUTPUT_NAME), None)
    if out_vi is None:
        raise ValueError(f"{path.name} missing output '{OUTPUT_NAME}'")
    dims = out_vi.type.tensor_type.shape.dim
    actual_dim = dims[1].dim_value if len(dims) == 2 and dims[1].HasField("dim_value") else None
    if actual_dim != expected_dim:
        raise ValueError(
            f"{path.name} output '{OUTPUT_NAME}' has dim {actual_dim}, expected {expected_dim}"
        )

    op_counts = Counter(node.op_type for node in model.graph.node)
    size_mib = path.stat().st_size / (1024 * 1024)
    print(
        f"[OK] {path.name}: {size_mib:.2f} MiB, single-file, "
        f"{OUTPUT_NAME}=[*, {actual_dim}], "
        f"MatMul={op_counts['MatMul']}, "
        f"MatMulInteger={op_counts['MatMulInteger']}, "
        f"DynamicQuantizeLinear={op_counts['DynamicQuantizeLinear']}"
    )


def resolve_model_names(args: argparse.Namespace) -> list[str]:
    if args.all:
        return [str(entry["repo"]).rsplit("/", 1)[-1] for entry in _load_manifest()]
    return [args.model]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify upstream model.onnx (+ model.onnx_data) against manifest.json, "
            "slice dense_1 to MRL dim, and produce single-file FP32 & INT8 artifacts."
        )
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--model",
        help="Model directory name under models/ (e.g. mdbr-leaf-mt) or full HF repo.",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Process every model listed in models/manifest.json.",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=384,
        help="Target MRL output embedding dimension (default: 384).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dim <= 0:
        print(f"[ERROR] --dim must be positive, got {args.dim}", file=sys.stderr)
        return 2

    for model_name in resolve_model_names(args):
        model_dir = verify_manifest_inputs(model_name)
        src_model = model_dir / "model.onnx"
        fp32_mrl_path = model_dir / "model_mrl.onnx"
        int8_mrl_path = model_dir / "model_int8_mrl.onnx"

        slice_dense_mrl(src_model, fp32_mrl_path, args.dim)
        summarize_artifact(fp32_mrl_path, args.dim)

        print(
            f"[INFO] Quantizing {fp32_mrl_path.name} -> {int8_mrl_path.name} (U8S8 dynamic, per_channel=True, reduce_range=False)"
        )
        quantize_model_int8(fp32_mrl_path, int8_mrl_path)
        summarize_artifact(int8_mrl_path, args.dim)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
