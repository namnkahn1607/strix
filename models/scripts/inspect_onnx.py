#!/usr/bin/env python3
"""Inspect an ONNX graph for:
  - Metadata, opsets, external `.onnx_data` references, and parameter counts
  - Graph I/O schema (filtering out initializers exposed as inputs on older IRs)
  - Tail topology (pooling, Dense/Gemm/MatMul projections, L2-norm, custom ops)
  - Quantization scheme, weight ranges, per-tensor vs per-channel scales
  - Hardware SIMD advisory for non-VNNI AVX2 (`vpmaddubsw`) vs AVX512-VNNI (`vpdpbusd`)
  - Optional ONNX Runtime optimized-graph dump and kernel profiling

Static graph inspection cannot prove runtime MLAS kernel dispatch or QDQ fusion;
run `--dump-optimized` and/or `--ort-profile` on the target CPU to verify.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import (
    AttributeProto,
    ModelProto,
    NodeProto,
    TensorProto,
    ValueInfoProto,
    helper,
    numpy_helper,
)

_DTYPE_NBYTES: dict[int, int] = {
    TensorProto.FLOAT: 4,
    TensorProto.FLOAT16: 2,
    TensorProto.BFLOAT16: 2,
    TensorProto.DOUBLE: 8,
    TensorProto.INT8: 1,
    TensorProto.UINT8: 1,
    TensorProto.INT16: 2,
    TensorProto.UINT16: 2,
    TensorProto.INT32: 4,
    TensorProto.UINT32: 4,
    TensorProto.INT64: 8,
    TensorProto.UINT64: 8,
    TensorProto.BOOL: 1,
}

QUANT_MATMUL_OPS = frozenset(
    {
        "MatMulInteger",
        "QLinearMatMul",
        "DynamicQuantizeMatMul",
        "MatMulIntegerToFloat",
        "ConvInteger",
        "QAttention",
        "MatMulNBits",
    }
)
DYNAMIC_QUANT_OPS = frozenset(
    {
        "DynamicQuantizeLinear",
        "DynamicQuantizeMatMul",
        "MatMulInteger",
        "MatMulIntegerToFloat",
    }
)
STATIC_QOP_OPS = frozenset({"QLinearMatMul", "QLinearConv", "QLinearAdd", "QAttention"})
QDQ_OPS = frozenset({"QuantizeLinear", "DequantizeLinear"})
FLOAT_MATMUL_OPS = frozenset({"MatMul", "Gemm"})
FUSED_MLAS_OPS = frozenset(
    {
        "DynamicQuantizeMatMul",
        "MatMulIntegerToFloat",
        "FusedMatMul",
        "QAttention",
        "Attention",
        "MultiHeadAttention",
        "EmbedLayerNormalization",
        "SkipLayerNormalization",
        "FastGelu",
        "BiasGelu",
    }
)
POOLING_OPS = frozenset({"ReduceMean", "GlobalAveragePool", "AveragePool"})
STANDARD_DOMAINS = frozenset({"", "ai.onnx"})


def classify_quantization(op_counts: dict[str, int]) -> str:
    """Classify graph quantization style from op histogram alone."""
    has_dyn = any(op_counts.get(op, 0) > 0 for op in DYNAMIC_QUANT_OPS)
    has_static_qop = any(op_counts.get(op, 0) > 0 for op in STATIC_QOP_OPS)
    has_qdq = any(op_counts.get(op, 0) > 0 for op in QDQ_OPS)
    has_nbits = op_counts.get("MatMulNBits", 0) > 0

    modes = []
    if has_dyn:
        modes.append("Dynamic QOperator")
    if has_static_qop:
        modes.append("Static QOperator")
    if has_qdq:
        modes.append("QDQ")
    if has_nbits:
        modes.append("NBits")

    if not modes:
        return "FP32/FP16"
    if len(modes) == 1:
        return modes[0]
    return f"Mixed ({', '.join(modes)})"


def has_unfused_qdq(op_counts: dict[str, int]) -> bool:
    """Return True when QuantizeLinear/DequantizeLinear remain in a graph."""
    return (
        op_counts.get("QuantizeLinear", 0) > 0
        or op_counts.get("DequantizeLinear", 0) > 0
    )


def classify_simd_advisory(
    scheme: str, weight_stats: dict[str, Any] | None
) -> dict[str, Any]:
    """Produce hardware SIMD advisories for non-VNNI AVX2 and AVX512-VNNI."""
    caveat = (
        "Static graph inspection cannot prove runtime MLAS kernel dispatch or QDQ fusion; "
        "verify with --dump-optimized / --ort-profile on target hardware."
    )
    if scheme == "FP32/FP16":
        return {
            "avx2_non_vnni": {
                "status": "N/A",
                "reason": "Unquantized float graph; vpmaddubsw 16-bit saturation does not apply.",
            },
            "avx512_vnni": {
                "status": "N/A",
                "reason": "Unquantized float graph; vpdpbusd integer dot-product kernels are not used.",
            },
            "caveat": caveat,
        }

    int8_info = (weight_stats or {}).get("by_dtype", {}).get("INT8")
    uint8_info = (weight_stats or {}).get("by_dtype", {}).get("UINT8")

    if int8_info is not None:
        wmin = int8_info["min"]
        wmax = int8_info["max"]
        if wmin >= -64 and wmax <= 63:
            avx2 = {
                "status": "SAFE",
                "reason": (
                    f"INT8 quantized weights stay within [{wmin}, {wmax}] (7-bit reduce_range); "
                    "avoids vpmaddubsw 16-bit signed saturation overflow on non-VNNI AVX2."
                ),
            }
            vnni = {
                "status": "SAFE",
                "reason": (
                    f"INT8 weights [{wmin}, {wmax}] are valid for vpdpbusd, though 7-bit "
                    "reduce_range is unnecessarily conservative on AVX512-VNNI (32-bit accumulation)."
                ),
            }
        else:
            avx2 = {
                "status": "WARNING",
                "reason": (
                    f"INT8 quantized weights span [{wmin}, {wmax}], exceeding 7-bit [-64, 63]; "
                    "risk of vpmaddubsw 16-bit saturation overflow on non-VNNI AVX2. "
                    "Rebuild with reduce_range=True for local AVX2."
                ),
            }
            vnni = {
                "status": "SAFE",
                "reason": (
                    f"Full-range INT8 weights [{wmin}, {wmax}] are supported by vpdpbusd "
                    "32-bit accumulation on AVX512-VNNI (e.g., c7i.xlarge)."
                ),
            }
    elif uint8_info is not None:
        wmin = uint8_info["min"]
        wmax = uint8_info["max"]
        avx2 = {
            "status": "WARNING",
            "reason": (
                f"UINT8 quantized weights span [{wmin}, {wmax}] (no INT8 reduce_range weights found); "
                "verify non-VNNI AVX2 MLAS saturation handling empirically."
            ),
        }
        vnni = {
            "status": "SAFE",
            "reason": (
                f"UINT8 quantized weights [{wmin}, {wmax}] can run on AVX512-VNNI; "
                "verify actual kernel selection via --ort-profile."
            ),
        }
    else:
        avx2 = {
            "status": "UNKNOWN",
            "reason": (
                f"Detected {scheme} ops but could not inspect INT8/UINT8 weight initializers "
                "(external data missing or non-constant weights)."
            ),
        }
        vnni = {
            "status": "UNKNOWN",
            "reason": "Quantized weight ranges unavailable for static check.",
        }

    return {"avx2_non_vnni": avx2, "avx512_vnni": vnni, "caveat": caveat}


def _format_shape(value_info: ValueInfoProto) -> list[int | str]:
    t = value_info.type.tensor_type
    if not t.HasField("shape"):
        return []
    dims: list[int | str] = []
    for d in t.shape.dim:
        if d.HasField("dim_value"):
            dims.append(int(d.dim_value))
        elif d.HasField("dim_param"):
            dims.append(d.dim_param)
        else:
            dims.append("?")
    return dims


def _dtype_name(elem_type: int) -> str:
    try:
        return TensorProto.DataType.Name(elem_type)
    except ValueError:
        return f"UNKNOWN({elem_type})"


def _dtype_nbytes(elem_type: int) -> int:
    return _DTYPE_NBYTES.get(elem_type, 0)


def _attr_to_python(attr: AttributeProto) -> Any:
    try:
        val = helper.get_attribute_value(attr)
    except (ValueError, TypeError):
        return "<unparsed>"
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, list):
        return [
            v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
            for v in val[:8]
        ]
    if isinstance(val, (int, float, str, bool)):
        return val
    return str(val)


def _collect_external_data(model_path: Path, model: ModelProto) -> list[dict[str, Any]]:
    locations: dict[str, int] = {}
    for init in model.graph.initializer:
        if init.data_location == TensorProto.EXTERNAL:
            loc = None
            for entry in init.external_data:
                if entry.key == "location":
                    loc = entry.value
                    break
            if loc:
                locations[loc] = locations.get(loc, 0) + 1
    results = []
    for loc, count in sorted(locations.items()):
        resolved = model_path.parent / loc
        exists = resolved.is_file()
        results.append(
            {
                "location": loc,
                "tensor_count": count,
                "exists": exists,
                "size_bytes": resolved.stat().st_size if exists else None,
            }
        )
    return results


def _detect_l2_norm_pattern(nodes: list[NodeProto]) -> bool:
    """Heuristic check for ReduceSum -> Sqrt -> Div (or LpNormalization)."""
    if any(n.op_type == "LpNormalization" for n in nodes):
        return True
    producers: dict[str, NodeProto] = {}
    for n in nodes:
        for out in n.output:
            if out:
                producers[out] = n
    for n in nodes:
        if n.op_type != "Div" or len(n.input) < 2:
            continue
        rhs = producers.get(n.input[1])
        if rhs and rhs.op_type == "Clip" and rhs.input:
            rhs = producers.get(rhs.input[0])
        if rhs and rhs.op_type == "Sqrt" and rhs.input:
            inner = producers.get(rhs.input[0])
            if inner and inner.op_type == "ReduceSum":
                return True
        if rhs and rhs.op_type == "ReduceL2":
            return True
    return False


def _inspect_tail_topology(
    model: ModelProto, init_map: dict[str, TensorProto]
) -> dict[str, Any]:
    nodes = list(model.graph.node)
    tail_nodes = nodes[-20:] if len(nodes) > 20 else nodes
    output_names = {o.name for o in model.graph.output}

    pooling_hits = [
        {"op": n.op_type, "name": n.name or "(unnamed)", "outputs": list(n.output)}
        for n in nodes
        if n.op_type in POOLING_OPS
    ]
    # Flag final Gather near graph tail (e.g., CLS token pooling).
    tail_gathers = [
        {"op": n.op_type, "name": n.name or "(unnamed)", "outputs": list(n.output)}
        for n in tail_nodes
        if n.op_type == "Gather"
    ]

    projections = []
    tail_indices = range(max(0, len(nodes) - 25), len(nodes))
    for idx in tail_indices:
        n = nodes[idx]
        if n.op_type not in (FLOAT_MATMUL_OPS | QUANT_MATMUL_OPS):
            continue
        attrs = {a.name: _attr_to_python(a) for a in n.attribute}
        weight_info = None
        if len(n.input) >= 2 and n.input[1] in init_map:
            w = init_map[n.input[1]]
            weight_info = {
                "name": w.name,
                "shape": [int(d) for d in w.dims],
                "dtype": _dtype_name(w.data_type),
            }
        bias_info = None
        if n.op_type == "Gemm" and len(n.input) >= 3 and n.input[2] in init_map:
            b = init_map[n.input[2]]
            bias_info = {
                "name": b.name,
                "shape": [int(d) for d in b.dims],
                "dtype": _dtype_name(b.data_type),
            }
        elif n.output:
            # Check for immediately following Add bias.
            out0 = n.output[0]
            for nxt in nodes[idx + 1 : min(len(nodes), idx + 4)]:
                if nxt.op_type == "Add" and out0 in nxt.input:
                    other = [x for x in nxt.input if x != out0]
                    if other and other[0] in init_map:
                        b = init_map[other[0]]
                        bias_info = {
                            "name": b.name,
                            "shape": [int(d) for d in b.dims],
                            "dtype": _dtype_name(b.data_type),
                        }
                    break
        projections.append(
            {
                "node_index": idx,
                "op": n.op_type,
                "name": n.name or "(unnamed)",
                "transB": attrs.get("transB"),
                "weight": weight_info,
                "bias": bias_info,
                "feeds_output": any(o in output_names for o in n.output),
            }
        )

    custom_ops = []
    for n in nodes:
        if n.domain not in STANDARD_DOMAINS:
            interesting_attrs = {}
            for a in n.attribute:
                if any(
                    k in a.name.lower()
                    for k in ("trunc", "max_len", "pad", "special", "lower")
                ):
                    interesting_attrs[a.name] = _attr_to_python(a)
            custom_ops.append(
                {
                    "domain": n.domain,
                    "op": n.op_type,
                    "name": n.name or "(unnamed)",
                    "attributes": interesting_attrs,
                }
            )

    return {
        "total_nodes": len(nodes),
        "pooling_ops": pooling_hits[-10:],
        "tail_gathers": tail_gathers[-5:],
        "has_l2_normalize": _detect_l2_norm_pattern(nodes),
        "has_lp_normalization_op": any(n.op_type == "LpNormalization" for n in nodes),
        "trailing_projections": projections[-8:],
        "custom_ops": custom_ops[:20],
        "custom_op_total": len(custom_ops),
    }


def _inspect_quant_weights(
    model: ModelProto, init_map: dict[str, TensorProto], external_complete: bool
) -> dict[str, Any]:
    quant_weight_names: set[str] = set()
    scale_names: set[str] = set()
    for n in model.graph.node:
        if n.op_type == "MatMulInteger":
            if len(n.input) >= 2 and n.input[1] in init_map:
                quant_weight_names.add(n.input[1])
        elif n.op_type == "QLinearMatMul":
            if len(n.input) >= 4 and n.input[3] in init_map:
                quant_weight_names.add(n.input[3])
            if len(n.input) >= 5 and n.input[4] in init_map:
                scale_names.add(n.input[4])
        elif n.op_type in ("QuantizeLinear", "DequantizeLinear"):
            if len(n.input) >= 1 and n.input[0] in init_map:
                quant_weight_names.add(n.input[0])
            if len(n.input) >= 2 and n.input[1] in init_map:
                scale_names.add(n.input[1])
        elif (
            n.op_type == "ConvInteger" and len(n.input) >= 2 and n.input[1] in init_map
        ):
            quant_weight_names.add(n.input[1])

    by_dtype: dict[str, dict[str, Any]] = {}
    skipped_external = 0
    for name in sorted(quant_weight_names):
        init = init_map[name]
        if init.data_type not in (TensorProto.INT8, TensorProto.UINT8):
            continue
        if init.data_location == TensorProto.EXTERNAL and not external_complete:
            skipped_external += 1
            continue
        try:
            arr = numpy_helper.to_array(init)
        except (ValueError, OSError, KeyError):
            skipped_external += 1
            continue
        if arr.size == 0:
            continue
        dtype_str = _dtype_name(init.data_type)
        tmin = int(np.min(arr))
        tmax = int(np.max(arr))
        if dtype_str not in by_dtype:
            by_dtype[dtype_str] = {
                "tensor_count": 0,
                "min": tmin,
                "max": tmax,
            }
        else:
            by_dtype[dtype_str]["min"] = min(by_dtype[dtype_str]["min"], tmin)
            by_dtype[dtype_str]["max"] = max(by_dtype[dtype_str]["max"], tmax)
        by_dtype[dtype_str]["tensor_count"] += 1

    per_tensor_scales = 0
    per_channel_scales = 0
    for name in scale_names:
        init = init_map[name]
        numel = 1
        for d in init.dims:
            numel *= int(d)
        if numel <= 1:
            per_tensor_scales += 1
        else:
            per_channel_scales += 1

    return {
        "by_dtype": by_dtype,
        "skipped_external_tensors": skipped_external,
        "scale_granularity": {
            "per_tensor_scales": per_tensor_scales,
            "per_channel_scales": per_channel_scales,
        },
    }


def analyze_model(model_path: Path) -> dict[str, Any]:
    model = onnx.load(str(model_path), load_external_data=False)
    external_data = _collect_external_data(model_path, model)
    external_complete = all(e["exists"] for e in external_data)
    if external_data and external_complete:
        onnx.load_external_data_for_model(model, str(model_path.parent))

    init_map = {init.name: init for init in model.graph.initializer}
    init_names = set(init_map.keys())

    # Parameter stats
    param_counts: Counter[str] = Counter()
    param_bytes: Counter[str] = Counter()
    for init in model.graph.initializer:
        dtype_str = _dtype_name(init.data_type)
        numel = 1
        for d in init.dims:
            numel *= int(d)
        param_counts[dtype_str] += numel
        param_bytes[dtype_str] += numel * _dtype_nbytes(init.data_type)

    op_counts = dict(Counter(n.op_type for n in model.graph.node).most_common())
    quant_ops = {
        k: v
        for k, v in op_counts.items()
        if k in (QUANT_MATMUL_OPS | DYNAMIC_QUANT_OPS | STATIC_QOP_OPS | QDQ_OPS)
    }
    float_matmul_ops = {k: v for k, v in op_counts.items() if k in FLOAT_MATMUL_OPS}

    inputs = [
        {
            "name": inp.name,
            "dtype": _dtype_name(inp.type.tensor_type.elem_type),
            "shape": _format_shape(inp),
        }
        for inp in model.graph.input
        if inp.name not in init_names
    ]
    outputs = [
        {
            "name": out.name,
            "dtype": _dtype_name(out.type.tensor_type.elem_type),
            "shape": _format_shape(out),
        }
        for out in model.graph.output
    ]

    weight_stats = _inspect_quant_weights(model, init_map, external_complete)
    scheme = classify_quantization(op_counts)
    simd_advisory = classify_simd_advisory(scheme, weight_stats)
    tail_topology = _inspect_tail_topology(model, init_map)

    return {
        "path": str(model_path),
        "file_size_bytes": model_path.stat().st_size,
        "ir_version": int(model.ir_version),
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "opsets": [
            {"domain": o.domain or "ai.onnx", "version": int(o.version)}
            for o in model.opset_import
        ],
        "external_data": external_data,
        "external_data_complete": external_complete,
        "parameters": {
            "total": int(sum(param_counts.values())),
            "total_bytes": int(sum(param_bytes.values())),
            "by_dtype": {
                k: {"count": int(param_counts[k]), "bytes": int(param_bytes[k])}
                for k in sorted(param_counts)
            },
        },
        "io": {"inputs": inputs, "outputs": outputs},
        "tail_topology": tail_topology,
        "quantization": {
            "scheme": scheme,
            "quant_ops": quant_ops,
            "float_matmul_ops": float_matmul_ops,
            "unfused_qdq": has_unfused_qdq(op_counts),
            "weights": weight_stats,
        },
        "simd_advisory": simd_advisory,
        "op_counts": op_counts,
    }


def _synthesize_dummy_inputs(
    session: ort.InferenceSession, seq_len: int = 16
) -> dict[str, Any]:
    feeds: dict[str, Any] = {}
    for inp in session.get_inputs():
        shape = [
            d if isinstance(d, int) and d > 0 else (1 if i == 0 else seq_len)
            for i, d in enumerate(inp.shape)
        ]
        if not shape:
            shape = [1]
        t = inp.type
        if t == "tensor(int64)":
            feeds[inp.name] = np.ones(shape, dtype=np.int64)
        elif t == "tensor(int32)":
            feeds[inp.name] = np.ones(shape, dtype=np.int32)
        elif t == "tensor(float)":
            feeds[inp.name] = np.zeros(shape, dtype=np.float32)
        elif t == "tensor(string)":
            feeds[inp.name] = np.array(
                ["strix profile probe"] * int(np.prod(shape)), dtype=object
            ).reshape(shape)
        elif t == "tensor(bool)":
            feeds[inp.name] = np.ones(shape, dtype=bool)
        else:
            feeds[inp.name] = np.zeros(shape, dtype=np.float32)
    return feeds


def run_ort_checks(
    model_path: Path, dump_optimized: Path | None, do_profile: bool
) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Match spec/design/inference.md: 1 intra-op thread per RPC worker.
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1

    if dump_optimized is not None:
        dump_optimized.parent.mkdir(parents=True, exist_ok=True)
        opts.optimized_model_filepath = str(dump_optimized)

    profile_tmp_dir = None
    if do_profile:
        profile_tmp_dir = tempfile.TemporaryDirectory(prefix="strix-ort-prof-")
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(profile_tmp_dir.name) / "profile")

    result: dict[str, Any] = {}
    try:
        session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        result["providers"] = session.get_providers()

        if dump_optimized is not None and dump_optimized.is_file():
            opt_model = onnx.load(str(dump_optimized), load_external_data=False)
            opt_ops = dict(
                Counter(n.op_type for n in opt_model.graph.node).most_common()
            )
            result["optimized_graph"] = {
                "path": str(dump_optimized),
                "total_nodes": len(opt_model.graph.node),
                "fused_mlas_ops": {
                    k: v for k, v in opt_ops.items() if k in FUSED_MLAS_OPS
                },
                "unfused_qdq": has_unfused_qdq(opt_ops),
                "qdq_ops": {k: v for k, v in opt_ops.items() if k in QDQ_OPS},
            }

        if do_profile:
            feeds = _synthesize_dummy_inputs(session)
            session.run(None, feeds)  # warmup
            session.run(None, feeds)
            prof_path = Path(session.end_profiling())
            try:
                events = json.loads(prof_path.read_text(encoding="utf-8"))
            finally:
                if prof_path.exists():
                    prof_path.unlink()
            by_op: defaultdict[str, float] = defaultdict(float)
            op_calls: Counter[str] = Counter()
            for ev in events:
                if ev.get("cat") == "Node":
                    op_name = ev.get("args", {}).get("op_name", "unknown")
                    by_op[op_name] += float(ev.get("dur", 0.0))
                    op_calls[op_name] += 1
            top = [
                {"op": op, "total_us": round(dur, 1), "calls": op_calls[op]}
                for op, dur in sorted(
                    by_op.items(), key=lambda kv: kv[1], reverse=True
                )[:15]
            ]
            result["profile"] = {
                "note": "Dummy input run (seq_len=16); timings reflect this host CPU only.",
                "top_kernels": top,
            }
    finally:
        if profile_tmp_dir is not None:
            profile_tmp_dir.cleanup()

    return result


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if val < 1024.0 or unit == "GiB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def print_human_report(report: dict[str, Any], top_ops: int) -> None:
    print(f"=== ONNX Model Inspection: {report['path']} ===")
    print(f"File size   : {_fmt_bytes(report['file_size_bytes'])}")
    print(
        f"IR version  : {report['ir_version']} | Producer: {report['producer'] or 'unknown'}"
    )
    opsets = ", ".join(f"{o['domain']}@{o['version']}" for o in report["opsets"])
    print(f"Opsets      : {opsets}")

    if report["external_data"]:
        print("External data:")
        for e in report["external_data"]:
            status = _fmt_bytes(e["size_bytes"]) if e["exists"] else "MISSING"
            print(f"  - {e['location']} ({e['tensor_count']} tensors): {status}")
    else:
        print("External data: none")

    params = report["parameters"]
    print(f"Parameters  : {params['total']:,} ({_fmt_bytes(params['total_bytes'])})")
    for dtype, info in params["by_dtype"].items():
        print(f"  - {dtype}: {info['count']:,} ({_fmt_bytes(info['bytes'])})")

    print("\n--- I/O Schema ---")
    print("Inputs:")
    for inp in report["io"]["inputs"]:
        print(f"  - {inp['name']}: {inp['dtype']} {inp['shape']}")
    print("Outputs:")
    for out in report["io"]["outputs"]:
        print(f"  - {out['name']}: {out['dtype']} {out['shape']}")

    tail = report["tail_topology"]
    print("\n--- Tail / Surgery Topology ---")
    print(f"Total nodes : {tail['total_nodes']}")
    print(
        f"L2 norm     : {'yes' if tail['has_l2_normalize'] else 'no'} (LpNormalization op: {'yes' if tail['has_lp_normalization_op'] else 'no'})"
    )
    if tail["pooling_ops"]:
        print(
            f"Pooling ops : {', '.join(p['op'] + ':' + p['name'] for p in tail['pooling_ops'])}"
        )
    else:
        print("Pooling ops : none detected")
    if tail["tail_gathers"]:
        print(f"Tail Gathers: {', '.join(g['name'] for g in tail['tail_gathers'])}")
    if tail["trailing_projections"]:
        print("Trailing MatMul/Gemm projections:")
        for p in tail["trailing_projections"]:
            w = (
                f"W={p['weight']['shape']}({p['weight']['dtype']})"
                if p["weight"]
                else "W=dynamic"
            )
            b = f" b={p['bias']['shape']}" if p["bias"] else ""
            tb = f" transB={p['transB']}" if p["transB"] is not None else ""
            out_tag = " [->output]" if p["feeds_output"] else ""
            print(f"  - [{p['node_index']}] {p['op']} {p['name']}: {w}{b}{tb}{out_tag}")
    if tail["custom_op_total"]:
        print(f"Custom ops  : {tail['custom_op_total']} node(s)")
        for c in tail["custom_ops"][:10]:
            attrs = f" attrs={c['attributes']}" if c["attributes"] else ""
            print(f"  - {c['domain']}::{c['op']} ({c['name']}){attrs}")

    quant = report["quantization"]
    print("\n--- Quantization & Weight Ranges ---")
    print(f"Scheme      : {quant['scheme']}")
    if quant["quant_ops"]:
        print(f"Quant ops   : {quant['quant_ops']}")
    if quant["float_matmul_ops"]:
        print(f"Float MM/Gm : {quant['float_matmul_ops']}")
    weights = quant["weights"]
    for dtype, info in weights["by_dtype"].items():
        print(
            f"  - {dtype} weights ({info['tensor_count']} tensors): min={info['min']}, max={info['max']}"
        )
    if weights["skipped_external_tensors"]:
        print(f"  - Skipped {weights['skipped_external_tensors']} external tensor(s)")
    sg = weights["scale_granularity"]
    if sg["per_tensor_scales"] or sg["per_channel_scales"]:
        print(
            f"Scales      : per-tensor={sg['per_tensor_scales']}, per-channel={sg['per_channel_scales']}"
        )

    adv = report["simd_advisory"]
    print("\n--- Hardware SIMD Advisory ---")
    print(
        f"AVX2 (non-VNNI) : [{adv['avx2_non_vnni']['status']}] {adv['avx2_non_vnni']['reason']}"
    )
    print(
        f"AVX512-VNNI     : [{adv['avx512_vnni']['status']}] {adv['avx512_vnni']['reason']}"
    )
    print(f"Note            : {adv['caveat']}")

    if top_ops > 0:
        print(f"\n--- Top {top_ops} Ops ---")
        for op, count in list(report["op_counts"].items())[:top_ops]:
            print(f"  {count:5d}  {op}")

    if "ort" in report:
        ort_info = report["ort"]
        print("\n--- ONNX Runtime Verification ---")
        print(f"Providers   : {ort_info.get('providers', [])}")
        if "optimized_graph" in ort_info:
            og = ort_info["optimized_graph"]
            print(f"Optimized   : {og['path']} ({og['total_nodes']} nodes)")
            print(f"Fused MLAS  : {og['fused_mlas_ops'] or 'none'}")
            if og["unfused_qdq"]:
                print(
                    f"WARNING     : Unfused QDQ ops remain after ORT_ENABLE_ALL: {og['qdq_ops']}"
                )
        if "profile" in ort_info:
            print(f"Profile     : {ort_info['profile']['note']}")
            for k in ort_info["profile"]["top_kernels"]:
                print(f"  {k['total_us']:9.1f} us  ({k['calls']:4d} calls)  {k['op']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect an ONNX graph for I/O schema, tail topology, quantization, and SIMD readiness."
    )
    parser.add_argument("model", type=Path, help="Path to the .onnx model file")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    parser.add_argument(
        "--top-ops",
        type=int,
        default=20,
        help="Number of op types to show in text mode (default: 20)",
    )
    parser.add_argument(
        "--dump-optimized",
        type=Path,
        default=None,
        help="Run ORT_ENABLE_ALL on CPUExecutionProvider and save the optimized graph",
    )
    parser.add_argument(
        "--ort-profile",
        action="store_true",
        help="Run a dummy-input ORT profile on CPUExecutionProvider and print top kernels",
    )
    args = parser.parse_args(argv)

    if not args.model.is_file():
        print(f"[ERROR] File not found: {args.model}", file=sys.stderr)
        return 1

    report = analyze_model(args.model)
    if args.dump_optimized is not None or args.ort_profile:
        report["ort"] = run_ort_checks(
            args.model, args.dump_optimized, args.ort_profile
        )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_human_report(report, args.top_ops)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
