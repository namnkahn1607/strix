#!/usr/bin/env python3
"""Generate a self-contained ONNX graph for BERT WordPiece tokenizer.

Targets BertTokenizer custom op, sets max_length = max_tokens + 1 so prompts exceeding token limit
are detectable (not silently truncated), and emits a golden fixture using HF tokenizers for parity
verification against the shared library.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnx
from tokenizers import Tokenizer, Truncation

MODELS_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = MODELS_DIR / "manifest.json"
DEFAULT_MAX_POSITION_EMBEDDINGS = 512
MAX_SANE_MODEL_LENGTH = 100_000


@dataclass(frozen=True)
class TokenizerConfig:
    model_name: str
    max_tokens: int
    do_lower_case: bool
    do_basic_tokenize: bool
    tokenize_chinese_chars: bool
    strip_accents: bool
    unk_token: str
    sep_token: str
    pad_token: str
    cls_token: str
    mask_token: str
    suffix_indicator: str
    truncation_strategy: str


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return data


def _extract_special_token(tok_cfg: dict[str, Any], key: str, default: str) -> str:
    val = tok_cfg.get(key, default)
    if isinstance(val, str) and val:
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str) and val["content"]:
        return val["content"]
    return default


def load_model_config(model_dir: Path) -> TokenizerConfig:
    vocab_path = model_dir / "vocab.txt"
    config_path = model_dir / "config.json"
    tok_cfg_path = model_dir / "tokenizer_config.json"
    tok_json_path = model_dir / "tokenizer.json"

    for required in (vocab_path, config_path, tok_cfg_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required file not found: {required}")

    config = _read_json(config_path)
    tok_cfg = _read_json(tok_cfg_path)

    tokenizer_class = str(tok_cfg.get("tokenizer_class", ""))
    if "bert" not in tokenizer_class.lower():
        raise ValueError(
            f"Unsupported tokenizer_class '{tokenizer_class}' in {tok_cfg_path}; "
            "only BERT-family WordPiece tokenizers are supported."
        )

    suffix_indicator = "##"
    if tok_json_path.is_file():
        tok_json = _read_json(tok_json_path)
        model_section = tok_json.get("model", {})
        if not isinstance(model_section, dict):
            raise ValueError(f"Invalid 'model' section in {tok_json_path}")
        model_type = str(model_section.get("type", ""))
        if model_type != "WordPiece":
            raise ValueError(
                f"Unsupported tokenizer model.type '{model_type}' in {tok_json_path}; "
                "expected 'WordPiece'."
            )
        prefix = model_section.get("continuing_subword_prefix")
        if isinstance(prefix, str) and prefix:
            suffix_indicator = prefix

    raw_max_pos = config.get("max_position_embeddings")
    if raw_max_pos is None:
        raw_max_pos = DEFAULT_MAX_POSITION_EMBEDDINGS
    max_tokens = int(raw_max_pos)

    raw_model_max = tok_cfg.get("model_max_length")
    if isinstance(raw_model_max, int) and 0 < raw_model_max <= MAX_SANE_MODEL_LENGTH:
        max_tokens = min(max_tokens, raw_model_max)

    if max_tokens <= 2:
        raise ValueError(f"Invalid max_tokens={max_tokens} for {model_dir.name}")

    do_lower_case = bool(tok_cfg.get("do_lower_case", True))
    do_basic_tokenize = bool(tok_cfg.get("do_basic_tokenize", True))
    tokenize_chinese_chars = bool(tok_cfg.get("tokenize_chinese_chars", True))

    raw_strip_accents = tok_cfg.get("strip_accents")
    # Matches HuggingFace BertTokenizer: when strip_accents is null/omitted,
    # it inherits do_lower_case.
    strip_accents = do_lower_case if raw_strip_accents is None else bool(raw_strip_accents)

    truncation_strategy = str(tok_cfg.get("truncation_strategy", "longest_first"))

    return TokenizerConfig(
        model_name=model_dir.name,
        max_tokens=max_tokens,
        do_lower_case=do_lower_case,
        do_basic_tokenize=do_basic_tokenize,
        tokenize_chinese_chars=tokenize_chinese_chars,
        strip_accents=strip_accents,
        unk_token=_extract_special_token(tok_cfg, "unk_token", "[UNK]"),
        sep_token=_extract_special_token(tok_cfg, "sep_token", "[SEP]"),
        pad_token=_extract_special_token(tok_cfg, "pad_token", "[PAD]"),
        cls_token=_extract_special_token(tok_cfg, "cls_token", "[CLS]"),
        mask_token=_extract_special_token(tok_cfg, "mask_token", "[MASK]"),
        suffix_indicator=suffix_indicator,
        truncation_strategy=truncation_strategy,
    )


def build_tokenizer_onnx(model_dir: Path, cfg: TokenizerConfig) -> Path:
    helper = onnx.helper
    TensorProto = onnx.TensorProto

    vocab_text = (model_dir / "vocab.txt").read_text(encoding="utf-8")
    vocab_normalized = "\n".join(vocab_text.splitlines())

    # Set max_length to max_tokens + 1 so valid prompts (<= max_tokens) stay
    # unpadded at their exact length, while overflowing prompts produce length
    # max_tokens + 1 so C++ can reject them instead of silently truncating.
    tokenizer_max_length = cfg.max_tokens + 1

    bert_tok_node = helper.make_node(
        "BertTokenizer",
        inputs=["text"],
        outputs=["raw_input_ids", "raw_token_type_ids", "raw_attention_mask"],
        name="bert_tokenizer",
        domain="com.microsoft.extensions",
        vocab_file=vocab_normalized,
        do_lower_case=int(cfg.do_lower_case),
        do_basic_tokenize=int(cfg.do_basic_tokenize),
        unk_token=cfg.unk_token,
        sep_token=cfg.sep_token,
        pad_token=cfg.pad_token,
        cls_token=cfg.cls_token,
        mask_token=cfg.mask_token,
        tokenize_chinese_chars=int(cfg.tokenize_chinese_chars),
        strip_accents=int(cfg.strip_accents),
        suffix_indicator=cfg.suffix_indicator,
        truncation_strategy_name=cfg.truncation_strategy,
        max_length=tokenizer_max_length,
    )

    axes_init = helper.make_tensor(
        name="unsqueeze_axes", data_type=TensorProto.INT64, dims=[1], vals=[0]
    )

    unsqueeze_nodes = [
        helper.make_node(
            "Unsqueeze",
            inputs=["raw_input_ids", "unsqueeze_axes"],
            outputs=["input_ids"],
            name="unsqueeze_input_ids",
        ),
        helper.make_node(
            "Unsqueeze",
            inputs=["raw_attention_mask", "unsqueeze_axes"],
            outputs=["attention_mask"],
            name="unsqueeze_attention_mask",
        ),
        helper.make_node(
            "Unsqueeze",
            inputs=["raw_token_type_ids", "unsqueeze_axes"],
            outputs=["token_type_ids"],
            name="unsqueeze_token_type_ids",
        ),
    ]

    graph_input = helper.make_tensor_value_info("text", TensorProto.STRING, [1])
    graph_outputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "seq_len"]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, "seq_len"]),
        helper.make_tensor_value_info("token_type_ids", TensorProto.INT64, [1, "seq_len"]),
    ]

    graph = helper.make_graph(
        nodes=[bert_tok_node, *unsqueeze_nodes],
        name=f"{cfg.model_name}_bert_tokenizer",
        inputs=[graph_input],
        outputs=graph_outputs,
        initializer=[axes_init],
    )

    model = helper.make_model(
        graph,
        producer_name="strix_gen_tokenizer",
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft.extensions", 1),
        ],
    )
    model.ir_version = 9

    onnx.checker.check_model(model)

    out_path = model_dir / "tokenizer.onnx"
    tmp_path = model_dir / "tokenizer.onnx.part"
    try:
        onnx.save(model, str(tmp_path))
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return out_path


def _format_tensor_info(value_info: Any) -> str:
    t = value_info.type.tensor_type
    dtype = onnx.TensorProto.DataType.Name(t.elem_type)
    dims: list[str] = []
    for d in t.shape.dim:
        if d.HasField("dim_value"):
            dims.append(str(d.dim_value))
        elif d.HasField("dim_param"):
            dims.append(d.dim_param)
        else:
            dims.append("?")
    return f"{value_info.name}: {dtype}[{', '.join(dims)}]"


def inspect_embedding_model(model_dir: Path) -> None:
    model_path = model_dir / "model.onnx"
    if not model_path.is_file():
        print(f"[INFO] No model.onnx found in {model_dir}; skipping I/O inspection")
        return

    model = onnx.load(str(model_path), load_external_data=False)
    print(f"[INFO] {model_dir.name}/model.onnx I/O:")
    print("  inputs:")
    for inp in model.graph.input:
        print(f"    - {_format_tensor_info(inp)}")
    print("  outputs:")
    for out in model.graph.output:
        print(f"    - {_format_tensor_info(out)}")


def generate_parity_fixture(model_dir: Path, cfg: TokenizerConfig) -> Path | None:
    tok_json_path = model_dir / "tokenizer.json"
    if not tok_json_path.is_file():
        print(
            f"[WARN] No tokenizer.json found in {model_dir}; skipping parity fixture",
            file=sys.stderr,
        )
        return None

    tok = Tokenizer.from_file(str(tok_json_path))
    # Override any baked-in padding/truncation (e.g., Fixed 128 in mdbr-leaf-mt).
    tok.padding = None
    tokenizer_max_length = cfg.max_tokens + 1
    tok.truncation = Truncation(max_length=tokenizer_max_length)
    compiled = tok.compile()

    exact_max_text = ("hello " * (cfg.max_tokens - 2)).strip()
    overflow_text = ("hello " * (cfg.max_tokens + 5)).strip()

    raw_cases: list[tuple[str, str, bool]] = [
        ("empty", "", False),
        ("simple_ascii", "Hello, world! Semantic caching for LLMs.", False),
        (
            "mixed_case_and_punct",
            "ONNX-Runtime (v1.32.0): AVX-512 VNNI @ 50ms SLO!",
            False,
        ),
        ("accents", "Café naïve résumé über", False),
        ("cjk", "语义缓存 semantic cache テスト", False),
        ("subwords_and_numbers", "unbelievable tokenization 1234567890", False),
        ("exact_max_tokens", exact_max_text, False),
        ("overflow_max_tokens_plus_1", overflow_text, True),
    ]

    cases: list[dict[str, Any]] = []
    for name, text, expect_overflow in raw_cases:
        enc = compiled.encode(text)
        seq_len = len(enc.ids)
        if name == "exact_max_tokens" and seq_len != cfg.max_tokens:
            raise AssertionError(
                f"Expected exact_max_tokens length {cfg.max_tokens}, got {seq_len}"
            )
        if name == "overflow_max_tokens_plus_1" and seq_len != tokenizer_max_length:
            raise AssertionError(f"Expected overflow length {tokenizer_max_length}, got {seq_len}")
        cases.append(
            {
                "name": name,
                "text": text,
                "expect_overflow": expect_overflow,
                "input_ids": list(enc.ids),
                "attention_mask": list(enc.attention_mask),
                "token_type_ids": list(enc.type_ids),
            }
        )

    fixture = {
        "model": cfg.model_name,
        "max_tokens": cfg.max_tokens,
        "tokenizer_max_length": tokenizer_max_length,
        "cases": cases,
    }

    out_path = model_dir / "tokenizer_parity.json"
    tmp_path = model_dir / "tokenizer_parity.json.part"
    try:
        tmp_path.write_text(
            json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return out_path


def resolve_model_dirs(args: argparse.Namespace) -> list[Path]:
    if args.all:
        if not MANIFEST_PATH.is_file():
            raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
        with MANIFEST_PATH.open("r", encoding="utf-8") as f:
            entries = json.load(f)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"No model entries found in {MANIFEST_PATH}")
        return [MODELS_DIR / str(entry["repo"]).rsplit("/", 1)[-1] for entry in entries]

    model_dir_name = args.model.rsplit("/", 1)[-1]
    model_dir = MODELS_DIR / model_dir_name
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Model directory not found: {model_dir} (run models/fetch.sh first?)"
        )
    return [model_dir]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate self-contained BERT WordPiece tokenizer.onnx and parity fixture."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--model",
        help="Model directory name under models/ (e.g. mdbr-leaf-mt) or full HF repo.",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Generate tokenizer.onnx for every model listed in models/manifest.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    model_dirs = resolve_model_dirs(args)
    for model_dir in model_dirs:
        cfg = load_model_config(model_dir)
        print(
            f"[INFO] {cfg.model_name}: max_tokens={cfg.max_tokens} "
            f"(tokenizer max_length={cfg.max_tokens + 1}), "
            f"do_lower_case={cfg.do_lower_case}, "
            f"strip_accents={cfg.strip_accents}, "
            f"do_basic_tokenize={cfg.do_basic_tokenize}, "
            f"tokenize_chinese_chars={cfg.tokenize_chinese_chars}, "
            f"suffix_indicator={cfg.suffix_indicator!r}"
        )

        tok_path = build_tokenizer_onnx(model_dir, cfg)
        print(f"[OK] Wrote {tok_path} ({tok_path.stat().st_size} bytes)")

        fixture_path = generate_parity_fixture(model_dir, cfg)
        if fixture_path is not None:
            print(f"[OK] Wrote {fixture_path}")

        inspect_embedding_model(model_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
