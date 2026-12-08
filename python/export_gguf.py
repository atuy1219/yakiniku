#!/usr/bin/env python3
"""Yakiniku SafeTensors チェックポイントから llama.cpp 完全互換 GGUF v3 へ変換するエクスポータ。

対応アーキテクチャ:
  - BaselineTransformer (qk_norm=true)  -> `qwen3` (Pre-RMSNorm + GQA + NeoX RoPE + QK-Norm + SwiGLU + Weight Tying)
  - BaselineTransformer (qk_norm=false) -> `llama` (Pre-RMSNorm + GQA + RoPE + SwiGLU + Weight Tying)

Tokenizer:
  - 学習時 `tokenizer.json` (独自 Byte-level BPE) の語彙・マージ規則・特殊トークン ID を
    GPT-2 bytes_to_unicode 表現で完全に埋め込む (`tokenizer.ggml.model = "gpt2"`).
  - モデル埋め込み行数 (`vocab_size`) が学習語彙数より大きい場合、未使用スロットを
    `LLAMA_TOKEN_TYPE_UNUSED (4)` として厳密に整合させる。

一次ソース仕様:
  - GGUF v3: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
  - Qwen3 in llama.cpp: https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen3.cpp
"""

from __future__ import annotations

import argparse
import json
import struct
import tomllib
from pathlib import Path

import numpy as np
from safetensors import safe_open

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

# llama.cpp token types (llama_token_type)
LLAMA_TOKEN_TYPE_NORMAL = 1
LLAMA_TOKEN_TYPE_CONTROL = 3
LLAMA_TOKEN_TYPE_UNUSED = 4

# GGUF general.file_type
LLAMA_FTYPE_ALL_F32 = 0
LLAMA_FTYPE_MOSTLY_F16 = 1

SPECIAL_PAD = 0
SPECIAL_BOS = 1
SPECIAL_EOS = 2
SPECIAL_UNK = 3
NUM_SPECIAL_TOKENS = 4


def gpt2_bytes_to_unicode() -> dict[int, str]:
    """GPT-2 / llama.cpp 標準の 256 バイト -> 可視 Unicode 文字マッピング。"""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_str(k: str, v: str) -> bytes:
    return pack_string(k) + struct.pack("<I", GGUF_TYPE_STRING) + pack_string(v)


def pack_kv_u32(k: str, v: int) -> bytes:
    return pack_string(k) + struct.pack("<II", GGUF_TYPE_UINT32, v)


def pack_kv_f32(k: str, v: float) -> bytes:
    return pack_string(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, v)


def pack_kv_bool(k: str, v: bool) -> bytes:
    return pack_string(k) + struct.pack("<IB", GGUF_TYPE_BOOL, 1 if v else 0)


def pack_kv_str_array(k: str, items: list[str]) -> bytes:
    header = pack_string(k) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(items))
    return header + b"".join(pack_string(x) for x in items)


def pack_kv_i32_array(k: str, items: list[int]) -> bytes:
    header = pack_string(k) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, len(items))
    return header + struct.pack(f"<{len(items)}i", *items)


def align_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def build_gguf_vocab(tok_json: dict, model_vocab_size: int) -> tuple[list[str], list[int], list[str]]:
    """学習時 `tokenizer.json` から llama.cpp GPT-2 BPE 互換の tokens / token_type / merges を構築する。"""
    b2u = gpt2_bytes_to_unicode()
    id_to_bytes: list[list[int]] = tok_json["id_to_bytes"]
    learned_vocab = len(id_to_bytes)
    if learned_vocab > model_vocab_size:
        raise ValueError(f"tokenizer vocab ({learned_vocab}) exceeds model vocab_size ({model_vocab_size})")

    tokens: list[str] = []
    token_types: list[int] = []

    for idx, raw_bytes in enumerate(id_to_bytes):
        if idx < NUM_SPECIAL_TOKENS:
            tokens.append(bytes(raw_bytes).decode("utf-8"))
            token_types.append(LLAMA_TOKEN_TYPE_CONTROL)
        else:
            tokens.append("".join(b2u[b] for b in raw_bytes))
            token_types.append(LLAMA_TOKEN_TYPE_NORMAL)

    # 埋め込み行列の未使用行は UNUSED トークンとして埋め、token_embd.weight の行数と厳密一致させる
    for idx in range(learned_vocab, model_vocab_size):
        tokens.append(f"<|unused_{idx}|>")
        token_types.append(LLAMA_TOKEN_TYPE_UNUSED)

    merges: list[str] = []
    for (left_id, right_id), _merged_id in tok_json["merges"]:
        merges.append(f"{tokens[left_id]} {tokens[right_id]}")

    return tokens, token_types, merges


def map_baseline_tensors(
    raw_tensors: list[tuple[str, np.ndarray]],
    cfg: dict,
    dtype: str,
) -> list[tuple[str, np.ndarray]]:
    """Burn の `BaselineTransformer` パラメータ巡回順を llama.cpp (`qwen3`/`llama`) テンソル名・形状へ厳密変換する。"""
    vocab_size = int(cfg["vocab_size"])
    d_model = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    n_heads = int(cfg["n_heads"])
    n_kv_heads = int(cfg["n_kv_heads"])
    d_head = d_model // n_heads
    kv_dim = n_kv_heads * d_head
    d_ff = int(cfg["d_ff"])
    qk_norm = bool(cfg.get("qk_norm", True))
    tie_weights = bool(cfg.get("tie_weights", True))

    per_layer = 11 if qk_norm else 9
    expected_count = 1 + n_layers * per_layer + 1 + (0 if tie_weights else 1)
    if len(raw_tensors) != expected_count:
        raise ValueError(
            f"Unexpected tensor count: got {len(raw_tensors)}, expected {expected_count} "
            f"(n_layers={n_layers}, qk_norm={qk_norm}, tie_weights={tie_weights})"
        )

    def cast_2d(arr: np.ndarray, transpose: bool, expected_shape: tuple[int, int], label: str) -> np.ndarray:
        if tuple(arr.shape) != expected_shape:
            raise ValueError(f"{label}: expected raw shape {expected_shape}, got {arr.shape}")
        if transpose:
            arr = arr.T
        arr = arr.astype(np.float16 if dtype == "f16" else np.float32)
        return np.ascontiguousarray(arr)

    def cast_1d(arr: np.ndarray, expected_len: int, label: str) -> np.ndarray:
        if tuple(arr.shape) != (expected_len,):
            raise ValueError(f"{label}: expected raw shape ({expected_len},), got {arr.shape}")
        # RMSNorm 重みは常に F32 で保持（llama.cpp 標準）
        return np.ascontiguousarray(arr.astype(np.float32))

    mapped: list[tuple[str, np.ndarray]] = []
    pos = 0

    # 1. Token Embedding: Burn [V, D] -> GGUF [V, D] (ne[0]=D, ne[1]=V)
    mapped.append(("token_embd.weight", cast_2d(raw_tensors[pos][1], False, (vocab_size, d_model), "token_embd")))
    pos += 1

    # 2. Transformer Blocks (Burn Linear は [d_in, d_out]、GGUF は [d_out, d_in] のため転置)
    for i in range(n_layers):
        mapped.append((f"blk.{i}.attn_norm.weight", cast_1d(raw_tensors[pos][1], d_model, f"blk.{i}.attn_norm")))
        pos += 1
        mapped.append((f"blk.{i}.attn_q.weight", cast_2d(raw_tensors[pos][1], True, (d_model, d_model), f"blk.{i}.attn_q")))
        pos += 1
        mapped.append((f"blk.{i}.attn_k.weight", cast_2d(raw_tensors[pos][1], True, (d_model, kv_dim), f"blk.{i}.attn_k")))
        pos += 1
        mapped.append((f"blk.{i}.attn_v.weight", cast_2d(raw_tensors[pos][1], True, (d_model, kv_dim), f"blk.{i}.attn_v")))
        pos += 1
        mapped.append((f"blk.{i}.attn_output.weight", cast_2d(raw_tensors[pos][1], True, (d_model, d_model), f"blk.{i}.attn_output")))
        pos += 1
        if qk_norm:
            mapped.append((f"blk.{i}.attn_q_norm.weight", cast_1d(raw_tensors[pos][1], d_head, f"blk.{i}.attn_q_norm")))
            pos += 1
            mapped.append((f"blk.{i}.attn_k_norm.weight", cast_1d(raw_tensors[pos][1], d_head, f"blk.{i}.attn_k_norm")))
            pos += 1
        mapped.append((f"blk.{i}.ffn_norm.weight", cast_1d(raw_tensors[pos][1], d_model, f"blk.{i}.ffn_norm")))
        pos += 1
        mapped.append((f"blk.{i}.ffn_gate.weight", cast_2d(raw_tensors[pos][1], True, (d_model, d_ff), f"blk.{i}.ffn_gate")))
        pos += 1
        mapped.append((f"blk.{i}.ffn_up.weight", cast_2d(raw_tensors[pos][1], True, (d_model, d_ff), f"blk.{i}.ffn_up")))
        pos += 1
        mapped.append((f"blk.{i}.ffn_down.weight", cast_2d(raw_tensors[pos][1], True, (d_ff, d_model), f"blk.{i}.ffn_down")))
        pos += 1

    # 3. Final RMSNorm
    mapped.append(("output_norm.weight", cast_1d(raw_tensors[pos][1], d_model, "output_norm")))
    pos += 1

    # 4. LM Head (Weight Tying 時は省略し、llama.cpp 側で token_embd.weight を自動共有)
    if not tie_weights:
        mapped.append(("output.weight", cast_2d(raw_tensors[pos][1], True, (d_model, vocab_size), "output")))
        pos += 1

    assert pos == len(raw_tensors)
    return mapped


YAKINIKU_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}### システム:\n{{ message['content'] }}\n"
    "{% elif message['role'] == 'user' %}### ユーザー:\n{{ message['content'] }}\n"
    "{% elif message['role'] == 'assistant' %}### アシスタント:\n{{ message['content'] }}{{ eos_token }}\n"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}### アシスタント:\n{% endif %}"
)


def export_gguf(
    ckpt_dir: Path,
    out_path: Path,
    dtype: str = "f16",
    pre_tokenizer: str = "qwen2",
    chat_template: str = "none",
) -> None:
    cfg = tomllib.loads((ckpt_dir / "config.toml").read_text(encoding="utf-8"))
    tok_json = json.loads((ckpt_dir / "tokenizer.json").read_text(encoding="utf-8"))

    if cfg.get("architecture") != "baseline_transformer":
        raise ValueError(f"Unsupported architecture for GGUF export: {cfg.get('architecture')}")

    qk_norm = bool(cfg.get("qk_norm", True))
    arch = "qwen3" if qk_norm else "llama"
    vocab_size = int(cfg["vocab_size"])
    d_model = int(cfg["d_model"])
    n_heads = int(cfg["n_heads"])
    d_head = d_model // n_heads

    # 1. SafeTensors 読み込み（param_00000_... の昇順）
    raw_tensors: list[tuple[str, np.ndarray]] = []
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="numpy") as f:
        for name in sorted(f.keys()):
            raw_tensors.append((name, f.get_tensor(name)))

    tensors = map_baseline_tensors(raw_tensors, cfg, dtype)
    tokens, token_types, merges = build_gguf_vocab(tok_json, vocab_size)

    # 2. GGUF メタデータ構築（llama.cpp qwen3 / llama 必須キー網羅）
    kvs = [
        pack_kv_str("general.architecture", arch),
        pack_kv_str("general.type", "model"),
        pack_kv_str("general.name", f"Yakiniku-{d_model}d-{cfg['n_layers']}L"),
        pack_kv_u32("general.file_type", LLAMA_FTYPE_MOSTLY_F16 if dtype == "f16" else LLAMA_FTYPE_ALL_F32),
        pack_kv_u32("general.quantization_version", 2),
        pack_kv_u32(f"{arch}.vocab_size", vocab_size),
        pack_kv_u32(f"{arch}.context_length", int(cfg["max_seq_len"])),
        pack_kv_u32(f"{arch}.embedding_length", d_model),
        pack_kv_u32(f"{arch}.block_count", int(cfg["n_layers"])),
        pack_kv_u32(f"{arch}.feed_forward_length", int(cfg["d_ff"])),
        pack_kv_u32(f"{arch}.attention.head_count", n_heads),
        pack_kv_u32(f"{arch}.attention.head_count_kv", int(cfg["n_kv_heads"])),
        pack_kv_u32(f"{arch}.attention.key_length", d_head),
        pack_kv_u32(f"{arch}.attention.value_length", d_head),
        pack_kv_f32(f"{arch}.attention.layer_norm_rms_epsilon", float(cfg["rms_norm_eps"])),
        pack_kv_u32(f"{arch}.rope.dimension_count", d_head),
        pack_kv_f32(f"{arch}.rope.freq_base", float(cfg["rope_theta"])),
        # Tokenizer メタデータ（学習時 Tokenizer の完全埋め込み）
        pack_kv_str("tokenizer.ggml.model", "gpt2"),
        pack_kv_str("tokenizer.ggml.pre", pre_tokenizer),
        pack_kv_str_array("tokenizer.ggml.tokens", tokens),
        pack_kv_i32_array("tokenizer.ggml.token_type", token_types),
        pack_kv_str_array("tokenizer.ggml.merges", merges),
        pack_kv_u32("tokenizer.ggml.bos_token_id", SPECIAL_BOS),
        pack_kv_u32("tokenizer.ggml.eos_token_id", SPECIAL_EOS),
        pack_kv_u32("tokenizer.ggml.padding_token_id", SPECIAL_PAD),
        pack_kv_u32("tokenizer.ggml.unknown_token_id", SPECIAL_UNK),
        pack_kv_bool("tokenizer.ggml.add_bos_token", False),
        pack_kv_bool("tokenizer.ggml.add_eos_token", False),
    ]
    if chat_template == "yakiniku":
        kvs.append(pack_kv_str("tokenizer.chat_template", YAKINIKU_CHAT_TEMPLATE))

    tensor_infos = bytearray()
    data_offset = 0
    aligned_payloads: list[tuple[int, bytes]] = []
    total_params = 0

    for name, arr in tensors:
        ggml_type = GGML_TYPE_F16 if arr.dtype == np.float16 else GGML_TYPE_F32
        raw = arr.tobytes()
        total_params += int(arr.size)
        aligned_off = align_offset(data_offset)
        pad = aligned_off - data_offset
        aligned_payloads.append((pad, raw))
        # GGUF は次元を逆順（ne[0] = 最内次元）で格納
        dims = list(reversed(arr.shape))
        tensor_infos += pack_string(name)
        tensor_infos += struct.pack("<I", len(dims))
        for d in dims:
            tensor_infos += struct.pack("<Q", int(d))
        tensor_infos += struct.pack("<IQ", ggml_type, aligned_off)
        data_offset = aligned_off + len(raw)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)))
        for kv in kvs:
            f.write(kv)
        f.write(tensor_infos)
        cur = f.tell()
        pad0 = align_offset(cur) - cur
        if pad0:
            f.write(b"\x00" * pad0)
        for pad, raw in aligned_payloads:
            if pad:
                f.write(b"\x00" * pad)
            f.write(raw)

    print(
        f"Exported GGUF v3 ({arch}, {dtype}, pre={pre_tokenizer}): {out_path} "
        f"({out_path.stat().st_size / (1024 * 1024):.2f} MiB, {len(tensors)} tensors, "
        f"{total_params:,} params, {len(kvs)} KV metadata, {len(merges)} BPE merges)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Yakiniku checkpoint to llama.cpp-compatible GGUF v3")
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    parser.add_argument("--pre-tokenizer", default="qwen2", help="llama.cpp tokenizer.ggml.pre (default: qwen2)")
    parser.add_argument("--chat-template", choices=["none", "yakiniku"], default="none", help="GGUF tokenizer.chat_template (SFT モデルは yakiniku)")
    args = parser.parse_args()
    export_gguf(args.ckpt_dir, args.out, args.dtype, args.pre_tokenizer, args.chat_template)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
