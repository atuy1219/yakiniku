#!/usr/bin/env python3
"""Yakiniku SafeTensors チェックポイントから GGUF v3 フォーマットへ変換するエクスポータ。

仕様: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""

from __future__ import annotations

import argparse
import json
import struct
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_str(k: str, v: str) -> bytes:
    return pack_string(k) + struct.pack("<I", GGUF_TYPE_STRING) + pack_string(v)


def pack_kv_u32(k: str, v: int) -> bytes:
    return pack_string(k) + struct.pack("<II", GGUF_TYPE_UINT32, v)


def pack_kv_f32(k: str, v: float) -> bytes:
    return pack_string(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, v)


def pack_kv_str_array(k: str, items: list[str]) -> bytes:
    header = pack_string(k) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(items))
    return header + b"".join(pack_string(x) for x in items)


def align_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def export_gguf(ckpt_dir: Path, out_path: Path, dtype: str = "f16") -> None:
    cfg = tomllib.loads((ckpt_dir / "config.toml").read_text(encoding="utf-8"))
    tok_json = json.loads((ckpt_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab_tokens = [bytes(b).decode("utf-8", errors="replace") for b in tok_json["id_to_bytes"]]

    tensors: list[tuple[str, np.ndarray]] = []
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="numpy") as f:
        for name in f.keys():
            arr = f.get_tensor(name)
            if dtype == "f16" and arr.ndim >= 2:
                arr = arr.astype(np.float16)
            else:
                arr = arr.astype(np.float32)
            tensors.append((name, np.ascontiguousarray(arr)))

    kvs = [
        pack_kv_str("general.architecture", "llama"),
        pack_kv_str("general.name", f"yakiniku-{cfg['architecture']}"),
        pack_kv_u32("llama.vocab_size", int(cfg["vocab_size"])),
        pack_kv_u32("llama.context_length", int(cfg["max_seq_len"])),
        pack_kv_u32("llama.embedding_length", int(cfg["d_model"])),
        pack_kv_u32("llama.block_count", int(cfg["n_layers"])),
        pack_kv_u32("llama.feed_forward_length", int(cfg["d_ff"])),
        pack_kv_u32("llama.attention.head_count", int(cfg["n_heads"])),
        pack_kv_u32("llama.attention.head_count_kv", int(cfg["n_kv_heads"])),
        pack_kv_f32("llama.rope.freq_base", float(cfg["rope_theta"])),
        pack_kv_f32("llama.attention.layer_norm_rms_epsilon", float(cfg["rms_norm_eps"])),
        pack_kv_str_array("tokenizer.ggml.tokens", vocab_tokens),
    ]

    tensor_infos = bytearray()
    data_offset = 0
    aligned_payloads: list[tuple[int, bytes]] = []
    for name, arr in tensors:
        ggml_type = GGML_TYPE_F16 if arr.dtype == np.float16 else GGML_TYPE_F32
        raw = arr.tobytes()
        aligned_off = align_offset(data_offset)
        pad = aligned_off - data_offset
        aligned_payloads.append((pad, raw))
        # GGUF stores dimensions in reverse order (ne[0] = innermost)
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
        f"Exported GGUF v3 ({dtype}): {out_path} "
        f"({out_path.stat().st_size / (1024 * 1024):.2f} MiB, {len(tensors)} tensors)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Yakiniku checkpoint to GGUF v3")
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    args = parser.parse_args()
    export_gguf(args.ckpt_dir, args.out, args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
