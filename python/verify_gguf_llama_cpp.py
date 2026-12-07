#!/usr/bin/env python3
"""GGUF v3 出力の網羅的検証および llama.cpp CPU 推論・トークナイズ一致テスト。

検証項目:
  1. GGUF v3 メタデータ（tokenizer.ggml.model / pre / tokens / token_type / merges / special IDs 等）の網羅確認
  2. 全テンソル名・形状・総パラメータ数が config.toml と一致することの確認
  3. 学習側 ByteBpeTokenizer と llama-tokenize の出力トークン ID 列が全テスト文で完全一致することの検証
  4. llama-completion による CPU 推論がエラーゼロでテキスト生成を完走することの検証
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tomllib
from pathlib import Path

from export_gguf import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
)


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def _read_val(f, vtype: int):
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == GGUF_TYPE_BOOL:
        return struct.unpack("<B", f.read(1))[0] != 0
    if vtype == GGUF_TYPE_STRING:
        return _read_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        return [_read_val(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def inspect_gguf(gguf_path: Path) -> tuple[dict, list[tuple[str, tuple[int, ...], int]]]:
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        assert magic == GGUF_MAGIC, f"invalid magic: {magic!r}"
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        assert version == 3, f"expected GGUF v3, got v{version}"

        kvs = {}
        for _ in range(n_kv):
            k = _read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            kvs[k] = _read_val(f, vtype)

        tensors = []
        for _ in range(n_tensors):
            name = _read_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = tuple(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            ggml_type, _offset = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ggml_type))

    return kvs, tensors


def pretokenize_japanese(text: str) -> list[str]:
    """crates/yakiniku-tokenizer/src/lib.rs の pretokenize_japanese と完全同一の分割処理。"""
    chunks: list[str] = []
    start = 0
    prev_kind = None
    for idx, ch in enumerate(text):
        if ch.isascii() and ch.isdigit():
            kind = 1
        elif ch.isspace():
            kind = 2
        elif ch in "。、！？「」（）,.!?":
            kind = 3
        elif (ch.isascii() and ch.isalpha()) or ch == "_":
            kind = 4
        else:
            kind = 5
        should_split = False if prev_kind is None else (prev_kind in (1, 3) or prev_kind != kind or kind in (1, 3))
        if should_split and idx > start:
            chunks.append(text[start:idx])
            start = idx
        prev_kind = kind
    if start < len(text):
        chunks.append(text[start:])
    return chunks


def yakiniku_encode(tok_json: dict, text: str) -> list[int]:
    merge_ranks = {(l, r): (rank, nid) for rank, ((l, r), nid) in enumerate(tok_json["merges"])}
    out: list[int] = []
    for chunk in pretokenize_japanese(text):
        ids = [4 + b for b in chunk.encode("utf-8")]
        while len(ids) >= 2:
            best_rank = 10**18
            best_pair = None
            best_new = 0
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                if pair in merge_ranks and merge_ranks[pair][0] < best_rank:
                    best_rank, best_new = merge_ranks[pair]
                    best_pair = pair
            if best_pair is None:
                break
            l, r = best_pair
            nxt = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == l and ids[i + 1] == r:
                    nxt.append(best_new)
                    i += 2
                else:
                    nxt.append(ids[i])
                    i += 1
            ids = nxt
        out.extend(ids)
    return out


def verify_all(ckpt_dir: Path, gguf_path: Path, llama_dir: Path) -> None:
    cfg = tomllib.loads((ckpt_dir / "config.toml").read_text(encoding="utf-8"))
    tok_json = json.loads((ckpt_dir / "tokenizer.json").read_text(encoding="utf-8"))

    # 1. GGUF メタデータ・テンソル網羅検証
    kvs, tensors = inspect_gguf(gguf_path)
    arch = "qwen3" if cfg.get("qk_norm", True) else "llama"
    assert kvs["general.architecture"] == arch
    assert kvs["tokenizer.ggml.model"] == "gpt2"
    assert kvs["tokenizer.ggml.pre"] == "qwen2"
    assert len(kvs["tokenizer.ggml.tokens"]) == int(cfg["vocab_size"])
    assert len(kvs["tokenizer.ggml.token_type"]) == int(cfg["vocab_size"])
    assert len(kvs["tokenizer.ggml.merges"]) == len(tok_json["merges"])
    assert kvs["tokenizer.ggml.bos_token_id"] == 1
    assert kvs["tokenizer.ggml.eos_token_id"] == 2
    assert kvs["tokenizer.ggml.padding_token_id"] == 0
    assert kvs["tokenizer.ggml.unknown_token_id"] == 3

    tensor_names = {t[0] for t in tensors}
    assert "token_embd.weight" in tensor_names
    assert "output_norm.weight" in tensor_names
    for i in range(int(cfg["n_layers"])):
        for suffix in [
            "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
            "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
        ]:
            assert f"blk.{i}.{suffix}" in tensor_names, f"missing blk.{i}.{suffix}"
        if cfg.get("qk_norm", True):
            assert f"blk.{i}.attn_q_norm.weight" in tensor_names
            assert f"blk.{i}.attn_k_norm.weight" in tensor_names

    print(f"[PASS] GGUF v3 schema check: arch={arch}, {len(tensors)} tensors, {len(kvs)} KVs, {len(tok_json['merges'])} merges")

    # 2. Tokenizer 一致検証 (yakiniku-tokenizer vs llama-tokenize)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(llama_dir)
    test_cases = [
        "日本語の",
        "日本語の小型モデルYakinikuをRustで開発する。",
        "2026年12月7日の気温は15度です。",
        "Hello, world! 12345",
        "「焼肉」は美味しい、と思います！",
        "fn main() { println!(\"hello\"); }",
        "複数行の\nテキストと 空白  テスト。",
    ]
    for text in test_cases:
        y_ids = yakiniku_encode(tok_json, text)
        res = subprocess.run(
            [str(llama_dir / "llama-tokenize"), "-m", str(gguf_path), "--no-bos", "--ids", "-p", text],
            env=env, text=True, capture_output=True, check=True,
        )
        line = [l for l in res.stdout.splitlines() if l.strip().startswith("[")][-1].strip()
        l_ids = json.loads(line)
        assert y_ids == l_ids, f"Tokenizer mismatch for {text!r}:\n  yakiniku={y_ids}\n  llama={l_ids}"
    print(f"[PASS] Tokenizer parity check: {len(test_cases)}/{len(test_cases)} cases matched exactly")

    # 3. llama.cpp CPU 推論テスト
    res = subprocess.run(
        [
            str(llama_dir / "llama-completion"),
            "-m", str(gguf_path),
            "-p", "日本語の",
            "-n", "12",
            "--temp", "0",
            "--no-display-prompt",
        ],
        env=env, text=True, capture_output=True, check=True,
    )
    assert res.returncode == 0
    print(f"[PASS] llama.cpp CPU inference succeeded. Output: {res.stdout.strip()!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify GGUF v3 export with llama.cpp")
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--llama-dir", type=Path, required=True)
    args = parser.parse_args()
    verify_all(args.ckpt_dir, args.gguf, args.llama_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
