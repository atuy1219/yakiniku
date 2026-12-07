#!/usr/bin/env python3
"""FineWeb2-Edu Japanese から大規模日本語コーパスをストリーミング取得し、
24,576 語彙の Byte-level BPE トークナイザー（Yakiniku ByteBpeTokenizer JSON 互換）と
SHA-256 整合性検証付き .ybin バイナリを高速生成する補助スクリプト。

一次ソース: https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\b0\d{1,4}-\d{1,4}-\d{3,4}\b")

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]
SPECIAL_EOS = 2
YBIN_MAGIC = b"YKBIN001"
YBIN_VERSION = 1


def bytes_to_unicode() -> dict[int, str]:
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
    return dict(zip(bs, [chr(c) for c in cs]))


def clean_text(text: str) -> str:
    text = text.strip()
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text


def build_yakiniku_tokenizer_and_remap(hf_tok_json: dict) -> tuple[dict, dict[int, int]]:
    """HF ByteLevel BPE JSON を Yakiniku ByteBpeTokenizer JSON 形式へロスレス変換し、
    HF ID -> Yakiniku ID のリマップ辞書を返す。
    """
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    model = hf_tok_json["model"]
    hf_vocab: dict[str, int] = model["vocab"]
    raw_merges = model["merges"]

    # Yakiniku ID 規約:
    #   0..3: <|pad|>, <|bos|>, <|eos|>, <|unk|>
    #   4..259: 単一バイト 0x00..0xFF
    #   260..: BPE マージ順に採番
    id_to_bytes: list[list[int]] = [list(s.encode("utf-8")) for s in SPECIAL_TOKENS]
    for b in range(256):
        id_to_bytes.append([b])

    token_str_to_yk_id: dict[str, int] = {}
    for idx, s in enumerate(SPECIAL_TOKENS):
        token_str_to_yk_id[s] = idx
    for b in range(256):
        token_str_to_yk_id[b2u[b]] = 4 + b

    merges: list[list] = []
    for m in raw_merges:
        if isinstance(m, str):
            left_s, right_s = m.split(" ", 1)
        else:
            left_s, right_s = m[0], m[1]
        if left_s not in token_str_to_yk_id or right_s not in token_str_to_yk_id:
            continue
        merged_s = left_s + right_s
        if merged_s in token_str_to_yk_id:
            continue
        left_id = token_str_to_yk_id[left_s]
        right_id = token_str_to_yk_id[right_s]
        new_id = len(id_to_bytes)
        merged_bytes = [u2b[ch] for ch in merged_s]
        id_to_bytes.append(merged_bytes)
        token_str_to_yk_id[merged_s] = new_id
        merges.append([[left_id, right_id], new_id])

    hf_to_yk: dict[int, int] = {}
    for tok_s, hf_id in hf_vocab.items():
        if tok_s in token_str_to_yk_id:
            hf_to_yk[hf_id] = token_str_to_yk_id[tok_s]

    yk_json = {
        "vocab_size": len(id_to_bytes),
        "id_to_bytes": id_to_bytes,
        "merges": merges,
    }
    return yk_json, hf_to_yk


def write_ybin(out_path: Path, token_arr: array.array) -> int:
    if sys.byteorder != "little":
        token_arr.byteswap()
    raw = token_arr.tobytes()
    digest = hashlib.sha256(raw).digest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(YBIN_MAGIC)
        f.write(struct.pack("<I", YBIN_VERSION))
        f.write(struct.pack("<Q", len(token_arr)))
        f.write(digest)
        f.write(raw)
    return len(token_arr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast 24k Japanese Byte-BPE + .ybin builder")
    parser.add_argument("--out-ybin", type=Path, required=True)
    parser.add_argument("--out-tokenizer", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=24576)
    parser.add_argument("--target-mb", type=float, default=420.0, help="日本語テキスト目標容量 (MB, 420MB ≈ 100M+ tokens)")
    parser.add_argument("--tokenizer-train-mb", type=float, default=40.0, help="トークナイザー学習に使う先頭容量 (MB)")
    parser.add_argument("--subset", default="sample_10BT")
    parser.add_argument("--min-score", type=float, default=2.5)
    parser.add_argument("--input-txt", type=Path, default=None, help="既存のローカルテキストを使う場合（テスト用）")
    args = parser.parse_args()

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    t0 = time.time()
    docs: list[str] = []
    train_docs: list[str] = []
    written_bytes = 0
    train_bytes = 0
    target_bytes = int(args.target_mb * 1024 * 1024)
    train_limit = int(args.tokenizer_train_mb * 1024 * 1024)

    if args.input_txt is not None:
        raw_txt = args.input_txt.read_text(encoding="utf-8")
        for d in raw_txt.split("<|eos|>"):
            d = clean_text(d)
            if len(d) >= 16:
                docs.append(d)
                train_docs.append(d)
                written_bytes += len(d.encode("utf-8"))
    else:
        from datasets import load_dataset

        ds = load_dataset(
            "hotchpotch/fineweb-2-edu-japanese",
            name=args.subset,
            split="train",
            streaming=True,
        )
        seen_hashes: set[bytes] = set()
        for row in ds:
            score = row.get("score", 3.0)
            if score is not None and float(score) < args.min_score:
                continue
            txt = clean_text(str(row.get("text", "")))
            if len(txt) < 64:
                continue
            h = hashlib.sha256(txt.encode("utf-8")).digest()[:16]
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            txt = txt.replace("\r\n", "\n")
            b_len = len(txt.encode("utf-8"))
            docs.append(txt)
            written_bytes += b_len
            if train_bytes < train_limit:
                train_docs.append(txt)
                train_bytes += b_len
            if written_bytes >= target_bytes:
                break

    print(
        f"[{time.time()-t0:.1f}s] Collected {len(docs):,} docs ({written_bytes/(1024*1024):.1f} MiB; "
        f"tokenizer sample={len(train_docs):,} docs)",
        flush=True,
    )

    # 1. Train Byte-level BPE with HuggingFace Rust tokenizers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(train_docs, trainer=trainer)
    hf_json = json.loads(tok.to_str())
    yk_json, hf_to_yk = build_yakiniku_tokenizer_and_remap(hf_json)

    args.out_tokenizer.parent.mkdir(parents=True, exist_ok=True)
    args.out_tokenizer.write_text(json.dumps(yk_json, ensure_ascii=False), encoding="utf-8")
    print(
        f"[{time.time()-t0:.1f}s] Trained tokenizer: vocab_size={yk_json['vocab_size']} "
        f"merges={len(yk_json['merges'])} -> {args.out_tokenizer}",
        flush=True,
    )

    # 2. Fast batch encode -> .ybin (u16)
    all_ids = array.array("H")
    total_chars = 0
    total_utf8_bytes = 0
    batch_size = 512
    for i in range(0, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        encs = tok.encode_batch(batch)
        for doc, enc in zip(batch, encs):
            total_chars += len(doc)
            total_utf8_bytes += len(doc.encode("utf-8"))
            for hid in enc.ids:
                all_ids.append(hf_to_yk[hid])
            all_ids.append(SPECIAL_EOS)

    n_tokens = write_ybin(args.out_ybin, all_ids)
    cpt = total_chars / max(n_tokens, 1)
    bpt = total_utf8_bytes / max(n_tokens, 1)
    print(
        json.dumps(
            {
                "vocab_size": yk_json["vocab_size"],
                "merges": len(yk_json["merges"]),
                "docs": len(docs),
                "total_tokens": n_tokens,
                "chars_per_token": round(cpt, 3),
                "bytes_per_token": round(bpt, 3),
                "elapsed_sec": round(time.time() - t0, 2),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
