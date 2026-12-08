#!/usr/bin/env python3
"""FineWeb2-Edu Japanese + 日本語 Wikipedia から高純度な日本語コーパスを生成し、
24,576 語彙の Byte-level BPE トークナイザー（新規学習または既存再利用）と
SHA-256 整合性検証付き .ybin バイナリを高速生成する補助スクリプト。

一次ソース:
- https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese
- https://huggingface.co/datasets/wikimedia/wikipedia
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import random
import re
import struct
import sys
import time
from pathlib import Path

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\b0\d{1,4}[-‐ー−\s]\d{1,4}[-‐ー−\s]\d{3,4}\b|\b0\d{9,10}\b|TEL\s*[:：]|FAX\s*[:：])", re.IGNORECASE)
URL_RE = re.compile(r"(?:https?://\S+|ftp://\S+|\bwww\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}\S*)", re.IGNORECASE)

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


def clean_document(text: str) -> str:
    """URL・メールアドレス・電話番号・パイプ表組み・定型フッターを含む行を丸ごと除去する。
    プレースホルダ置換（[EMAIL]/[PHONE]等）は行わず、ノイズ行自体を除外する。
    """
    clean_lines: list[str] = []
    for raw_line in text.replace("\r\n", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if EMAIL_RE.search(line) or PHONE_RE.search(line) or URL_RE.search(line):
            continue
        # ナビゲーション・表組み・記号羅列行を除外
        if line.count("|") >= 2 or line.startswith("|") or line.endswith("|"):
            continue
        if "[EMAIL]" in line or "[PHONE]" in line:
            continue
        clean_lines.append(line)

    cleaned = "\n".join(clean_lines).strip()
    if len(cleaned) < 128:
        return ""
    # ASCII 記号過多のドキュメントを除外
    sym_count = sum(1 for c in cleaned if c in "|[]{}<>@#*_~=`\\^")
    if sym_count / max(len(cleaned), 1) > 0.08:
        return ""
    return cleaned


def build_yakiniku_tokenizer_and_remap(hf_tok_json: dict) -> tuple[dict, dict[int, int]]:
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    model = hf_tok_json["model"]
    hf_vocab: dict[str, int] = model["vocab"]
    raw_merges = model["merges"]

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


def load_hf_tokenizer_from_yakiniku(yk_tok_path: Path):
    """既存の Yakiniku ByteBpeTokenizer JSON から高速な HF ByteLevel BPE を再構築する。"""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    yk = json.loads(yk_tok_path.read_text(encoding="utf-8"))
    b2u = bytes_to_unicode()
    id_to_bytes = yk["id_to_bytes"]
    raw_merges = yk["merges"]

    vocab: dict[str, int] = {}
    id_to_str: list[str] = []
    for idx, b_arr in enumerate(id_to_bytes):
        if idx < len(SPECIAL_TOKENS):
            s = SPECIAL_TOKENS[idx]
        else:
            s = "".join(b2u[b] for b in b_arr)
        vocab[s] = idx
        id_to_str.append(s)

    merges: list[tuple[str, str]] = []
    for (l_id, r_id), _merged_id in raw_merges:
        merges.append((id_to_str[l_id], id_to_str[r_id]))

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    # HF ID == Yakiniku ID
    identity_map = {i: i for i in range(len(id_to_bytes))}
    return tok, yk, identity_map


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
    parser = argparse.ArgumentParser(description="Clean 24k Japanese Byte-BPE + .ybin builder (no URL/email/phone)")
    parser.add_argument("--out-ybin", type=Path, required=True)
    parser.add_argument("--out-tokenizer", type=Path, required=True)
    parser.add_argument("--reuse-tokenizer", type=Path, default=None, help="既存 Yakiniku tokenizer.json を再利用して .ybin をエンコード")
    parser.add_argument("--vocab-size", type=int, default=24576)
    parser.add_argument("--target-mb", type=float, default=360.0, help="FineWeb2-Edu JA 目標容量 (MB)")
    parser.add_argument("--wiki-mb", type=float, default=120.0, help="日本語 Wikipedia 混合容量 (MB, 0 で無効)")
    parser.add_argument("--tokenizer-train-mb", type=float, default=40.0)
    parser.add_argument("--subset", default="sample_10BT")
    parser.add_argument("--min-score", type=float, default=2.5)
    parser.add_argument("--input-txt", type=Path, default=None)
    args = parser.parse_args()

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    t0 = time.time()
    docs: list[str] = []
    train_docs: list[str] = []
    seen_hashes: set[bytes] = set()
    train_bytes = 0
    train_limit = int(args.tokenizer_train_mb * 1024 * 1024)

    def add_doc(raw_text: str) -> int:
        nonlocal train_bytes
        txt = clean_document(raw_text)
        if not txt:
            return 0
        h = hashlib.sha256(txt.encode("utf-8")).digest()[:16]
        if h in seen_hashes:
            return 0
        seen_hashes.add(h)
        b_len = len(txt.encode("utf-8"))
        docs.append(txt)
        if train_bytes < train_limit:
            train_docs.append(txt)
            train_bytes += b_len
        return b_len

    if args.input_txt is not None:
        raw_txt = args.input_txt.read_text(encoding="utf-8")
        for d in raw_txt.split("<|eos|>"):
            add_doc(d)
    else:
        from datasets import load_dataset

        # 1. FineWeb2-Edu Japanese
        fw_bytes = 0
        fw_target = int(args.target_mb * 1024 * 1024)
        if fw_target > 0:
            ds = load_dataset(
                "hotchpotch/fineweb-2-edu-japanese",
                name=args.subset,
                split="train",
                streaming=True,
            )
            for row in ds:
                score = row.get("score", 3.0)
                if score is not None and float(score) < args.min_score:
                    continue
                fw_bytes += add_doc(str(row.get("text", "")))
                if fw_bytes >= fw_target:
                    break
            print(f"[{time.time()-t0:.1f}s] FineWeb2-Edu JA clean: {fw_bytes/(1024*1024):.1f} MiB ({len(docs):,} docs)", flush=True)

        # 2. Japanese Wikipedia (factual encyclopedia knowledge)
        wiki_bytes = 0
        wiki_target = int(args.wiki_mb * 1024 * 1024)
        if wiki_target > 0:
            wiki_ds = load_dataset(
                "wikimedia/wikipedia",
                name="20231101.ja",
                split="train",
                streaming=True,
            )
            wiki_docs = 0
            for row in wiki_ds:
                added = add_doc(str(row.get("text", "")))
                if added > 0:
                    wiki_bytes += added
                    wiki_docs += 1
                if wiki_bytes >= wiki_target:
                    break
            print(f"[{time.time()-t0:.1f}s] Wikipedia JA clean: {wiki_bytes/(1024*1024):.1f} MiB ({wiki_docs:,} docs)", flush=True)

    # Shuffle documents deterministically so FineWeb2 and Wikipedia are evenly mixed
    rng = random.Random(42)
    rng.shuffle(docs)

    if args.reuse_tokenizer is not None:
        tok, yk_json, hf_to_yk = load_hf_tokenizer_from_yakiniku(args.reuse_tokenizer)
        if args.out_tokenizer.resolve() != args.reuse_tokenizer.resolve():
            args.out_tokenizer.parent.mkdir(parents=True, exist_ok=True)
            args.out_tokenizer.write_text(json.dumps(yk_json, ensure_ascii=False), encoding="utf-8")
        print(f"[{time.time()-t0:.1f}s] Reused tokenizer: vocab_size={yk_json['vocab_size']}", flush=True)
    else:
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
        print(f"[{time.time()-t0:.1f}s] Trained tokenizer: vocab_size={yk_json['vocab_size']}", flush=True)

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
    print(
        json.dumps(
            {
                "vocab_size": yk_json["vocab_size"],
                "merges": len(yk_json["merges"]),
                "docs": len(docs),
                "total_tokens": n_tokens,
                "chars_per_token": round(total_chars / max(n_tokens, 1), 3),
                "bytes_per_token": round(total_utf8_bytes / max(n_tokens, 1), 3),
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
