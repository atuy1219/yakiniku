#!/usr/bin/env python3
"""FineWeb2-Edu Japanese (hotchpotch/fineweb-2-edu-japanese) から日本語コーパスをストリーミング取得し、
Yakiniku 用のテキストコーパス (.txt) および事前確認メタデータを生成する補助スクリプト。

一次ソース: https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\b0\d{1,4}-\d{1,4}-\d{3,4}\b")


def clean_text(text: str) -> str:
    text = text.strip()
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="Stream FineWeb2-Edu Japanese for Yakiniku")
    parser.add_argument("--out-txt", type=Path, required=True, help="出力テキストファイルパス")
    parser.add_argument("--target-mb", type=float, default=25.0, help="取得する日本語テキスト容量 (MB)")
    parser.add_argument("--subset", default="sample_10BT", help="HF データセットサブセット名")
    parser.add_argument("--min-score", type=float, default=2.5, help="教育的品質スコア下限")
    args = parser.parse_args()

    from datasets import load_dataset

    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(
        "hotchpotch/fineweb-2-edu-japanese",
        name=args.subset,
        split="train",
        streaming=True,
    )

    target_bytes = int(args.target_mb * 1024 * 1024)
    seen_hashes: set[bytes] = set()
    written_bytes = 0
    docs = 0

    with args.out_txt.open("w", encoding="utf-8") as f:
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
            line = txt.replace("\r\n", "\n") + "\n<|eos|>\n"
            b = line.encode("utf-8")
            f.write(line)
            written_bytes += len(b)
            docs += 1
            if written_bytes >= target_bytes:
                break

    print(
        f"Prepared FineWeb2-Edu Japanese: docs={docs}, bytes={written_bytes:,} "
        f"({written_bytes / (1024 * 1024):.2f} MiB) -> {args.out_txt}",
        flush=True,
    )
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
