#!/usr/bin/env python3
"""日本語 SFT（指示学習）用 .ybin コーパスを生成する補助スクリプト。

PocketPal AI / llama.cpp の `tokenizer.chat_template`（`yakiniku` テンプレート）と完全一致する
対話フォーマット:
    ### ユーザー:
    {instruction}
    ### アシスタント:
    {response}<|eos|>

URL・メール・電話番号を含むサンプルは除外する。
"""

from __future__ import annotations

import argparse
import array
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from prepare_corpus_24k import (
    EMAIL_RE,
    PHONE_RE,
    SPECIAL_EOS,
    URL_RE,
    load_hf_tokenizer_from_yakiniku,
    write_ybin,
)

# 基本的な挨拶・自己紹介・一般常識のクリーンな日本語対話（オーバーフィット防止のため適度に混合）
CORE_JA_PAIRS: list[tuple[str, str]] = [
    ("こんにちは", "こんにちは！何かお手伝いできることはありますか？"),
    ("こんにちは！", "こんにちは！今日はどのようなご用件でしょうか？"),
    ("おはよう", "おはようございます！今日も良い一日になりますように。何かお手伝いしましょうか？"),
    ("こんばんは", "こんばんは！何か質問や調べたいことはありますか？"),
    ("ありがとう", "どういたしまして！他にも何かあればいつでも聞いてください。"),
    ("あなたは誰ですか？", "私は日本語を中心に学習した小型言語モデル「Yakiniku（焼肉）」です。質問への回答や文章作成などをお手伝いできます。"),
    ("自己紹介してください。", "はじめまして、Yakiniku（焼肉）と申します。Rust と Burn を使ってゼロから事前学習された日本語向けの小型 AI モデルです。"),
    ("日本の首都は？", "日本の首都は東京です。"),
    ("日本の首都はどこですか？", "日本の首都は東京（東京都）です。政治・経済・文化の中心地として機能しています。"),
    ("日本で一番高い山は？", "日本で一番高い山は富士山で、標高は3,776メートルです。"),
    ("1年は何日ありますか？", "平年は365日、うるう年は366日です。"),
    ("太陽はどちらから昇りますか？", "太陽は東から昇り、西へ沈みます。"),
    ("Rustとは何ですか？", "Rustは、メモリ安全性と高い実行性能を両立するシステムプログラミング言語です。ガベージコレクションなしで安全な並行処理を書ける点が特徴です。"),
    ("人工知能とは何ですか？", "人工知能（AI）は、人間の学習・推論・認識・言語理解などの知的な働きをコンピュータ上で実現する技術や研究分野の総称です。"),
    ("機械学習と深層学習の違いを簡単に教えてください。", "機械学習はデータから規則を学ぶ技術の総称で、深層学習（ディープラーニング）はその中でも多層のニューラルネットワークを用いる手法を指します。"),
]


def is_clean_pair(q: str, a: str) -> bool:
    if not q or not a:
        return False
    if len(q) < 2 or len(a) < 4 or len(q) + len(a) > 2000:
        return False
    for s in (q, a):
        if EMAIL_RE.search(s) or PHONE_RE.search(s) or URL_RE.search(s):
            return False
        if "[EMAIL]" in s or "[PHONE]" in s or s.count("|") >= 3:
            return False
    return True


def format_turn(user_text: str, assistant_text: str) -> str:
    return f"### ユーザー:\n{user_text.strip()}\n### アシスタント:\n{assistant_text.strip()}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Japanese SFT .ybin for Yakiniku (PocketPal chat_template compatible)")
    parser.add_argument("--tokenizer", type=Path, required=True, help="学習済み Yakiniku tokenizer.json")
    parser.add_argument("--out-ybin", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=30000)
    parser.add_argument("--epochs", type=int, default=2, help="SFT コーパスのエポック繰り返し回数")
    args = parser.parse_args()

    from datasets import load_dataset

    t0 = time.time()
    pairs: list[tuple[str, str]] = []

    # 1. kunishou/databricks-dolly-15k-ja (CC BY-SA 3.0)
    try:
        ds = load_dataset("kunishou/databricks-dolly-15k-ja", split="train")
        added = 0
        for row in ds:
            inst = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            out = str(row.get("output", "")).strip()
            q = f"{inst}\n{inp}".strip() if inp else inst
            if is_clean_pair(q, out):
                pairs.append((q, out))
                added += 1
        print(f"[{time.time()-t0:.1f}s] Loaded databricks-dolly-15k-ja: {added:,} clean pairs", flush=True)
    except Exception as e:
        print(f"[warn] databricks-dolly-15k-ja skipped: {e}", flush=True)

    # 2. fujiki/japanese_alpaca_data (補足指示データ)
    if len(pairs) < args.max_samples:
        try:
            ds2 = load_dataset("fujiki/japanese_alpaca_data", split="train")
            added = 0
            for row in ds2:
                inst = str(row.get("instruction", "")).strip()
                inp = str(row.get("input", "")).strip()
                out = str(row.get("output", "")).strip()
                q = f"{inst}\n{inp}".strip() if inp else inst
                if is_clean_pair(q, out):
                    pairs.append((q, out))
                    added += 1
                    if len(pairs) >= args.max_samples:
                        break
            print(f"[{time.time()-t0:.1f}s] Loaded japanese_alpaca_data: {added:,} clean pairs", flush=True)
        except Exception as e:
            print(f"[warn] japanese_alpaca_data skipped: {e}", flush=True)

    # 基本対話セットをバランス良く混合（各 20 回程度）
    for _ in range(20):
        pairs.extend(CORE_JA_PAIRS)

    rng = random.Random(42)
    tok, yk_json, hf_to_yk = load_hf_tokenizer_from_yakiniku(args.tokenizer)

    all_ids = array.array("H")
    total_examples = 0
    for _ep in range(args.epochs):
        rng.shuffle(pairs)
        texts = [format_turn(q, a) for q, a in pairs]
        batch_size = 512
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encs = tok.encode_batch(batch)
            for enc in encs:
                for hid in enc.ids:
                    all_ids.append(hf_to_yk[hid])
                all_ids.append(SPECIAL_EOS)
                total_examples += 1

    n_tokens = write_ybin(args.out_ybin, all_ids)
    print(
        json.dumps(
            {
                "unique_pairs": len(pairs),
                "total_examples": total_examples,
                "total_tokens": n_tokens,
                "vocab_size": yk_json["vocab_size"],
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
