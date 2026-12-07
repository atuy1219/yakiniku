# Yakiniku 評価基準・検証プロトコル・ベンチマーク記録 (`BENCHMARKS.md`)

> [!IMPORTANT]
> 本プロジェクトでは **「推測に基づく性能判断」を禁止** する。すべてのアーキテクチャ採否、カーネル最適化、GPU 選定は、本書に定める統一プロトコルでの実測値と自動検証テストの結果に基づいて決定する。

---

## 1. 比較実験の 3 大原則（公平性プロトコル）

Phase 4 以降のすべてのモデル比較は、以下の 3 軸のうち該当する軸を厳密に揃えて実施する。

1. **同一パラメータ数（Iso-Parameter）**: 実装モデルの `count_parameters()` 実測値が基準モデル（`95,380,864`）の $\pm 2\%$ 以内であること。
2. **同一学習トークン数（Iso-Token）**: 同一データ順・同一語彙・同一バッチサイズで規定トークン数（100M / 500M / 2B / 10B）を学習すること。
3. **同一計算予算（Iso-Compute / Iso-CU）**: 同一 FLOPs および同一 Colab Compute Units 消費時点での Validation Loss / 下流スコアを比較すること（学習速度が速いアーキテクチャの優位性を正当評価するため）。

---

## 2. 論文再現・品質保証テストスイート（必須ゲート）

すべてのモデル・カーネル実装は、学習ジョブへ投入する前に以下の 5 項目を `cargo test` でパスしなければならない。

| テスト項目 | 検証内容 | 合格基準 |
| --- | --- | --- |
| **1. パラメータ厳密算出** | モデルの全 `Param` テンソル要素数を集計 | 設計書の厳密値と 1 パラメータの誤差もなく一致 |
| **2. 因果性（Causality）** | 時刻 $t+1$ 以降の入力トークンをランダム改変し、時刻 $\le t$ の出力ロジットを比較 | 最大絶対誤差 $= 0$（浮動小数点非決定性がある場合 $< 10^{-6}$） |
| **3. 勾配検証（Grad Check）** | PyTorch 参照実装（FP64/FP32）または数値微分（有限差分）との勾配比較 | コサイン類似度 $> 0.9999$、相対誤差 $< 10^{-3}$ |
| **4. 数値精度・安定性** | BF16 / FP16 混在精度での NaN / Inf 発生有無、長系列（2,048 / 8,192）でのロジット最大値監視 | NaN / Inf ゼロ、ロジット発散なし |
| **5. 学習時と推論時の整合性** | 教師強制（Prefill 一括）とステップ毎自己回帰（KV キャッシュ / 再帰状態更新）の出力比較 | 最大絶対誤差 $< 10^{-4}$（FP32）、$< 10^{-2}$（BF16）。PHOTON は HierGen と RecGen の KL ダイバージェンスも記録 |

---

## 3. 全評価指標の定義

### 3.1 言語モデリング・日本語品質指標
- **Training Loss / Validation Loss**: 評価用ホールドアウト（日本語 Web・Wikipedia・数学・コードのドメイン別）におけるクロスエントロピー損失。
- **Perplexity (PPL)** および **Bits-per-Byte (BPB)**: トークナイザーが異なるモデル（語彙数比較・H-Net バイトレベル比較）を公平比較するため、トークン単位 PPL に加え **BPB（バイトあたりビット数）** を必須指標とする。
- **日本語トークン化効率**: 日本語評価コーパスに対する平均文字数/トークン、平均バイト数/トークン、Fertility。
- **日本語生成品質**: 固定プロンプト群（要約・解説・創作・論理推論・コード生成）での生成サンプル定性評価＋小型 LLM 向け評価セット（`llm-jp-eval` / JGLUE / 日本語常識推論のサブセット）。
- **長文処理能力**: コンテキスト長 2,048 / 4,096 / 8,192 での Needle-in-a-Haystack（日本語・多キー検索）正答率および位置別 Perplexity。

### 3.2 システム・効率指標
- **学習スループット**: `tokens/sec`（データ読み込み・チェックポイント保存込みの実効値と、純粋ステップ時間の両方を記録）および **MFU**（Model FLOPs Utilization）。
- **推論スループット**: Prefill `tokens/sec`、Decode `tokens/sec`（Batch=1 および Multi-query Batch=8/32）。
- **Time to First Token (TTFT)**: プロンプト長 128 / 512 / 2,048 における初回トークン出力までの遅延（ms）。
- **メモリ消費**: ピーク **VRAM 使用量**（MiB）およびホスト **RAM 使用量**（MiB）。
- **Throughput-per-Memory (TPM)**: PHOTON 論文準拠の効率指標（$\text{TPM} = \text{Throughput} / \text{Memory}$ [K tok/s/GiB]）。Prefill-heavy（PF: 2048 in / 128 out）と Decode-heavy（DE: 128 in / 2048 out）の両条件で計測。
- **コスト効率**: 消費 **Colab Compute Units (CU)** および **Tokens per CU**（1 CU あたり学習可能トークン数）。

---

## 4. ベンチマーク記録テンプレート（Phase 2〜6 実測値記入欄）

> [!NOTE]
> 以下は実測前の記録テンプレートである。未計測項目はすべて `TBD`（未計測）とし、推測値を記入しない。

### 4.1 トークナイザー比較（Phase 2）

| 候補 | 方式 | 語彙数 $V$ | 日本語 文字/tok | 日本語 Byte/tok | 英語 Byte/tok | コード Byte/tok | 0.1B Emb 比率 | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tok-bpe-16k` | Byte-BPE | 16,384 | TBD | TBD | TBD | TBD | 10.6% ($L=20$) | TBD |
| `tok-bpe-24k` | Byte-BPE | 24,576 | TBD | TBD | TBD | TBD | 16.5% ($L=18$) | TBD |
| `tok-bpe-32k` | Byte-BPE | 32,768 | TBD | TBD | TBD | TBD | 20.8% ($L=18$) | TBD |
| `tok-uni-24k` | Unigram | 24,576 | TBD | TBD | TBD | TBD | 16.5% ($L=18$) | TBD |

### 4.2 Colab GPU コスト効率計測（Phase 3・10M トークン）

| GPU | 精度 | Batch / Seq | 学習 tok/s | VRAM (GiB) | 実測 CU/h | Tokens / CU | 備考 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T4 (15.4GB, CUDA 13.0) | FP32 (未融合) | 4 / 256 | **1,502.1** (Base) / **1,574.3** (PHOTON) | <15.4 | TBD | TBD | Phase 3 初回 CUDA 動作確認完了 |
| L4 (24GB) | BF16 | TBD | TBD | TBD | TBD | TBD | TBD |
| A100 (40GB) | BF16 | TBD | TBD | TBD | TBD | TBD | TBD |

### 4.3 Phase 4 アーキテクチャ比較（100M トークン・Iso-Parameter）

| モデル / 構成 | 実測 Params | Val Loss | Val BPB | 学習 tok/s | 推論 DE tok/s | VRAM (GiB) | DE TPM | 消費 CU | 整合性テスト |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Baseline (AdamW)` | **95,380,864** (実測・200 tensors) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `Baseline + Muon` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `Baseline + Block AttnRes` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `Baseline + SLC (2x)` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `Baseline + TST` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `PHOTON (2x2, α=0.3)` | TBD (目標 95.38M) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `PHOTON (4x4, α=0.3)` | **95,381,248** (実測・187 tensors) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `Gated DeltaNet-2` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `MoR (Depth Recursion)` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `Mamba-3` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `H-Net (Byte-level)` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `BitNet b1.58` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

### 4.4 Phase 5〜6 本格学習・エッジ推論ベンチマーク

| ステージ / デバイス | モデル・量子化 | Context | Val Loss / PPL | TTFT (ms) | Decode tok/s | RAM / VRAM (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| Phase 5 (500M tok) | `Yakiniku-0.1B` (BF16) | 2,048 | TBD | TBD | TBD | TBD |
| Phase 5 (2B tok) | `Yakiniku-0.1B` (BF16) | 2,048 | TBD | TBD | TBD | TBD |
| Phase 5 (10B tok) | `Yakiniku-0.1B` (BF16) | 2,048 / 8,192 | TBD | TBD | TBD | TBD |
| Phase 6 PC (CPU / Vulkan) | `Yakiniku-0.1B` (FP16 / INT8 / INT4) | 2,048 | TBD | TBD | TBD | TBD |
| Phase 6 Android (Vulkan / CPU) | `Yakiniku-0.1B` (INT8 / INT4) | 2,048 | TBD | TBD | TBD | TBD |

---

## 5. 実測ログ（Phase 2 ローカル検証: 2026-12-07）

- **実テンソル厳密パラメータ算出 (`yakiniku inspect-params`)**:
  - `Yakiniku-0.1B-Base`: `95,380,864` パラメータ（`200` ユニークテンソル、設計値と 0 誤差一致）
  - `Yakiniku-0.1B-PHOTON`: `95,381,248` パラメータ（`187` ユニークテンソル、設計値と 0 誤差一致、Baseline 差 `+384`）
- **自動検証テストスイート (`cargo test --workspace`)**: 15/15 PASS（警告ゼロ）
  - 因果性（Baseline, Gated DeltaNet-2）: PASS（最大誤差 $< 10^{-5}$）
  - 学習/推論整合性（Baseline KV キャッシュ、Gated DeltaNet-2 再帰状態）: PASS（最大誤差 $< 10^{-4}$）
  - PHOTON 学習・勾配更新（損失減少確認）・RecGen 推論ステップ: PASS
  - Block AttnRes / SLC (2x) / MTP (k=2) / MoR / BitNet b1.58 数値安定性: PASS
  - 原子的チェックポイント保存・破損世代自動スキップ・自動再開: PASS
  - WSD Scheduler / Muon Newton-Schulz 特異値収束: PASS
  - 日本語 Byte-BPE ロスレス往復・圧縮率・`.ybin` mmap + 非同期プリフェッチ・INT8/INT4 量子化: PASS

---

## 6. 実測ログ（Phase 3 Colab Tesla T4 CUDA 検証: 2026-12-07）

- **接続環境**: Google Colab Pro (`SUBSCRIPTION_TIER_PRO`), Tesla T4 (15,360 MiB VRAM, Driver 580.82.07, CUDA 13.0), Rust `1.100.1`, `burn 0.22.1` + `cubecl-cuda 0.11.4`
- **実テンソルパラメータ算出（CUDA 上）**:
  - `Yakiniku-0.1B-Base`: `95,380,864` (200 tensors, 0.86s)
  - `Yakiniku-0.1B-PHOTON`: `95,381,248` (187 tensors, 0.75s)
- **学習スループット実測（FP32・`fusion` 未使用の初期ベースライン、`batch_size=4, seq_len=256`, warmup=1, steps=5）**:
  - `Yakiniku-0.1B-Base`: **`1,502.1 tokens/sec`**（3.409s, Loss `549.7047` -> `68.8653`）
  - `Yakiniku-0.1B-PHOTON`: **`1,574.3 tokens/sec`**（3.252s, Base 比 +4.8%, Total Loss `584.5770` -> `163.4676`, Recursive Loss `0.7912`）
- **ビルド最適化知見**: `Cargo.toml` の `[profile.release]` を `lto = false`, `codegen-units = 16` に変更し、Colab 2 vCPU 環境でのビルド時間を大幅短縮。次は `burn/fusion` + Mixed Precision (FP16/BF16) + L4/A100 での速度比較を実施予定。

---

## 7. 実測ログ（FineWeb2-Edu Japanese 実データ学習・再開検証・0.5B CUDA・GGUF 変換: 2026-12-07）

- **FineWeb2-Edu Japanese (`sample_10BT`) 前処理 & 独自日本語 Byte-BPE**:
  - 取得テキスト: 8.1 MiB -> `fineweb2_ja.ybin` (5.9 MiB, **`3,045,015` トークン**)
  - 日本語トークン化効率 (`vocab=1,024`, 検証用): `chars_per_token = 1.041`, `bytes_per_token = 2.976` (8.60s)
- **`Yakiniku-0.1B-Base` (95,380,864 params) FineWeb2-Edu Japanese 実データ学習 & 破損チェックポイント自動再開（Tesla T4 CUDA）**:
  - Run 1 (Step 0 -> 10, `batch=4, seq=256`, 5 ステップ毎保存): Loss `539.56` -> `534.62` (29.25s)
  - 強制中断・破損シミュレーション: `ckpt_step_00000010/model.safetensors` を意図的に破損
  - Run 2 (自動検出・自動再開): SHA-256 検証により破損世代をスキップし **`resumed_from_step = 5`** から自動再開 -> Step 15 完走 (`15,360` 累積トークン, Loss `539.42` -> `529.57`, 34.27s)
  - CUDA 推論生成 (`generate`) & GGUF v3 エクスポート (`export_gguf.py`): `yakiniku-0.1b-step15-f16.gguf` (**182.00 MiB, 200 tensors**, 1.2s) 正常出力
- **`Yakiniku-0.5B-Base` (491,591,168 params, 288 tensors) Tesla T4 CUDA 実測**:
  - 実テンソルパラメータ算出: **`491,591,168`** (設計値と 0 誤差一致, 0.62s)
  - 学習ステップ動作 (`batch=1, seq=128`, FP32): **`240.3 tokens/sec`** (Loss `966.89` -> `100.74`, 1.065s, OOM なし)

---

## 8. 実測ログ（`burn/fusion` + FP16 + バッチサイズ最適化ベンチマーク: 2026-12-07）

Tesla T4 (15,360 MiB VRAM, CUDA 13.0) 上での `Yakiniku-0.1B-Base` (95,380,864 params) 学習スループット実測:

| 精度 | `fusion` | Batch / Seq | Tokens / step | 学習速度 (`tokens/sec`) | 初期比 | 状態 |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | OFF | 4 / 256 | 1,024 | `1,502.1` | `1.00x` | 正常 |
| FP32 | ON | 8 / 256 | 2,048 | `3,321.0` | `2.21x` | 正常 |
| FP32 | ON | 16 / 256 | 4,096 | `3,522.5` | `2.35x` | 正常 |
| FP32 | ON | 16 / 512 | 8,192 | — | — | OOM |
| **FP16** | **ON** | **16 / 256** | **4,096** | **`6,401.0`** | **`4.26x`** | **正常 (Loss 546 -> 3.47)** |
| **FP16** | **ON** | **16 / 512** | **8,192** | **`6,474.9`** | **`4.31x`** | **正常 (FP32 では OOM の条件が完走)** |

- **PHOTON FP16 課題検知**: T4（BF16 非対応）で GradScaler なしの FP16 を PHOTON に適用すると `cosine_distance` 周辺でアンダーフローによる `NaN` を確認。PHOTON の混合精度学習は BF16 ネイティブ対応 GPU（L4 / A100）または損失スケーリング（GradScaler）導入が必須。
- **10M / 100M トークン学習所要時間見積もり（T4 `f16 + fusion`, `6,475 tok/s` 基準）**:
  - 10M トークン: 約 **25.7 分**（~0.47 CU）
  - 100M トークン: 約 **4.3 時間**（~4.7 CU）
