# Yakiniku（焼肉）アーキテクチャ・システム設計書 (`DESIGN.md`)

> [!NOTE]
> 本設計書は **2026年12月7日** 時点の一次ソース（論文・クレート仕様・公式ドキュメント）に基づき、Phase 1 の調査・設計フェーズとして策定したものである。すべてのパラメータ数・メモリ試算は実装予定テンソル形状からの厳密計算であり、Phase 2 実装時に実テンソル集計による検証テストで一致を保証する。

---

## 1. プロジェクト目標と設計原則

**Yakiniku** は、日本語を主体とするスクラッチ事前学習（ランダム初期化）の小型LLMプロジェクトである。初期モデル **Yakiniku-0.1B**（約 100M パラメータ）で基盤と先端研究の検証を確立し、将来的に 300M / 500M / 1B へのスケーリングおよびスマートフォン（Android / Vulkan・CPU）上でのローカル実行を目指す。

- **スクラッチ学習**: 既存学習済みモデルの重み・蒸留には依存せず、ランダム初期化から事前学習する。
- **学習・推論コードの統一**: Rust の単一モデル実装を学習（CUDA）と推論（CUDA / Vulkan / CPU）で共有する。
- **独立検証可能なモジュール設計**: 標準 Transformer を基準（Baseline）とし、各論文技術は独立して ON/OFF 可能（互換性のないマクロアーキテクチャは別モデル実装）とする。
- **論文再現と独自拡張の分離**: 論文の数式・アルゴリズム忠実再現モジュール（`paper_impl`）と、Yakiniku 向けの独自統合・拡張（`yakiniku_ext`）をディレクトリ・型・設定レベルで明確に分離する。

---

## 2. 技術スタックと依存ライブラリ（2026年12月確認）

| カテゴリ | 採用クレート / 技術 | 確認済み最新安定版 | 選定理由と役割 |
| --- | --- | --- | --- |
| 言語 | Rust (2024 Edition) | Stable (1.85+) | メモリ安全性、ゼロコスト抽象化、PC/Colab/Android での単一コード共有 |
| DL フレームワーク | [`burn`](https://crates.io/crates/burn) | `0.22.1` | Rust ネイティブで学習（autodiff）と推論を統一。`cuda`, `vulkan`, `cpu`, `fusion`, `autotune`, `safetensors` 機能を内蔵 |
| GPU カーネル基盤 | [`burn-cubecl`](https://crates.io/crates/burn-cubecl) / [`cubecl`](https://crates.io/crates/cubecl) | `0.22.1` / `0.11.4` | `#[cube]` マクロで記述した単一 Rust カーネルを CUDA / Vulkan (SPIR-V) / Metal / CPU SIMD へ JIT コンパイル可能 |
| 重み保存形式 | [`safetensors`](https://crates.io/crates/safetensors) (+ `burn-store`) | `0.7.0` | ゼロコピー読み込み・安全なシリアライズ。PyTorch / Python 検証スクリプトとの相互運用性を確保 |
| データ I/O | [`memmap2`](https://crates.io/crates/memmap2) | `0.9.12` | バイナリ化済みトークン列のゼロコピー mmap 読み込み（※ `0.9.11` 以前の RUSTSEC-2026-0186 を回避するため `0.9.12` 以降を固定） |
| トークナイザー | 独自 Rust 実装（+ 比較検証用に [`tokenizers`](https://github.com/huggingface/tokenizers/releases)） | 独自 / `1.0.0-rc.5` 確認 | 学習・推論の依存最小化とモバイル実行のため推論器は軽量独自実装とし、語彙学習・検証時に公式ツールとクロスチェック |
| 補助環境 | Python 3.11+ | Colab 標準 | 論文再現の数値参照実装（PyTorch）、Colab MCP 操作、データ前処理・評価スクリプトに限定 |

> [!IMPORTANT]
> `burn-cubecl = "0.22.1"` は内部で互換性検証済みの `cubecl` を re-export する。カスタム GPU カーネルを記述する際は、依存バージョンの不整合を防ぐため `burn_cubecl::cubecl` 経由でインポートする構成とする。

---

## 3. アーキテクチャ選定理由とモデル仕様

### 3.1 全体構成図（比較・統合アーキテクチャ）

```mermaid
flowchart TD
    Data["バイナリトークン列 (u16 / mmap + 非同期プリフェッチ)"] --> Tok["独自日本語トークナイザー (V=24,576 基準)"]
    Tok --> Branch{"モデルファミリー選択"}
    Branch --> Base["Baseline: Yakiniku-0.1B-Base (Dense Transformer + GQA + RoPE + SwiGLU + QK-Norm)"]
    Branch --> Photon["重点研究: Yakiniku-0.1B-PHOTON (L=2 階層自己回帰 + RecGen)"]
    Branch --> Lin["線形・状態空間系: Gated DeltaNet-2 / Mamba-3 / KDA"]
    Branch --> Rec["深度・チャンク系: MoR / H-Net / SLC"]
    Base --> Opt["最適化: Muon (Matrix) + AdamW (Emb/Norm) + WSD Scheduler"]
    Photon --> Opt
    Lin --> Opt
    Rec --> Opt
    Opt --> Ckpt["SafeTensors + チェックポイント世代管理 (SHA-256)"]
```

### 3.2 基準モデル仕様：`Yakiniku-0.1B-Base`（標準 Transformer）

小型 LLM における **「Deep & Thin」** の原則（MobileLLM 等の知見）に基づき、同パラメータ数で表現力を最大化するため、層数を 18 層と厚めに確保しつつ GQA（5:1）と Weight Tying でメモリ・KV キャッシュを削減する。

| ハイパーパラメータ | 設定値 | 選定理由 |
| --- | --- | --- |
| 語彙数 $V$ | `24,576`（比較範囲: `16,384` / `24,576` / `32,768`） | 128 の倍数で Tensor Core 効率を最大化。日本語圧縮率と Embedding パラメータ比率（16.5%）のバランス点 |
| 隠れ層次元 $d_{\text{model}}$ | `640` | 64 の倍数。PHOTON の $C_1 = 4$ 連結（$160 \times 4 = 640$）とも完全整合 |
| 層数 $L$ | `18` | Deep & Thin 設計。Block AttnRes（例: 6 ブロック $\times$ 3 層）にも綺麗に分割可能 |
| Attention Heads ($n_h / n_{kv}$) | `10` / `2`（GQA 5:1, $d_h = 64$） | KV キャッシュを MHA 比 1/5 に圧縮。ヘッド次元 64 は FlashAttention / CubeCL で最適 |
| SwiGLU 中間次元 $d_{\text{ff}}$ | `1,792` | $\approx \frac{8}{3} d_{\text{model}}$ を 128 の倍数に整合 |
| 正規化 | Pre-RMSNorm + **QK-Norm** (per-head RMSNorm) | Muon / 高学習率・長期学習時の Attention Logit 発散を防止 |
| 位置埋め込み | RoPE ($\theta = 10,000$、長文拡張時に YaRN / $\theta$ 拡張) | 初期コンテキスト 2,048、将来 8,192+ への拡張性を確保 |
| Weight Tying | 有効（Token Embedding と LM Head を共有） | 0.1B 規模では非共有にすると約 15.7M（16%）が重複消費されるため共有必須 |
| 学習 / 推論精度 | 学習: `BF16`（L4/A100）または `FP16` / 推論: `FP16`, `INT8`, `INT4` | BF16 はダイナミックレンジが広く GradScaler 不要で安定 |

#### `Yakiniku-0.1B-Base` 厳密パラメータ数算出（テンソル形状ベース）

| モジュール | テンソル形状 | 計算式 | パラメータ数 | 構成比 |
| --- | --- | --- | --- | --- |
| Token Embedding (Tied) | `[24576, 640]` | $24,576 \times 640$ | `15,728,640` | 16.49% |
| Attention $W_Q, W_O$ ($\times 18$) | `[640, 640]` $\times 2 \times 18$ | $819,200 \times 18$ | `14,745,600` | 15.46% |
| Attention $W_K, W_V$ ($\times 18$) | `[640, 128]` $\times 2 \times 18$ | $163,840 \times 18$ | `2,949,120` | 3.09% |
| QK-Norm ($\times 18$) | `[64]` $\times 2 \times 18$ | $128 \times 18$ | `2,304` | <0.01% |
| SwiGLU FFN ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}} \times 18$) | `[640, 1792]` $\times 3 \times 18$ | $3,440,640 \times 18$ | `61,931,520` | 64.93% |
| Layer RMSNorm ($\times 18$) | `[640]` $\times 2 \times 18$ | $1,280 \times 18$ | `23,040` | 0.02% |
| Final RMSNorm | `[640]` | $640$ | `640` | <0.01% |
| LM Head | Tied with Embedding | $0$ | `0` | 0.00% |
| **合計 (Total)** | — | **Non-Emb: `79,652,224`** | **`95,380,864`** | **100.00%** |

> 語彙数比較時の総パラメータ数（$d=640$ 固定）：
> - $V = 16,384$ ($L = 20$): `98,988,160`（98.99M）
> - $V = 24,576$ ($L = 18$): `95,380,864`（95.38M）
> - $V = 32,768$ ($L = 18$): `100,623,744`（100.62M）

---

### 3.3 重点研究モデル仕様：`Yakiniku-0.1B-PHOTON`

[PHOTON (arXiv:2512.20687v2)](https://arxiv.org/abs/2512.20687) は、従来の水平（トークン単位）スキャンを垂直（多解像度階層）スキャンへ置き換えることで、デコード時の KV キャッシュ転送量を劇的に削減するアーキテクチャである。スマートフォン等のメモリ帯域律速なエッジデバイスにおいて、**「メモリ単位あたりのスループット（TPM）」** を最大化する本プロジェクトの理念と最も合致する。

#### 構造設計（原論文 Table 10〜12 を 0.1B 規模へ iso-parameter 縮小）

- **階層数**: $L = 2$
- **チャンク長**: デフォルト $(C_1, C_2) = (4, 4)$（メタコンテキスト長 $B = 16$ トークン）。品質重視アブレーションとして $(C_1, C_2) = (2, 2)$（$B = 4$）も実装・比較する（原論文 Appendix B.2 にて $(2, 2)$ が PPL を大幅に改善しつつ高 TPM を維持することが示されている）。
- **損失関数**: $\mathcal{L}_{\text{PHOTON}} = \mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}$。$\mathcal{L}_{\text{rec}}$ は各階層における Encoder 状態と Top-Down 再構成状態のコサイン距離（$1 - \text{CosineSimilarity}$）。原論文 Appendix B.1 の知見より $\alpha \in \{0.0, 0.1, 0.3\}$ を検証する。
- **推論モード**:
  - **HierGen**: 生成チャンクを Bottom-up 再エンコードする厳密モード（Perplexity・教師強制評価に使用）。
  - **RecGen**: 推論時は最上位 KV キャッシュ $\mathrm{KV}^{(2)}$ のみを保持し、Decoder 側のボトルネック再構成 $\widehat{X}^{(1)}$ から直接次ステップの最上位入力を生成。下位 Encoder をメモリから解放可能にし、スマホ実行時の RAM 消費と帯域負荷を最小化する。

#### `Yakiniku-0.1B-PHOTON` 厳密パラメータ数算出（$V=24,576, C_1=4, C_2=4, R_1=4, R_2=4$）

| 階層 / モジュール | 構成詳細 | パラメータ数 |
| --- | --- | --- |
| Bottom Embedder | `vocab=24576, d=160`（$C_1=4$ 連結 $\to 640$） | `3,932,160` |
| Enc ($l=1$) Ctx Chunker | Concatenation ($4 \times 160 \to 640$) | `0` |
| Enc ($l=1$) Ctx Encoder | 4 層 Transformer ($d=640, h=10/2, d_{\text{ff}}=1792$) + Norm | `17,700,992` |
| Enc ($l=2$) Ctx Chunker | Linear ($4 \times 640 \to 640$) | `1,638,400` |
| Enc ($l=2$) Ctx Encoder | 4 層 Transformer + Norm | `17,700,992` |
| Dec ($l=2$) Ctx Converter | Linear/Conv1d ($640 \to 4 \times 640$) | `1,638,400` |
| Dec ($l=2$) Ctx Decoder | 4 層 Local Causal Transformer (窓長 $R_2+C_2=8$) + Norm | `17,700,992` |
| Dec ($l=1$) Ctx Converter | Linear/Conv1d ($640 \to 4 \times 640$) | `1,638,400` |
| Dec ($l=1$) Token Embedder | `vocab=24576, d=640`（LM Head と Weight Tying） | `15,728,640` |
| Dec ($l=1$) Ctx Decoder | 4 層 Local Causal Transformer (窓長 $R_1+C_1=8$) + Norm | `17,700,992` |
| 初期潜在ベクトル $\widehat{X}^{(1)}_0, \widehat{X}^{(2)}_0$ | `[2, 640]` | `1,280` |
| **合計 (Total)** | **Baseline (`95,380,864`) との差: `+384` (+0.0004%)** | **`95,381,248`** |

> [!TIP]
> Baseline（`95,380,864`）と PHOTON（`95,381,248`）のパラメータ差はわずか **384 個（0.0004%）** に抑えられており、厳密な同一パラメータ数比較が可能である。

---

### 3.4 将来スケーリング設計（300M / 500M / 1B）

| モデル名 | $V$ | $d_{\text{model}}$ | $L$ | $n_h / n_{kv}$ ($d_h$) | $d_{\text{ff}}$ | 総パラメータ数（厳密値） |
| --- | --- | --- | --- | --- | --- | --- |
| `Yakiniku-0.1B` | 24,576 | 640 | 18 | 10 / 2 (64) | 1,792 | `95,380,864` (95.4M) |
| `Yakiniku-0.3B` | 24,576 | 1,024 | 24 | 16 / 4 (64) | 2,816 | `295,751,680` (295.8M) |
| `Yakiniku-0.5B` | 24,576 | 1,280 | 26 | 20 / 4 (64) | 3,584 | `491,591,168` (491.6M) |
| `Yakiniku-1B` | 24,576 | 1,792 | 28 | 28 / 4 (64) | 4,864 | `981,835,008` (981.8M) |

---

## 4. 最新研究の統合方針（トグル設計と別モデル分離）

詳細は `PAPERS.md` に記載するが、アーキテクチャへの組み込みは以下の 2 系統に整理する。

1. **既存モデルへのプラグイン（Feature / Config トグルで独立 ON/OFF 可能）**
   - **最適化・学習手法**: `Muon`（+ Weight Decay・スケール調整）、`Monarch-Muon`（構造化重み比較）、`WSD Scheduler`、`Multi-Token Prediction (MTP)`、`Token Superposition Training (TST)`
   - **ブロック内改良**: `Block Attention Residuals (AttnRes)`、`QK-Norm`、`Sequence Length Compression (SLC)`、`Engram`（N-gram 条件付きメモリ、ホスト/RAM オフロード検証）
2. **独立マクロアーキテクチャ（別モデルとして実装し、iso-parameter / iso-FLOPs 比較）**
   - **`PHOTON`**（重点研究対象：階層自己回帰＋RecGen）
   - **`Gated DeltaNet-2`**（および縮退サブケースとしての `KDA` / `Complex KDA`）
   - **`Mamba-3`**（複素状態・MIMO 状態空間モデル）
   - **`Mixture-of-Recursions (MoR)`**（動的深度再帰 Transformer）
   - **`H-Net`**（トークナイザーフリー動的チャンキング階層モデル：日本語バイト列での圧縮効率検証）
   - **`BitNet b1.58`**（1.58-bit 三値量子化ネイティブ学習モデル）

---

## 5. Rust ワークスペース構成とクレート設計

```text
yakiniku/
├── Cargo.toml                  # Workspace 定義 (resolver = "3", edition = "2024")
├── docs/                       # DESIGN.md, ROADMAP.md, PAPERS.md, BENCHMARKS.md
├── crates/
│   ├── yakiniku-core/          # 設定型 (Config), パラメータ厳密算出, 乱数シード管理, 共通 Trait
│   ├── yakiniku-kernels/       # CubeCL (#[cube]) 独自 GPU カーネル (FlashAttention, RMSNorm+SwiGLU Fusion, Chunkwise DeltaNet-2 等)
│   ├── yakiniku-models/        # モデル実装 (baseline, photon, deltanet2, mamba3, mor, hnet, bitnet)
│   │   ├── paper_impl/         # 論文数式の忠実再現実装
│   │   └── yakiniku_ext/       # Yakiniku 向け統合・拡張
│   ├── yakiniku-tokenizer/     # 独自日本語トークナイザー (Byte-level BPE / Unigram 推論器 + 効率計測)
│   ├── yakiniku-data/          # バイナリトークン形式 (.ybin) + memmap2 + 非同期プリフェッチローダー
│   ├── yakiniku-optim/         # AdamW, Muon (Newton-Schulz), Monarch-Muon, WSD Scheduler
│   ├── yakiniku-train/         # 学習ループ, Gradient Accumulation/Checkpointing, 世代管理チェックポイント
│   ├── yakiniku-eval/          # Perplexity, 因果性・勾配・学習/推論整合性テスト, ベンチマークランナー
│   └── yakiniku-infer/         # KV キャッシュ最適化, INT8/INT4 量子化, Speculative Decoding, Android/PC CLI & FFI
└── python/                     # 補助用途限定 (PyTorch 数値参照検証, データ前処理, Colab MCP ランチャー)
```

---

## 6. 独自日本語トークナイザーとデータパイプライン

### 6.1 トークナイザー設計
- **方式**: Byte-level BPE（未知語ゼロ、日本語 UTF-8 バイト列のフォールバック保証）と Unigram LM の日本語トークン化効率（文字数/トークン、バイト数/トークン、Fertility）を比較検証。
- **語彙サイズ比較**: `16,384` / `24,576` / `32,768` の 3 通りを同一コーパスで学習し、日本語圧縮率と 0.1B における Embedding パラメータ比率（10.5% / 16.5% / 20.8%）のトレードオフを実測する。
- **正規化と前処理**: 日本語固有のNFKC過剰変換（全角記号・数式・コード破壊）を避け、コード・数式・日本語混在に強い最小限の正規化＋数字1桁分割または3桁分割を検証。

### 6.2 学習データ混合比率（初期設計）

| データセット | 主言語・領域 | 確認ライセンス | 初期混合比（目安） | 備考 |
| --- | --- | --- | --- | --- |
| [`FineWeb2-Edu Japanese`](https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese) | 日本語（教育品質フィルタ済, ~89.3B tokens） | ODC-By / CC Terms | 45% | 主力日本語コーパス（`sample_10BT` から段階導入） |
| [`LLM-jp Corpus v4`](https://gitlab.llm-jp.nii.ac.jp/datasets/llm-jp-corpus-v4) | 日本語（Web / Wikipedia / 学術等） | サブコーパス別確認（CC BY 4.0 / ODC-By 等） | 20% | DataTrove 重複除去済サブセットを厳選利用 |
| 日本語 Wikipedia + 青空文庫 (`aozorabunko-clean`) | 日本語（百科事典・文学） | CC BY-SA 4.0 / CC BY 4.0 | 5% | 事実知識・文体多様性の補強 |
| `FineWeb-Edu` | 英語（高品質教育） | ODC-By | 12% | 論理・汎用知識の転移学習 |
| [`FineMath`](https://huggingface.co/datasets/HuggingFaceTB/finemath) (`finemath-3+` / `4+`) | 数学・ステップ推論（~34B–54B tokens） | ODC-By v1.0 | 8% | 推論能力の底上げ |
| `The Stack v2`（許容ライセンス厳選） | プログラミング（Rust, Python, C 等） | Permissive licenses | 10% | 構造化思考・コード能力 |

### 6.3 データ前処理とバイナリローダー（`.ybin`）
- **クレンジング**: MinHash LSH によるコーパス横断重複除去、PII（電話番号・メールアドレス・マイナンバー等）正規表現除去、評価データ（WikiText / JGLUE / llm-jp-eval 等）に対する 13-gram 汚染除去。
- **バイナリ形式 (`.ybin`)**: 固定長ヘッダ（マジックバイト、バージョン、語彙ハッシュ、総トークン数、`u16` / `u32` 型、SHA-256）＋連続トークン ID 配列。
- **高速読み込み**: `memmap2` によるゼロコピーマッピング＋専用スレッドによる非同期リングバッファプリフェッチ（GPU 転送と I/O のオーバーラップ）。

---

## 7. Google Colab MCP 連携と中断・再開設計

### 7.1 Colab MCP 運用設計
- **公式エンドポイント**: `https://colaboratory.googleapis.com/mcp`（仕様: [Colab MCP Reference](https://developers.google.com/colab/api/reference/mcp)）
- **基本フロー**:
  1. `get_subscription` と `list_runtime_specs` で契約状態・利用可能 GPU（T4 / L4 / A100 等）・利用枠を確認。
  2. `list_runtimes` で既存ランタイムを確認し、再利用可能な場合は新規作成せず `create_session` でセッションを確保。
  3. ノートブックには実装を埋め込まず、GitHub リポジトリから `git clone` / `git pull` した Rust コードを `cargo build --release --features cuda` でビルド・実行。
  4. `execute_code` には必ず一意の `executionId`（UUID）を付与し、600 秒タイムアウト（`DEADLINE_EXCEEDED`）時は同一 `session` + `executionId` で再アタッチする。
  5. **追加課金禁止**: 利用枠・残高を常時監視し、Google AI Pro の月 200 CU 枠を超過する操作は一切行わない。

### 7.2 計算予算試算（Google AI Pro: 200 CU / 月）

2026年12月時点の公開実測値（[Fastero Colab Compute Units 分析](https://fastero.com/blog/colab-compute-units) 等。Phase 3 にて実環境で再計測する）に基づく見積もり：

| GPU | 理論 BF16/FP16 | 実効想定 (MFU 30%) | 目安単価 (CU/h) | 100M tok 時間 / CU | 2B tok 時間 / CU | 10B tok 時間 / CU | 評価 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **T4 (16GB)** | 65 TFLOPS (FP16) | ~18 TFLOPS | ~1.07–1.27 | ~0.88h / ~1.0 CU | ~17.7h / ~20 CU | ~88.3h / ~100 CU | BF16 非対応。デバッグ・小規模確認向き |
| **L4 (24GB)** | 121 TFLOPS (BF16) | ~35 TFLOPS | ~1.54–1.94 | ~0.45h / ~0.8 CU | ~9.1h / ~16 CU | ~45.4h / ~80 CU | **最有力**: BF16 ネイティブ・CU 単価効率最高 |
| **A100 (40GB)** | 312 TFLOPS (BF16) | ~95 TFLOPS | ~5.30–7.00 | ~0.17h / ~1.0 CU | ~3.3h / ~20 CU | ~16.7h / ~102 CU | 短期集中・大型バッチ検証向き |

※ 学習 FLOPs は $6 N D$（$N = 95.38\text{M}$）で算出（100M tok = 57.2 PFLOPs、2B tok = 1.14 EFLOPs、10B tok = 5.72 EFLOPs）。

### 7.3 原子的（Atomic）チェックポイントと自動再開
Colab ランタイムの予告なき終了を前提とし、Google Drive（マウント領域）へ以下を定期保存する：

```text
drive/yakiniku_checkpoints/<run_id>/
├── ckpt_step_00010000/
│   ├── model.safetensors          # モデル重み
│   ├── optimizer.safetensors      # AdamW / Muon モーメント状態
│   ├── trainer_state.json         # step, cumulative_tokens, lr_scheduler_state, rng_state (ChaCha20), data_cursor
│   ├── config.toml                # モデル・学習設定
│   ├── tokenizer.json             # トークナイザー定義
│   └── manifest.sha256            # 全ファイルの SHA-256 ハッシュ一覧
└── LATEST                         # 検証完了後にのみ原子的リネームで更新されるポインタ
```

- **破損防止プロトコル**: 一時ディレクトリ `ckpt_step_<N>.tmp/` に全ファイルを書き出し、`fsync` 後に `manifest.sha256` を生成・自己検証 → `ckpt_step_<N>/` へリネーム → `LATEST.tmp` 書き出し後に `LATEST` へ原子的リネーム。直近 3 世代を保持し、古い世代のみ削除する。
- **自動再開**: 起動時に `LATEST` から降順にチェックポイントを走査し、`manifest.sha256` が完全一致する最新の正常チェックポイントを自動復元する。

---

## 8. 技術的課題と対策

| 課題カテゴリ | 具体的なリスク | 対策方針 |
| --- | --- | --- |
| **Burn / CubeCL 成熟度** | `burn 0.22.1` / `cubecl 0.11.4` での一部演算（BF16 勾配、FlashAttention、RNN 系 chunkwise scan）の未最適化またはバグ | Phase 2 で PyTorch 参照実装との勾配・出力一致テスト（相対誤差 $< 10^{-3}$）を自動化。ボトルネック演算は `#[cube]` カスタムカーネルで直接実装 |
| **PHOTON の 0.1B 規模での品質劣化** | 原論文は 600M–1.2B で評価されており、100M 規模・$C=(4,4)$ では情報ボトルネックが強すぎる可能性 | $(C_1, C_2) = (2, 2)$ と $(4, 4)$、および $\alpha \in \{0.0, 0.1, 0.3\}$ を早期アブレーション。RecGen 時の長期ドリフトを HierGen との KL ダイバージェンスで定量監視 |
| **Colab での Rust ビルド時間** | ランタイム再作成のたびに `burn` + `cubecl` をフルビルドすると 5–10 分と CU を浪費 | ビルド済みバイナリおよび `target/` キャッシュ（`sccache` 等）を Google Drive へ退避し、同一 CUDA 環境ではバイナリ直接起動または差分ビルドに短縮 |
| **Muon の小規模・埋め込み層適用** | Muon は 2D 行列専用であり、Embedding / LM Head / 1D Norm に適用すると学習が不安定化 | ハイブリッド構成（2D 隠れ層重みは Muon、Embedding / Norm / 1D パラメータは AdamW）を採用し、Moonlight の Weight Decay + スケール調整を実装 |
| **モバイル（Android）展開** | 100M モデルでも FP16 で約 190MB、INT4 で約 50MB。Vulkan シェーダコンパイル時間とメモリ帯域が課題 | `burn-cubecl` の Vulkan バックエンド + INT4 グループ量子化 + PHOTON RecGen（KV キャッシュ極小化）を組み合わせ、OnePlus 13 等での実機ベンチマークで検証 |
