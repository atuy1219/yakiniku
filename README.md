# Yakiniku（焼肉）

日本語を主体とした独自の小型 LLM（初期モデル `Yakiniku-0.1B`、約 95.4M パラメータ）をランダム初期化からスクラッチ事前学習する Rust（Burn + CubeCL）プロジェクトです。

## 設計・調査ドキュメント

- [アーキテクチャ・システム設計 (`docs/DESIGN.md`)](docs/DESIGN.md)
- [最新論文調査・採否判定 (`docs/PAPERS.md`)](docs/PAPERS.md)
- [開発ロードマップ・計算予算 (`docs/ROADMAP.md`)](docs/ROADMAP.md)
- [評価基準・検証プロトコル (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)

## ワークスペース構成

- `crates/yakiniku-core`: 設定型、実テンソルからの厳密パラメータ算出、RNG 状態管理
- `crates/yakiniku-tokenizer`: 独自日本語 Byte-level BPE トークナイザー学習・推論・効率計測
- `crates/yakiniku-data`: `.ybin` バイナリ形式、`memmap2` ゼロコピー読込、非同期プリフェッチ、重複/PII フィルタ
- `crates/yakiniku-models`: 標準 Transformer、重点研究対象 **PHOTON**、**Gated DeltaNet-2 / KDA**、**MoR (Depth Recursion)**、**Block AttnRes**、**SLC**、**MTP**、**BitNet b1.58**（`paper_impl` と `yakiniku_ext` を分離）
- `crates/yakiniku-optim`: AdamW、Muon（Newton-Schulz 直交化）、Monarch-Muon、WSD Scheduler
- `crates/yakiniku-train`: 学習ループ、SafeTensors 保存・読込、SHA-256 世代管理原子的チェックポイント・自動再開
- `crates/yakiniku-eval`: 因果性・勾配・数値精度・学習/推論整合性検証テストおよび Perplexity / BPB / TPM 計測
- `crates/yakiniku-infer`: KV キャッシュ最適化、FP16 / INT8 / INT4 量子化推論、PC / Android 向け CLI
- `crates/yakiniku-kernels`: CubeCL (`#[cube]`) 独自 GPU カーネル（CUDA / Vulkan / CPU SIMD）
- `python/`: PyTorch 数値参照検証、データ前処理、Google Colab MCP 連携スクリプト（補助用途限定）

## ビルド・テスト

```bash
cargo test --workspace
```

Colab (CUDA) 環境でのビルド例：

```bash
cargo build --release --features cuda
```
