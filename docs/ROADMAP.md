# Yakiniku 開発ロードマップ (`ROADMAP.md`)

> [!NOTE]
> 本ロードマップは Google AI Pro（月 200 Compute Units・追加課金なし）の計算予算制約と、テスト・検証ファーストの開発ルールを前提に、Phase 1〜6 の実行順序・完了基準（DoD）・予算配分を定義する。

---

## 全体スケジュールと依存関係

```mermaid
gantt
    title Yakiniku-0.1B 開発フェーズ
    dateFormat  YYYY-MM-DD
    section Phase 1
    論文・依存調査と設計 (4文書策定)     :done, p1, 2026-12-07, 2d
    section Phase 2
    Rust基盤・Baseline・トークナイザー   :p2, after p1, 10d
    section Phase 3
    Colab MCP接続・GPU計測・チェックポイント :p3, after p2, 5d
    section Phase 4
    先端アーキテクチャ実装・比較実験      :p4, after p3, 21d
    section Phase 5
    技術統合・Yakiniku-0.1B 本格事前学習  :p5, after p4, 14d
    section Phase 6
    SFT・量子化・Android/PC推論エンジン   :p6, after p5, 14d
```

---

## Phase 1：最新論文・依存ライブラリ調査とアーキテクチャ設計（現在地）

- [x] 2026年12月時点の主要 16+ 論文の一次ソース調査と採否判定（`PAPERS.md`）
- [x] Rust 依存クレート最新安定版の確認（`burn 0.22.1`, `burn-cubecl 0.22.1`, `cubecl 0.11.4`, `safetensors 0.7.0`, `memmap2 0.9.12`）
- [x] `Yakiniku-0.1B-Base` および `Yakiniku-0.1B-PHOTON` の厳密パラメータ設計（`DESIGN.md`）
- [x] Google Colab MCP 仕様および Google AI Pro 計算予算の試算
- [x] 評価指標・検証プロトコル策定（`BENCHMARKS.md`）
- [ ] 設計レビュー完了・GitHub リポジトリ初期化（`atuy1219` 名義・認証情報除外設定確認）

**完了基準 (DoD)**: 4 つの設計文書が確定し、アーキテクチャ選定理由・想定パラメータ数・計算予算・技術的課題について合意が得られていること。

---

## Phase 2：Rust 学習・推論基盤、標準 Transformer、トークナイザー実装

- [ ] Cargo Workspace 構築（`yakiniku-core`, `yakiniku-models`, `yakiniku-tokenizer`, `yakiniku-data`, `yakiniku-optim`, `yakiniku-train`, `yakiniku-eval`, `yakiniku-infer`, `yakiniku-kernels`）
- [ ] `Yakiniku-0.1B-Base` 実装（GQA, RoPE, RMSNorm, QK-Norm, SwiGLU, Weight Tying）
- [ ] 実テンソルからの厳密パラメータ数集計関数 `count_parameters()` と設計値（`95,380,864`）一致テスト
- [ ] 独自日本語トークナイザー実装（語彙数 `16,384` / `24,576` / `32,768` の比較ベンチマーク実施）
- [ ] データ前処理パイプライン（重複除去・PII 除去・汚染除去・`.ybin` バイナリ変換）と `memmap2` + 非同期プリフェッチローダー実装
- [ ] オプティマイザ（AdamW, Muon）および WSD Scheduler 実装
- [ ] `SafeTensors` 保存・読込、PyTorch 参照実装との数値・勾配一致テスト、因果性・学習/推論整合性テスト
- [ ] CPU / Vulkan（ローカル PC: Intel Iris Xe 等）でのスモークテスト（10M トークン小規模動作確認）

**完了基準 (DoD)**: `cargo test --workspace` 全パス、PyTorch 参照との Forward/Backward 誤差 $< 10^{-3}$、ローカル環境で 10M トークンの学習ループ完走および SafeTensors 保存・推論復元が確認できること。

---

## Phase 3：Colab MCP 接続、GPU 動作確認、チェックポイント機能実装

- [ ] Google Colab MCP Server（`https://colaboratory.googleapis.com/mcp`）認証・接続確認
- [ ] `get_subscription` / `list_runtime_specs` による契約状態・利用可能 GPU（T4 / L4 / A100 等）・利用枠の取得
- [ ] Colab ランタイム上で GitHub からリポジトリ取得 → Rust (`cuda` feature) ビルドキャッシュ運用（Google Drive 連携）の確立
- [ ] 原子的チェックポイント（モデル重み・オプティマイザ・スケジューラ・ステップ・累積トークン・RNG 状態・データ位置・トークナイザー・設定・SHA-256 マニフェスト）と強制終了からの自動再開テスト
- [ ] GPU 別ベンチマーク（T4 / L4 / A100）で学習 tokens/sec と CU/hour を実測し、**CU あたり最大学習トークン数** の最適 GPU を確定（10M トークン規模）

**完了基準 (DoD)**: 意図的なセッション強制終了後に最新正常チェックポイントから 1 ステップの欠損・破損なく再開でき、最適 GPU と実測 CU 消費レートが `BENCHMARKS.md` に記録されていること。

---

## Phase 4：最新アーキテクチャの個別実装と比較実験（100M トークン統一評価）

すべての比較実験は **同一パラメータ数（約 95.4M）、同一学習トークン数（100M トークン）、同一計算予算（FLOPs / CU）** の 3 軸で評価する。

### Wave 4A：オプティマイザ・プラグイン技術（Baseline 上のトグル検証）
- [ ] **Muon** vs AdamW（+ **Monarch-Muon** 比較）
- [ ] **Block Attention Residuals (AttnRes)**（6 ブロック構成）
- [ ] **Sequence Length Compression (SLC)**（$2\times$ 圧縮）
- [ ] **Token Superposition Training (TST)**（Superposition + Recovery 2 段階）
- [ ] **Multi-Token Prediction (MTP)**（$k=2$）および **Engram**（RAM オフロード N-gram メモリ）

### Wave 4B：重点研究対象 `PHOTON` の徹底検証
- [ ] `Yakiniku-0.1B-PHOTON`（`paper_impl`）の忠実実装と実テンソルパラメータ一致確認（`95,381,248`）
- [ ] チャンク長アブレーション：$(C_1, C_2) = (2, 2)$ vs $(4, 4)$
- [ ] 再帰一貫性損失係数アブレーション：$\alpha \in \{0.0, 0.1, 0.3\}$
- [ ] **HierGen vs RecGen** の TPM・VRAM・出力一致度（KL ダイバージェンス）検証

### Wave 4C：その他マクロアーキテクチャの独立実装と比較
- [ ] **Gated DeltaNet-2**（および縮退設定での **KDA** / **Complex KDA**）＋ CubeCL chunkwise カスタムカーネル
- [ ] **Mixture-of-Recursions (MoR)**（共有層動的再帰＋KV 共有）
- [ ] **Mamba-3**（複素状態＋MIMO）
- [ ] **H-Net**（日本語バイト列動的チャンキング）および **BitNet b1.58**（三値ネイティブ学習）

**完了基準 (DoD)**: 全検証対象について因果性・勾配・数値・学習/推論整合性テストをパスし、100M トークン比較表（Loss, PPL, 日本語生成品質, 学習/推論 tok/s, VRAM, TPM, CU 消費）に基づき Phase 5 統合アーキテクチャが決定されていること。

---

## Phase 5：有効技術の統合と `Yakiniku-0.1B` 本格事前学習

- [ ] Phase 4 で実証された有効技術のみを統合した最終モデル `Yakiniku-0.1B`（`yakiniku_ext`）の確定
- [ ] プロファイリングに基づくボトルネック特定と CubeCL カスタムカーネル（FlashAttention / Fused RMSNorm+SwiGLU / 採用アーキテクチャ専用カーネル）の最適化
- [ ] 段階的学習の実行（WSD Scheduler の Stable 維持 → マイルストーンごとに Decay 分岐評価）：
  1. **初期学習**: 500M トークン（学習安定性・日本語文法獲得確認）
  2. **本格学習**: 2B トークン（Chinchilla 計算最適点付近、約 16–20 CU 想定）
  3. **長期学習**: 10B トークン以上（推論最適の過学習レジーム、月次 CU 枠内で継続実行）

**完了基準 (DoD)**: 2B トークン（および予算内で 10B トークン）の事前学習が完了し、SafeTensors 重みと全評価スコアが記録されていること。

---

## Phase 6：指示学習（SFT）、量子化、Android・PC 向け推論エンジン開発

- [ ] 日本語指示データセットによる SFT（WSD の Decay 前チェックポイントからの分岐も比較）
- [ ] 量子化パイプライン実装（`FP16`, `INT8`, `INT4` グループ量子化）と品質劣化計測
- [ ] 推論最適化：KV キャッシュ最適化（PHOTON RecGen / GQA ページング）、SIMD、メモリプール、ゼロコピー読み込み、Speculative Decoding（MTP 活用時）
- [ ] PC（Windows / Linux: CPU・Vulkan・CUDA）および Android（`aarch64-linux-android` クロスコンパイル / Vulkan・CPU・Termux / JNI 連携）での実機ベンチマーク（TTFT, 推論 tok/s, RAM 消費）

**完了基準 (DoD)**: スマートフォン実機（Android）および PC 上でローカル推論が安定動作し、量子化別の品質・速度・メモリ実測値が `BENCHMARKS.md` に記録されていること。

---

## 計算予算配分計画（Google AI Pro: 月 200 CU・追加課金なし）

| フェーズ / 用途 | 想定 GPU | 想定規模 | 見込み CU 消費 | 備考 |
| --- | --- | --- | --- | --- |
| Phase 3: GPU 計測・再開テスト | T4 / L4 / A100 | 10M tok $\times$ 3 | ~5 CU | 単価・速度の実測のみ |
| Phase 4A: プラグイン比較（6 条件） | L4 | 100M tok $\times$ 6 | ~6 CU | 1 条件あたり ~0.8–1.0 CU |
| Phase 4B: PHOTON アブレーション（5 条件） | L4 | 100M tok $\times$ 5 | ~5 CU | チャンク長・$\alpha$ 検証 |
| Phase 4C: 別アーキテクチャ比較（5 モデル） | L4 | 100M tok $\times$ 5 | ~6 CU | 予備・デバッグ込み |
| Phase 5: 初期学習（500M）＋本格学習（2B） | L4 | 2.5B tok | ~20–25 CU | 1 ヶ月目枠内で完了可能 |
| Phase 5: 長期学習（10B トークン） | L4 | 10B tok | ~80–95 CU | 2 ヶ月目枠と合わせて余裕あり |
| Phase 6: SFT・評価・予備バッファ | L4 | — | ~15 CU | 異常終了・再実行バッファ含む |
| **累計見込み** | — | — | **~137–157 CU** | **月 200 CU（90 日有効）枠内に収束** |
