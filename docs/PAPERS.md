# Yakiniku 参照論文調査・技術選定レポート (`PAPERS.md`)

> [!NOTE]
> 調査基準日: **2026年12月7日**。すべての評価は一次ソース（arXiv 論文・学会予稿・公式リポジトリ）に基づき、**「論文が新しいから採用する」のではなく、0.1B（100M）規模での有効性・計算量・メモリ消費・CubeCL 実装難易度・他技術との互換性** を基準に採否を判定している。

---

## 1. 技術選定サマリーマトリクス（0.1B 規模評価）

| 技術 / 論文 | 公開時期 | arXiv / 一次ソース | 100M 有効性 | メモリ・推論効率 | CubeCL 実装難易度 | 他技術互換性 | Yakiniku での扱い |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **PHOTON** | 2025-12 / 2026-01 | [arXiv:2512.20687](https://arxiv.org/abs/2512.20687) | 高（要チャンク調整） | 極めて高（TPM 最大 $10^3\times$） | 中（標準 Transformer 部品で構成可） | 独立アーキテクチャ | **重点研究・独立実装** |
| **Gated DeltaNet-2** | 2026-05 / 2026-11 | [arXiv:2605.22791](https://arxiv.org/abs/2605.22791) | 高 | 極めて高（定数状態メモリ） | 高（Chunkwise WY + 独自 backward） | 独立 / ハイブリッド可 | **独立実装・比較対象** |
| **Kimi Delta Attention (KDA / CKDA)** | 2025-10 / 2026-09 | [arXiv:2510.26692](https://arxiv.org/abs/2510.26692) / [2609.24797](https://arxiv.org/abs/2609.24797) | 高 | 高（定数状態メモリ） | 高（DPLR chunkwise） | Gated DeltaNet-2 の特殊ケース | **DeltaNet-2 内で縮退比較** |
| **Mamba-3** | 2026-03 (ICLR 2026) | [arXiv:2603.15569](https://arxiv.org/abs/2603.15569) | 高 | 極めて高（Mamba-2 比状態半減） | 極めて高（複素 SSM + MIMO） | 独立アーキテクチャ | **独立実装・比較対象** |
| **Mixture-of-Recursions (MoR)** | 2025-07 | [arXiv:2507.10524](https://arxiv.org/abs/2507.10524) | 極めて高（135M で実証） | 高（KV 共有・動的計算） | 中（動的ルーティング・パディング） | 独立 / Transformer 拡張 | **独立実装・比較対象** |
| **Token Superposition Training (TST)** | 2026-05 | [arXiv:2605.06546](https://arxiv.org/abs/2605.06546) | 中〜高（270M で実証） | 学習スループット最大 $2.5\times$ | 低（Drop-in 損失・データ構成） | 極めて高（全モデル互換） | **トグル採用（Phase 4 検証）** |
| **Sequence Length Compression (SLC)** | 2026-12 | [arXiv:2612.02368](https://arxiv.org/abs/2612.02368) | 高（79M–537M で実証） | Prefill/Decode/学習すべて加速 | 低（Norm-Proj モジュールのみ） | 極めて高（GQA と乗算合成） | **トグル採用（Phase 4 検証）** |
| **Attention Residuals (Block AttnRes)** | 2026-03 | [arXiv:2603.15031](https://arxiv.org/abs/2603.15031) | 中〜高 | オーバーヘッド極小 | 低〜中（ブロック単位 softmax 集約） | 高（Transformer / Linear 両対応） | **トグル採用（Phase 4 検証）** |
| **Multi-Token Prediction (MTP)** | 2024–2026 | [arXiv:2502.09419](https://arxiv.org/abs/2502.09419) 等 | 中（100M では過負荷注意） | 推論 Speculative Decoding に直結 | 低 | 高 | **トグル検証（$k=2$ から）** |
| **Muon** | 2024-12 / 2025-02 | [arXiv:2502.16982](https://arxiv.org/abs/2502.16982) | 極めて高（FLOPs 約 $2\times$ 効率） | AdamW 比状態メモリ約半減 | 低〜中（Newton-Schulz 5 反復） | 極めて高（2D 重み全般） | **最優先採用候補** |
| **Monarch-Muon** | 2026-10 | [arXiv:2610.17429](https://arxiv.org/abs/2610.17429) | 中（257M で実証） | 状態・ステップ時間大幅削減 | 中（Monarch 構造化行列層が必要） | 構造化 Linear 置換が必要 | **Phase 4 比較検証** |
| **WSD Scheduler** | 2024–2026 | [arXiv:2410.05192](https://arxiv.org/abs/2410.05192) / [ANLP 2026](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/C8-4.pdf) | 極めて高 | オーバーヘッドなし | 極低 | 極めて高 | **標準採用** |
| **Engram (Conditional Memory)** | 2026-01 / 2026-07 | [arXiv:2601.07372](https://arxiv.org/abs/2601.07372) | 中（小規模でのテーブル比率要検証） | $O(1)$ ルックアップ・RAM オフロード可 | 低（N-gram ハッシュ + Embedding） | 高（早期層へ挿入） | **Phase 4 実験（メモリ予算枠検証）** |
| **MemT-1.0** | 2026-10 / 2026-11 | [arXiv:2610.26825](https://arxiv.org/abs/2610.26825) | 低（マルチターン長文エージェント前提） | 長履歴 128K 向け（1.86$\times$ 加速） | 高（DeltaNet-2 + Mixture-of-Storage） | DeltaNet-2 ベース | **見送り（将来 1B+ 拡張時に再評価）** |
| **H-Net / H-Net++** | 2025-07 / 2025-08 | [arXiv:2507.07955](https://arxiv.org/abs/2507.07955) / [2508.05628](https://arxiv.org/abs/2508.05628) | 高（形態素豊かな言語で優位） | バイト列処理のため学習コスト増 | 高（動的境界ルーティング + STE） | 独立（トークナイザーフリー） | **Phase 4 後半で別モデル検証** |
| **BitNet b1.58** | 2025-04 | [arXiv:2504.12285](https://arxiv.org/abs/2504.12285) | 中（100M では FP16 比劣化大の懸念） | 推論メモリ・電力圧倒的（スマホ向き） | 中（STE + 1.58-bit パック推論カーネル） | 独立モデル（専用 QAT 学習） | **Phase 4/6 で比較・エッジ推論検証** |

---

## 2. 重点研究対象の詳細分析：PHOTON

### PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation
- **著者・所属**: Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai（Fujitsu / RIKEN AIP / 東京科学大学 / 東海大学）
- **一次ソース**: [arXiv:2512.20687v2](https://arxiv.org/abs/2512.20687)（2025年12月22日初版、2026年1月8日改訂）
- **核となるアイデア**:
  - 従来の Transformer はトークン単位の水平スキャンであり、デコード時の KV キャッシュ読み書き帯域が律速となる。
  - PHOTON は $L$ 階層の潜在ストリームを構築する：
    1. **Hierarchical Encoder** $\mathcal{E}^{(l)}_\theta = \mathcal{F}^{(l)}_\theta \circ \mathcal{C}^{(l)}_\theta$：チャンク長 $C_l$ ごとに連結/線形射影（Context Chunker）し、粗い時間解像度の自己回帰 Transformer（Context Encoder）で長距離文脈を符号化。
    2. **Hierarchical Decoder** $\mathcal{D}^{(l)}_\theta = \mathcal{G}^{(l)}_\theta \circ \mathcal{U}^{(l)}_\theta$：上位潜在状態 $X^{(l)}_{g-1}$ を 1D Conv / Linear（Context Converter）で $R_l$ 個の条件付けプレフィックス $U^{(l)}_{g-1}$ へ展開し、チャンク内の局所因果 Attention（最大窓長 $R_l + C_l$、系列長 $T$ 非依存）で下位を並列復元。
  - **学習目的関数**:
    $$\mathcal{L}_{\text{PHOTON}} = \mathcal{L}_{\text{token}} + \alpha \sum_{l=1}^{L} \sum_{g=1}^{M_l} \left(1 - \mathrm{CosineSim}\big(\widehat{X}^{(l-1)}_{I_g^{(l)}}, X^{(l-1)}_{I_g^{(l)}}\big)\right)$$
  - **Recursive Generation (RecGen)**: 推論時は最上位の $\mathrm{KV}^{(L)}$ のみを保持し、Decoder 側のボトルネック再構成 $\widehat{X}^{(L-1)}$ を Chunker に通して直接 $\widehat{A}^{(L)}_{g+1}$ を生成することで、Bottom-up 再エンコードを廃止。ボトルネック再帰一貫性（$\widehat{X}^{(L-1)} = X^{(L-1)}$）が成り立つとき、厳密な HierGen と出力分布が一致する（Theorem A.6）。
- **原論文の主要結果（600M〜1.2B, The Pile 134B）**:
  - 600M において Decode-heavy (DE) 時の TPM が Vanilla `7.35` → PHOTON HierGen `3062.17` → PHOTON RecGen `13642.50` K tok/s/GiB（最大 $1,856\times$）。
  - トレードオフとして $(C_1, C_2) = (4, 4)$ では WikiText PPL が `22.38` → `29.91` と劣化するが、$(C_1, C_2) = (2, 2)$ にすることで PPL `24.28`・Zero-shot 精度大幅改善（`48.72` → `52.01`）を保ちつつ Vanilla 比 $57\times$ の TPM を達成。
- **Yakiniku-0.1B での研究課題**:
  1. 100M パラメータ規模および日本語トークン列（英語より 1 トークンあたり情報密度が高い傾向）における最適な $(C_1, C_2)$（$(2,2)$ vs $(4,2)$ vs $(4,4)$）と $\alpha$（$0.0, 0.1, 0.3$）の特定。
  2. RecGen の長文生成時におけるボトルネック誤差蓄積（HierGen との出力乖離）の定量評価。
  3. **独自拡張案（`yakiniku_ext`）**: PHOTON の最上位 Context Encoder $\mathcal{F}^{(2)}_\theta$ に Gated DeltaNet-2 や Block AttnRes を適用し、長文時の最上位 KV 増加すら定数化するハイブリッド構成の検証。

---

## 3. 各カテゴリ別論文レビュー

### 3.1 線形 Attention・状態空間モデル（SSM）

1. **Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention** ([arXiv:2605.22791](https://arxiv.org/abs/2605.22791), NeurIPS 2026, NVlabs)
   - **要点**: 従来の Gated DeltaNet や KDA が単一のスカラーゲートで「古い記憶の消去（Erase）」と「新しい値の書き込み（Write）」を同時に制御していた制約を解消。チャネル別消去ゲート $b_t$ と書き込みゲート $w_t$ を分離し、残差更新を $w_t \odot v_t - (D_t S_{t-1})^\top (b_t \odot k_t)$ と定式化。Chunkwise WY アルゴリズムとゲート対応 backward を導出。1.3B / 100B tokens で Mamba-2, Gated DeltaNet, KDA, Mamba-3 を上回り、RULER 多重キー検索で顕著な優位性を示す。
   - **判定**: **独立実装・比較対象**。両ゲートをスカラー縮退させることで KDA / Gated DeltaNet も同一コードベースで再現可能。公式コード（`NVlabs/GatedDeltaNet-2`）を参照しつつ Rust + CubeCL で独自実装する。

2. **Kimi Delta Attention (KDA) / Complex KDA (CKDA)** ([arXiv:2510.26692](https://arxiv.org/abs/2510.26692), [arXiv:2609.24797](https://arxiv.org/abs/2609.24797))
   - **要点**: KDA はチャネル別減衰ゲート付き DPLR 遷移で有限状態 RNN メモリの効率を高めた線形 Attention。2026年9月の Complex KDA (CKDA) ではゲート値域を $[-1, 1]$、$\beta \in [0, 2]$ へ拡張するだけで 2D 回転（$\mathrm{SO}(3)$ 部分群の状態追跡）をランク増加なしで表現可能であることを証明。
   - **判定**: Gated DeltaNet-2 の縮退版および CKDA 値域拡張フラグとして実装し、状態追跡タスク（算術・括弧対応等）での効果を比較する。

3. **Mamba-3: Improved Sequence Modeling using State Space Principles** ([arXiv:2603.15569](https://arxiv.org/abs/2603.15569), ICLR 2026)
   - **要点**: 推論ファーストの視点で (1) 改良離散化、(2) RoPE 的な計算で効率化できる複素数値状態更新（状態追跡能力の劇的向上）、(3) デコード遅延を増やさずハードウェア利用率と精度を上げる MIMO（Multi-Input Multi-Output）定式化を導入。Mamba-2 の半分の状態サイズで同等 PPL、1.5B で Gated DeltaNet を +1.8pt 上回る。
   - **判定**: **独立実装・比較対象**。ただし MIMO 複素スキャンの CubeCL カーネル実装難易度が極めて高いため、Gated DeltaNet-2 の後に着手する。

### 3.2 深度・系列圧縮・動的チャンク

4. **Mixture-of-Recursions (MoR)** ([arXiv:2507.10524](https://arxiv.org/abs/2507.10524), 2025年7月)
   - **要点**: 共有 Transformer 層スタックをトークンごとに動的回数再帰実行する「Depth Recursion」の代表作。軽量ルーターが難しいトークンに深い再帰を割り当て、KV 共有バリアントによりメモリも削減。**135M〜1.7B 規模でパレート最前線を更新**しており、0.1B 規模での実績が明確。
   - **判定**: **独立実装・比較対象**。100M パラメータの表現力を実質的に 2〜3 倍の深さへ引き上げられるため、スマホ向け小型モデルとの相性が極めて良い。

5. **Shorter Sequences, Faster Models: Sequence Length Compression (SLC)** ([arXiv:2612.02368](https://arxiv.org/abs/2612.02368), 2026年12月1日)
   - **要点**: Embedding 層と既存の Transformer 本体の間に単一の Normalization-Projection モジュールを挟むだけで、圧縮係数 $X$（例: $2\times$）で圧縮された系列上でネイティブに学習・生成する手法。すべての自己回帰デコード状態をちょうど1回カバーする学習構成により train-inference mismatch を解消。**79M〜537M 規模で実験済み**で、専用推論カーネル不要かつ GQA と乗算的に合成可能。
   - **判定**: **トグル採用（Phase 4 優先検証）**。実装コストが極めて低く、PHOTON と対比する「軽量な系列長圧縮ベースライン」として絶好の比較対象となる。

6. **Token-Superposition Training (TST)** ([arXiv:2605.06546](https://arxiv.org/abs/2605.06546), 2026年5月)
   - **要点**: モデル構造・トークナイザー・オプティマイザを一切変えず、(i) 連続複数トークンを重ね合わせて Multi-hot Cross-Entropy (MCE) で高速学習する Superposition フェーズと、(ii) 標準学習に戻す Recovery フェーズの 2 段階で事前学習スループットを大幅向上（270M / 600M / 10B-A1B で検証、等損失で最大 $2.5\times$ 時間短縮）。
   - **判定**: **トグル採用（Phase 4 検証）**。限られた Colab Compute Units で 2B〜10B トークンを学習する際のコスト圧縮手段として極めて有望。

7. **H-Net / H-Net++** ([arXiv:2507.07955](https://arxiv.org/abs/2507.07955), [arXiv:2508.05628](https://arxiv.org/abs/2508.05628))
   - **要点**: バイト列から End-to-End で動的チャンキングを学習しトークナイザーを廃する階層ネットワーク。形態素が豊かな言語（日本語にも該当）で BPE に対して高い圧縮・ロバスト性を示す。
   - **判定**: トークナイザー自体が不要になる別パラダイムのため、Phase 4 後半に独立モデルとして日本語バイト列での圧縮効率・学習速度を検証する。

### 3.3 残差接続・メモリ・予測ヘッド

8. **Attention Residuals (AttnRes / Block AttnRes)** ([arXiv:2603.15031](https://arxiv.org/abs/2603.15031), Kimi Team, 2026年3月)
   - **要点**: PreNorm Transformer の固定重み残差加算による「深さ方向の表現希釈（PreNorm dilution）」を、過去ブロック出力に対する入力依存 Softmax Attention 集約へ置換。Block AttnRes によりメモリ・通信負荷を最小化しつつ、全モデルサイズで一貫したスケーリング改善を確認。
   - **判定**: **トグル採用（Phase 4 優先検証）**。18 層構成の Yakiniku-0.1B に対し 6 ブロック（3 層/ブロック）で低コストに実装・検証可能。

9. **Engram: Conditional Memory via Scalable Lookup** ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372), DeepSeek-AI, 2026年1月/7月)
   - **要点**: MoE（条件付き計算）と直交するスパース軸として、古典的 N-gram Embedding を近代化した $O(1)$ ルックアップ「条件付きメモリ」を導入。早期層を静的知識の再構成から解放し推論能力を向上させる。決定論的アドレッシングによりホスト RAM からの事前プリフェッチが可能。
   - **判定**: **Phase 4 実験対象**。ただし 100M 総パラメータ枠内に N-gram テーブルを含めると本体パラメータを圧迫するため、「本体 100M + RAM オフロード用 Engram テーブル」の現実的なスマホ RAM 制約下での有効性を検証する。

10. **MemT-1.0: Towards Memory-Native Evolution** ([arXiv:2610.26825](https://arxiv.org/abs/2610.26825), 2026年10月/11月)
    - **要点**: Gated DeltaNet-2 と Mixture-of-Storage を組み合わせ、マルチステップのエージェント対話履歴（128K トークン級）をパラメータ内ネイティブメモリへ蓄積する基盤モデル。
    - **判定**: **現段階は見送り**。34B トークンの継続事前学習・エージェント履歴を前提としており、初期 0.1B / コンテキスト 2,048 の事前学習フェーズにはオーバースペック。将来 1B 規模＋エージェント用途拡張時に再評価する。

11. **Multi-Token Prediction (MTP)** (Gloeckle et al. 2024; DeepSeek-V3; [arXiv:2502.09419](https://arxiv.org/abs/2502.09419))
    - **要点**: $t+1$ だけでなく $t+2, \dots, t+k$ を同時に予測する補助ヘッドを追加。学習表現の改善に加え、推論時の Speculative Decoding（ドラフトモデル不要の自己投機デコード）に直結する。
    - **判定**: **トグル検証**。100M 規模では過剰な予測深度（$k \ge 4$）が容量を圧迫する懸念があるため、軽量な $k=2$（次＋2トークン先）から検証する。

### 3.4 オプティマイザ・スケジューラ・量子化

12. **Muon** (Jordan 2024; Moonlight [arXiv:2502.16982](https://arxiv.org/abs/2502.16982); ICLR 2026)
    - **要点**: 2D 行列パラメータのモーメンタム勾配を Newton-Schulz 反復（5 ステップ程度）で直交化するオプティマイザ。Moonlight にて Weight Decay とパラメータ別スケール調整を加えることで AdamW 比 **約 $2\times$ の計算効率** を達成。さらに 2 次モーメント不要のためオプティマイザ状態メモリも約半減。
    - **判定**: **最優先採用候補**。2D 行列（Attention $W_Q, W_K, W_V, W_O$・FFN）に Muon、Embedding / Norm に AdamW を適用するハイブリッド構成を Phase 2〜4 で AdamW 単体と比較する。

13. **Monarch-Muon** ([arXiv:2610.17429](https://arxiv.org/abs/2610.17429), 2026年10月)
    - **要点**: 重みを Monarch 構造化行列でパラメータ化し、密行列の直交化を小ブロック独立の高速な更新問題へ分解。257M 密モデルで Monarch-AdamW を上回り、大規模測定でステップ時間 4 倍以上高速化・状態メモリ半減。
    - **判定**: **Phase 4 比較検証**。100M 規模では行列サイズが小さいため、密 Muon に対するオーバーヘッド削減効果と表現力損失のバランスを実測して採否を決定する。

14. **WSD Scheduler (Warmup-Stable-Decay)** ([arXiv:2410.05192](https://arxiv.org/abs/2410.05192); [ANLP 2026 C8-4](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/C8-4.pdf))
    - **要点**: Warmup 後に一定学習率（Stable）を維持し、終盤のみ Decay させるスケジューラ。総学習トークン数を事前に固定せず「500M → 2B → 10B」と段階拡張でき、任意のチェックポイントから Decay 分岐（および SFT 向け WSO 分岐）が可能。
    - **判定**: **標準採用**。Colab での段階的学習拡張と完璧に合致する。

15. **BitNet b1.58** ([arXiv:2504.12285](https://arxiv.org/abs/2504.12285), 2025年4月)
    - **要点**: 線形層重みを $\{-1, 0, +1\}$ の三値（1.58 bit）に制約してスクラッチ学習。乗算を加減算へ置換でき、スマホ CPU/NPU 推論での省電力・省メモリ効果が極めて大きい。
    - **判定**: **Phase 4 後半〜Phase 6 比較対象**。2B 規模で FP16 と拮抗することが示されている一方、0.1B 規模では容量制約が厳しいため、FP16 学習＋事後 INT4 量子化（PTQ/QAT）との品質・速度比較で採否を決める。

### 3.5 追加調査で採用検討する補完技術（小型 LLM 安定化）

- **QK-Norm**（Qwen 3 / OLMo 3 / [IMU-1 (arXiv:2602.02522)](https://arxiv.org/abs/2602.02522)）: 100M 規模＋Muon 高学習率環境での Attention 発散防止にコスト極小（0.1B で計 2,304 パラメータ）で絶大な効果があるため、Baseline に標準組み込みする。
- **Z-loss**（PaLM / IMU-1）: 出力ロジットのドリフト抑制用オプションとして Config トグルを用意する。
