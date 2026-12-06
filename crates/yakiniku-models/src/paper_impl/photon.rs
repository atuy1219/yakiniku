//! PHOTON: Parallel Hierarchical Operation for TOp-down Networks
//! 原論文: Yuma Ichikawa et al., arXiv:2512.20687v2 (2026-01-08) 忠実再現実装。
//!
//! - L = 2 階層構成:
//!   - Bottom Embedder (V x d_model/C1) -> Enc(l=1) Chunker (Concat) -> Enc(l=1) Ctx Encoder
//!   - Enc(l=2) Chunker (Linear C2*d -> d) -> Enc(l=2) Ctx Encoder
//!   - Dec(l=2) Ctx Converter (d -> R2*d) -> Dec(l=2) Chunk-local Causal Decoder
//!   - Dec(l=1) Ctx Converter (d -> R1*d) -> Dec(l=1) Embedder (Tied with LM Head) -> Dec(l=1) Local Decoder
//! - 学習目的関数: L_PHOTON = L_token + alpha * L_rec (式 9–11, Cosine Distance)
//! - 推論モード: HierGen（教師強制・厳密）および RecGen（最上位 KV^{(2)} のみ保持する再帰生成、式 12–13）

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::Device;
use burn::tensor::{Int, Tensor};
use yakiniku_core::ModelConfig;

use crate::common::{TransformerBlock, cross_entropy_loss};
use crate::paper_impl::baseline::KvCache;

/// PHOTON の学習フォワード出力（トークン損失・再帰一貫性損失を分離保持）。
#[derive(Debug, Clone)]
pub struct PhotonOutput {
    pub logits: Tensor<3>,
    pub token_loss: Tensor<1>,
    pub recursive_loss: Tensor<1>,
    pub total_loss: Tensor<1>,
}

/// PHOTON RecGen 推論状態: 最上位 Context Encoder (l=2) の KV キャッシュのみを保持する。
#[derive(Debug, Clone)]
pub struct PhotonRecGenState {
    pub top_kv: KvCache,
    pub current_top_latent: Tensor<3>, // [B, 1, d_model]
}

#[derive(Module, Debug)]
pub struct PhotonModel {
    // Bottom Encoder Embedder: [V, d_model / C1]
    pub enc_emb: Embedding,
    // Encoder l=1
    pub enc1_layers: Vec<TransformerBlock>,
    pub enc1_norm: RmsNorm,
    // Encoder l=2
    pub chunker2: Linear,
    pub enc2_layers: Vec<TransformerBlock>,
    pub enc2_norm: RmsNorm,
    // Decoder l=2
    pub conv2: Linear,
    pub dec2_layers: Vec<TransformerBlock>,
    pub dec2_norm: RmsNorm,
    // Decoder l=1
    pub conv1: Linear,
    pub dec_emb: Embedding, // LM Head と Weight Tying
    pub dec1_layers: Vec<TransformerBlock>,
    pub dec1_norm: RmsNorm,
    // 学習可能な初期潜在ベクトル \hat{X}^{(1)}_0, \hat{X}^{(2)}_0
    pub start_latent_l1: Param<Tensor<1>>,
    pub start_latent_l2: Param<Tensor<1>>,

    pub vocab_size: usize,
    pub d_model: usize,
    pub c1: usize,
    pub c2: usize,
    pub r1: usize,
    pub r2: usize,
    pub alpha: f32,
}

impl PhotonModel {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        cfg.validate().expect("invalid PHOTON ModelConfig");
        let d_enc_emb = cfg.d_model / cfg.photon_chunk_c1;
        let enc_emb = EmbeddingConfig::new(cfg.vocab_size, d_enc_emb).init(device);

        let make_stack = |n: usize| -> (Vec<TransformerBlock>, RmsNorm) {
            let mut layers = Vec::with_capacity(n);
            for _ in 0..n {
                layers.push(TransformerBlock::new(
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.d_ff,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    cfg.qk_norm,
                    device,
                ));
            }
            let norm = RmsNormConfig::new(cfg.d_model)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device);
            (layers, norm)
        };

        let n = cfg.photon_layers_per_stage;
        let (enc1_layers, enc1_norm) = make_stack(n);
        let chunker2 = LinearConfig::new(cfg.photon_chunk_c2 * cfg.d_model, cfg.d_model)
            .with_bias(false)
            .init(device);
        let (enc2_layers, enc2_norm) = make_stack(n);

        let conv2 = LinearConfig::new(cfg.d_model, cfg.photon_conv_r2 * cfg.d_model)
            .with_bias(false)
            .init(device);
        let (dec2_layers, dec2_norm) = make_stack(n);

        let conv1 = LinearConfig::new(cfg.d_model, cfg.photon_conv_r1 * cfg.d_model)
            .with_bias(false)
            .init(device);
        let dec_emb = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device);
        let (dec1_layers, dec1_norm) = make_stack(n);

        Self {
            enc_emb,
            enc1_layers,
            enc1_norm,
            chunker2,
            enc2_layers,
            enc2_norm,
            conv2,
            dec2_layers,
            dec2_norm,
            conv1,
            dec_emb,
            dec1_layers,
            dec1_norm,
            start_latent_l1: Param::from_tensor(Tensor::zeros([cfg.d_model], device)),
            start_latent_l2: Param::from_tensor(Tensor::zeros([cfg.d_model], device)),
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
            c1: cfg.photon_chunk_c1,
            c2: cfg.photon_chunk_c2,
            r1: cfg.photon_conv_r1,
            r2: cfg.photon_conv_r2,
            alpha: cfg.photon_recursive_loss_alpha,
        }
    }

    fn run_stack(
        layers: &[TransformerBlock],
        norm: &RmsNorm,
        mut x: Tensor<3>,
        mut cache: Option<KvCache>,
    ) -> (Tensor<3>, KvCache) {
        let mut kv = cache.take().unwrap_or_else(|| KvCache::empty(layers.len()));
        for (i, layer) in layers.iter().enumerate() {
            let c = kv.layers[i].take();
            let (nx, nc) = layer.forward_with_cache(x, c);
            kv.layers[i] = Some(nc);
            x = nx;
        }
        (norm.forward(x), kv)
    }

    fn project_vocab(&self, h: Tensor<3>) -> Tensor<3> {
        let [b, t, d] = h.dims();
        let w_t = self.dec_emb.weight.val().transpose();
        h.reshape([b * t, d])
            .matmul(w_t)
            .reshape([b, t, self.vocab_size])
    }

    /// コサイン距離: `mean(1 - cos_sim(a, b))`（PHOTON 式 11）。
    fn cosine_distance(a: Tensor<3>, b: Tensor<3>) -> Tensor<1> {
        let eps = 1e-6;
        let dot = (a.clone() * b.clone()).sum_dim(2);
        let na = (a.powf_scalar(2.0).sum_dim(2) + eps).sqrt();
        let nb = (b.powf_scalar(2.0).sum_dim(2) + eps).sqrt();
        let cos = dot / (na * nb);
        (cos.neg() + 1.0).mean()
    }

    /// 階層フォワード（教師強制 / 学習用）。入力系列長 `T` は `C1 * C2` の倍数であること。
    pub fn forward_train(
        &self,
        inputs: Tensor<2, Int>,
        targets: Tensor<2, Int>,
    ) -> PhotonOutput {
        let [b, t] = inputs.dims();
        let meta = self.c1 * self.c2;
        assert!(
            t % meta == 0,
            "PHOTON sequence length T ({}) must be divisible by C1*C2 ({})",
            t,
            meta
        );
        let m1 = t / self.c1;
        let m2 = m1 / self.c2;

        // --- 1. Bottom-Up Hierarchical Encoder ---
        // l = 1: Embed -> Concat Chunker -> Context Encoder
        let x0_enc = self.enc_emb.forward(inputs.clone()); // [B, T, d/C1]
        let a1 = x0_enc.reshape([b, m1, self.d_model]);
        let (x1, _) = Self::run_stack(&self.enc1_layers, &self.enc1_norm, a1, None); // [B, M1, D]

        // l = 2: Linear Chunker -> Context Encoder
        let a2 = self
            .chunker2
            .forward(x1.clone().reshape([b, m2, self.c2 * self.d_model]));
        let (x2, _) = Self::run_stack(&self.enc2_layers, &self.enc2_norm, a2, None); // [B, M2, D]

        // --- 2. Top-Down Hierarchical Decoder ---
        // 因果性を保つため上位潜在を 1 ステップ右シフト: [\hat{X}^{(2)}_0, X^{(2)}_{1..M2-1}]
        let start2 = self
            .start_latent_l2
            .val()
            .reshape([1, 1, self.d_model])
            .repeat_dim(0, b);
        let x2_shifted = if m2 > 1 {
            Tensor::cat(
                vec![start2, x2.slice([0..b, 0..(m2 - 1), 0..self.d_model])],
                1,
            )
        } else {
            start2
        };

        // Dec l = 2: Context Converter -> Local Causal Decoder (各チャンク長 R2 + C2 で並列処理)
        let u2 = self
            .conv2
            .forward(x2_shifted)
            .reshape([b * m2, self.r2, self.d_model]);
        let x1_chunks = x1.clone().reshape([b * m2, self.c2, self.d_model]);
        let dec2_in = if self.c2 > 1 {
            Tensor::cat(
                vec![
                    u2,
                    x1_chunks.slice([0..(b * m2), 0..(self.c2 - 1), 0..self.d_model]),
                ],
                1,
            )
        } else {
            u2
        };
        let (dec2_out, _) = Self::run_stack(&self.dec2_layers, &self.dec2_norm, dec2_in, None);
        // 末尾 C2 個の表現を l=1 潜在の再構成 \hat{X}^{(1)} として取り出す
        let total_l2 = self.r2 + self.c2 - 1;
        let x1_hat = dec2_out
            .slice([0..(b * m2), (total_l2 - self.c2)..total_l2, 0..self.d_model])
            .reshape([b, m1, self.d_model]);

        // Dec l = 1: l=1 潜在も因果シフトし、トークン埋め込みと結合してチャンク内並列デコード
        let start1 = self
            .start_latent_l1
            .val()
            .reshape([1, 1, self.d_model])
            .repeat_dim(0, b);
        let x1_hat_shifted = if m1 > 1 {
            Tensor::cat(
                vec![start1, x1_hat.clone().slice([0..b, 0..(m1 - 1), 0..self.d_model])],
                1,
            )
        } else {
            start1
        };
        let u1 = self
            .conv1
            .forward(x1_hat_shifted)
            .reshape([b * m1, self.r1, self.d_model]);
        let tok_emb_dec = self
            .dec_emb
            .forward(inputs)
            .reshape([b * m1, self.c1, self.d_model]);
        let dec1_in = Tensor::cat(vec![u1, tok_emb_dec], 1); // [B*M1, R1 + C1, D]
        let (dec1_out, _) = Self::run_stack(&self.dec1_layers, &self.dec1_norm, dec1_in, None);
        let x0_hat = dec1_out
            .slice([0..(b * m1), self.r1..(self.r1 + self.c1), 0..self.d_model])
            .reshape([b, t, self.d_model]);

        let logits = self.project_vocab(x0_hat);
        let token_loss = cross_entropy_loss(logits.clone(), targets);
        let recursive_loss = Self::cosine_distance(x1_hat, x1);
        let total_loss = token_loss.clone() + recursive_loss.clone() * self.alpha;

        PhotonOutput {
            logits,
            token_loss,
            recursive_loss,
            total_loss,
        }
    }

    /// RecGen プリフィル: プロンプトを 1 回だけ階層エンコードし、最上位 KV^{(2)} のみ保持する。
    pub fn recgen_prefill(&self, prompt: Tensor<2, Int>) -> PhotonRecGenState {
        let [b, t] = prompt.dims();
        let meta = self.c1 * self.c2;
        assert!(
            t % meta == 0 && t > 0,
            "RecGen prefill length must be a positive multiple of C1*C2 ({})",
            meta
        );
        let m1 = t / self.c1;
        let m2 = m1 / self.c2;

        let x0_enc = self.enc_emb.forward(prompt);
        let a1 = x0_enc.reshape([b, m1, self.d_model]);
        let (x1, _) = Self::run_stack(&self.enc1_layers, &self.enc1_norm, a1, None);
        let a2 = self
            .chunker2
            .forward(x1.reshape([b, m2, self.c2 * self.d_model]));
        let (x2, top_kv) = Self::run_stack(&self.enc2_layers, &self.enc2_norm, a2, None);
        let last_top = x2.slice([0..b, (m2 - 1)..m2, 0..self.d_model]);

        PhotonRecGenState {
            top_kv,
            current_top_latent: last_top,
        }
    }

    /// RecGen 1 メタコンテキスト生成ステップ（式 12–13）:
    /// Bottom-up 再エンコードを行わず、Decoder l=2 のボトルネック再構成から最上位 KV^{(2)} を直接更新する。
    /// 返り値: `(生成された C1*C2 トークンの貪欲 ID [B, C1*C2], 次ステップ状態)`。
    pub fn recgen_step(
        &self,
        state: PhotonRecGenState,
    ) -> (Tensor<2, Int>, PhotonRecGenState) {
        let [b, _, _] = state.current_top_latent.dims();

        // 1. Dec l=2: 最上位潜在から C2 個の l=1 潜在を再構成（局所窓のみで自己回帰）
        let u2 = self
            .conv2
            .forward(state.current_top_latent)
            .reshape([b, self.r2, self.d_model]);
        let (dec2_hidden, mut dec2_kv) =
            Self::run_stack(&self.dec2_layers, &self.dec2_norm, u2, None);
        let mut x1_recon_list = Vec::with_capacity(self.c2);
        let mut last_vec = dec2_hidden.slice([0..b, (self.r2 - 1)..self.r2, 0..self.d_model]);
        x1_recon_list.push(last_vec.clone());
        for _ in 1..self.c2 {
            let (out, next_kv) =
                Self::run_stack(&self.dec2_layers, &self.dec2_norm, last_vec, Some(dec2_kv));
            dec2_kv = next_kv;
            last_vec = out;
            x1_recon_list.push(last_vec.clone());
        }
        let x1_hat_block = Tensor::cat(x1_recon_list, 1); // [B, C2, D]

        // 2. Dec l=1: 各 l=1 潜在から C1 個のトークンを並列生成（局所窓 R1+C1 のみ）
        let u1 = self
            .conv1
            .forward(x1_hat_block.clone())
            .reshape([b * self.c2, self.r1, self.d_model]);
        let (prefill_l1, mut dec1_kv) =
            Self::run_stack(&self.dec1_layers, &self.dec1_norm, u1, None);
        let mut h_step = prefill_l1.slice([0..(b * self.c2), (self.r1 - 1)..self.r1, 0..self.d_model]);
        let mut generated_chunks = Vec::with_capacity(self.c1);

        for step in 0..self.c1 {
            let logits = self.project_vocab(h_step.clone()); // [B*C2, 1, V]
            let next_tok = logits.argmax(2).squeeze_dim::<2>(2); // [B*C2, 1]
            generated_chunks.push(next_tok.clone());
            if step + 1 < self.c1 {
                let emb = self.dec_emb.forward(next_tok); // [B*C2, 1, D]
                let (out, next_kv) =
                    Self::run_stack(&self.dec1_layers, &self.dec1_norm, emb, Some(dec1_kv));
                dec1_kv = next_kv;
                h_step = out;
            }
        }
        let meta_tokens = Tensor::cat(generated_chunks, 1).reshape([b, self.c2 * self.c1]);

        // 3. RecGen 更新: ボトルネック再構成 \hat{X}^{(1)} を Chunker2 へ直接入力し最上位 KV^{(2)} を更新
        let a2_hat = self
            .chunker2
            .forward(x1_hat_block.reshape([b, 1, self.c2 * self.d_model]));
        let (next_top, next_top_kv) = Self::run_stack(
            &self.enc2_layers,
            &self.enc2_norm,
            a2_hat,
            Some(state.top_kv),
        );

        (
            meta_tokens,
            PhotonRecGenState {
                top_kv: next_top_kv,
                current_top_latent: next_top,
            },
        )
    }
}
