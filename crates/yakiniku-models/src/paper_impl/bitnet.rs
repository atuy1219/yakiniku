//! BitNet b1.58: Native 1.58-bit Ternary Language Model
//! 原論文: Shuming Ma et al., arXiv:2504.12285 (2025-04) 忠実再現実装。
//!
//! - 重み三値化 (Absmean): W_q = round_clip(W / mean(|W|), -1, 1) with Straight-Through Estimator (STE)
//! - 活性化 8-bit 量子化 (Absmax per-token): X_q = round_clip(X * 127 / max(|X|), -128, 127)

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::Device;
use burn::tensor::{Int, Tensor, activation};
use yakiniku_core::ModelConfig;

use crate::common::{apply_rope, causal_mask, cross_entropy_loss, repeat_kv};

/// BitLinear (b1.58): Absmean 三値重み + Per-token 8-bit 活性化 + STE。
#[derive(Module, Debug)]
pub struct BitLinear {
    pub linear: Linear,
}

impl BitLinear {
    pub fn new(d_in: usize, d_out: usize, device: &Device) -> Self {
        Self {
            linear: LinearConfig::new(d_in, d_out).with_bias(false).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d_in] = x.dims();
        // 1. 活性化 Absmax 8-bit 量子化 (STE)
        let x_scale = x.clone().abs().max_dim(2).clamp_min(1e-5) / 127.0;
        let x_q_hard = (x.clone() / x_scale.clone()).round().clamp(-128.0, 127.0) * x_scale;
        let x_ste = x.clone() + (x_q_hard - x).detach();

        // 2. 重み Absmean 三値量子化 {-1, 0, +1} (STE)
        let w = self.linear.weight.val(); // [d_in, d_out]
        let gamma = w.clone().abs().mean().clamp_min(1e-5).unsqueeze_dim::<2>(0);
        let w_q_hard = (w.clone() / gamma.clone()).round().clamp(-1.0, 1.0) * gamma;
        let w_ste = w.clone() + (w_q_hard - w).detach();

        let d_out = w_ste.dims()[1];
        x_ste
            .reshape([b * t, d_in])
            .matmul(w_ste)
            .reshape([b, t, d_out])
    }
}

#[derive(Module, Debug)]
pub struct BitNetBlock {
    pub attn_norm: RmsNorm,
    pub sub_norm_attn: RmsNorm,
    pub w_q: BitLinear,
    pub w_k: BitLinear,
    pub w_v: BitLinear,
    pub w_o: BitLinear,
    pub ffn_norm: RmsNorm,
    pub sub_norm_ffn: RmsNorm,
    pub w_gate: BitLinear,
    pub w_up: BitLinear,
    pub w_down: BitLinear,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_head: usize,
    pub rope_theta: f32,
}

impl BitNetBlock {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        let d = cfg.d_model;
        let d_head = cfg.d_head();
        let kv_dim = cfg.n_kv_heads * d_head;
        Self {
            attn_norm: RmsNormConfig::new(d)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            sub_norm_attn: RmsNormConfig::new(d)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            w_q: BitLinear::new(d, d, device),
            w_k: BitLinear::new(d, kv_dim, device),
            w_v: BitLinear::new(d, kv_dim, device),
            w_o: BitLinear::new(d, d, device),
            ffn_norm: RmsNormConfig::new(d)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            sub_norm_ffn: RmsNormConfig::new(cfg.d_ff)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            w_gate: BitLinear::new(d, cfg.d_ff, device),
            w_up: BitLinear::new(d, cfg.d_ff, device),
            w_down: BitLinear::new(cfg.d_ff, d, device),
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            d_head,
            rope_theta: cfg.rope_theta,
        }
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, t, _d] = x.dims();
        let h_in = self.attn_norm.forward(x.clone());
        let q = apply_rope(
            self.w_q
                .forward(h_in.clone())
                .reshape([b, t, self.n_heads, self.d_head])
                .swap_dims(1, 2),
            0,
            self.rope_theta,
        );
        let k = apply_rope(
            self.w_k
                .forward(h_in.clone())
                .reshape([b, t, self.n_kv_heads, self.d_head])
                .swap_dims(1, 2),
            0,
            self.rope_theta,
        );
        let v = self
            .w_v
            .forward(h_in)
            .reshape([b, t, self.n_kv_heads, self.d_head])
            .swap_dims(1, 2);

        let n_rep = self.n_heads / self.n_kv_heads;
        let k_rep = repeat_kv(k, n_rep);
        let v_rep = repeat_kv(v, n_rep);

        let scale = (self.d_head as f32).sqrt().recip();
        let mut scores = q.matmul(k_rep.swap_dims(2, 3)) * scale;
        let mask = causal_mask(t, t, 0, &scores.device());
        scores = scores.mask_fill(mask, -1.0e9);
        let ctx = activation::softmax(scores, 3)
            .matmul(v_rep)
            .swap_dims(1, 2)
            .reshape([b, t, self.n_heads * self.d_head]);
        let h = x + self.w_o.forward(self.sub_norm_attn.forward(ctx));

        let f_in = self.ffn_norm.forward(h.clone());
        // BitNet b1.58 2B4T: ReLU^2 ゲート（ここでは SwiGLU 互換または ReLU^2）
        let gate = activation::relu(self.w_gate.forward(f_in.clone())).powf_scalar(2.0);
        let up = self.w_up.forward(f_in);
        let f_mid = self.sub_norm_ffn.forward(gate * up);
        h + self.w_down.forward(f_mid)
    }
}

#[derive(Module, Debug)]
pub struct BitNetModel {
    pub tok_emb: Embedding,
    pub layers: Vec<BitNetBlock>,
    pub final_norm: RmsNorm,
    pub vocab_size: usize,
    pub d_model: usize,
}

impl BitNetModel {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        let tok_emb = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(BitNetBlock::new(cfg, device));
        }
        let final_norm = RmsNormConfig::new(cfg.d_model)
            .with_epsilon(cfg.rms_norm_eps)
            .init(device);
        Self {
            tok_emb,
            layers,
            final_norm,
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
        }
    }

    pub fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [b, t] = tokens.dims();
        let mut x = self.tok_emb.forward(tokens);
        for layer in &self.layers {
            x = layer.forward(x);
        }
        let h = self.final_norm.forward(x);
        let w_t = self.tok_emb.weight.val().transpose();
        h.reshape([b * t, self.d_model])
            .matmul(w_t)
            .reshape([b, t, self.vocab_size])
    }

    pub fn forward_loss(
        &self,
        inputs: Tensor<2, Int>,
        targets: Tensor<2, Int>,
    ) -> Tensor<1> {
        cross_entropy_loss(self.forward(inputs), targets)
    }
}
