//! Mixture-of-Recursions (MoR): Learning Dynamic Recursive Depths
//! 原論文: Bae et al., arXiv:2507.10524 (2025-07) 再現実装。
//!
//! 共有 Transformer 層スタックを最大 `recursion_depth` 回再帰実行し、
//! トークンごとの軽量ルーターで各再帰ステップの寄与を動的にゲート制御する。

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::Device;
use burn::tensor::{Int, Tensor, activation};
use yakiniku_core::ModelConfig;

use crate::common::{TransformerBlock, cross_entropy_loss};

#[derive(Module, Debug)]
pub struct MixtureOfRecursionsModel {
    pub tok_emb: Embedding,
    pub shared_layers: Vec<TransformerBlock>,
    /// 各再帰ステップのトークン単位継続ルーター (d_model -> 1)
    pub depth_routers: Vec<Linear>,
    pub final_norm: RmsNorm,
    pub recursion_depth: usize,
    pub vocab_size: usize,
    pub d_model: usize,
}

impl MixtureOfRecursionsModel {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        let tok_emb = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device);
        let n_unique = cfg.mor_unique_layers.max(1);
        let mut shared_layers = Vec::with_capacity(n_unique);
        for _ in 0..n_unique {
            shared_layers.push(TransformerBlock::new(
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
        let depth = cfg.mor_recursion_depth.max(1);
        let mut depth_routers = Vec::with_capacity(depth);
        for _ in 0..depth {
            depth_routers.push(LinearConfig::new(cfg.d_model, 1).with_bias(true).init(device));
        }
        let final_norm = RmsNormConfig::new(cfg.d_model)
            .with_epsilon(cfg.rms_norm_eps)
            .init(device);

        Self {
            tok_emb,
            shared_layers,
            depth_routers,
            final_norm,
            recursion_depth: depth,
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
        }
    }

    pub fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [b, t] = tokens.dims();
        let mut x = self.tok_emb.forward(tokens);

        for r in 0..self.recursion_depth {
            let gate = activation::sigmoid(self.depth_routers[r].forward(x.clone())); // [B, T, 1]
            let mut h = x.clone();
            for layer in &self.shared_layers {
                let (nh, _) = layer.forward_with_cache(h, None);
                h = nh;
            }
            // ルーター重みによる残差ゲーティング（トークンごとの動的深度寄与）
            x = x.clone() + (h - x) * gate;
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
