//! 基準モデル: 標準 Dense Transformer (GQA + RoPE + RMSNorm + QK-Norm + SwiGLU + Weight Tying)
//! および独立トグル可能なプラグイン（Block AttnRes, Sequence Length Compression, MTP）。

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::Device;
use burn::tensor::{Int, Tensor, activation};
use yakiniku_core::ModelConfig;

use crate::common::{TransformerBlock, cross_entropy_loss};

/// 1 層分の KV キャッシュ `(K, V)`。形状は `[B, n_kv_heads, past_len, d_head]`。
pub type LayerKvCache = (Tensor<4>, Tensor<4>);

/// 全層の KV キャッシュコンテナ。
#[derive(Debug, Clone)]
pub struct KvCache {
    pub layers: Vec<Option<LayerKvCache>>,
}

impl KvCache {
    pub fn empty(n_layers: usize) -> Self {
        Self {
            layers: vec![None; n_layers],
        }
    }

    pub fn seq_len(&self) -> usize {
        self.layers
            .first()
            .and_then(|c| c.as_ref())
            .map(|(k, _)| k.dims()[2])
            .unwrap_or(0)
    }
}

/// 標準 Transformer およびトグルプラグイン統合モデル。
#[derive(Module, Debug)]
pub struct BaselineTransformer {
    pub tok_emb: Embedding,
    pub layers: Vec<TransformerBlock>,
    pub final_norm: RmsNorm,
    pub lm_head: Option<Linear>,

    // Block Attention Residuals (arXiv:2603.15031)
    pub attn_res_queries: Vec<Param<Tensor<1>>>,
    pub attn_res_blocks: usize,

    // Sequence Length Compression (arXiv:2612.02368)
    pub slc_norm: Option<RmsNorm>,
    pub slc_down: Option<Linear>,
    pub slc_up: Option<Linear>,
    pub slc_factor: usize,

    // Multi-Token Prediction (MTP) 補助射影ヘッド
    pub mtp_heads: Vec<Linear>,

    pub vocab_size: usize,
    pub d_model: usize,
    pub tie_weights: bool,
    pub z_loss_weight: f32,
}

impl BaselineTransformer {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        cfg.validate().expect("invalid ModelConfig");
        let tok_emb = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model)
            .with_initializer(Initializer::Normal { mean: 0.0, std: 0.02 })
            .init(device);

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(TransformerBlock::new_with_depth(
                cfg.d_model,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.d_ff,
                cfg.rope_theta,
                cfg.rms_norm_eps,
                cfg.qk_norm,
                cfg.n_layers,
                device,
            ));
        }

        let final_norm = RmsNormConfig::new(cfg.d_model)
            .with_epsilon(cfg.rms_norm_eps)
            .init(device);

        let lm_head = if cfg.tie_weights {
            None
        } else {
            Some(
                LinearConfig::new(cfg.d_model, cfg.vocab_size)
                    .with_bias(false)
                    .with_initializer(Initializer::Normal { mean: 0.0, std: 0.02 })
                    .init(device),
            )
        };

        let mut attn_res_queries = Vec::new();
        if cfg.attn_res_blocks > 0 {
            for _ in 0..cfg.attn_res_blocks {
                attn_res_queries.push(Param::from_tensor(Tensor::zeros([cfg.d_model], device)));
            }
        }

        let (slc_norm, slc_down, slc_up) = if cfg.slc_factor > 1 {
            (
                Some(
                    RmsNormConfig::new(cfg.d_model)
                        .with_epsilon(cfg.rms_norm_eps)
                        .init(device),
                ),
                Some(
                    LinearConfig::new(cfg.d_model * cfg.slc_factor, cfg.d_model)
                        .with_bias(false)
                        .init(device),
                ),
                Some(
                    LinearConfig::new(cfg.d_model, cfg.d_model * cfg.slc_factor)
                        .with_bias(false)
                        .init(device),
                ),
            )
        } else {
            (None, None, None)
        };

        let mut mtp_heads = Vec::new();
        if cfg.mtp_depth > 1 {
            for _ in 0..(cfg.mtp_depth - 1) {
                mtp_heads.push(
                    LinearConfig::new(cfg.d_model, cfg.d_model)
                        .with_bias(false)
                        .init(device),
                );
            }
        }

        Self {
            tok_emb,
            layers,
            final_norm,
            lm_head,
            attn_res_queries,
            attn_res_blocks: cfg.attn_res_blocks,
            slc_norm,
            slc_down,
            slc_up,
            slc_factor: cfg.slc_factor,
            mtp_heads,
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
            tie_weights: cfg.tie_weights,
            z_loss_weight: cfg.z_loss_weight,
        }
    }

    fn project_vocab(&self, h: Tensor<3>) -> Tensor<3> {
        let [b, t, d] = h.dims();
        if let Some(head) = &self.lm_head {
            head.forward(h)
        } else {
            // Weight Tying: tok_emb.weight は [V, D]
            let w_t = self.tok_emb.weight.val().transpose(); // [D, V]
            h.reshape([b * t, d])
                .matmul(w_t)
                .reshape([b, t, self.vocab_size])
        }
    }

    /// Block Attention Residuals の集約（過去ブロック表現に対して入力依存 Softmax 重み和）。
    fn apply_block_attn_res(
        &self,
        block_idx: usize,
        history: &[Tensor<3>],
    ) -> Tensor<3> {
        let q = self.attn_res_queries[block_idx].val(); // [D]
        let [b, t, d] = history[0].dims();
        let n = history.len();
        // 各ブロック表現との内積スコアを計算: [B, T, N]
        let mut score_cols = Vec::with_capacity(n);
        let q_3d = q.reshape([1, 1, d]);
        let scale = (d as f32).sqrt().recip();
        for h in history {
            let s = (h.clone() * q_3d.clone()).sum_dim(2) * scale; // [B, T, 1]
            score_cols.push(s);
        }
        let scores = Tensor::cat(score_cols, 2); // [B, T, N]
        let weights = activation::softmax(scores, 2); // [B, T, N]

        let mut acc = Tensor::zeros([b, t, d], &weights.device());
        for (i, h) in history.iter().enumerate() {
            let w_i = weights.clone().slice([0..b, 0..t, i..(i + 1)]); // [B, T, 1]
            acc = acc + h.clone() * w_i;
        }
        acc
    }

    /// 隠れ状態と更新済み KV キャッシュを返す統一フォワードパス（学習・推論共有）。
    pub fn forward_hidden_with_cache(
        &self,
        tokens: Tensor<2, Int>,
        mut cache: Option<KvCache>,
    ) -> (Tensor<3>, KvCache) {
        let [b, t] = tokens.dims();
        let mut x = self.tok_emb.forward(tokens);

        // Sequence Length Compression (SLC) 適用時: T を X 分の 1 に圧縮して本体へ通す
        let slc_active = self.slc_factor > 1 && t % self.slc_factor == 0 && cache.is_none();
        if slc_active {
            let x_norm = self.slc_norm.as_ref().unwrap().forward(x);
            let t_comp = t / self.slc_factor;
            x = self
                .slc_down
                .as_ref()
                .unwrap()
                .forward(x_norm.reshape([b, t_comp, self.d_model * self.slc_factor]));
        }

        let mut kv = cache.take().unwrap_or_else(|| KvCache::empty(self.layers.len()));
        let block_size = if self.attn_res_blocks > 0 {
            self.layers.len() / self.attn_res_blocks
        } else {
            0
        };
        let mut block_history: Vec<Tensor<3>> = Vec::new();
        if self.attn_res_blocks > 0 {
            block_history.push(x.clone());
        }

        for (i, layer) in self.layers.iter().enumerate() {
            let layer_cache = kv.layers[i].take();
            let (next_x, updated) = layer.forward_with_cache(x, layer_cache);
            kv.layers[i] = Some(updated);
            x = next_x;

            if block_size > 0 && (i + 1) % block_size == 0 {
                block_history.push(x.clone());
                let block_idx = (i + 1) / block_size - 1;
                x = self.apply_block_attn_res(block_idx, &block_history);
            }
        }

        if slc_active {
            let expanded = self.slc_up.as_ref().unwrap().forward(x);
            x = expanded.reshape([b, t, self.d_model]);
        }

        let h = self.final_norm.forward(x);
        (h, kv)
    }

    /// ロジット `[B, T, V]` と更新済み KV キャッシュを返す。
    pub fn forward_with_cache(
        &self,
        tokens: Tensor<2, Int>,
        cache: Option<KvCache>,
    ) -> (Tensor<3>, KvCache) {
        let (h, kv) = self.forward_hidden_with_cache(tokens, cache);
        (self.project_vocab(h), kv)
    }

    /// 学習用フォワード（Cross-Entropy + オプショナル MTP 損失 + Z-loss）。
    pub fn forward_loss(
        &self,
        inputs: Tensor<2, Int>,
        targets: Tensor<2, Int>,
    ) -> Tensor<1> {
        let (h, _) = self.forward_hidden_with_cache(inputs, None);
        let logits = self.project_vocab(h.clone());
        let mut loss = cross_entropy_loss(logits.clone(), targets.clone());

        // Z-loss (ロジット発散抑制)
        if self.z_loss_weight > 0.0 {
            let max_l = logits.clone().max_dim(2);
            let shifted = logits - max_l.clone();
            let lse = shifted.exp().sum_dim(2).log() + max_l;
            let z_loss = lse.powf_scalar(2.0).mean();
            loss = loss + z_loss * self.z_loss_weight;
        }

        // Multi-Token Prediction (MTP) 補助損失
        if !self.mtp_heads.is_empty() {
            let [b, t, d] = h.dims();
            let mut mtp_total = Tensor::zeros([1], &h.device());
            let mut valid_heads = 0usize;
            for (k_idx, head) in self.mtp_heads.iter().enumerate() {
                let shift = k_idx + 1;
                if t <= shift {
                    break;
                }
                let h_slice = h.clone().slice([0..b, 0..(t - shift), 0..d]);
                let tgt_slice = targets.clone().slice([0..b, shift..t]);
                let mtp_logits = self.project_vocab(head.forward(h_slice));
                mtp_total = mtp_total + cross_entropy_loss(mtp_logits, tgt_slice);
                valid_heads += 1;
            }
            if valid_heads > 0 {
                loss = loss + mtp_total * (0.3 / valid_heads as f32);
            }
        }

        loss
    }
}
