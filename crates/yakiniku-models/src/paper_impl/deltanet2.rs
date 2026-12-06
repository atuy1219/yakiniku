//! Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention
//! 原論文: Ali Hatamizadeh, Yejin Choi, Jan Kautz, arXiv:2605.22791 (NeurIPS 2026) 忠実再現実装。
//!
//! 状態更新式 (Eq. 17):
//!   e_t = b_t ⊙ k_t   (チャネル別消去ゲート b_t)
//!   z_t = w_t ⊙ v_t   (チャネル別書込ゲート w_t)
//!   S_t = D_t S_{t-1} + k_t (z_t - (D_t S_{t-1})^T e_t)^T
//!
//! - `collapse_to_kda = true`: b_t, w_t を単一スカラーに縮退（Kimi Delta Attention 相当）
//! - `complex_kda = true`: Complex KDA (arXiv:2609.24797) のゲート値域 [-1, 1], beta in [0, 2] を有効化

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::Device;
use burn::tensor::{Int, Tensor, activation};
use yakiniku_core::ModelConfig;

use crate::common::{SwiGluFfn, cross_entropy_loss};

/// 1 層分の固定サイズ再帰状態 `S_t: [B, H, D_h, D_h]`。
pub type DeltaNetState = Vec<Option<Tensor<4>>>;

#[derive(Module, Debug)]
pub struct GatedDeltaNet2Layer {
    pub norm: RmsNorm,
    pub w_q: Linear,
    pub w_k: Linear,
    pub w_v: Linear,
    pub w_decay: Linear,
    pub w_erase: Linear,
    pub w_write: Linear,
    pub w_o: Linear,
    pub ffn_norm: RmsNorm,
    pub ffn: SwiGluFfn,
    pub n_heads: usize,
    pub d_head: usize,
    pub collapse_to_kda: bool,
    pub complex_kda: bool,
}

impl GatedDeltaNet2Layer {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        let d = cfg.d_model;
        let n_heads = cfg.n_heads;
        let d_head = cfg.d_head();
        let gate_dim = if cfg.deltanet_collapse_to_kda {
            n_heads
        } else {
            d
        };

        Self {
            norm: RmsNormConfig::new(d)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            w_q: LinearConfig::new(d, d).with_bias(false).init(device),
            w_k: LinearConfig::new(d, d).with_bias(false).init(device),
            w_v: LinearConfig::new(d, d).with_bias(false).init(device),
            w_decay: LinearConfig::new(d, d).with_bias(false).init(device),
            w_erase: LinearConfig::new(d, gate_dim).with_bias(false).init(device),
            w_write: LinearConfig::new(d, gate_dim).with_bias(false).init(device),
            w_o: LinearConfig::new(d, d).with_bias(false).init(device),
            ffn_norm: RmsNormConfig::new(d)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            ffn: SwiGluFfn::new(d, cfg.d_ff, device),
            n_heads,
            d_head,
            collapse_to_kda: cfg.deltanet_collapse_to_kda,
            complex_kda: cfg.deltanet_complex_kda,
        }
    }

    pub fn forward_with_state(
        &self,
        x: Tensor<3>,
        init_state: Option<Tensor<4>>,
    ) -> (Tensor<3>, Tensor<4>) {
        let [b, t, d] = x.dims();
        let h_in = self.norm.forward(x.clone());

        let q = self
            .w_q
            .forward(h_in.clone())
            .reshape([b, t, self.n_heads, self.d_head]);
        let k_raw = self
            .w_k
            .forward(h_in.clone())
            .reshape([b, t, self.n_heads, self.d_head]);
        // L2 正規化により状態ノルム発散を防止（DeltaNet 標準）
        let k_norm = (k_raw.clone().powf_scalar(2.0).sum_dim(3) + 1e-6).sqrt();
        let k = k_raw / k_norm;
        let v = self
            .w_v
            .forward(h_in.clone())
            .reshape([b, t, self.n_heads, self.d_head]);

        // チャネル別減衰ゲート D_t
        let decay_raw = self
            .w_decay
            .forward(h_in.clone())
            .reshape([b, t, self.n_heads, self.d_head]);
        let decay = if self.complex_kda {
            decay_raw.tanh() // [-1, 1] 回転遷移対応 (CKDA)
        } else {
            activation::sigmoid(decay_raw) // (0, 1)
        };

        // 分離された消去ゲート b_t・書込ゲート w_t
        let (erase_gate, write_gate) = if self.collapse_to_kda {
            let g_raw = self
                .w_erase
                .forward(h_in)
                .reshape([b, t, self.n_heads, 1])
                .repeat_dim(3, self.d_head);
            let g = if self.complex_kda {
                activation::sigmoid(g_raw) * 2.0 // [0, 2]
            } else {
                activation::sigmoid(g_raw)
            };
            (g.clone(), g)
        } else {
            let e_raw = self
                .w_erase
                .forward(h_in.clone())
                .reshape([b, t, self.n_heads, self.d_head]);
            let w_raw = self
                .w_write
                .forward(h_in)
                .reshape([b, t, self.n_heads, self.d_head]);
            let scale = if self.complex_kda { 2.0 } else { 1.0 };
            (
                activation::sigmoid(e_raw) * scale,
                activation::sigmoid(w_raw) * scale,
            )
        };

        let mut state = init_state.unwrap_or_else(|| {
            Tensor::zeros([b, self.n_heads, self.d_head, self.d_head], &x.device())
        });

        let mut outputs = Vec::with_capacity(t);
        for step in 0..t {
            let q_t = q
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads, 0..self.d_head])
                .squeeze_dim::<3>(1); // [B, H, D_h]
            let k_t = k
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads, 0..self.d_head])
                .squeeze_dim::<3>(1);
            let v_t = v
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads, 0..self.d_head])
                .squeeze_dim::<3>(1);
            let d_t = decay
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads, 0..self.d_head])
                .squeeze_dim::<3>(1);
            let b_t = erase_gate
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads, 0..self.d_head])
                .squeeze_dim::<3>(1);
            let w_t = write_gate
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads, 0..self.d_head])
                .squeeze_dim::<3>(1);

            // 減衰後状態: S_bar = D_t S_{t-1} (行方向チャネル減衰)
            let s_bar = state * d_t.unsqueeze_dim::<4>(3); // [B, H, D_h, D_h]

            // 消去キー e_t = b_t ⊙ k_t による現在値読み出し: read = S_bar^T e_t -> [B, H, D_h]
            let e_t = b_t * k_t.clone();
            let read_val = s_bar
                .clone()
                .swap_dims(2, 3)
                .matmul(e_t.unsqueeze_dim::<4>(3))
                .squeeze_dim::<3>(3);

            // 独立書込ゲートによる残差: delta = w_t ⊙ v_t - read_val
            let delta = w_t * v_t - read_val;

            // ランク1状態更新: S_t = S_bar + k_t delta^T
            state = s_bar + k_t.unsqueeze_dim::<4>(3).matmul(delta.unsqueeze_dim::<4>(2));

            // 出力読み出し: y_t = S_t^T q_t -> [B, H, D_h]
            let y_t = state
                .clone()
                .swap_dims(2, 3)
                .matmul(q_t.unsqueeze_dim::<4>(3))
                .squeeze_dim::<3>(3)
                .reshape([b, 1, d]);
            outputs.push(y_t);
        }

        let seq_out = Tensor::cat(outputs, 1);
        let h = x + self.w_o.forward(seq_out);
        let out = h.clone() + self.ffn.forward(self.ffn_norm.forward(h));
        (out, state)
    }
}

#[derive(Module, Debug)]
pub struct GatedDeltaNet2Model {
    pub tok_emb: Embedding,
    pub layers: Vec<GatedDeltaNet2Layer>,
    pub final_norm: RmsNorm,
    pub vocab_size: usize,
    pub d_model: usize,
}

impl GatedDeltaNet2Model {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        let tok_emb = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(GatedDeltaNet2Layer::new(cfg, device));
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

    pub fn forward_with_state(
        &self,
        tokens: Tensor<2, Int>,
        mut states: Option<DeltaNetState>,
    ) -> (Tensor<3>, DeltaNetState) {
        let [b, t] = tokens.dims();
        let mut x = self.tok_emb.forward(tokens);
        let mut st = states
            .take()
            .unwrap_or_else(|| vec![None; self.layers.len()]);

        for (i, layer) in self.layers.iter().enumerate() {
            let s = st[i].take();
            let (nx, ns) = layer.forward_with_state(x, s);
            st[i] = Some(ns);
            x = nx;
        }

        let h = self.final_norm.forward(x);
        let w_t = self.tok_emb.weight.val().transpose();
        let logits = h
            .reshape([b * t, self.d_model])
            .matmul(w_t)
            .reshape([b, t, self.vocab_size]);
        (logits, st)
    }

    pub fn forward_loss(
        &self,
        inputs: Tensor<2, Int>,
        targets: Tensor<2, Int>,
    ) -> Tensor<1> {
        let (logits, _) = self.forward_with_state(inputs, None);
        cross_entropy_loss(logits, targets)
    }
}
