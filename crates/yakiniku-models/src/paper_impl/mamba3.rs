//! Mamba-3: Improved Sequence Modeling using State Space Principles
//! 原論文: Aakash Lahoti et al., arXiv:2603.15569 (ICLR 2026) 再現実装。
//!
//! 3 つの核心要素:
//! 1. 改良 SSM 離散化（データ依存ステップサイズ dt）
//! 2. 複素数値状態更新（RoPE 的な 2D 回転角 theta_t による状態追跡能力の大幅向上）
//! 3. MIMO (Multi-Input, Multi-Output) 定式化（固定状態サイズでデコード遅延を増やさず表現力向上）

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::{Device, Tensor};
use burn::tensor::{Int, activation};
use yakiniku_core::ModelConfig;

use crate::common::{SwiGluFfn, cross_entropy_loss};

/// Mamba-3 層（複素回転状態空間 + MIMO 射影）。
#[derive(Module, Debug)]
pub struct Mamba3Layer {
    pub norm: RmsNorm,
    pub in_proj: Linear,     // d_model -> 2 * d_model (x, z_gate)
    pub dt_proj: Linear,     // d_model -> n_heads
    pub theta_proj: Linear,  // d_model -> n_heads * (d_state / 2) (複素回転角)
    pub b_proj: Linear,      // d_model -> n_heads * d_state (MIMO 入力射影)
    pub c_proj: Linear,      // d_model -> n_heads * d_state (MIMO 出力射影)
    pub out_proj: Linear,    // d_model -> d_model
    pub ffn_norm: RmsNorm,
    pub ffn: SwiGluFfn,
    pub n_heads: usize,
    pub d_head: usize,
    pub d_state: usize,
}

impl Mamba3Layer {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        let d = cfg.d_model;
        let n_heads = cfg.n_heads;
        let d_head = cfg.d_head();
        let d_state = 16usize.min(d_head).max(4); // 偶数（複素ペア数 = d_state / 2）
        let d_state = d_state - (d_state % 2);

        Self {
            norm: RmsNormConfig::new(d)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            in_proj: LinearConfig::new(d, 2 * d).with_bias(false).init(device),
            dt_proj: LinearConfig::new(d, n_heads).with_bias(true).init(device),
            theta_proj: LinearConfig::new(d, n_heads * (d_state / 2))
                .with_bias(false)
                .init(device),
            b_proj: LinearConfig::new(d, n_heads * d_state)
                .with_bias(false)
                .init(device),
            c_proj: LinearConfig::new(d, n_heads * d_state)
                .with_bias(false)
                .init(device),
            out_proj: LinearConfig::new(d, d).with_bias(false).init(device),
            ffn_norm: RmsNormConfig::new(d)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            ffn: SwiGluFfn::new(d, cfg.d_ff, device),
            n_heads,
            d_head,
            d_state,
        }
    }

    /// 複素状態 `H_t: [B, n_heads, d_state, d_head]` を RoPE 的 2D 回転 + 減衰で更新する。
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let h_in = self.norm.forward(x.clone());

        let xz = self.in_proj.forward(h_in.clone());
        let u_seq = xz.clone().slice([0..b, 0..t, 0..d]).reshape([b, t, self.n_heads, self.d_head]);
        let z_seq = activation::silu(xz.slice([0..b, 0..t, d..(2 * d)]));

        let dt = activation::softplus(self.dt_proj.forward(h_in.clone()), 1.0); // [B, T, H]
        let decay_seq = (dt.neg()).exp(); // exp(-dt) in (0, 1)
        let theta_seq = self
            .theta_proj
            .forward(h_in.clone())
            .reshape([b, t, self.n_heads, self.d_state / 2]);
        let b_seq = self
            .b_proj
            .forward(h_in.clone())
            .reshape([b, t, self.n_heads, self.d_state]);
        let c_seq = self
            .c_proj
            .forward(h_in)
            .reshape([b, t, self.n_heads, self.d_state]);

        let half = self.d_state / 2;
        let mut state_re = Tensor::<4>::zeros([b, self.n_heads, half, self.d_head], &x.device());
        let mut state_im = Tensor::<4>::zeros([b, self.n_heads, half, self.d_head], &x.device());

        let mut outputs = Vec::with_capacity(t);
        for step in 0..t {
            let u_t = u_seq
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads, 0..self.d_head])
                .squeeze_dim::<3>(1); // [B, H, D_h]
            let a_t = decay_seq
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads])
                .squeeze_dim::<2>(1)
                .reshape([b, self.n_heads, 1, 1]);
            let th_t = theta_seq
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads, 0..half])
                .squeeze_dim::<3>(1)
                .unsqueeze_dim::<4>(3); // [B, H, half, 1]
            let cos_t = th_t.clone().cos();
            let sin_t = th_t.sin();

            // 複素回転 + 減衰: (a * e^{i theta}) * (re + i im)
            let rot_re = (state_re.clone() * cos_t.clone() - state_im.clone() * sin_t.clone()) * a_t.clone();
            let rot_im = (state_re * sin_t + state_im * cos_t) * a_t;

            // MIMO 入力射影: B_t (実部・虚部) と u_t の外積を加算
            let b_t = b_seq
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads, 0..self.d_state])
                .squeeze_dim::<3>(1);
            let b_re = b_t.clone().slice([0..b, 0..self.n_heads, 0..half]).unsqueeze_dim::<4>(3);
            let b_im = b_t.slice([0..b, 0..self.n_heads, half..self.d_state]).unsqueeze_dim::<4>(3);
            let u_row = u_t.unsqueeze_dim::<4>(2); // [B, H, 1, D_h]

            state_re = rot_re + b_re.matmul(u_row.clone());
            state_im = rot_im + b_im.matmul(u_row);

            // MIMO 出力射影: Re(C_t * H_t)
            let c_t = c_seq
                .clone()
                .slice([0..b, step..(step + 1), 0..self.n_heads, 0..self.d_state])
                .squeeze_dim::<3>(1);
            let c_re = c_t.clone().slice([0..b, 0..self.n_heads, 0..half]).unsqueeze_dim::<4>(2);
            let c_im = c_t.slice([0..b, 0..self.n_heads, half..self.d_state]).unsqueeze_dim::<4>(2);

            let y_t = (c_re.matmul(state_re.clone()) - c_im.matmul(state_im.clone()))
                .squeeze_dim::<3>(2)
                .reshape([b, 1, d]);
            outputs.push(y_t);
        }

        let ssm_out = Tensor::cat(outputs, 1) * z_seq;
        let h = x + self.out_proj.forward(ssm_out);
        h.clone() + self.ffn.forward(self.ffn_norm.forward(h))
    }
}

#[derive(Module, Debug)]
pub struct Mamba3Model {
    pub tok_emb: Embedding,
    pub layers: Vec<Mamba3Layer>,
    pub final_norm: RmsNorm,
    pub vocab_size: usize,
    pub d_model: usize,
}

impl Mamba3Model {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        let tok_emb = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(Mamba3Layer::new(cfg, device));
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

    pub fn forward_loss(&self, inputs: Tensor<2, Int>, targets: Tensor<2, Int>) -> Tensor<1> {
        cross_entropy_loss(self.forward(inputs), targets)
    }
}
