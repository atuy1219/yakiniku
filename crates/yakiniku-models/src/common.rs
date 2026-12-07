//! 全モデル共通のプリミティブ（RoPE, GQA Causal Attention, SwiGLU FFN, RMSNorm, Cross-Entropy）。

use burn::module::{Module, Param};
use burn::nn::{Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::Device;
use burn::tensor::{Bool, Int, Tensor, activation};
use yakiniku_kernels::{fused_swiglu, rms_norm_with_weight};

/// RoPE（Rotary Position Embedding）を `[B, H, T, D_h]` へ適用する。
pub fn apply_rope(
    x: Tensor<4>,
    offset: usize,
    theta: f32,
) -> Tensor<4> {
    let [_b, _h, seq_len, d_head] = x.dims();
    let half = d_head / 2;
    let dev = x.device();

    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);
    for pos in 0..seq_len {
        let p = (pos + offset) as f32;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / d_head as f32);
            let angle = p * freq;
            cos_vals.push(angle.cos());
            sin_vals.push(angle.sin());
        }
    }

    let cos = Tensor::<1>::from_floats(cos_vals.as_slice(), &dev)
        .reshape([1, 1, seq_len, half]);
    let sin = Tensor::<1>::from_floats(sin_vals.as_slice(), &dev)
        .reshape([1, 1, seq_len, half]);

    let x1 = x.clone().slice([0.._b, 0.._h, 0..seq_len, 0..half]);
    let x2 = x.slice([0.._b, 0.._h, 0..seq_len, half..d_head]);

    let out1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let out2 = x1 * sin + x2 * cos;
    Tensor::cat(vec![out1, out2], 3)
}

/// `[1, 1, q_len, kv_len]` の因果マスク（未来位置が `true`）を生成する。
pub fn causal_mask(
    q_len: usize,
    kv_len: usize,
    offset: usize,
    device: &Device,
) -> Tensor<4, Bool> {
    let mut mask_vals = Vec::with_capacity(q_len * kv_len);
    for i in 0..q_len {
        let q_pos = offset + i;
        for j in 0..kv_len {
            mask_vals.push(j > q_pos);
        }
    }
    Tensor::<1, Bool>::from_bool(burn::tensor::TensorData::new(mask_vals, [q_len * kv_len]), device)
        .reshape([1, 1, q_len, kv_len])
}

/// GQA 用に KV ヘッドを `[B, n_kv_heads, T, D_h]` から `[B, n_heads, T, D_h]` へ拡張する。
pub fn repeat_kv(x: Tensor<4>, n_rep: usize) -> Tensor<4> {
    if n_rep == 1 {
        return x;
    }
    let [b, n_kv, t, d] = x.dims();
    x.unsqueeze_dim::<5>(2)
        .repeat_dim(2, n_rep)
        .reshape([b, n_kv * n_rep, t, d])
}

/// 標準 SwiGLU FFN ブロック（Bias なし）。
#[derive(Module, Debug)]
pub struct SwiGluFfn {
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
}

impl SwiGluFfn {
    pub fn new(d_model: usize, d_ff: usize, device: &Device) -> Self {
        Self::new_with_init(d_model, d_ff, 0.02, 0.02, device)
    }

    pub fn new_with_init(
        d_model: usize,
        d_ff: usize,
        init_std: f64,
        resid_std: f64,
        device: &Device,
    ) -> Self {
        let base_init = Initializer::Normal { mean: 0.0, std: init_std };
        let resid_init = Initializer::Normal { mean: 0.0, std: resid_std };
        Self {
            w_gate: LinearConfig::new(d_model, d_ff)
                .with_bias(false)
                .with_initializer(base_init.clone())
                .init(device),
            w_up: LinearConfig::new(d_model, d_ff)
                .with_bias(false)
                .with_initializer(base_init)
                .init(device),
            w_down: LinearConfig::new(d_ff, d_model)
                .with_bias(false)
                .with_initializer(resid_init)
                .init(device),
        }
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let gate = self.w_gate.forward(x.clone());
        let up = self.w_up.forward(x);
        self.w_down.forward(fused_swiglu(gate, up))
    }
}

/// GQA + RoPE + オプショナル QK-Norm を備えた Causal Self-Attention。
#[derive(Module, Debug)]
pub struct GqaAttention {
    pub w_q: Linear,
    pub w_k: Linear,
    pub w_v: Linear,
    pub w_o: Linear,
    pub q_norm: Option<Param<Tensor<1>>>,
    pub k_norm: Option<Param<Tensor<1>>>,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_head: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f64,
}

impl GqaAttention {
    pub fn new(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        rope_theta: f32,
        rms_norm_eps: f64,
        use_qk_norm: bool,
        device: &Device,
    ) -> Self {
        Self::new_with_init(
            d_model,
            n_heads,
            n_kv_heads,
            rope_theta,
            rms_norm_eps,
            use_qk_norm,
            0.02,
            0.02,
            device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_init(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        rope_theta: f32,
        rms_norm_eps: f64,
        use_qk_norm: bool,
        init_std: f64,
        resid_std: f64,
        device: &Device,
    ) -> Self {
        let d_head = d_model / n_heads;
        let kv_dim = n_kv_heads * d_head;
        let (q_norm, k_norm) = if use_qk_norm {
            (
                Some(Param::from_tensor(Tensor::ones([d_head], device))),
                Some(Param::from_tensor(Tensor::ones([d_head], device))),
            )
        } else {
            (None, None)
        };
        let base_init = Initializer::Normal { mean: 0.0, std: init_std };
        let resid_init = Initializer::Normal { mean: 0.0, std: resid_std };
        Self {
            w_q: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .with_initializer(base_init.clone())
                .init(device),
            w_k: LinearConfig::new(d_model, kv_dim)
                .with_bias(false)
                .with_initializer(base_init.clone())
                .init(device),
            w_v: LinearConfig::new(d_model, kv_dim)
                .with_bias(false)
                .with_initializer(base_init)
                .init(device),
            w_o: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .with_initializer(resid_init)
                .init(device),
            q_norm,
            k_norm,
            n_heads,
            n_kv_heads,
            d_head,
            rope_theta,
            rms_norm_eps,
        }
    }

    pub fn forward_with_cache(
        &self,
        x: Tensor<3>,
        kv_cache: Option<(Tensor<4>, Tensor<4>)>,
    ) -> (Tensor<3>, (Tensor<4>, Tensor<4>)) {
        let [b, t, _d] = x.dims();
        let mut q = self
            .w_q
            .forward(x.clone())
            .reshape([b, t, self.n_heads, self.d_head])
            .swap_dims(1, 2);
        let mut k = self
            .w_k
            .forward(x.clone())
            .reshape([b, t, self.n_kv_heads, self.d_head])
            .swap_dims(1, 2);
        let v = self
            .w_v
            .forward(x)
            .reshape([b, t, self.n_kv_heads, self.d_head])
            .swap_dims(1, 2);

        if let (Some(qn), Some(kn)) = (&self.q_norm, &self.k_norm) {
            q = rms_norm_with_weight(q, qn.val(), self.rms_norm_eps);
            k = rms_norm_with_weight(k, kn.val(), self.rms_norm_eps);
        }

        let offset = kv_cache.as_ref().map(|(pk, _)| pk.dims()[2]).unwrap_or(0);
        q = apply_rope(q, offset, self.rope_theta);
        k = apply_rope(k, offset, self.rope_theta);

        let (k_full, v_full) = if let Some((pk, pv)) = kv_cache {
            (Tensor::cat(vec![pk, k], 2), Tensor::cat(vec![pv, v], 2))
        } else {
            (k, v)
        };

        let kv_len = k_full.dims()[2];
        let n_rep = self.n_heads / self.n_kv_heads;
        let k_rep = repeat_kv(k_full.clone(), n_rep);
        let v_rep = repeat_kv(v_full.clone(), n_rep);

        let scale = (self.d_head as f32).sqrt().recip();
        let mut scores = q.matmul(k_rep.swap_dims(2, 3)) * scale;

        if t > 1 || offset == 0 {
            let mask = causal_mask(t, kv_len, offset, &scores.device());
            scores = scores.mask_fill(mask, -1.0e4);
        }

        let probs = activation::softmax(scores, 3);
        let ctx = probs
            .matmul(v_rep)
            .swap_dims(1, 2)
            .reshape([b, t, self.n_heads * self.d_head]);
        let out = self.w_o.forward(ctx);
        (out, (k_full, v_full))
    }
}

/// 標準 Pre-RMSNorm Transformer ブロック。
#[derive(Module, Debug)]
pub struct TransformerBlock {
    pub attn_norm: RmsNorm,
    pub attn: GqaAttention,
    pub ffn_norm: RmsNorm,
    pub ffn: SwiGluFfn,
}

impl TransformerBlock {
    pub fn new(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: usize,
        rope_theta: f32,
        rms_norm_eps: f64,
        use_qk_norm: bool,
        device: &Device,
    ) -> Self {
        Self::new_with_depth(
            d_model,
            n_heads,
            n_kv_heads,
            d_ff,
            rope_theta,
            rms_norm_eps,
            use_qk_norm,
            1,
            device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_depth(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: usize,
        rope_theta: f32,
        rms_norm_eps: f64,
        use_qk_norm: bool,
        n_layers: usize,
        device: &Device,
    ) -> Self {
        let init_std = 0.02f64;
        let resid_std = init_std / (2.0 * n_layers.max(1) as f64).sqrt();
        Self {
            attn_norm: RmsNormConfig::new(d_model)
                .with_epsilon(rms_norm_eps)
                .init(device),
            attn: GqaAttention::new_with_init(
                d_model,
                n_heads,
                n_kv_heads,
                rope_theta,
                rms_norm_eps,
                use_qk_norm,
                init_std,
                resid_std,
                device,
            ),
            ffn_norm: RmsNormConfig::new(d_model)
                .with_epsilon(rms_norm_eps)
                .init(device),
            ffn: SwiGluFfn::new_with_init(d_model, d_ff, init_std, resid_std, device),
        }
    }

    pub fn forward_with_cache(
        &self,
        x: Tensor<3>,
        kv_cache: Option<(Tensor<4>, Tensor<4>)>,
    ) -> (Tensor<3>, (Tensor<4>, Tensor<4>)) {
        let h_norm = self.attn_norm.forward(x.clone());
        let (attn_out, new_cache) = self.attn.forward_with_cache(h_norm, kv_cache);
        let h = x + attn_out;
        let ffn_out = self.ffn.forward(self.ffn_norm.forward(h.clone()));
        (h + ffn_out, new_cache)
    }
}

/// 言語モデリング用 Cross-Entropy 損失（`logits: [B, T, V]`, `targets: [B, T]`）。
pub fn cross_entropy_loss(
    logits: Tensor<3>,
    targets: Tensor<2, Int>,
) -> Tensor<1> {
    let [b, t, v] = logits.dims();
    let flat_logits = logits.reshape([b * t, v]);
    let log_probs = activation::log_softmax(flat_logits, 1);
    let flat_targets = targets.reshape([b * t, 1]);
    let gathered = log_probs.gather(1, flat_targets).squeeze_dim::<1>(1);
    gathered.neg().mean()
}
