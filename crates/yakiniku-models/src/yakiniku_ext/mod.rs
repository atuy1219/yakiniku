//! Yakiniku 独自拡張モジュール（`paper_impl` の忠実再現とは明確に分離）。
//!
//! - `TokenSuperpositionLoss`: Token-Superposition Training (arXiv:2605.06546) の
//!   Multi-hot Cross-Entropy (MCE) を全モデルへ Drop-in 適用するラッパー。
//! - `EngramLookupTable`: DeepSeek Engram (arXiv:2601.07372) に着想を得た
//!   ホストメモリ常駐 N-gram 条件付きメモリルックアップの軽量プロトタイプ。

use burn::tensor::{Int, Tensor, activation};

/// Token Superposition Training (TST) 用 Multi-hot Cross-Entropy 損失。
/// 連続する `bag_size` 個のターゲットトークンに対する平均対数尤度を最大化する。
pub fn multi_hot_cross_entropy(
    logits: Tensor<3>,
    target_bags: &[Tensor<2, Int>],
) -> Tensor<1> {
    assert!(!target_bags.is_empty(), "target_bags must not be empty");
    let [b, t, v] = logits.dims();
    let log_probs = activation::log_softmax(logits.reshape([b * t, v]), 1);
    let mut total = Tensor::zeros([1], &log_probs.device());
    for tgt in target_bags {
        let flat = tgt.clone().reshape([b * t, 1]);
        let g = log_probs.clone().gather(1, flat).squeeze_dim::<1>(1);
        total = total + g.neg().mean();
    }
    total / (target_bags.len() as f32)
}

/// ホスト RAM 常駐型 N-gram 条件付きメモリ（Engram プロトタイプ）。
/// 決定論的ハッシュにより O(1) で静的知識埋め込みを引く。
pub struct HostEngramTable {
    pub num_buckets: usize,
    pub dim: usize,
    pub weights: Vec<f32>,
}

impl HostEngramTable {
    pub fn new_zeroed(num_buckets: usize, dim: usize) -> Self {
        Self {
            num_buckets,
            dim,
            weights: vec![0.0; num_buckets * dim],
        }
    }

    pub fn hash_bigram(&self, prev: u32, curr: u32) -> usize {
        let h = (prev as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(curr as u64)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (h as usize) % self.num_buckets
    }

    pub fn lookup(&self, prev: u32, curr: u32) -> &[f32] {
        let idx = self.hash_bigram(prev, curr);
        let start = idx * self.dim;
        &self.weights[start..(start + self.dim)]
    }
}
