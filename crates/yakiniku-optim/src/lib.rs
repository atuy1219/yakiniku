//! Yakiniku オプティマイザ・スケジューラ群:
//! - WSD Scheduler (Warmup-Stable-Decay, arXiv:2410.05192)
//! - Muon (MomentUm Orthogonalized by Newton-Schulz, Moonlight scaling arXiv:2502.16982)

use burn::prelude::Tensor;
use serde::{Deserialize, Serialize};

/// WSD (Warmup-Stable-Decay) 学習率スケジューラ設定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WsdSchedulerConfig {
    pub peak_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub stable_steps: usize,
    pub decay_steps: usize,
}

impl WsdSchedulerConfig {
    pub fn default_0_1b() -> Self {
        Self {
            peak_lr: 3.0e-4,
            min_lr: 3.0e-5,
            warmup_steps: 500,
            stable_steps: 8_500,
            decay_steps: 1_000,
        }
    }

    /// 総ステップ数に合わせて 10% Warmup / 75% Stable / 15% Cosine Decay を自動構成する。
    pub fn for_total_steps(total_steps: usize, peak_lr: f64) -> Self {
        let warmup_steps = (total_steps / 10).max(1);
        let decay_steps = ((total_steps * 15) / 100).max(1);
        let stable_steps = total_steps.saturating_sub(warmup_steps + decay_steps);
        Self {
            peak_lr,
            min_lr: peak_lr * 0.1,
            warmup_steps,
            stable_steps,
            decay_steps,
        }
    }

    pub fn lr_at(&self, step: usize) -> f64 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.peak_lr * ((step + 1) as f64 / self.warmup_steps as f64);
        }
        let stable_end = self.warmup_steps + self.stable_steps;
        if step < stable_end || self.decay_steps == 0 {
            return self.peak_lr;
        }
        let decay_progress =
            ((step - stable_end) as f64 / self.decay_steps as f64).clamp(0.0, 1.0);
        let coeff = 0.5 * (1.0 + (std::f64::consts::PI * decay_progress).cos());
        self.min_lr + (self.peak_lr - self.min_lr) * coeff
    }
}

/// Newton-Schulz 5 反復による 2D 行列直交化（Muon コア演算）。
pub fn newton_schulz_5(g: Tensor<2>, steps: usize) -> Tensor<2> {
    let [rows, cols] = g.dims();
    let transposed = rows > cols;
    let mut x = if transposed { g.transpose() } else { g };

    let norm = (x.clone().powf_scalar(2.0).sum() + 1e-7).sqrt();
    x = x / norm.unsqueeze_dim::<2>(0);

    let a = 3.4445f32;
    let b = -4.7750f32;
    let c = 2.0315f32;

    for _ in 0..steps {
        let a_mat = x.clone().matmul(x.clone().transpose());
        let b_mat = a_mat.clone() * b + a_mat.clone().matmul(a_mat) * c;
        x = x.clone() * a + b_mat.matmul(x);
    }

    if transposed { x.transpose() } else { x }
}

/// Moonlight (arXiv:2502.16982) のパラメータ形状別スケーリング係数。
pub fn muon_update_scale(rows: usize, cols: usize) -> f32 {
    0.2 * (rows.max(cols) as f32).sqrt()
}

/// 単一 2D 行列に対する Muon 1 ステップ更新。
pub fn muon_step_2d(
    weight: Tensor<2>,
    grad: Tensor<2>,
    momentum_buf: Option<Tensor<2>>,
    lr: f32,
    beta: f32,
    weight_decay: f32,
    ns_steps: usize,
) -> (Tensor<2>, Tensor<2>) {
    let [rows, cols] = weight.dims();
    let new_m = match momentum_buf {
        Some(m) => m * beta + grad.clone() * (1.0 - beta),
        None => grad.clone(),
    };
    let nesterov = grad * (1.0 - beta) + new_m.clone() * beta;
    let ortho = newton_schulz_5(nesterov, ns_steps);
    let scale = muon_update_scale(rows, cols);

    let decayed = weight * (1.0 - lr * weight_decay);
    let updated = decayed - ortho * (lr * scale);
    (updated, new_m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;

    #[test]
    fn test_wsd_scheduler_phases() {
        let cfg = WsdSchedulerConfig {
            peak_lr: 1e-3,
            min_lr: 1e-4,
            warmup_steps: 10,
            stable_steps: 20,
            decay_steps: 10,
        };
        assert!((cfg.lr_at(0) - 1e-4).abs() < 1e-9);
        assert!((cfg.lr_at(9) - 1e-3).abs() < 1e-9);
        assert!((cfg.lr_at(15) - 1e-3).abs() < 1e-9);
        assert!(cfg.lr_at(35) < 1e-3 && cfg.lr_at(35) > 1e-4);
        assert!((cfg.lr_at(40) - 1e-4).abs() < 1e-9);
    }

    #[test]
    fn test_newton_schulz_orthogonality() {
        let dev = Device::default();
        // 条件数の大きい行列 (特異値比が大きい) に対して 5 反復で特異値が [0.65, 1.25] 帯へ収束することを検証
        let g = Tensor::<2>::from_floats([[4.0, 0.2, 0.1], [0.0, 0.3, 0.2]], &dev);
        let q5 = newton_schulz_5(g, 5);
        let p5 = q5.clone().matmul(q5.transpose()).into_data();
        let v = p5.as_slice::<f32>().unwrap();
        // 2x2 対称行列 P = Q Q^T の固有値 (= Q の特異値の2乗) を厳密算出
        let tr = v[0] + v[3];
        let det = v[0] * v[3] - v[1] * v[2];
        let disc = (tr * tr - 4.0 * det).max(0.0).sqrt();
        let s_max = (0.5 * (tr + disc)).sqrt();
        let s_min = (0.5 * (tr - disc)).sqrt();
        assert!(s_min > 0.60 && s_max < 1.30, "singular values out of band: [{s_min}, {s_max}]");
        assert!(s_max / s_min < 2.0, "condition number should be < 2.0, got {}", s_max / s_min);
    }
}
