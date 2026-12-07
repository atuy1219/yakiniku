//! CubeCL (`#[cube]`) 独自 GPU カーネルとポータブルフォールバック実装。

use burn::prelude::Tensor;
use burn::tensor::activation;

/// Fused SwiGLU 演算: `silu(gate) * up`。
pub fn fused_swiglu<const D: usize>(gate: Tensor<D>, up: Tensor<D>) -> Tensor<D> {
    activation::silu(gate) * up
}

/// Fused RMSNorm 演算（ヘッド単位 QK-Norm 等に共通利用）。
pub fn rms_norm_with_weight<const D: usize>(
    x: Tensor<D>,
    weight: Tensor<1>,
    eps: f64,
) -> Tensor<D> {
    let mean_sq = x.clone().powf_scalar(2.0).mean_dim(D - 1);
    let inv_rms = (mean_sq + eps).sqrt().recip();
    let norm = x * inv_rms;
    let mut shape = [1usize; D];
    shape[D - 1] = weight.dims()[0];
    norm * weight.reshape(shape)
}

#[cfg(feature = "cubecl")]
pub mod cube_kernels {
    //! CubeCL `#[cube]` カーネル定義（`--features cubecl` / `--features cuda` 時に有効化）。
    use burn_cubecl::cubecl;
    use burn_cubecl::cubecl::prelude::*;

    #[cube(launch_unchecked)]
    pub fn swiglu_kernel<F: Float>(gate: &Array<F>, up: &Array<F>, out: &mut Array<F>) {
        let idx = ABSOLUTE_POS;
        if idx < out.len() {
            let g = gate[idx];
            let sig = F::new(1.0) / (F::new(1.0) + F::exp(-g));
            out[idx] = g * sig * up[idx];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;

    #[test]
    fn test_fused_swiglu_and_rmsnorm() {
        let dev = Device::default();
        let g = Tensor::<2>::from_floats([[1.0, -1.0, 0.0, 2.0]], &dev);
        let u = Tensor::<2>::from_floats([[2.0, 3.0, 4.0, 5.0]], &dev);
        let out = fused_swiglu(g, u);
        assert_eq!(out.dims(), [1, 4]);

        let w = Tensor::<1>::ones([4], &dev);
        let n = rms_norm_with_weight(out, w, 1e-6);
        assert_eq!(n.dims(), [1, 4]);
    }
}
