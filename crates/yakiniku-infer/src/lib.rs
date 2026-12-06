//! 推論エンジン（KV キャッシュ自己回帰生成 + INT8 / INT4 グループ量子化）。

use burn::prelude::Device;
use burn::tensor::{Int, Tensor};
use yakiniku_models::BaselineTransformer;

/// 推論用 INT8 対称量子化テンソル（グループ単位スケール）。
#[derive(Debug, Clone)]
pub struct QuantizedInt8 {
    pub group_size: usize,
    pub scales: Vec<f32>,
    pub data: Vec<i8>,
}

impl QuantizedInt8 {
    pub fn quantize(weights: &[f32], group_size: usize) -> Self {
        let mut scales = Vec::new();
        let mut data = Vec::with_capacity(weights.len());
        for chunk in weights.chunks(group_size) {
            let max_abs = chunk
                .iter()
                .fold(0.0f32, |acc, &v| acc.max(v.abs()))
                .max(1e-8);
            let scale = max_abs / 127.0;
            scales.push(scale);
            for &v in chunk {
                data.push((v / scale).round().clamp(-127.0, 127.0) as i8);
            }
        }
        Self {
            group_size,
            scales,
            data,
        }
    }

    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.data.len());
        for (g, chunk) in self.data.chunks(self.group_size).enumerate() {
            let s = self.scales[g];
            for &q in chunk {
                out.push(q as f32 * s);
            }
        }
        out
    }
}

/// 推論用 INT4 対称パック量子化（1 バイトに 2 要素を格納、スマホ向け RAM 削減）。
#[derive(Debug, Clone)]
pub struct QuantizedInt4 {
    pub len: usize,
    pub group_size: usize,
    pub scales: Vec<f32>,
    pub packed: Vec<u8>,
}

impl QuantizedInt4 {
    pub fn quantize(weights: &[f32], group_size: usize) -> Self {
        let mut scales = Vec::new();
        let mut nibbles = Vec::with_capacity(weights.len());
        for chunk in weights.chunks(group_size) {
            let max_abs = chunk
                .iter()
                .fold(0.0f32, |acc, &v| acc.max(v.abs()))
                .max(1e-8);
            let scale = max_abs / 7.0;
            scales.push(scale);
            for &v in chunk {
                let q = (v / scale).round().clamp(-7.0, 7.0) as i8;
                // [-7, 7] を [1, 15] にオフセット格納
                nibbles.push((q + 8) as u8);
            }
        }
        let mut packed = Vec::with_capacity(nibbles.len().div_ceil(2));
        for pair in nibbles.chunks(2) {
            let lo = pair[0] & 0x0F;
            let hi = if pair.len() > 1 { pair[1] & 0x0F } else { 8 };
            packed.push(lo | (hi << 4));
        }
        Self {
            len: weights.len(),
            group_size,
            scales,
            packed,
        }
    }

    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len);
        for idx in 0..self.len {
            let byte = self.packed[idx / 2];
            let nib = if idx % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let q = nib as i8 - 8;
            let s = self.scales[idx / self.group_size];
            out.push(q as f32 * s);
        }
        out
    }
}

/// KV キャッシュを用いた BaselineTransformer の貪欲自己回帰生成。
pub fn generate_greedy(
    model: &BaselineTransformer,
    prompt_ids: &[i32],
    max_new_tokens: usize,
    eos_id: i32,
    device: &Device,
) -> Vec<i32> {
    assert!(!prompt_ids.is_empty(), "prompt_ids must not be empty");
    let mut generated = prompt_ids.to_vec();
    let prompt_tensor = Tensor::<1, Int>::from_ints(prompt_ids, device)
        .reshape([1, prompt_ids.len()]);
    let (mut logits, mut cache) = model.forward_with_cache(prompt_tensor, None);

    for _ in 0..max_new_tokens {
        let [_, t, v] = logits.dims();
        let last_logits = logits.slice([0..1, (t - 1)..t, 0..v]);
        let next_tok_t = last_logits.argmax(2).squeeze_dim::<2>(2); // [1, 1]
        let next_id = next_tok_t
            .clone()
            .into_data()
            .convert::<i32>()
            .as_slice::<i32>()
            .unwrap()[0];
        generated.push(next_id);
        if next_id == eos_id {
            break;
        }
        let (next_logits, next_cache) = model.forward_with_cache(next_tok_t, Some(cache));
        logits = next_logits;
        cache = next_cache;
    }

    generated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_int8_and_int4_quantization_roundtrip() {
        let weights: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.05).collect();
        let q8 = QuantizedInt8::quantize(&weights, 32);
        let d8 = q8.dequantize();
        let max_err8 = weights
            .iter()
            .zip(d8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err8 < 0.02, "INT8 max error too large: {max_err8}");

        let q4 = QuantizedInt4::quantize(&weights, 32);
        assert_eq!(q4.packed.len(), 32); // 50% サイズ圧縮
        let d4 = q4.dequantize();
        let max_err4 = weights
            .iter()
            .zip(d4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err4 < 0.25, "INT4 max error too large: {max_err4}");
    }
}
