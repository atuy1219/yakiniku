//! Yakiniku コア基盤: モデル設定・実テンソルパラメータ算出・RNG状態管理。

use std::collections::HashSet;

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::prelude::Tensor;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Yakiniku で選択可能なモデルアーキテクチャ種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchitectureKind {
    /// 標準 Dense Transformer (GQA + RoPE + RMSNorm + QK-Norm + SwiGLU + Weight Tying)
    BaselineTransformer,
    /// PHOTON: 階層自己回帰モデル (arXiv:2512.20687v2)
    Photon,
    /// Gated DeltaNet-2 / KDA / Complex KDA (arXiv:2605.22791)
    GatedDeltaNet2,
    /// Mixture-of-Recursions (Depth Recursion, arXiv:2507.10524)
    MixtureOfRecursions,
    /// BitNet b1.58 (三値量子化ネイティブ, arXiv:2504.12285)
    BitNet158,
}

/// 基準モデルおよびプラグイン機能トグル設定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub architecture: ArchitectureKind,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f64,
    pub tie_weights: bool,
    pub qk_norm: bool,

    // --- プラグイン機能トグル（独立 ON/OFF 可能） ---
    /// Block Attention Residuals (arXiv:2603.15031): 0 なら無効、正の値ならブロック数
    pub attn_res_blocks: usize,
    /// Sequence Length Compression (arXiv:2612.02368): 1 なら無効、2 以上で圧縮率 X
    pub slc_factor: usize,
    /// Multi-Token Prediction (MTP): 1 なら標準 next-token、2 以上で k トークン同時予測
    pub mtp_depth: usize,
    /// Token Superposition Training (arXiv:2605.06546): 1 なら無効、2 以上で重ね合わせ数
    pub tst_bag_size: usize,
    /// Z-loss 係数 (0.0 なら無効)
    pub z_loss_weight: f32,

    // --- PHOTON 専用設定 ---
    pub photon_chunk_c1: usize,
    pub photon_chunk_c2: usize,
    pub photon_conv_r1: usize,
    pub photon_conv_r2: usize,
    pub photon_layers_per_stage: usize,
    pub photon_recursive_loss_alpha: f32,

    // --- Gated DeltaNet-2 / KDA 専用設定 ---
    /// true の場合、erase/write ゲートを単一スカラーに縮退（KDA 相当）
    pub deltanet_collapse_to_kda: bool,
    /// true の場合、Complex KDA (ゲート値域 [-1, 1], beta in [0, 2]) を有効化
    pub deltanet_complex_kda: bool,

    // --- Mixture-of-Recursions (MoR) 専用設定 ---
    pub mor_recursion_depth: usize,
    pub mor_unique_layers: usize,
}

impl ModelConfig {
    /// 設計書 `DESIGN.md` に基づく `Yakiniku-0.1B-Base`（95,380,864 パラメータ）
    pub fn yakiniku_0_1b_base() -> Self {
        Self {
            architecture: ArchitectureKind::BaselineTransformer,
            vocab_size: 24_576,
            d_model: 640,
            n_layers: 18,
            n_heads: 10,
            n_kv_heads: 2,
            d_ff: 1_792,
            max_seq_len: 2_048,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            tie_weights: true,
            qk_norm: true,
            attn_res_blocks: 0,
            slc_factor: 1,
            mtp_depth: 1,
            tst_bag_size: 1,
            z_loss_weight: 0.0,
            photon_chunk_c1: 4,
            photon_chunk_c2: 4,
            photon_conv_r1: 4,
            photon_conv_r2: 4,
            photon_layers_per_stage: 4,
            photon_recursive_loss_alpha: 0.3,
            deltanet_collapse_to_kda: false,
            deltanet_complex_kda: false,
            mor_recursion_depth: 3,
            mor_unique_layers: 6,
        }
    }

    /// 設計書 `DESIGN.md` に基づく `Yakiniku-0.5B-Base`（491,591,168 パラメータ）
    pub fn yakiniku_0_5b_base() -> Self {
        let mut cfg = Self::yakiniku_0_1b_base();
        cfg.d_model = 1_280;
        cfg.n_layers = 26;
        cfg.n_heads = 20;
        cfg.n_kv_heads = 4;
        cfg.d_ff = 3_584;
        cfg
    }

    /// 設計書 `DESIGN.md` に基づく `Yakiniku-0.1B-PHOTON`（95,381,248 パラメータ）
    pub fn yakiniku_0_1b_photon() -> Self {
        let mut cfg = Self::yakiniku_0_1b_base();
        cfg.architecture = ArchitectureKind::Photon;
        cfg.photon_chunk_c1 = 4;
        cfg.photon_chunk_c2 = 4;
        cfg.photon_conv_r1 = 4;
        cfg.photon_conv_r2 = 4;
        cfg.photon_layers_per_stage = 4;
        cfg.photon_recursive_loss_alpha = 0.3;
        cfg
    }

    /// ユニットテスト・スモーク検証用の極小構成
    pub fn tiny_test(architecture: ArchitectureKind) -> Self {
        Self {
            architecture,
            vocab_size: 320,
            d_model: 64,
            n_layers: 4,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 128,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            tie_weights: true,
            qk_norm: true,
            attn_res_blocks: 0,
            slc_factor: 1,
            mtp_depth: 1,
            tst_bag_size: 1,
            z_loss_weight: 0.0,
            photon_chunk_c1: 2,
            photon_chunk_c2: 2,
            photon_conv_r1: 2,
            photon_conv_r2: 2,
            photon_layers_per_stage: 1,
            photon_recursive_loss_alpha: 0.3,
            deltanet_collapse_to_kda: false,
            deltanet_complex_kda: false,
            mor_recursion_depth: 2,
            mor_unique_layers: 2,
        }
    }

    pub fn d_head(&self) -> usize {
        assert!(
            self.d_model % self.n_heads == 0,
            "d_model ({}) must be divisible by n_heads ({})",
            self.d_model,
            self.n_heads
        );
        self.d_model / self.n_heads
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.d_model % self.n_heads != 0 {
            return Err("d_model must be divisible by n_heads".into());
        }
        if self.n_heads % self.n_kv_heads != 0 {
            return Err("n_heads must be divisible by n_kv_heads".into());
        }
        if self.architecture == ArchitectureKind::Photon
            && self.d_model % self.photon_chunk_c1 != 0
        {
            return Err("d_model must be divisible by photon_chunk_c1".into());
        }
        if self.attn_res_blocks > 0 && self.n_layers % self.attn_res_blocks != 0 {
            return Err("n_layers must be divisible by attn_res_blocks".into());
        }
        Ok(())
    }
}

/// 実テンソルから算出したパラメータ数内訳。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterSummary {
    pub unique_params: usize,
    pub unique_tensors: usize,
}

struct ParamCounter {
    seen: HashSet<ParamId>,
    total: usize,
}

impl ModuleVisitor for ParamCounter {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.seen.insert(param.id) {
            let elems: usize = param.shape().dims::<D>().iter().product();
            self.total += elems;
        }
    }
}

/// 実装された Burn モジュールの実際のテンソルから厳密なパラメータ数を算出する。
/// 同一 `ParamId`（Weight Tying や共有層）は二重計上しない。
pub fn count_module_parameters<M: Module>(module: &M) -> ParameterSummary {
    let mut visitor = ParamCounter {
        seen: HashSet::new(),
        total: 0,
    };
    module.visit(&mut visitor);
    ParameterSummary {
        unique_params: visitor.total,
        unique_tensors: visitor.seen.len(),
    }
}

/// チェックポイント保存・再開用の決定論的 RNG 状態。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RngState {
    pub seed: [u8; 32],
    pub word_pos: u128,
}

impl RngState {
    pub fn from_u64(seed: u64) -> Self {
        let mut s = [0u8; 32];
        s[..8].copy_from_slice(&seed.to_le_bytes());
        Self {
            seed: s,
            word_pos: 0,
        }
    }

    pub fn to_rng(&self) -> ChaCha20Rng {
        let mut rng = ChaCha20Rng::from_seed(self.seed);
        rng.set_word_pos(self.word_pos);
        rng
    }

    pub fn from_rng(rng: &ChaCha20Rng) -> Self {
        Self {
            seed: rng.get_seed(),
            word_pos: rng.get_word_pos(),
        }
    }
}

/// バイト列の SHA-256 を小文字 16 進文字列で返す。
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngCore;

    #[test]
    fn test_config_validation() {
        assert!(ModelConfig::yakiniku_0_1b_base().validate().is_ok());
        assert!(ModelConfig::yakiniku_0_1b_photon().validate().is_ok());
        assert!(ModelConfig::yakiniku_0_5b_base().validate().is_ok());
    }

    #[test]
    fn test_rng_state_roundtrip() {
        let state0 = RngState::from_u64(42);
        let mut rng = state0.to_rng();
        let _ = rng.next_u64();
        let _ = rng.next_u64();
        let saved = RngState::from_rng(&rng);
        let expected = rng.next_u64();

        let mut restored = saved.to_rng();
        assert_eq!(restored.next_u64(), expected);
    }
}
