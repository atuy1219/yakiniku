//! Yakiniku モデル実装群。
//!
//! 開発ルールに従い、論文の忠実再現実装（`paper_impl`）と
//! Yakiniku 向け独自統合・拡張（`yakiniku_ext`）を明確に分離する。

pub mod common;
pub mod paper_impl;
pub mod yakiniku_ext;

pub use paper_impl::baseline::{BaselineTransformer, KvCache, LayerKvCache};
pub use paper_impl::bitnet::BitNetModel;
pub use paper_impl::deltanet2::GatedDeltaNet2Model;
pub use paper_impl::mor::MixtureOfRecursionsModel;
pub use paper_impl::photon::{PhotonModel, PhotonOutput, PhotonRecGenState};
pub use paper_impl::mamba3::Mamba3Model;
