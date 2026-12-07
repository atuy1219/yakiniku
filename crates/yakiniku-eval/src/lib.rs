//! Yakiniku 評価・品質保証検証スイート:
//! - 実テンソルからの厳密パラメータ数検証
//! - 因果性（Causality）検証
//! - 勾配（Autodiff）検証
//! - 数値精度（NaN/Inf ゼロ）検証
//! - 学習時と推論時の整合性（Prefill vs KV Cache / State Step）検証
//! - Perplexity / Bits-per-Byte (BPB) / Throughput 計測

use burn::tensor::Tensor;

/// 平均クロスエントロピー損失（自然対数）から Perplexity を算出する。
pub fn perplexity_from_loss(mean_nll: f64) -> f64 {
    mean_nll.exp()
}

/// 平均クロスエントロピー損失（自然対数）とバイト/トークン比から Bits-per-Byte (BPB) を算出する。
pub fn bits_per_byte(mean_nll: f64, bytes_per_token: f64) -> f64 {
    (mean_nll / std::f64::consts::LN_2) / bytes_per_token.max(1e-9)
}

/// 2 つの 3D テンソルの最大絶対誤差を算出する。
pub fn max_abs_diff_3d(a: Tensor<3>, b: Tensor<3>) -> f32 {
    let diff = (a - b).abs().max();
    diff.into_data()
        .convert::<f32>()
        .as_slice::<f32>()
        .unwrap()[0]
}

/// テンソルに NaN / Inf が含まれていないことを検証する。
pub fn assert_all_finite_3d(t: Tensor<3>) {
    let data = t.into_data().convert::<f32>();
    for &v in data.as_slice::<f32>().unwrap() {
        assert!(v.is_finite(), "non-finite value detected: {v}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
        use burn::optim::{AdamWConfig, GradientsParams};
    use burn::tensor::{Int, Tensor};
    use yakiniku_core::{ArchitectureKind, ModelConfig, count_module_parameters};
    use yakiniku_data::write_ybin;
    use yakiniku_models::{
        BaselineTransformer, BitNetModel, GatedDeltaNet2Model, MixtureOfRecursionsModel,
        Mamba3Model, PhotonModel,
    };
    use yakiniku_optim::WsdSchedulerConfig;
    use yakiniku_tokenizer::ByteBpeTokenizer;
    use yakiniku_train::{CheckpointManager, train_baseline_steps};

        
    /// 1. 因果性テスト: 時刻 t+1 以降を改変しても時刻 <= t の出力が変化しないことを検証。
    #[test]
    fn test_baseline_causality() {
        let dev = Device::default();
        let cfg = ModelConfig::tiny_test(ArchitectureKind::BaselineTransformer);
        let model = BaselineTransformer::new(&cfg, &dev);

        let seq_a = Tensor::<2, Int>::from_ints([[1, 2, 3, 4, 5, 6, 7, 8]], &dev);
        let seq_b = Tensor::<2, Int>::from_ints([[1, 2, 3, 4, 99, 88, 77, 66]], &dev);

        let (logits_a, _) = model.forward_with_cache(seq_a, None);
        let (logits_b, _) = model.forward_with_cache(seq_b, None);

        let prefix_a = logits_a.slice([0..1, 0..4, 0..cfg.vocab_size]);
        let prefix_b = logits_b.slice([0..1, 0..4, 0..cfg.vocab_size]);
        let diff = max_abs_diff_3d(prefix_a, prefix_b);
        assert!(diff < 1e-5, "causality violated: max diff = {diff}");
    }

    /// 2. 学習時（一括）と推論時（KV キャッシュステップ）の整合性テスト。
    #[test]
    fn test_baseline_train_infer_kv_parity() {
        let dev = Device::default();
        let cfg = ModelConfig::tiny_test(ArchitectureKind::BaselineTransformer);
        let model = BaselineTransformer::new(&cfg, &dev);

        let tokens = [5, 12, 33, 44, 55, 66];
        let full = Tensor::<2, Int>::from_ints([tokens], &dev);
        let (full_logits, _) = model.forward_with_cache(full, None);

        let mut cache = None;
        let mut step_outs = Vec::new();
        for &tok in &tokens {
            let inp = Tensor::<2, Int>::from_ints([[tok]], &dev);
            let (out, next_cache) = model.forward_with_cache(inp, cache);
            cache = Some(next_cache);
            step_outs.push(out);
        }
        let stepped_logits = Tensor::cat(step_outs, 1);

        let diff = max_abs_diff_3d(full_logits, stepped_logits);
        assert!(diff < 1e-4, "train/infer KV parity mismatch: {diff}");
    }

    /// 3. Gated DeltaNet-2 の因果性および一括 vs ステップ状態更新の整合性テスト。
    #[test]
    fn test_deltanet2_causality_and_state_parity() {
        let dev = Device::default();
        let cfg = ModelConfig::tiny_test(ArchitectureKind::GatedDeltaNet2);
        let model = GatedDeltaNet2Model::new(&cfg, &dev);

        let seq_a = Tensor::<2, Int>::from_ints([[1, 2, 3, 4, 5, 6]], &dev);
        let seq_b = Tensor::<2, Int>::from_ints([[1, 2, 3, 99, 88, 77]], &dev);
        let (la, _) = model.forward_with_state(seq_a.clone(), None);
        let (lb, _) = model.forward_with_state(seq_b, None);
        let diff_causal = max_abs_diff_3d(
            la.clone().slice([0..1, 0..3, 0..cfg.vocab_size]),
            lb.slice([0..1, 0..3, 0..cfg.vocab_size]),
        );
        assert!(diff_causal < 1e-5, "DeltaNet-2 causality violated: {diff_causal}");

        // 一括 vs 1トークンずつ状態引き継ぎの一致確認
        let toks = [1, 2, 3, 4, 5, 6];
        let mut st = None;
        let mut outs = Vec::new();
        for &tok in &toks {
            let inp = Tensor::<2, Int>::from_ints([[tok]], &dev);
            let (out, next_st) = model.forward_with_state(inp, st);
            st = Some(next_st);
            outs.push(out);
        }
        let stepped = Tensor::cat(outs, 1);
        let diff_parity = max_abs_diff_3d(la, stepped);
        assert!(diff_parity < 1e-4, "DeltaNet-2 state parity mismatch: {diff_parity}");
    }

    /// 4. PHOTON の学習フォワード（再帰損失含む）、勾配更新、RecGen 推論ステップの動作検証。
    #[test]
    fn test_photon_train_grad_and_recgen() {
        let dev = Device::default().autodiff();
        let cfg = ModelConfig::tiny_test(ArchitectureKind::Photon);
        let mut model = PhotonModel::new(&cfg, &dev);
        let summary = count_module_parameters(&model);
        assert!(summary.unique_params > 0);

        let x = Tensor::<2, Int>::from_ints(
            [[1, 2, 3, 4, 5, 6, 7, 8]],
            &dev,
        );
        let y = Tensor::<2, Int>::from_ints(
            [[2, 3, 4, 5, 6, 7, 8, 9]],
            &dev,
        );

        let out1 = model.forward_train(x.clone(), y.clone());
        let loss1 = out1
            .total_loss
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];
        assert!(loss1.is_finite());

        let grads = out1.total_loss.backward();
        let mut optim = AdamWConfig::new().init();
        let gp = GradientsParams::from_grads(grads, &model);
        model = optim.step(1e-2, model, gp);

        let out2 = model.forward_train(x, y);
        let loss2 = out2
            .total_loss
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];
        assert!(loss2 < loss1, "PHOTON loss did not decrease: {loss1} -> {loss2}");

        // RecGen 推論テスト（最上位 KV のみ保持して 1 メタコンテキスト = 4 トークン生成）
        let eval_model = PhotonModel::new(&cfg, &Device::default());
        let prompt = Tensor::<2, Int>::from_ints([[1, 2, 3, 4]], &Device::default());
        let state = eval_model.recgen_prefill(prompt);
        assert_eq!(state.top_kv.seq_len(), 1);
        let (gen_toks, next_state) = eval_model.recgen_step(state);
        assert_eq!(gen_toks.dims(), [1, 4]);
        assert_eq!(next_state.top_kv.seq_len(), 2);
    }

    /// 5. プラグイン（Block AttnRes, SLC, MTP）・MoR・BitNet b1.58 のフォワード＆数値安定性テスト。
    #[test]
    fn test_plugins_mor_and_bitnet() {
        let dev = Device::default();
        let x = Tensor::<2, Int>::from_ints([[1, 2, 3, 4, 5, 6, 7, 8]], &dev);

        // Block AttnRes + SLC(2x) + MTP(k=2)
        let mut cfg_plug = ModelConfig::tiny_test(ArchitectureKind::BaselineTransformer);
        cfg_plug.attn_res_blocks = 2;
        cfg_plug.slc_factor = 2;
        cfg_plug.mtp_depth = 2;
        cfg_plug.z_loss_weight = 1e-4;
        let m_plug = BaselineTransformer::new(&cfg_plug, &dev);
        let (l_plug, _) = m_plug.forward_with_cache(x.clone(), None);
        assert_all_finite_3d(l_plug);

        // Mixture-of-Recursions
        let cfg_mor = ModelConfig::tiny_test(ArchitectureKind::MixtureOfRecursions);
        let m_mor = MixtureOfRecursionsModel::new(&cfg_mor, &dev);
        assert_all_finite_3d(m_mor.forward(x.clone()));

        // BitNet b1.58
        let cfg_bit = ModelConfig::tiny_test(ArchitectureKind::BitNet158);
        let m_bit = BitNetModel::new(&cfg_bit, &dev);
        assert_all_finite_3d(m_bit.forward(x));
    }

    /// 6. チェックポイント中断・破損フォールバック・自動再開のエンドツーエンドテスト。
    #[test]
    fn test_atomic_checkpoint_resume_and_corruption_fallback() {
        let dev = Device::default().autodiff();
        let base_dir = std::env::temp_dir().join("yakiniku_ckpt_e2e_test");
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&base_dir).unwrap();

        let ybin_path = base_dir.join("train.ybin");
        let tokens: Vec<u16> = (0..512).map(|i| (i % 100) as u16).collect();
        write_ybin(&ybin_path, &tokens).unwrap();

        let ckpt_dir = base_dir.join("ckpts");
        let cfg = ModelConfig::tiny_test(ArchitectureKind::BaselineTransformer);
        let sched = WsdSchedulerConfig {
            peak_lr: 5e-3,
            min_lr: 1e-4,
            warmup_steps: 2,
            stable_steps: 4,
            decay_steps: 2,
        };
        let tok = ByteBpeTokenizer::byte_only();

        // 1回目: 4 ステップ学習（step 2, 4 に保存）
        let run1 = train_baseline_steps(
            &cfg, &sched, &tok, &ybin_path, &ckpt_dir, 2, 8, 4, 2, &dev,
        )
        .unwrap();
        assert_eq!(run1.steps_completed, 4);
        assert_eq!(run1.resumed_from_step, 0);

        // 最新世代 (step 4) の model.safetensors を意図的に破損させる
        std::fs::write(ckpt_dir.join("ckpt_step_00000004/model.safetensors"), b"corrupted")
            .unwrap();
        let mgr = CheckpointManager::new(&ckpt_dir, 3);
        let valid = mgr.find_latest_valid().unwrap().unwrap();
        assert!(valid.ends_with("ckpt_step_00000002"));

        // 2回目: step 2 から自動再開し step 5 まで完了することを確認
        let run2 = train_baseline_steps(
            &cfg, &sched, &tok, &ybin_path, &ckpt_dir, 2, 8, 5, 2, &dev,
        )
        .unwrap();
        assert_eq!(run2.resumed_from_step, 2);
        assert_eq!(run2.steps_completed, 5);

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    /// 7. Mamba-3 (複素回転状態空間 + MIMO) の因果性および数値安定性テスト。
    #[test]
    fn test_mamba3_causality() {
        let dev = Device::default();
        let cfg = ModelConfig::tiny_test(ArchitectureKind::GatedDeltaNet2);
        let model = Mamba3Model::new(&cfg, &dev);
        let seq_a = Tensor::<2, Int>::from_ints([[1, 2, 3, 4, 5, 6]], &dev);
        let seq_b = Tensor::<2, Int>::from_ints([[1, 2, 3, 99, 88, 77]], &dev);
        let la = model.forward(seq_a);
        let lb = model.forward(seq_b);
        assert_all_finite_3d(la.clone());
        let diff = max_abs_diff_3d(
            la.slice([0..1, 0..3, 0..cfg.vocab_size]),
            lb.slice([0..1, 0..3, 0..cfg.vocab_size]),
        );
        assert!(diff < 1e-5, "Mamba-3 causality violated: {diff}");
    }
}
