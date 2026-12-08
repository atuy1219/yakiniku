//! 学習ループ・SafeTensors 保存/読込・SHA-256 世代管理原子的チェックポイント・自動再開。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::Device;

use burn::tensor::{Int, Tensor, TensorData};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use yakiniku_core::{ModelConfig, RngState, sha256_hex};
use yakiniku_data::{AsyncPrefetchLoader, DataCursor};
use yakiniku_models::BaselineTransformer;
use yakiniku_optim::WsdSchedulerConfig;
use yakiniku_tokenizer::ByteBpeTokenizer;

/// チェックポイントに保存する学習メタデータ（中断・再開の完全状態）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainerState {
    pub step: usize,
    pub cumulative_tokens: usize,
    pub last_loss: f32,
    pub rng_state: RngState,
    pub data_cursor: DataCursor,
    pub scheduler: WsdSchedulerConfig,
}

/// 世代管理マニフェスト（全ファイルの SHA-256 ハッシュ）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub step: usize,
    pub files: BTreeMap<String, String>,
}

struct TensorCollector {
    tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    index: usize,
}

impl ModuleVisitor for TensorCollector {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let name = format!("param_{:05}_{}", self.index, param.id);
        self.index += 1;
        let shape = param.shape().dims::<D>().to_vec();
        let data = param.val().into_data();
        let floats: Vec<f32> = data
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("convert param to f32");
        self.tensors.insert(name, (shape, floats));
    }
}

struct TensorLoader<'a> {
    loaded: &'a BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    index: usize,
}

impl<'a> ModuleMapper for TensorLoader<'a> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let prefix = format!("param_{:05}_", self.index);
        self.index += 1;
        let found = self
            .loaded
            .iter()
            .find(|(k, _)| k.starts_with(&prefix))
            .map(|(_, v)| v);

        if let Some((shape, floats)) = found {
            let orig = param.val();
            let dev = orig.device();
            let tracked = orig.is_tracked();
            let mut arr = [0usize; D];
            arr.copy_from_slice(&shape[..D]);
            let td = TensorData::new(floats.clone(), arr);
            let mut t = Tensor::<D>::from_data(td, &dev);
            if tracked {
                t = t.require_grad();
            }
            Param::initialized(param.id, t)
        } else {
            param
        }
    }
}

/// Burn モジュールの全重みを `SafeTensors` ファイルへ保存する。
pub fn save_module_safetensors<M: Module>(
    module: &M,
    path: impl AsRef<Path>,
) -> Result<()> {
    let mut collector = TensorCollector {
        tensors: BTreeMap::new(),
        index: 0,
    };
    module.visit(&mut collector);

    let mut raw_buffers: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, (shape, floats)) in collector.tensors {
        let bytes = bytemuck::cast_slice::<f32, u8>(&floats).to_vec();
        raw_buffers.push((name, shape, bytes));
    }

    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(raw_buffers.len());
    for (name, shape, bytes) in &raw_buffers {
        let view = TensorView::new(Dtype::F32, shape.clone(), bytes)?;
        views.push((name.as_str(), view));
    }

    let serialized = safetensors::serialize(views, None)?;
    fs::write(path, serialized)?;
    Ok(())
}

/// `SafeTensors` ファイルから Burn モジュールの全重みを復元する。
pub fn load_module_safetensors<M: Module>(
    module: M,
    path: impl AsRef<Path>,
) -> Result<M> {
    let bytes = fs::read(path)?;
    let st = SafeTensors::deserialize(&bytes)?;
    let mut loaded = BTreeMap::new();
    for (name, view) in st.tensors() {
        let shape = view.shape().to_vec();
        let floats = bytemuck::cast_slice::<u8, f32>(view.data()).to_vec();
        loaded.insert(name, (shape, floats));
    }
    let mut loader = TensorLoader {
        loaded: &loaded,
        index: 0,
        };
    Ok(module.map(&mut loader))
}

/// 原子的チェックポイントマネージャ（世代管理 + SHA-256 整合性検証 + 自動再開）。
pub struct CheckpointManager {
    pub root_dir: PathBuf,
    pub keep_generations: usize,
}

impl CheckpointManager {
    pub fn new(root_dir: impl AsRef<Path>, keep_generations: usize) -> Self {
        Self {
            root_dir: root_dir.as_ref().to_path_buf(),
            keep_generations: keep_generations.max(1),
        }
    }

    /// 既存チェックポイントを破損させない原子的保存プロトコル。
    pub fn save_atomic<M: Module>(
        &self,
        module: &M,
        state: &TrainerState,
        model_cfg: &ModelConfig,
        tokenizer: &ByteBpeTokenizer,
    ) -> Result<PathBuf> {
        if !state.last_loss.is_finite() {
            bail!(
                "refusing to save checkpoint at step {} with non-finite loss ({})",
                state.step,
                state.last_loss
            );
        }
        fs::create_dir_all(&self.root_dir)?;
        let dir_name = format!("ckpt_step_{:08}", state.step);
        let tmp_dir = self.root_dir.join(format!("{dir_name}.tmp"));
        let final_dir = self.root_dir.join(&dir_name);

        if tmp_dir.exists() {
            fs::remove_dir_all(&tmp_dir)?;
        }
        fs::create_dir_all(&tmp_dir)?;

        // 1. 全ファイル書き出し
        save_module_safetensors(module, tmp_dir.join("model.safetensors"))?;
        fs::write(
            tmp_dir.join("trainer_state.json"),
            serde_json::to_string_pretty(state)?,
        )?;
        fs::write(tmp_dir.join("config.toml"), toml::to_string_pretty(model_cfg)?)?;
        tokenizer.save_json(tmp_dir.join("tokenizer.json"))?;

        // 2. SHA-256 マニフェスト生成
        let target_files = [
            "model.safetensors",
            "trainer_state.json",
            "config.toml",
            "tokenizer.json",
        ];
        let mut hashes = BTreeMap::new();
        for fname in target_files {
            let content = fs::read(tmp_dir.join(fname))?;
            hashes.insert(fname.to_string(), sha256_hex(&content));
        }
        let manifest = CheckpointManifest {
            step: state.step,
            files: hashes,
        };
        fs::write(
            tmp_dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;

        // 3. 自己検証
        Self::verify_dir(&tmp_dir)?;

        // 4. 最終ディレクトリへ原子的リネーム
        if final_dir.exists() {
            fs::remove_dir_all(&final_dir)?;
        }
        fs::rename(&tmp_dir, &final_dir)?;

        // 5. LATEST ポインタ原子的更新
        let latest_tmp = self.root_dir.join("LATEST.tmp");
        fs::write(&latest_tmp, &dir_name)?;
        fs::rename(&latest_tmp, self.root_dir.join("LATEST"))?;

        // 6. 古い世代のクリーンアップ
        self.prune_old_generations()?;
        Ok(final_dir)
    }

    /// 指定チェックポイントディレクトリの全ファイル SHA-256 を検証する。
    pub fn verify_dir(dir: &Path) -> Result<CheckpointManifest> {
        let manifest_path = dir.join("manifest.json");
        let raw = fs::read_to_string(&manifest_path)
            .with_context(|| format!("missing manifest: {}", manifest_path.display()))?;
        let manifest: CheckpointManifest = serde_json::from_str(&raw)?;
        for (fname, expected_hash) in &manifest.files {
            let fpath = dir.join(fname);
            let bytes = fs::read(&fpath)
                .with_context(|| format!("missing checkpoint file: {}", fpath.display()))?;
            let actual = sha256_hex(&bytes);
            if &actual != expected_hash {
                bail!(
                    "SHA-256 mismatch for {}: expected {}, got {}",
                    fname,
                    expected_hash,
                    actual
                );
            }
        }
        Ok(manifest)
    }

    /// 最新の正常なチェックポイントを自動検出する（破損世代はスキップしてフォールバック）。
    pub fn find_latest_valid(&self) -> Result<Option<PathBuf>> {
        if !self.root_dir.exists() {
            return Ok(None);
        }
        let mut candidates: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(&self.root_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir()
                && let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name.starts_with("ckpt_step_")
                && !name.ends_with(".tmp")
            {
                candidates.push(path);
            }
        }
        candidates.sort();
        candidates.reverse(); // 新しいステップ順

        for dir in candidates {
            if Self::verify_dir(&dir).is_ok() {
                return Ok(Some(dir));
            }
        }
        Ok(None)
    }

    fn prune_old_generations(&self) -> Result<()> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(&self.root_dir)? {
            let path = entry?.path();
            if path.is_dir()
                && let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name.starts_with("ckpt_step_")
                && !name.ends_with(".tmp")
            {
                dirs.push(path);
            }
        }
        dirs.sort();
        while dirs.len() > self.keep_generations {
            let oldest = dirs.remove(0);
            let _ = fs::remove_dir_all(oldest);
        }
        Ok(())
    }
}

/// 学習実行結果サマリー。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainRunSummary {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub steps_completed: usize,
    pub cumulative_tokens: usize,
    pub resumed_from_step: usize,
}

/// BaselineTransformer の学習ループ（自動再開 + 定期チェックポイント保存）。
pub fn train_baseline_steps(
    model_cfg: &ModelConfig,
    scheduler: &WsdSchedulerConfig,
    tokenizer: &ByteBpeTokenizer,
    ybin_path: &Path,
    ckpt_dir: &Path,
    batch_size: usize,
    seq_len: usize,
    total_steps: usize,
    save_every: usize,
    device: &Device,
) -> Result<TrainRunSummary> {
    train_baseline_steps_with_init(
        model_cfg,
        scheduler,
        tokenizer,
        ybin_path,
        ckpt_dir,
        None,
        batch_size,
        seq_len,
        total_steps,
        save_every,
        device,
    )
}

/// 初期重みチェックポイント指定対応の学習ループ（継続事前学習・SFT 共通）。
#[allow(clippy::too_many_arguments)]
pub fn train_baseline_steps_with_init(
    model_cfg: &ModelConfig,
    scheduler: &WsdSchedulerConfig,
    tokenizer: &ByteBpeTokenizer,
    ybin_path: &Path,
    ckpt_dir: &Path,
    init_ckpt: Option<&Path>,
    batch_size: usize,
    seq_len: usize,
    total_steps: usize,
    save_every: usize,
    device: &Device,
) -> Result<TrainRunSummary> {
    let ckpt_mgr = CheckpointManager::new(ckpt_dir, 3);
    let mut model = BaselineTransformer::new(model_cfg, device);
    let mut state = TrainerState {
        step: 0,
        cumulative_tokens: 0,
        last_loss: 0.0,
        rng_state: RngState::from_u64(42),
        data_cursor: DataCursor::default(),
        scheduler: scheduler.clone(),
    };
    let mut resumed_from = 0usize;

    if let Some(valid_dir) = ckpt_mgr.find_latest_valid()? {
        model = load_module_safetensors(model, valid_dir.join("model.safetensors"))?;
        let st_raw = fs::read_to_string(valid_dir.join("trainer_state.json"))?;
        state = serde_json::from_str(&st_raw)?;
        resumed_from = state.step;
    } else if let Some(init_path) = init_ckpt {
        let weights_path = if init_path.join("model.safetensors").exists() {
            init_path.join("model.safetensors")
        } else {
            let init_mgr = CheckpointManager::new(init_path, 3);
            let latest = init_mgr.find_latest_valid()?.ok_or_else(|| {
                anyhow::anyhow!("no valid init checkpoint found in {}", init_path.display())
            })?;
            latest.join("model.safetensors")
        };
        eprintln!("[train] loading initial weights from {}", weights_path.display());
        model = load_module_safetensors(model, weights_path)?;
    }

    let mut optim = AdamWConfig::new()
        .with_beta_1(0.9)
        .with_beta_2(0.95)
        .with_epsilon(1e-4)
        .with_weight_decay(0.1)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();
    let remaining = total_steps.saturating_sub(state.step);
    let loader = AsyncPrefetchLoader::spawn(
        ybin_path,
        batch_size,
        seq_len,
        state.data_cursor,
        2,
        Some(remaining),
    )?;

    let mut initial_loss = state.last_loss;
    let mut first = true;

    while let Some(batch) = loader.next_batch() {
        let lr = scheduler.lr_at(state.step);
        let x = Tensor::<1, Int>::from_ints(batch.inputs.as_slice(), device)
            .reshape([batch.batch_size, batch.seq_len]);
        let y = Tensor::<1, Int>::from_ints(batch.targets.as_slice(), device)
            .reshape([batch.batch_size, batch.seq_len]);

        let loss = model.forward_loss(x, y);
        let loss_val = loss
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];
        if !loss_val.is_finite() {
            bail!(
                "non-finite loss detected at step {} (lr={:.6}, loss={}); aborting before optimizer step to preserve last valid checkpoint",
                state.step + 1,
                lr,
                loss_val
            );
        }
        if first {
            initial_loss = loss_val;
            first = false;
        }

        let grads = loss.backward();
        let grads_params = GradientsParams::from_grads(grads, &model);
        model = optim.step(lr, model, grads_params);

        state.step += 1;
        state.cumulative_tokens += batch.batch_size * batch.seq_len;
        if state.step == 1 || state.step % 50 == 0 || state.step == total_steps {
            eprintln!("[train] step={}/{} tokens={} lr={:.6} loss={:.4}", state.step, total_steps, state.cumulative_tokens, lr, loss_val);
        }
        state.last_loss = loss_val;
        state.data_cursor = batch.next_cursor;

        if save_every > 0 && (state.step % save_every == 0 || state.step == total_steps) {
            let valid_model = model.clone();
            ckpt_mgr.save_atomic(&valid_model, &state, model_cfg, tokenizer)?;
        }
    }

    Ok(TrainRunSummary {
        initial_loss,
        final_loss: state.last_loss,
        steps_completed: state.step,
        cumulative_tokens: state.cumulative_tokens,
        resumed_from_step: resumed_from,
    })
}
