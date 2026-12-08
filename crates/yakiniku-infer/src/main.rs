//! Yakiniku 統合 CLI: パラメータ厳密算出・データ前処理・学習・CUDA/CPU ベンチマーク・推論生成。

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::Device;
use burn::tensor::{FloatDType, Int, Tensor};
use clap::{Parser, Subcommand};
use yakiniku_core::{ArchitectureKind, ModelConfig, count_module_parameters};
use yakiniku_data::write_ybin;
use yakiniku_infer::generate_greedy;
use yakiniku_models::{BaselineTransformer, PhotonModel};
use yakiniku_optim::WsdSchedulerConfig;
use yakiniku_tokenizer::{ByteBpeTokenizer, SPECIAL_EOS};
use yakiniku_train::{CheckpointManager, load_module_safetensors, train_baseline_steps_with_init};

#[derive(Parser)]
#[command(name = "yakiniku", about = "Yakiniku Japanese Small LLM (Rust + Burn + CubeCL)")]
struct Cli {
    /// 実行デバイス ("auto", "cpu", "cuda", "vulkan")
    #[arg(long, default_value = "auto", global = true)]
    device: String,

    /// 演算精度 ("auto", "bf16", "f16", "f32")
    #[arg(long, default_value = "auto", global = true)]
    dtype: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// 実テンソルからモデルパラメータ数を厳密算出する
    InspectParams {
        /// "base" (0.1B), "photon" (0.1B), "base-0.5b" (0.5B)
        #[arg(long, default_value = "base")]
        model: String,
    },
    /// テキストコーパスから独自日本語 Byte-BPE トークナイザーを学習し .ybin を生成する
    PrepareData {
        #[arg(long)]
        input_txt: PathBuf,
        #[arg(long)]
        out_ybin: PathBuf,
        #[arg(long)]
        out_tokenizer: PathBuf,
        #[arg(long, default_value_t = 4096)]
        vocab_size: usize,
        /// トークナイザー学習に使用する先頭サンプル文字数（高速化用）
        #[arg(long, default_value_t = 200_000)]
        train_chars: usize,
    },
    /// BaselineTransformer の学習を実行する（原子的チェックポイント・自動再開対応）
    Train {
        /// "tiny", "base" (0.1B), "base-0.5b" (0.5B)
        #[arg(long, default_value = "base")]
        model: String,
        #[arg(long)]
        ybin: PathBuf,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        ckpt_dir: PathBuf,
        /// 継続事前学習・SFT 用の初期重みチェックポイント（ckpt_dir が空のときのみ読み込み）
        #[arg(long)]
        init_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 4)]
        batch_size: usize,
        #[arg(long, default_value_t = 256)]
        seq_len: usize,
        #[arg(long, default_value_t = 50)]
        steps: usize,
        #[arg(long, default_value_t = 25)]
        save_every: usize,
        #[arg(long, default_value_t = 1.5e-4)]
        peak_lr: f64,
    },
    /// 指定モデルの学習ステップ速度 (tokens/sec) と Loss 推移を計測する
    BenchTrain {
        /// "base" (0.1B), "photon" (0.1B), "base-0.5b" (0.5B)
        #[arg(long, default_value = "base")]
        model: String,
        #[arg(long, default_value_t = 4)]
        batch_size: usize,
        #[arg(long, default_value_t = 256)]
        seq_len: usize,
        #[arg(long, default_value_t = 5)]
        steps: usize,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(long, default_value_t = false)]
        tiny: bool,
    },
    /// チェックポイントから最新モデルを読み込みテキスト生成する
    Generate {
        #[arg(long)]
        ckpt_dir: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 48)]
        max_tokens: usize,
    },
}

fn select_device(name: &str) -> Result<Device> {
    match name {
        "auto" => {
            #[cfg(feature = "cuda")]
            {
                return Ok(Device::cuda(0));
            }
            #[cfg(all(not(feature = "cuda"), feature = "vulkan"))]
            {
                return Ok(Device::vulkan(Default::default()));
            }
            #[allow(unreachable_code)]
            Ok(Device::default())
        }
        "cpu" => Ok(Device::default()),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Ok(Device::cuda(0))
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("binary was built without `--features cuda`")
            }
        }
        "vulkan" => {
            #[cfg(feature = "vulkan")]
            {
                Ok(Device::vulkan(Default::default()))
            }
            #[cfg(not(feature = "vulkan"))]
            {
                anyhow::bail!("binary was built without `--features vulkan`")
            }
        }
        other => anyhow::bail!("unknown device: {other}"),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut dev = select_device(&cli.device)?;
    let chosen_dtype = match cli.dtype.as_str() {
        "bf16" => FloatDType::BF16,
        "f16" => FloatDType::F16,
        "f32" => FloatDType::F32,
        "auto" => {
            if dev.supports_dtype(FloatDType::BF16) {
                FloatDType::BF16
            } else if dev.supports_dtype(FloatDType::F16) {
                FloatDType::F16
            } else {
                FloatDType::F32
            }
        }
        other => anyhow::bail!("unknown dtype: {other}"),
    };
    if chosen_dtype != FloatDType::F32 {
        dev.configure(chosen_dtype)
            .map_err(|e| anyhow::anyhow!("failed to configure dtype {:?}: {:?}", chosen_dtype, e))?;
    }

    match cli.command {
        Commands::InspectParams { model } => {
            let t0 = Instant::now();
            match model.as_str() {
                "base" => {
                    let cfg = ModelConfig::yakiniku_0_1b_base();
                    let m = BaselineTransformer::new(&cfg, &dev);
                    let s = count_module_parameters(&m);
                    println!(
                        "Yakiniku-0.1B-Base: unique_params={} unique_tensors={} ({:.2}s)",
                        s.unique_params,
                        s.unique_tensors,
                        t0.elapsed().as_secs_f64()
                    );
                }
                "base-0.5b" => {
                    let cfg = ModelConfig::yakiniku_0_5b_base();
                    let m = BaselineTransformer::new(&cfg, &dev);
                    let s = count_module_parameters(&m);
                    println!(
                        "Yakiniku-0.5B-Base: unique_params={} unique_tensors={} ({:.2}s)",
                        s.unique_params,
                        s.unique_tensors,
                        t0.elapsed().as_secs_f64()
                    );
                }
                "photon" => {
                    let cfg = ModelConfig::yakiniku_0_1b_photon();
                    let m = PhotonModel::new(&cfg, &dev);
                    let s = count_module_parameters(&m);
                    println!(
                        "Yakiniku-0.1B-PHOTON: unique_params={} unique_tensors={} ({:.2}s)",
                        s.unique_params,
                        s.unique_tensors,
                        t0.elapsed().as_secs_f64()
                    );
                }
                other => anyhow::bail!("unknown model: {other} (use 'base', 'base-0.5b', or 'photon')"),
            }
        }
        Commands::PrepareData {
            input_txt,
            out_ybin,
            out_tokenizer,
            vocab_size,
            train_chars,
        } => {
            let t0 = Instant::now();
            let text = fs::read_to_string(&input_txt)?;
            let sample: String = text.chars().take(train_chars).collect();
            let docs: Vec<&str> = sample.split("<|eos|>").filter(|s| !s.trim().is_empty()).collect();
            let tok = ByteBpeTokenizer::train(&docs, vocab_size);
            if let Some(parent) = out_tokenizer.parent() {
                fs::create_dir_all(parent)?;
            }
            tok.save_json(&out_tokenizer)?;

            let mut all_ids: Vec<u16> = Vec::new();
            for doc in text.split("<|eos|>") {
                let d = doc.trim();
                if d.is_empty() {
                    continue;
                }
                for id in tok.encode(d, false, true) {
                    all_ids.push(u16::try_from(id).expect("token id fits in u16"));
                }
            }
            if let Some(parent) = out_ybin.parent() {
                fs::create_dir_all(parent)?;
            }
            write_ybin(&out_ybin, &all_ids)?;
            let stats = tok.measure_efficiency(&docs[..docs.len().min(50)]);
            println!(
                "{{\"vocab_size\":{},\"total_tokens\":{},\"chars_per_token\":{:.3},\"bytes_per_token\":{:.3},\"elapsed_sec\":{:.2}}}",
                tok.vocab_size,
                all_ids.len(),
                stats.chars_per_token,
                stats.bytes_per_token,
                t0.elapsed().as_secs_f64()
            );
        }
        Commands::Train {
            model,
            ybin,
            tokenizer,
            ckpt_dir,
            init_ckpt,
            batch_size,
            seq_len,
            steps,
            save_every,
            peak_lr,
        } => {
            let tok = match tokenizer {
                Some(path) => ByteBpeTokenizer::load_json(path)?,
                None => ByteBpeTokenizer::byte_only(),
            };
            let mut cfg = match model.as_str() {
                "tiny" => ModelConfig::tiny_test(ArchitectureKind::BaselineTransformer),
                "base" => ModelConfig::yakiniku_0_1b_base(),
                "base-0.5b" => ModelConfig::yakiniku_0_5b_base(),
                other => anyhow::bail!("unknown model: {other}"),
            };
            if tok.vocab_size > cfg.vocab_size {
                cfg.vocab_size = tok.vocab_size;
            }
            let sched = WsdSchedulerConfig::for_total_steps(steps, peak_lr);
            eprintln!(
                "[train] model={} steps={} peak_lr={:.2e} warmup={} stable={} decay={}",
                model, steps, sched.peak_lr, sched.warmup_steps, sched.stable_steps, sched.decay_steps
            );
            let t0 = Instant::now();
            let summary = train_baseline_steps_with_init(
                &cfg,
                &sched,
                &tok,
                &ybin,
                &ckpt_dir,
                init_ckpt.as_deref(),
                batch_size,
                seq_len,
                steps,
                save_every,
                &dev.autodiff(),
            )?;
            let elapsed = t0.elapsed().as_secs_f64();
            println!(
                "{{\"summary\":{},\"elapsed_sec\":{:.2}}}",
                serde_json::to_string(&summary)?,
                elapsed
            );
        }
        Commands::BenchTrain {
            model,
            batch_size,
            seq_len,
            steps,
            warmup,
            tiny,
        } => {
            let ad_dev = dev.autodiff();
            let tokens_per_step = batch_size * seq_len;
            let mut input_vec = Vec::with_capacity(tokens_per_step);
            let mut target_vec = Vec::with_capacity(tokens_per_step);
            for i in 0..tokens_per_step {
                input_vec.push(((i * 17 + 3) % 256) as i32);
                target_vec.push((((i + 1) * 17 + 3) % 256) as i32);
            }

            let mut optim = AdamWConfig::new().with_weight_decay(0.1).init();

            match model.as_str() {
                "base" | "base-0.5b" => {
                    let cfg = if tiny {
                        ModelConfig::tiny_test(ArchitectureKind::BaselineTransformer)
                    } else if model == "base-0.5b" {
                        ModelConfig::yakiniku_0_5b_base()
                    } else {
                        ModelConfig::yakiniku_0_1b_base()
                    };
                    let mut m = BaselineTransformer::new(&cfg, &ad_dev);
                    let params = count_module_parameters(&m).unique_params;
                    let mut t_start = Instant::now();
                    let mut first_loss = 0.0f32;
                    let mut last_loss = 0.0f32;

                    for step in 0..(warmup + steps) {
                        if step == warmup {
                            t_start = Instant::now();
                        }
                        let x = Tensor::<1, Int>::from_ints(input_vec.as_slice(), &ad_dev)
                            .reshape([batch_size, seq_len]);
                        let y = Tensor::<1, Int>::from_ints(target_vec.as_slice(), &ad_dev)
                            .reshape([batch_size, seq_len]);
                        let loss = m.forward_loss(x, y);
                        let lv = loss
                            .clone()
                            .into_data()
                            .convert::<f32>()
                            .as_slice::<f32>()
                            .unwrap()[0];
                        if step == 0 {
                            first_loss = lv;
                        }
                        last_loss = lv;
                        let grads = loss.backward();
                        let gp = GradientsParams::from_grads(grads, &m);
                        m = optim.step(3e-4, m, gp);
                    }
                    let elapsed = t_start.elapsed().as_secs_f64();
                    let tok_per_sec = (tokens_per_step * steps) as f64 / elapsed.max(1e-9);
                    println!(
                        "{{\"model\":\"{}\",\"device\":\"{}\",\"params\":{},\"batch_size\":{},\"seq_len\":{},\"steps\":{},\"elapsed_sec\":{:.3},\"tokens_per_sec\":{:.1},\"first_loss\":{:.4},\"last_loss\":{:.4}}}",
                        model, cli.device, params, batch_size, seq_len, steps, elapsed, tok_per_sec, first_loss, last_loss
                    );
                }
                "photon" => {
                    let cfg = if tiny {
                        ModelConfig::tiny_test(ArchitectureKind::Photon)
                    } else {
                        ModelConfig::yakiniku_0_1b_photon()
                    };
                    let mut m = PhotonModel::new(&cfg, &ad_dev);
                    let params = count_module_parameters(&m).unique_params;
                    let mut t_start = Instant::now();
                    let mut first_loss = 0.0f32;
                    let mut last_loss = 0.0f32;
                    let mut last_rec = 0.0f32;

                    for step in 0..(warmup + steps) {
                        if step == warmup {
                            t_start = Instant::now();
                        }
                        let x = Tensor::<1, Int>::from_ints(input_vec.as_slice(), &ad_dev)
                            .reshape([batch_size, seq_len]);
                        let y = Tensor::<1, Int>::from_ints(target_vec.as_slice(), &ad_dev)
                            .reshape([batch_size, seq_len]);
                        let out = m.forward_train(x, y);
                        let lv = out
                            .total_loss
                            .clone()
                            .into_data()
                            .convert::<f32>()
                            .as_slice::<f32>()
                            .unwrap()[0];
                        let rv = out
                            .recursive_loss
                            .clone()
                            .into_data()
                            .convert::<f32>()
                            .as_slice::<f32>()
                            .unwrap()[0];
                        if step == 0 {
                            first_loss = lv;
                        }
                        last_loss = lv;
                        last_rec = rv;
                        let grads = out.total_loss.backward();
                        let gp = GradientsParams::from_grads(grads, &m);
                        m = optim.step(3e-4, m, gp);
                    }
                    let elapsed = t_start.elapsed().as_secs_f64();
                    let tok_per_sec = (tokens_per_step * steps) as f64 / elapsed.max(1e-9);
                    println!(
                        "{{\"model\":\"photon\",\"device\":\"{}\",\"params\":{},\"batch_size\":{},\"seq_len\":{},\"steps\":{},\"elapsed_sec\":{:.3},\"tokens_per_sec\":{:.1},\"first_loss\":{:.4},\"last_loss\":{:.4},\"last_rec_loss\":{:.4}}}",
                        cli.device, params, batch_size, seq_len, steps, elapsed, tok_per_sec, first_loss, last_loss, last_rec
                    );
                }
                other => anyhow::bail!("unknown model: {other}"),
            }
        }
        Commands::Generate {
            ckpt_dir,
            prompt,
            max_tokens,
        } => {
            let mgr = CheckpointManager::new(&ckpt_dir, 3);
            let latest = mgr
                .find_latest_valid()?
                .ok_or_else(|| anyhow::anyhow!("no valid checkpoint found in {}", ckpt_dir.display()))?;
            let cfg_raw = fs::read_to_string(latest.join("config.toml"))?;
            let cfg: ModelConfig = toml::from_str(&cfg_raw)?;
            let tok = ByteBpeTokenizer::load_json(latest.join("tokenizer.json"))?;
            let mut model = BaselineTransformer::new(&cfg, &dev);
            model = load_module_safetensors(model, latest.join("model.safetensors"))?;

            let prompt_ids: Vec<i32> = tok
                .encode(&prompt, true, false)
                .into_iter()
                .map(|x| x as i32)
                .collect();
            let gen_ids: Vec<u32> =
                generate_greedy(&model, &prompt_ids, max_tokens, SPECIAL_EOS as i32, &dev)
                    .into_iter()
                    .map(|x| x as u32)
                    .collect();
            println!("{}", tok.decode(&gen_ids));
        }
    }
    Ok(())
}
