//! Yakiniku 統合 CLI: パラメータ厳密算出・学習・CUDA/CPU ベンチマーク・チェックポイント再開。

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::Device;
use burn::tensor::{Int, Tensor};
use clap::{Parser, Subcommand};
use yakiniku_core::{ArchitectureKind, ModelConfig, count_module_parameters};
use yakiniku_models::{BaselineTransformer, PhotonModel};
use yakiniku_optim::WsdSchedulerConfig;
use yakiniku_tokenizer::ByteBpeTokenizer;
use yakiniku_train::train_baseline_steps;

#[derive(Parser)]
#[command(name = "yakiniku", about = "Yakiniku Japanese Small LLM (Rust + Burn + CubeCL)")]
struct Cli {
    /// 実行デバイス ("auto", "cpu", "cuda", "vulkan")
    #[arg(long, default_value = "auto", global = true)]
    device: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// 実テンソルからモデルパラメータ数を厳密算出する
    InspectParams {
        #[arg(long, default_value = "base")]
        model: String,
    },
    /// BaselineTransformer の学習を実行する（原子的チェックポイント・自動再開対応）
    Train {
        #[arg(long)]
        ybin: PathBuf,
        #[arg(long)]
        ckpt_dir: PathBuf,
        #[arg(long, default_value_t = 2)]
        batch_size: usize,
        #[arg(long, default_value_t = 32)]
        seq_len: usize,
        #[arg(long, default_value_t = 20)]
        steps: usize,
        #[arg(long, default_value_t = 10)]
        save_every: usize,
        #[arg(long, default_value_t = true)]
        tiny: bool,
    },
    /// 指定モデルの学習ステップ速度 (tokens/sec) と Loss 推移を計測する
    BenchTrain {
        #[arg(long, default_value = "base")]
        model: String,
        #[arg(long, default_value_t = 4)]
        batch_size: usize,
        #[arg(long, default_value_t = 256)]
        seq_len: usize,
        #[arg(long, default_value_t = 10)]
        steps: usize,
        #[arg(long, default_value_t = 2)]
        warmup: usize,
        #[arg(long, default_value_t = false)]
        tiny: bool,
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
    let dev = select_device(&cli.device)?;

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
                other => anyhow::bail!("unknown model: {other} (use 'base' or 'photon')"),
            }
        }
        Commands::Train {
            ybin,
            ckpt_dir,
            batch_size,
            seq_len,
            steps,
            save_every,
            tiny,
        } => {
            let cfg = if tiny {
                ModelConfig::tiny_test(ArchitectureKind::BaselineTransformer)
            } else {
                ModelConfig::yakiniku_0_1b_base()
            };
            let sched = WsdSchedulerConfig::default_0_1b();
            let tok = ByteBpeTokenizer::byte_only();
            let summary = train_baseline_steps(
                &cfg,
                &sched,
                &tok,
                &ybin,
                &ckpt_dir,
                batch_size,
                seq_len,
                steps,
                save_every,
                &dev.autodiff(),
            )?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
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
                "base" => {
                    let cfg = if tiny {
                        ModelConfig::tiny_test(ArchitectureKind::BaselineTransformer)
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
                        "{{\"model\":\"base\",\"device\":\"{}\",\"params\":{},\"batch_size\":{},\"seq_len\":{},\"steps\":{},\"elapsed_sec\":{:.3},\"tokens_per_sec\":{:.1},\"first_loss\":{:.4},\"last_loss\":{:.4}}}",
                        cli.device, params, batch_size, seq_len, steps, elapsed, tok_per_sec, first_loss, last_loss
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
                other => anyhow::bail!("unknown model: {other} (use 'base' or 'photon')"),
            }
        }
    }
    Ok(())
}
