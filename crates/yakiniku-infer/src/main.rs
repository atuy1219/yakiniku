//! Yakiniku 統合 CLI: パラメータ厳密算出・トークナイザー比較・学習・推論。

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use burn::prelude::Device;
use clap::{Parser, Subcommand};
use yakiniku_core::{ArchitectureKind, ModelConfig, count_module_parameters};
use yakiniku_models::{BaselineTransformer, PhotonModel};
use yakiniku_optim::WsdSchedulerConfig;
use yakiniku_tokenizer::ByteBpeTokenizer;
use yakiniku_train::train_baseline_steps;


#[derive(Parser)]
#[command(name = "yakiniku", about = "Yakiniku Japanese Small LLM (Rust + Burn)")]
struct Cli {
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
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let dev = Device::default();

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
                &cfg, &sched, &tok, &ybin, &ckpt_dir, batch_size, seq_len, steps, save_every, &dev.autodiff(),
            )?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
    }
    Ok(())
}
