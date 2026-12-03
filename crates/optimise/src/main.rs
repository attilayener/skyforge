use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;
use sky_optimise::{Options, optimise_vfs};
use sky_vfs::Vfs;

/// Recompress uncompressed textures into a cache BSA. Inputs are never modified.
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Archive to mount (repeat; later ones override earlier ones).
    #[arg(short, long = "archive")]
    archives: Vec<PathBuf>,
    /// Loose-file directory to mount above the archives (repeat).
    #[arg(short, long = "loose")]
    loose: Vec<PathBuf>,
    /// Output cache archive.
    #[arg(short, long, default_value = "Skyforge - Optimised.bsa")]
    out: PathBuf,
    /// Write per-file decisions to this TSV file.
    #[arg(long)]
    report: Option<PathBuf>,
    /// Only process the first N textures (sorted by path).
    #[arg(long)]
    limit: Option<usize>,
    /// Minimum PSNR in dB for BC1 results.
    #[arg(long, default_value_t = 36.0)]
    bc1_psnr: f64,
    /// Minimum PSNR in dB for BC7 results.
    #[arg(long, default_value_t = 40.0)]
    bc7_psnr: f64,
    /// Minimum PSNR in dB for BC7 results of non-colour maps (_n, _msn, _s, ...).
    #[arg(long, default_value_t = 45.0)]
    data_psnr: f64,
    /// Minimum PSNR in dB of the alpha channel alone.
    #[arg(long, default_value_t = 45.0)]
    alpha_psnr: f64,
    /// Alpha-test threshold that cutout textures must not cross.
    #[arg(long, default_value_t = 128)]
    alpha_threshold: u8,
    /// Alpha band around the threshold that counts as a soft cutout edge.
    #[arg(long, default_value_t = 48)]
    soft_cutout_band: u8,
    /// Minimum fraction of near-threshold texels for a soft edge to be a cutout.
    #[arg(long, default_value_t = 0.01)]
    soft_cutout_fraction: f64,
    /// BC1 quality level, 0 to 18.
    #[arg(long, default_value_t = 10)]
    bc1_level: u32,
    /// BC7 effort, 0 (fast) to 6 (slow).
    #[arg(long, default_value_t = 1)]
    bc7_level: u32,
    /// Use BC7 for opaque colour maps instead of trying BC1 first.
    #[arg(long)]
    prefer_bc7: bool,
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    if cli.archives.is_empty() && cli.loose.is_empty() {
        return Err("no inputs: give at least one --archive or --loose".into());
    }
    if cli.bc7_level > 6 {
        return Err("--bc7-level must be in 0..=6".into());
    }
    if cli.bc1_level > 18 {
        return Err("--bc1-level must be in 0..=18".into());
    }
    let mut b = Vfs::builder().archives(&cli.archives);
    for l in &cli.loose {
        b = b.loose_dir(l);
    }
    let vfs = b.build()?;
    let opts = Options {
        bc1_psnr: cli.bc1_psnr,
        bc7_psnr: cli.bc7_psnr,
        data_psnr: cli.data_psnr,
        alpha_psnr: cli.alpha_psnr,
        alpha_threshold: cli.alpha_threshold,
        cutout_soft_band: cli.soft_cutout_band,
        cutout_soft_fraction: cli.soft_cutout_fraction,
        bc7_level: cli.bc7_level,
        bc1_level: cli.bc1_level,
        prefer_bc7: cli.prefer_bc7,
    };
    let t = Instant::now();
    let run = optimise_vfs(&vfs, &opts, cli.limit)?;
    let s = run.report.summary();
    if run.converted_count() > 0 {
        run.write(&cli.out)?;
    } else {
        println!("nothing to write: no texture was converted");
    }
    if let Some(p) = &cli.report {
        std::fs::write(p, run.report.to_tsv())?;
    }
    let saved = s.bytes_before.saturating_sub(s.bytes_after);
    println!(
        "converted {} | already compressed {} | kept (quality) {} | kept (other) {}",
        s.converted, s.already_compressed, s.skipped_quality, s.skipped_other
    );
    println!(
        "bytes {} -> {} (saved {} = {:.1}%)",
        s.bytes_before,
        s.bytes_after,
        saved,
        100.0 * saved as f64 / s.bytes_before.max(1) as f64
    );
    println!(
        "PSNR dB: min {:.1} p10 {:.1} median {:.1} mean {:.1}",
        s.psnr_min, s.psnr_p10, s.psnr_median, s.psnr_mean
    );
    println!("time {:.1}s", t.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
