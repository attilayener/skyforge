//! Single-texture recompression policy and quality gate.

use rustbcx::image::Image;
use rustbcx::rdo_bc_encoder::{BlockFormat, RdoBcEncoder, RdoBcParams};
use sky_dds::{Dds, Format};

use crate::ddswrite::{DdsImage, OutFormat};

/// Tunables for the optimiser.
#[derive(Debug, Clone)]
pub struct Options {
    /// Minimum RGB PSNR (dB) of the worst mip of the worst face for a BC1 result.
    pub bc1_psnr: f64,
    /// Same, for a BC7 result of a diffuse colour map.
    pub bc7_psnr: f64,
    /// Same, for BC7 results of non-colour maps (`_n`, `_msn`, `_s`, ...).
    pub data_psnr: f64,
    /// Minimum PSNR (dB) of the alpha channel alone, worst mip, when the texture has alpha.
    pub alpha_psnr: f64,
    /// Alpha-test threshold; cutout textures must not have any texel cross it.
    pub alpha_threshold: u8,
    /// Alpha values within this distance of `alpha_threshold` count as a soft cutout edge.
    /// Alpha-to-coverage foliage has few binary texels but many near the test threshold.
    pub cutout_soft_band: u8,
    /// Minimum fraction of texels near the threshold before a soft edge is treated as a cutout.
    pub cutout_soft_fraction: f64,
    /// BC7 effort, 0 (fastest) to 6 (slowest).
    pub bc7_level: u32,
    /// BC1 quality level, 0 to 18.
    pub bc1_level: u32,
    /// Encode opaque colour maps as BC7 straight away instead of trying BC1 first.
    pub prefer_bc7: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            bc1_psnr: 36.0,
            bc7_psnr: 40.0,
            data_psnr: 45.0,
            alpha_psnr: 45.0,
            alpha_threshold: 128,
            cutout_soft_band: 48,
            cutout_soft_fraction: 0.01,
            bc7_level: 1,
            bc1_level: 10,
            prefer_bc7: false,
        }
    }
}

/// Block-compressed target chosen by the policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Bc1,
    Bc7,
}

impl Target {
    fn out(self) -> OutFormat {
        match self {
            Target::Bc1 => OutFormat::Bc1,
            Target::Bc7 => OutFormat::Bc7,
        }
    }
    fn block(self) -> BlockFormat {
        match self {
            Target::Bc1 => BlockFormat::Bc1,
            Target::Bc7 => BlockFormat::Bc7,
        }
    }
}

/// Why a file was left alone.
#[derive(Debug, Clone, PartialEq)]
pub enum SkipReason {
    /// Already block compressed (or otherwise not a candidate format).
    NotUncompressedColour(Format),
    /// Volume, texture array or partial cubemap.
    UnsupportedLayout,
    /// The file could not be parsed or decoded.
    Unreadable(String),
    /// Best encoding fell below the RGB quality threshold.
    BelowThreshold { target: Target, psnr: f64 },
    /// RGB was fine but the alpha channel PSNR fell below its threshold.
    AlphaBelowThreshold { psnr: f64 },
    /// Cutout texture where `texels` texels would cross the alpha-test threshold.
    AlphaCutoutCrossed { texels: u64 },
    /// The result would not be smaller.
    NotSmaller,
    /// Encoder failure.
    EncodeFailed(String),
}

/// What happened to one texture.
#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Converted {
        from: Format,
        to: Target,
        /// Worst RGB PSNR over all mips of all faces.
        psnr: f64,
        before: u64,
        after: u64,
    },
    Skipped(SkipReason),
}

/// Result of optimising one file; `data` is the replacement when converted.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub decision: Decision,
    pub data: Option<Vec<u8>>,
}

fn skip(r: SkipReason) -> Outcome {
    Outcome {
        decision: Decision::Skipped(r),
        data: None,
    }
}

/// Peak signal-to-noise ratio over RGBA bytes; infinite when identical.
pub fn psnr(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = i64::from(x) - i64::from(y);
            (d * d) as u64
        })
        .sum();
    if sum == 0 {
        return f64::INFINITY;
    }
    let mse = sum as f64 / a.len() as f64;
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

/// Suffixes (UESP naming plus common mod conventions) of maps that hold data rather than
/// colour: normals, model-space normals, specular/roughness, glow, environment, parallax,
/// height, subsurface, metalness, ambient occlusion, packed ORM/RMA maps and masks.
const DATA_SUFFIXES: &[&str] = &[
    // Vanilla / UESP
    "n",
    "msn",
    "norm",
    "s",
    "spec",
    "specular",
    "g",
    "e",
    "p",
    "sk",
    "m",
    "em",
    "b",
    "h",
    "l",
    "envmask",
    "env",
    "mask",
    // Popular mod and PBR conventions
    "ao",
    "r",
    "rough",
    "roughness",
    "metal",
    "metalness",
    "mtl",
    "mix",
    "detail",
    "cube",
    "height",
    "opacity",
    "alpha",
    "light",
    "lm",
    "shadow",
    "sss",
    "subsurface",
    "fuzz",
    "aniso",
    "orm",
    "rma",
    "mra",
    "mao",
    "arm",
    "rrma",
];

/// Explicit colour suffixes. Everything else with a non-numeric suffix is treated as
/// data so an uncommon map name can never be silently routed to BC1.
const COLOUR_SUFFIXES: &[&str] = &["d", "diffuse", "diff", "albedo", "col", "color"];

/// True for diffuse colour maps (no suffix, a numeric suffix, or an explicit colour
/// suffix); only these may use BC1.
pub fn is_colour_map(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let stem = lower.strip_suffix(".dds").unwrap_or(&lower);
    let name = stem.rsplit('\\').next().unwrap_or(stem);
    let name = name.rsplit('/').next().unwrap_or(name);
    match name.rsplit_once('_') {
        None => true,
        Some((_, suffix)) => {
            if DATA_SUFFIXES.contains(&suffix) {
                return false;
            }
            (!suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()))
                || COLOUR_SUFFIXES.contains(&suffix)
        }
    }
}

fn psnr_channels(a: &[u8], b: &[u8], channels: &[usize]) -> f64 {
    let mut sum = 0u64;
    let mut n = 0u64;
    for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for &c in channels {
            let d = i64::from(x[c]) - i64::from(y[c]);
            sum += (d * d) as u64;
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    if sum == 0 {
        return f64::INFINITY;
    }
    10.0 * (255.0f64 * 255.0 / (sum as f64 / n as f64)).log10()
}

/// Detect textures whose alpha is used as an alpha test (cutout / alpha-to-coverage).
///
/// Two shapes are recognised:
///
/// * the original binary rule — at least 90% of texels are near 0 or 255;
/// * soft-edged foliage — most texels are still binary, but a fringe of at
///   least `soft_fraction` sits in a band around the test threshold. Those
///   texels are exactly the ones a block compressor can push across the
///   threshold, changing the silhouette, so they must go through the crossing
///   gate too. A broad alpha gradient with no binary areas is not a cutout.
pub fn is_cutout(rgba: &[u8], threshold: u8, soft_band: u8, soft_fraction: f64) -> bool {
    let px = rgba.as_chunks::<4>().0;
    if px.is_empty() {
        return false;
    }
    let low_edge = threshold.saturating_sub(112);
    let high_edge = threshold.saturating_add(111);
    let mut low = false;
    let mut high = false;
    let mut extreme = 0u64;
    let mut near = 0u64;
    let band = i32::from(soft_band);
    let centre = i32::from(threshold);
    for p in px {
        let a = p[3];
        low |= a <= low_edge;
        high |= a >= high_edge;
        if a <= low_edge || a >= high_edge {
            extreme += 1;
        }
        if (i32::from(a) - centre).abs() <= band {
            near += 1;
        }
    }
    if !low || !high {
        return false;
    }
    let len = px.len() as u64;
    if extreme * 10 >= len * 9 {
        return true;
    }
    // Soft edges still need a mostly-binary silhouette; otherwise this is a
    // translucent gradient (smoke, glass), not an alpha-tested cutout.
    if extreme * 10 < len * 7 {
        return false;
    }
    let fraction = if soft_fraction.is_finite() {
        soft_fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    near as f64 >= (len as f64 * fraction).ceil()
}

fn crossings(src: &[u8], dec: &[u8], threshold: u8) -> u64 {
    src.as_chunks::<4>()
        .0
        .iter()
        .zip(dec.as_chunks::<4>().0)
        .filter(|(a, b)| (a[3] >= threshold) != (b[3] >= threshold))
        .count() as u64
}

fn encode_surface(
    rgba: &[u8],
    w: u32,
    h: u32,
    target: Target,
    opts: &Options,
) -> Result<Vec<u8>, String> {
    let img = Image::from_rgba8(w, h, rgba).ok_or("bad image dimensions")?;
    let mut p = RdoBcParams::new();
    p.format = target.block();
    p.threads = 1;
    p.rdo_lambda = 0.0;
    p.perceptual = false;
    p.use_bc7e = true;
    p.bc7_uber_level = opts.bc7_level;
    p.bc1_quality_level = opts.bc1_level;
    // Never emit 3-colour blocks: their transparent texel would change alpha.
    p.use_bc1_3color_mode = false;
    p.use_bc1_3color_mode_for_black = false;
    let mut enc = RdoBcEncoder::new();
    enc.init(&img, &p);
    enc.encode().map_err(|e| format!("{e:?}"))?;
    Ok(enc.into_blocks())
}

struct Encoded {
    bytes: Vec<u8>,
    /// Worst RGB PSNR over every mip of every face.
    rgb: f64,
    /// Worst alpha PSNR over every mip of every face.
    alpha: f64,
    /// Texels crossing the alpha-test threshold (cutout textures only).
    crossed: u64,
}

/// Encode every surface, rebuild the DDS, and measure every mip of every face.
fn try_target(
    src: &Dds<'_>,
    rgba: &[Vec<Vec<u8>>],
    target: Target,
    cutout: bool,
    opts: &Options,
) -> Result<Encoded, String> {
    let mut surfaces = Vec::new();
    for face in rgba {
        for (m, px) in face.iter().enumerate() {
            let (w, h) = src.mip_dims(m as u32);
            surfaces.push(encode_surface(px, w, h, target, opts)?);
        }
    }
    let bytes = DdsImage {
        format: target.out(),
        srgb: src.is_srgb(),
        width: src.width(),
        height: src.height(),
        mips: src.mips(),
        cubemap: src.is_cubemap(),
        surfaces: &surfaces,
    }
    .to_bytes();
    let out = Dds::parse(&bytes).map_err(|e| e.to_string())?;
    if out.width() != src.width()
        || out.height() != src.height()
        || out.mips() != src.mips()
        || out.faces() != src.faces()
        || out.is_srgb() != src.is_srgb()
    {
        return Err("output layout differs from source".into());
    }
    let (mut rgb, mut alpha, mut crossed) = (f64::INFINITY, f64::INFINITY, 0u64);
    for (f, face) in rgba.iter().enumerate() {
        for (m, px) in face.iter().enumerate() {
            let dec = out
                .decode_rgba8(f as u32, m as u32)
                .map_err(|e| e.to_string())?;
            rgb = rgb.min(psnr_channels(px, &dec, &[0, 1, 2]));
            alpha = alpha.min(psnr_channels(px, &dec, &[3]));
            if cutout {
                crossed += crossings(px, &dec, opts.alpha_threshold);
            }
        }
    }
    Ok(Encoded {
        bytes,
        rgb,
        alpha,
        crossed,
    })
}

/// Apply the policy to one DDS file.
pub fn optimise_texture(data: &[u8], path: &str, opts: &Options) -> Outcome {
    let dds = match Dds::parse(data) {
        Ok(d) => d,
        Err(e) => return skip(SkipReason::Unreadable(e.to_string())),
    };
    let fmt = dds.format();
    let has_alpha_channel = match fmt {
        Format::Bgra8 | Format::Rgba8 => true,
        Format::Bgrx8 | Format::Rgbx8 | Format::Bgr8 | Format::Rgb8 => false,
        other => return skip(SkipReason::NotUncompressedColour(other)),
    };
    let layout_ok =
        dds.depth() == 1 && (dds.faces() == 1 || (dds.is_cubemap() && dds.faces() == 6));
    if !layout_ok {
        return skip(SkipReason::UnsupportedLayout);
    }

    let mut rgba: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut any_alpha = false;
    for f in 0..dds.faces() {
        let mut mips = Vec::new();
        for m in 0..dds.mips() {
            match dds.decode_rgba8(f, m) {
                Ok(px) => {
                    if has_alpha_channel && !any_alpha {
                        any_alpha = px.as_chunks::<4>().0.iter().any(|p| p[3] != 255);
                    }
                    mips.push(px);
                }
                Err(e) => return skip(SkipReason::Unreadable(e.to_string())),
            }
        }
        rgba.push(mips);
    }

    // Policy: BC1 is for opaque diffuse colour maps only. BC1 is therefore only reached
    // when every texel of every mip is alpha 255 (any_alpha is false). Everything else,
    // including every non-colour suffix, goes to BC7 with its own gate.
    let colour = is_colour_map(path);
    let cutout = any_alpha
        && rgba.iter().flatten().any(|px| {
            is_cutout(
                px,
                opts.alpha_threshold,
                opts.cutout_soft_band,
                opts.cutout_soft_fraction,
            )
        });
    let mut plan = Vec::new();
    if colour && !any_alpha && !opts.prefer_bc7 {
        plan.push(Target::Bc1);
    }
    plan.push(Target::Bc7);

    let before = data.len() as u64;
    let mut last_fail = None;
    for target in plan {
        let threshold = match (target, colour) {
            (Target::Bc1, _) => opts.bc1_psnr,
            (Target::Bc7, true) => opts.bc7_psnr,
            (Target::Bc7, false) => opts.data_psnr,
        };
        let enc = match try_target(&dds, &rgba, target, cutout, opts) {
            Err(e) => return skip(SkipReason::EncodeFailed(e)),
            Ok(enc) => enc,
        };
        if enc.rgb < threshold {
            last_fail = Some(SkipReason::BelowThreshold {
                target,
                psnr: enc.rgb,
            });
            continue;
        }
        if any_alpha && enc.alpha < opts.alpha_psnr {
            last_fail = Some(SkipReason::AlphaBelowThreshold { psnr: enc.alpha });
            continue;
        }
        if enc.crossed > 0 {
            last_fail = Some(SkipReason::AlphaCutoutCrossed {
                texels: enc.crossed,
            });
            continue;
        }
        let after = enc.bytes.len() as u64;
        if after >= before {
            return skip(SkipReason::NotSmaller);
        }
        return Outcome {
            decision: Decision::Converted {
                from: fmt,
                to: target,
                psnr: enc.rgb,
                before,
                after,
            },
            data: Some(enc.bytes),
        };
    }
    skip(last_fail.unwrap_or(SkipReason::UnsupportedLayout))
}
