//! Review-driven policy tests: suffix routing, separate alpha gate, per-mip gate.

use sky_dds::Dds;
use sky_optimise::ddswrite::{DdsImage, OutFormat};
use sky_optimise::{
    Decision, Options, SkipReason, Target, is_colour_map, is_cutout, optimise_texture,
};

fn dds(fmt: OutFormat, w: u32, h: u32, surfaces: &[Vec<u8>]) -> Vec<u8> {
    DdsImage {
        format: fmt,
        srgb: false,
        width: w,
        height: h,
        mips: surfaces.len() as u32,
        cubemap: false,
        surfaces,
    }
    .to_bytes()
}

fn smooth(w: u32, h: u32) -> Vec<u8> {
    let mut px = Vec::new();
    for y in 0..h {
        for x in 0..w {
            px.extend_from_slice(&[
                (60 + (x + y) / 2) as u8,
                (80 + y * 2 / 3) as u8,
                (100 + x * 2 / 3) as u8,
                255,
            ]);
        }
    }
    px
}

fn noise(w: u32, h: u32) -> Vec<u8> {
    let mut s = 99u32;
    let mut px = Vec::new();
    for _ in 0..w * h {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        px.extend_from_slice(&[(s >> 24) as u8, (s >> 16) as u8, (s >> 8) as u8, 255]);
    }
    px
}

/// Opaque on the left, transparent on the right, one edge column of `edge` alpha.
fn cutout_px(w: u32, h: u32, edge: u8) -> Vec<u8> {
    let mut px = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let a = match x.cmp(&(w / 2)) {
                std::cmp::Ordering::Less => 255,
                std::cmp::Ordering::Equal => edge,
                std::cmp::Ordering::Greater => 0,
            };
            px.extend_from_slice(&[(60 + y / 2) as u8, (90 + x / 2) as u8, 120, a]);
        }
    }
    px
}

#[test]
fn non_colour_suffixes_never_bc1() {
    let src = dds(OutFormat::Bgrx8, 32, 32, &[smooth(32, 32)]);
    for suf in [
        "_msn",
        "_p",
        "_s",
        "_g",
        "_e",
        "_sk",
        "_m",
        "_em",
        "_b",
        "_n",
        "_ao",
        "_rma",
        "_orm",
        "_roughness",
        "_metalness",
        "_env",
        "_lm",
        "_cube",
    ] {
        let o = optimise_texture(&src, &format!("textures/x{suf}.dds"), &Options::default());
        match &o.decision {
            Decision::Converted { to, psnr, .. } => {
                assert_eq!(*to, Target::Bc7, "{suf}");
                assert!(*psnr >= 45.0, "{suf} {psnr}");
            }
            Decision::Skipped(SkipReason::BelowThreshold { target, .. }) => {
                assert_eq!(*target, Target::Bc7, "{suf}")
            }
            d => panic!("{suf}: {d:?}"),
        }
    }
}

#[test]
fn uncommon_data_suffixes_are_not_routed_to_bc1() {
    // Vanilla naming and the PBR / mod conventions that PR #10's list missed.
    for suffix in [
        "_ao",
        "_rma",
        "_orm",
        "_mra",
        "_mao",
        "_arm",
        "_roughness",
        "_metalness",
        "_env",
        "_lm",
        "_detail",
        "_cube",
        "_spec",
        "_alpha",
        "_height",
        "_sss",
    ] {
        let path = format!("textures/rock{suffix}.dds");
        assert!(!is_colour_map(&path), "{path}");
    }
    // Diffuse, numeric and unsuffixed names stay colour maps.
    for suffix in ["_d", "_diffuse", "_albedo", "_01", ""] {
        let path = format!("textures/rock{suffix}.dds");
        assert!(is_colour_map(&path), "{path}");
    }
}

#[test]
fn soft_alpha_to_coverage_foliage_is_detected_as_cutout() {
    let opts = Options::default();
    // A soft edge: binary interior/exterior plus a fringe around the threshold.
    // Only ~75% of texels are extreme, so the old 90% rule missed it.
    let mut foliage = Vec::new();
    for y in 0..32u32 {
        for x in 0..32u32 {
            let a = if x < 12 {
                255
            } else if x < 20 {
                (64 + (x - 12) * 16) as u8
            } else {
                0
            };
            foliage.extend_from_slice(&[(60 + y) as u8, 80, 100, a]);
        }
    }
    assert!(is_cutout(
        &foliage,
        opts.alpha_threshold,
        opts.cutout_soft_band,
        opts.cutout_soft_fraction
    ));

    // A broad translucent gradient is not a cutout even though it spans the
    // threshold — it has almost no binary texels.
    let mut gradient = Vec::new();
    for i in 0..=255u8 {
        gradient.extend_from_slice(&[60, 80, 100, i]);
    }
    assert!(!is_cutout(
        &gradient,
        opts.alpha_threshold,
        opts.cutout_soft_band,
        opts.cutout_soft_fraction
    ));

    // Hard binary cutout is still detected.
    let binary = cutout_px(32, 32, 255);
    assert!(is_cutout(
        &binary,
        opts.alpha_threshold,
        opts.cutout_soft_band,
        opts.cutout_soft_fraction
    ));

    // Fully opaque and fully transparent textures are not cutouts.
    let opaque = smooth(32, 32);
    assert!(!is_cutout(
        &opaque,
        opts.alpha_threshold,
        opts.cutout_soft_band,
        opts.cutout_soft_fraction
    ));
}

#[test]
fn non_colour_uses_configurable_gate() {
    let src = dds(OutFormat::Bgrx8, 32, 32, &[smooth(32, 32)]);
    let strict = Options {
        data_psnr: 200.0,
        ..Options::default()
    };
    let o = optimise_texture(&src, "textures/x_msn.dds", &strict);
    assert!(matches!(
        o.decision,
        Decision::Skipped(SkipReason::BelowThreshold {
            target: Target::Bc7,
            ..
        })
    ));
    // The colour gate does not apply to non-colour maps.
    let lax_colour = Options {
        bc7_psnr: 0.0,
        data_psnr: 200.0,
        ..Options::default()
    };
    assert!(
        optimise_texture(&src, "textures/x_s.dds", &lax_colour)
            .data
            .is_none()
    );
}

#[test]
fn clean_cutout_keeps_alpha_test_result() {
    let src = dds(OutFormat::Bgra8, 32, 32, &[cutout_px(32, 32, 255)]);
    let o = optimise_texture(&src, "textures/leaf_d.dds", &Options::default());
    let data = o.data.expect("converted");
    let d = Dds::parse(&data).expect("parse");
    let px = d.decode_rgba8(0, 0).expect("decode");
    for (i, p) in px.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(p[3] >= 128, (i as u32 % 32) <= 16, "texel {i}");
    }
}

#[test]
fn alpha_gate_is_separate_from_rgb() {
    let mut px = smooth(32, 32);
    for (i, p) in px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        p[3] = (i * 7 % 251) as u8;
    }
    let src = dds(OutFormat::Bgra8, 32, 32, &[px]);
    let strict = Options {
        alpha_psnr: 200.0,
        ..Options::default()
    };
    let o = optimise_texture(&src, "textures/leaf_d.dds", &strict);
    assert!(
        matches!(
            o.decision,
            Decision::Skipped(SkipReason::AlphaBelowThreshold { .. })
        ),
        "{:?}",
        o.decision
    );
}

#[test]
fn cutout_threshold_crossing_is_never_emitted() {
    let src = dds(OutFormat::Bgra8, 32, 32, &[cutout_px(32, 32, 129)]);
    let lax = Options {
        alpha_psnr: 0.0,
        ..Options::default()
    };
    let o = optimise_texture(&src, "textures/leaf_d.dds", &lax);
    match &o.data {
        Some(data) => {
            let d = Dds::parse(data).expect("parse");
            let px = d.decode_rgba8(0, 0).expect("decode");
            for (i, p) in px.as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(p[3] >= 128, (i as u32 % 32) <= 16, "texel {i}");
            }
        }
        None => assert!(matches!(
            o.decision,
            Decision::Skipped(SkipReason::AlphaCutoutCrossed { .. })
        )),
    }
}

#[test]
fn every_mip_is_gated() {
    let surfaces = vec![smooth(32, 32), noise(16, 16), noise(8, 8), noise(4, 4)];
    let src = dds(OutFormat::Bgrx8, 32, 32, &surfaces);
    let o = optimise_texture(&src, "textures/m_d.dds", &Options::default());
    assert!(
        matches!(
            o.decision,
            Decision::Skipped(SkipReason::BelowThreshold { .. })
        ),
        "{:?}",
        o.decision
    );
}
