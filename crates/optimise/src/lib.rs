//! Offline asset optimiser.

pub mod ddswrite;
mod run;
mod texture;

pub use run::{Error, FileResult, Report, Run, Summary, optimise_vfs};

pub use texture::{
    Decision, Options, Outcome, SkipReason, Target, is_colour_map, is_cutout, optimise_texture,
    psnr,
};

#[cfg(test)]
mod writer_tests {
    use crate::ddswrite::{DdsImage, OutFormat};
    use sky_dds::{Dds, Format};

    fn surf(f: OutFormat, w: u32, h: u32) -> Vec<u8> {
        vec![7; f.as_dds().surface_size(w, h) as usize]
    }

    #[test]
    fn bc1_legacy_roundtrip_with_mips() {
        let s = vec![
            surf(OutFormat::Bc1, 16, 8),
            surf(OutFormat::Bc1, 8, 4),
            surf(OutFormat::Bc1, 4, 2),
        ];
        let img = DdsImage {
            format: OutFormat::Bc1,
            srgb: false,
            width: 16,
            height: 8,
            mips: 3,
            cubemap: false,
            surfaces: &s,
        };
        let b = img.to_bytes();
        assert_eq!(&b[84..88], b"DXT1");
        let d = Dds::parse(&b).unwrap();
        assert_eq!(
            (d.format(), d.width(), d.height(), d.mips(), d.faces()),
            (Format::Bc1, 16, 8, 3, 1)
        );
        assert!(!d.is_srgb());
        assert_eq!(d.surface(0, 2).unwrap(), &s[2][..]);
    }

    #[test]
    fn bc7_srgb_cubemap_roundtrip() {
        let mut s = Vec::new();
        for f in 0..6u8 {
            for m in 0..2 {
                let mut v = surf(OutFormat::Bc7, 8 >> m, 8 >> m);
                v[0] = f;
                s.push(v);
            }
        }
        let img = DdsImage {
            format: OutFormat::Bc7,
            srgb: true,
            width: 8,
            height: 8,
            mips: 2,
            cubemap: true,
            surfaces: &s,
        };
        let b = img.to_bytes();
        let d = Dds::parse(&b).unwrap();
        assert_eq!((d.format(), d.faces(), d.mips()), (Format::Bc7, 6, 2));
        assert!(d.is_srgb() && d.is_cubemap());
        assert_eq!(d.surface(4, 0).unwrap()[0], 4);
    }

    #[test]
    fn uncompressed_roundtrip() {
        let s = vec![surf(OutFormat::Bgra8, 4, 4)];
        let img = DdsImage {
            format: OutFormat::Bgra8,
            srgb: false,
            width: 4,
            height: 4,
            mips: 1,
            cubemap: false,
            surfaces: &s,
        };
        let b = img.to_bytes();
        let d = Dds::parse(&b).unwrap();
        assert_eq!(d.format(), Format::Bgra8);
    }
}
