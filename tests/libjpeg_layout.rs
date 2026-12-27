//! `StreamLayout::LibjpegCompatible` (#21): a coefficient record written
//! back under that layout is, byte for byte, the file the black-box
//! lossless transcoder writes for the same coefficients.
//!
//! # Committed oracle
//!
//! `fixtures/layout/src_*.jpg` are black-box encoder output of one 61×45
//! picture: `cjpeg -quality 88 -sample 2x2` (`420`), `cjpeg -quality 60
//! -rgb` (`rgb`: identifiers `R G B`, every component on table
//! destination 0), `cjpeg -quality 92 -grayscale` (`gray`) and
//! ImageMagick `-colorspace CMYK -quality 80` (`ycck`: Adobe `transform
//! = 2`, `K` on destination 0). Next to each, `jpegtran -copy all` of it
//! (libjpeg-turbo 3.2.1) with: nothing (`_seq`), `-optimize` (`_opt`),
//! `-progressive` (`_prog`), `-arithmetic` (`_arith`), `-arithmetic
//! -progressive` (`_arith_prog`), `-restart 3B` (`_seq_rst3`),
//! `-progressive -restart 3B` (`_prog_rst3`) and `-arithmetic
//! -progressive -restart 3B` (`_arith_prog_rst3`).
//!
//! `fixtures/layout/corr_prog.jpg` is `jpegtran -progressive` of the
//! stream [`correction_record`] codes to: every block ends its band in
//! the last refinement scan with 63 correction bits pending, so the
//! end-of-band runs are cut by the buffered-bit limit and not by Table
//! G.1.
//!
//! # Live oracle
//!
//! With `cjpeg` and `jpegtran` installed, a matrix of sizes, sampling
//! layouts and qualities is transcoded live and compared the same way.

use oxideav_mjpeg::{
    CoefficientComponent, EncodeOptions, HuffmanTables, JpegCoefficients, JpegProcess, ScanScript,
    StreamLayout, decode, encode_coefficients, read_coefficients,
};
use std::process::Command;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/layout");

/// The options that mirror one `jpegtran` switch set.
fn options(variant: &str) -> EncodeOptions {
    let mut o = EncodeOptions::default()
        .with_layout(StreamLayout::LibjpegCompatible)
        .with_tables(HuffmanTables::Typical);
    let (base, restart) = match variant.strip_suffix("_rst3") {
        Some(b) => (b, 3),
        None => (variant, 0),
    };
    o.restart_interval = restart;
    match base {
        "seq" => o,
        "opt" => o.with_tables(HuffmanTables::Optimal),
        "prog" => o.with_progressive(true),
        "arith" => o.with_arithmetic(true),
        "arith_prog" => o.with_progressive(true).with_arithmetic(true),
        other => panic!("variant {other}"),
    }
}

const VARIANTS: [&str; 8] = [
    "seq",
    "opt",
    "prog",
    "arith",
    "arith_prog",
    "seq_rst3",
    "prog_rst3",
    "arith_prog_rst3",
];

#[test]
fn coefficient_records_are_written_as_the_transcoder_writes_them() {
    for src in ["420", "rgb", "gray", "ycck"] {
        let bytes = std::fs::read(format!("{DIR}/src_{src}.jpg")).unwrap();
        let coefs = read_coefficients(&bytes).unwrap();
        for variant in VARIANTS {
            let want = std::fs::read(format!("{DIR}/{src}_{variant}.jpg")).unwrap();
            let got = encode_coefficients(&coefs, &options(variant)).unwrap();
            assert!(
                got == want,
                "{src} {variant}: {} bytes against the transcoder's {}, first difference at {:?}",
                got.len(),
                want.len(),
                got.iter().zip(&want).position(|(a, b)| a != b)
            );
            // And the transcoder's file reads back to the same record.
            let back = read_coefficients(&want).unwrap();
            assert!(back.components == coefs.components, "{src} {variant}");
            assert_eq!(back.quant_tables, coefs.quant_tables, "{src} {variant}");
        }
    }
}

/// The record keeps what the source's scan headers selected, and a
/// progressive source's script is the preset the layout uses.
#[test]
fn records_note_table_destinations_and_scan_scripts() {
    let read = |n: &str| read_coefficients(&std::fs::read(format!("{DIR}/{n}.jpg")).unwrap());
    let c = read("src_420").unwrap();
    assert_eq!(c.entropy_tables, [(0, 0), (1, 1), (1, 1)]);
    assert_eq!(c.scans, None);
    assert_eq!(read("src_rgb").unwrap().entropy_tables, [(0, 0); 3]);
    assert_eq!(
        read("src_ycck").unwrap().entropy_tables,
        [(0, 0), (1, 1), (1, 1), (0, 0)]
    );
    assert_eq!(
        read("420_prog").unwrap().scans,
        Some(ScanScript::successive_ycbcr())
    );
    assert_eq!(
        read("420_arith_prog").unwrap().scans,
        Some(ScanScript::successive_ycbcr())
    );
    assert_eq!(
        read("rgb_prog").unwrap().scans,
        Some(ScanScript::successive(3))
    );
    assert_eq!(
        read("gray_prog").unwrap().scans,
        Some(ScanScript::successive(1))
    );
    assert_eq!(
        read("ycck_prog").unwrap().scans,
        Some(ScanScript::successive(4))
    );
    // The noted script writes the same file when it is passed explicitly.
    let p = read("420_prog").unwrap();
    let o = options("prog").with_scans(p.scans.clone());
    assert!(
        encode_coefficients(&p, &o).unwrap()
            == std::fs::read(format!("{DIR}/420_prog.jpg")).unwrap()
    );
}

/// The layout changes segments and selectors, never a coefficient; the
/// native layout of the same options decodes to the same picture.
#[test]
fn the_layout_does_not_change_the_picture() {
    for src in ["420", "rgb", "gray", "ycck"] {
        let bytes = std::fs::read(format!("{DIR}/src_{src}.jpg")).unwrap();
        let coefs = read_coefficients(&bytes).unwrap();
        let want = decode(&bytes).unwrap();
        for variant in VARIANTS {
            for layout in [StreamLayout::Native, StreamLayout::LibjpegCompatible] {
                let out =
                    encode_coefficients(&coefs, &options(variant).with_layout(layout)).unwrap();
                let back = read_coefficients(&out).unwrap();
                assert_eq!(
                    back.components, coefs.components,
                    "{src} {variant} {layout:?}"
                );
                let img = decode(&out).unwrap();
                assert_eq!(img.format, want.format, "{src} {variant} {layout:?}");
                for (a, b) in img.planes.iter().zip(&want.planes) {
                    assert!(a.data == b.data, "{src} {variant} {layout:?}: samples");
                }
            }
        }
    }
    assert_eq!(StreamLayout::parse("").unwrap(), StreamLayout::Native);
    assert_eq!(
        StreamLayout::parse("libjpeg").unwrap(),
        StreamLayout::LibjpegCompatible
    );
    assert_eq!(StreamLayout::LibjpegCompatible.as_str(), "libjpeg");
    assert!(StreamLayout::parse("jpeg").is_err());
}

/// `bw × bh` blocks of one component whose AC levels are all `±2` (or
/// `3`): nothing becomes non-zero in the last refinement scan, every
/// block contributes `nco` correction bits to one long end-of-band run.
fn correction_record(bw: usize, bh: usize, nco: usize) -> JpegCoefficients {
    let mut blocks = vec![[0i32; 64]; bw * bh];
    for (i, b) in blocks.iter_mut().enumerate() {
        // Natural order positions of the first `nco` AC coefficients in
        // any order: the count per block is what matters.
        for (k, v) in b.iter_mut().enumerate().skip(1).take(nco) {
            *v = if (i + k) % 3 == 0 {
                -2
            } else if (i * 7 + k * 3) % 11 == 0 {
                3
            } else {
                2
            };
        }
        b[0] = (i % 7) as i32;
    }
    JpegCoefficients::new((bw * 8) as u16, (bh * 8) as u16, 8)
        .with_quant_table(0, [1; 64])
        .with_component(CoefficientComponent::new(1, 1, 1, 0).with_blocks(blocks))
}

#[test]
fn long_correction_runs_are_cut_where_the_transcoder_cuts_them() {
    let c = correction_record(20, 16, 63);
    let want = std::fs::read(format!("{DIR}/corr_prog.jpg")).unwrap();
    let got = encode_coefficients(&c, &options("prog")).unwrap();
    assert!(got == want, "{} bytes against {}", got.len(), want.len());
    // The native layout lets the run grow (Table G.1 is the only bound)
    // and is smaller for it; both carry the same coefficients.
    let native = encode_coefficients(
        &c,
        &options("prog")
            .with_layout(StreamLayout::Native)
            .with_tables(HuffmanTables::PerScan)
            .with_scans(Some(ScanScript::successive(1))),
    )
    .unwrap();
    assert!(native.len() < got.len());
    for out in [&got, &native] {
        assert!(read_coefficients(out).unwrap().components == c.components);
    }
}

fn run(cmd: &str, args: &[&str]) -> Option<Vec<u8>> {
    let o = Command::new(cmd).args(args).output().ok()?;
    o.status.success().then_some(o.stdout)
}

/// A deterministic picture with gradients, edges and noise.
fn ppm(w: usize, h: usize, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let n = (s >> 24) as i32 / 6;
            let r = ((x * 255 / w) as i32 + n).clamp(0, 255) as u8;
            let g = ((y * 255 / h) as i32 + n / 2).clamp(0, 255) as u8;
            let b = ((((x / 5) ^ (y / 7)) & 1) as i32 * 200 + n).clamp(0, 255) as u8;
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

/// Live: `cjpeg` pictures of several sizes, layouts and qualities, each
/// transcoded by `jpegtran` under every switch set and compared with
/// our writing of the same record. Skips when the tools are missing.
#[test]
fn live_transcodes_match_byte_for_byte() {
    let dir = std::env::temp_dir().join(format!("oxideav-mjpeg-layout-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |n: &str| dir.join(n).to_string_lossy().into_owned();
    let mut compared = 0;
    'sizes: for (w, h) in [(1, 1), (7, 9), (33, 17), (123, 77), (320, 240)] {
        std::fs::write(p("s.ppm"), ppm(w, h, (w * 31 + h) as u32)).unwrap();
        for sampling in ["1x1", "2x1", "2x2", "1x2", "2x2,2x1,1x1"] {
            for mode in [
                &["-quality", "80"][..],
                &["-quality", "97"],
                &["-quality", "4"],
                &["-quality", "100", "-progressive"],
                &["-quality", "70", "-grayscale"],
                &["-quality", "70", "-rgb"],
                &["-quality", "70", "-arithmetic"],
            ] {
                if mode.contains(&"-rgb") && sampling != "1x1" {
                    continue;
                }
                let (src, out) = (p("s.ppm"), p("a.jpg"));
                let mut a = vec!["-sample", sampling];
                a.extend_from_slice(mode);
                a.extend(["-outfile", &out, &src]);
                if run("cjpeg", &a).is_none() {
                    break 'sizes; // tool not installed
                }
                let coefs = read_coefficients(&std::fs::read(&out).unwrap()).unwrap();
                for (variant, switches) in [
                    ("seq", &[][..]),
                    ("opt", &["-optimize"]),
                    ("prog", &["-progressive"]),
                    ("arith", &["-arithmetic"]),
                    ("arith_prog", &["-arithmetic", "-progressive"]),
                    ("seq_rst3", &["-restart", "3B"]),
                    ("prog_rst3", &["-progressive", "-restart", "3B"]),
                    (
                        "arith_prog_rst3",
                        &["-arithmetic", "-progressive", "-restart", "3B"],
                    ),
                ] {
                    let t = p("t.jpg");
                    let mut a = vec!["-copy", "all"];
                    a.extend_from_slice(switches);
                    a.extend(["-outfile", &t, &out]);
                    if run("jpegtran", &a).is_none() {
                        break 'sizes;
                    }
                    let want = std::fs::read(&t).unwrap();
                    let got = encode_coefficients(&coefs, &options(variant)).unwrap();
                    assert!(
                        got == want,
                        "{w}x{h} {sampling} {mode:?} {variant}: {} bytes against {}",
                        got.len(),
                        want.len()
                    );
                    compared += 1;
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(compared == 0 || compared >= 1000, "{compared} compared");
}

/// The layout is a writer option like the others: pixels in, and the
/// scan structure follows it.
#[test]
fn pixel_encodes_take_the_layout() {
    // (Whole MCUs: the AC scans of a progression do not carry the
    // padding blocks an interleaved scan does.)
    let (w, h) = (48u32, 32u32);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
    let o = EncodeOptions::default()
        .with_layout(StreamLayout::LibjpegCompatible)
        .with_progressive(true);
    let out = oxideav_mjpeg::encode_rgb8(w, h, &rgb, &o).unwrap();
    let c = read_coefficients(&out).unwrap();
    assert_eq!(c.scans, Some(ScanScript::successive_ycbcr()));
    assert_eq!(c.entropy_tables, [(0, 0), (1, 1), (1, 1)]);
    // The same levels as the sequential encode of the same options.
    let seq =
        oxideav_mjpeg::encode_rgb8(w, h, &rgb, &o.clone().with_process(JpegProcess::Sequential))
            .unwrap();
    assert!(read_coefficients(&seq).unwrap().components == c.components);
    // A hand-built record has no noted destinations and no script.
    let hand = JpegCoefficients::new(8, 8, 8)
        .with_quant_table(0, [1; 64])
        .with_component(CoefficientComponent::new(1, 1, 1, 0).with_blocks(vec![[0; 64]]));
    assert!(hand.entropy_tables.is_empty() && hand.scans.is_none());
    assert!(encode_coefficients(&hand, &o).is_ok());
    assert!(
        encode_coefficients(&hand.clone().with_entropy_tables(vec![(4, 0)]), &o).is_err(),
        "destination 4"
    );
}

/// The bytes ahead of the first entropy-coded segment.
fn header(jpeg: &[u8]) -> &[u8] {
    let mut i = 2;
    loop {
        let len = u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]) as usize;
        if jpeg[i + 1] == 0xDA {
            return &jpeg[..i + 2 + len];
        }
        i += 2 + len;
    }
}

/// Pixels in: with the compatible layout and typical tables the header
/// of a sequential encode — `JFIF`, `DQT`s, `SOF0`, the four `DHT`s
/// destination by destination, `SOS` — is the header `cjpeg` writes at
/// the same quality and sampling, byte for byte (the quantisation
/// tables included). The entropy-coded data differs: the levels come
/// from this crate's own colour conversion, downsampling and forward
/// transform.
#[test]
fn pixel_encode_headers_are_the_validator_headers() {
    use oxideav_mjpeg::{ChromaSubsampling, Quantisation};
    let (w, h) = (61u32, 45u32);
    let rgb = vec![90u8; (w * h * 3) as usize];
    let base = EncodeOptions::default()
        .with_layout(StreamLayout::LibjpegCompatible)
        .with_tables(HuffmanTables::Typical)
        .with_quantisation(Quantisation::Nearest);
    for (src, quality, chroma) in [
        ("420", 88u8, ChromaSubsampling::Yuv420),
        ("gray", 92, ChromaSubsampling::GrayscaleOnly),
    ] {
        let want = std::fs::read(format!("{DIR}/src_{src}.jpg")).unwrap();
        let o = base.clone().with_quality(quality).with_chroma(chroma);
        let got = oxideav_mjpeg::encode_rgb8(w, h, &rgb, &o).unwrap();
        assert!(
            header(&got) == header(&want),
            "{src}: header differs from the validator's"
        );
        // The native layout orders the four DHT segments by class.
        let native =
            oxideav_mjpeg::encode_rgb8(w, h, &rgb, &o.clone().with_layout(StreamLayout::Native))
                .unwrap();
        assert_eq!(header(&native).len(), header(&want).len());
        assert_eq!(header(&native) == header(&want), src == "gray");
    }
}

/// Lossless pixel encodes: the lossless process leaves nothing to the
/// encoder but the tables and the layout, so with fitted tables and the
/// compatible layout this crate writes the file `cjpeg -lossless`
/// writes. `fixtures/layout/ll_*.jpg` are `cjpeg -lossless psv[,Pt]`
/// of the 61×45 picture (`ll_rgb_*`: Adobe RGB, one table for the
/// three components), of its green plane (`ll_gray_p7`) and of a
/// 12-bit grey ramp (`-precision 12`), two of them with `-restart`
/// (in sample rows). Each is decoded and coded again from its samples.
#[test]
fn lossless_pixel_encodes_are_the_validator_files() {
    for (name, predictor, point_transform, restart) in [
        ("ll_rgb_p1", 1u8, 0u8, 0u16),
        ("ll_rgb_p4_pt2_rst2", 4, 2, 122),
        ("ll_gray_p7", 7, 0, 0),
        ("ll_gray12_p2_pt1_rst1", 2, 1, 61),
    ] {
        let want = std::fs::read(format!("{DIR}/{name}.jpg")).unwrap();
        let img = decode(&want).unwrap();
        let mut o = EncodeOptions::default()
            .with_layout(StreamLayout::LibjpegCompatible)
            .with_restart_interval(restart);
        o.process = JpegProcess::Lossless {
            predictor,
            point_transform,
        };
        let got = oxideav_mjpeg::encode(&img, &o).unwrap();
        assert!(
            got == want,
            "{name}: {} bytes against the validator's {}",
            got.len(),
            want.len()
        );
        // The native layout gives G and B a table of their own: another
        // file, the same samples.
        let native =
            oxideav_mjpeg::encode(&img, &o.clone().with_layout(StreamLayout::Native)).unwrap();
        assert_eq!(native == want, name.starts_with("ll_gray"), "{name}");
        let back = decode(&native).unwrap();
        for (a, b) in back.planes.iter().zip(&img.planes) {
            assert!(a.data == b.data, "{name}: native layout samples");
        }
    }
}

/// Exact transforms, then the compatible layout: the file `jpegtran`
/// writes for the same transform. `fixtures/coefficients/flip_h.jpg`
/// and `transpose.jpg` are committed transcoder output of
/// `flip_src.jpg`; the others are compared live when the tool is
/// installed.
#[test]
fn transformed_records_are_written_as_the_transcoder_writes_them() {
    let coef_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/coefficients");
    let src_path = format!("{coef_dir}/flip_src.jpg");
    let src = read_coefficients(&std::fs::read(&src_path).unwrap()).unwrap();
    let plain = options("seq");
    for (file, record) in [
        ("flip_h.jpg", src.flipped_horizontal().unwrap()),
        ("transpose.jpg", src.transposed()),
    ] {
        let want = std::fs::read(format!("{coef_dir}/{file}")).unwrap();
        let got = encode_coefficients(&record, &plain).unwrap();
        assert!(
            got == want,
            "{file}: {} bytes against {}",
            got.len(),
            want.len()
        );
    }
    let dir = std::env::temp_dir().join(format!("oxideav-mjpeg-tr-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("t.jpg").to_string_lossy().into_owned();
    let mut compared = 0;
    type Transform = fn(&JpegCoefficients) -> JpegCoefficients;
    let transforms: [(&[&str], Transform); 7] = [
        (&["-rotate", "90"], |c| c.rotated(1).unwrap()),
        (&["-rotate", "180"], |c| c.rotated(2).unwrap()),
        (&["-rotate", "270"], |c| c.rotated(3).unwrap()),
        (&["-flip", "vertical"], |c| c.flipped_vertical().unwrap()),
        (&["-transverse"], |c| c.rotated(2).unwrap().transposed()),
        (&["-crop", "32x16+16+16"], |c| {
            c.cropped(16, 16, 32, 16).unwrap()
        }),
        (&["-transpose"], |c| c.transposed()),
    ];
    'all: for (switches, transform) in transforms {
        let record = transform(&src);
        for variant in ["seq", "opt", "prog", "arith", "arith_prog", "prog_rst3"] {
            let mut a: Vec<&str> = vec!["-copy", "all"];
            a.extend_from_slice(switches);
            a.extend_from_slice(match variant {
                "opt" => &["-optimize"],
                "prog" => &["-progressive"],
                "arith" => &["-arithmetic"],
                "arith_prog" => &["-arithmetic", "-progressive"],
                "prog_rst3" => &["-progressive", "-restart", "3B"],
                _ => &[],
            });
            a.extend(["-outfile", &out, &src_path]);
            if run("jpegtran", &a).is_none() {
                break 'all; // tool not installed
            }
            let want = std::fs::read(&out).unwrap();
            let got = encode_coefficients(&record, &options(variant)).unwrap();
            assert!(
                got == want,
                "{switches:?} {variant}: {} bytes against {}",
                got.len(),
                want.len()
            );
            compared += 1;
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(compared == 0 || compared == 42, "{compared} compared");
}

/// Entropy-table destinations of a pixel encode under the compatible
/// layout: one for R, G and B, and the luma one for the K of YCCK —
/// what the validator files of those kinds carry. The native layout
/// keeps a second destination for every component after the first.
#[test]
fn pixel_encodes_share_destinations_as_the_validator_does() {
    use oxideav_mjpeg::ColorSignalling;
    let plane: Vec<u16> = (0..16 * 16).map(|i| (i * 5 % 256) as u16).collect();
    let planes = [&plane[..], &plane[..], &plane[..], &plane[..]];
    for (signalling, n, compatible, native) in [
        (
            ColorSignalling::Rgb,
            3,
            vec![(0, 0); 3],
            vec![(0, 0), (1, 1), (1, 1)],
        ),
        (
            ColorSignalling::Cmyk {
                adobe_transform: Some(2),
            },
            4,
            vec![(0, 0), (1, 1), (1, 1), (0, 0)],
            vec![(0, 0), (1, 1), (1, 1), (1, 1)],
        ),
        (
            ColorSignalling::Jfif,
            3,
            vec![(0, 0), (1, 1), (1, 1)],
            vec![(0, 0), (1, 1), (1, 1)],
        ),
    ] {
        for (layout, want) in [
            (StreamLayout::LibjpegCompatible, &compatible),
            (StreamLayout::Native, &native),
        ] {
            let o = EncodeOptions::default()
                .with_signalling(signalling)
                .with_layout(layout);
            let out = o.encode(16, 16, &planes[..n]).unwrap().data;
            let c = read_coefficients(&out).unwrap();
            assert_eq!(&c.entropy_tables, want, "{signalling:?} {layout:?}");
            // Explicit destinations are the caller's, whatever the layout.
            let ids: Vec<(u8, u8)> = (0..n as u8).map(|i| (i % 2, 1 - i % 2)).collect();
            let out = o
                .clone()
                .with_table_ids(ids.clone())
                .encode(16, 16, &planes[..n])
                .unwrap()
                .data;
            let c = read_coefficients(&out).unwrap();
            let want: Vec<(u8, u8)> = ids.iter().map(|t| (t.1, t.1)).collect();
            assert_eq!(c.entropy_tables, want, "{signalling:?} {layout:?} explicit");
        }
    }
}
