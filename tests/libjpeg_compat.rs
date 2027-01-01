//! `DecodeOptions::libjpeg_compatible()` reproduces `djpeg`'s default
//! output bit-exactly.
//!
//! # Committed oracle
//!
//! `tests/fixtures/libjpeg/*.jpg` are black-box validator output
//! (libjpeg-turbo 3.2.0 `cjpeg`, `jpegtran -arithmetic`, `ffmpeg`): 4:4:4,
//! 4:2:2, 4:2:0, 4:4:0, 4:1:1, 4×2 luma, mixed chroma factors, ffmpeg's
//! `Y 2×2 / C 1×2` 4:2:2, grey, progressive, restart intervals, arithmetic
//! coding, quality 10 and 100, and frames of 1×1 to 9×9 pixels. Added
//! for #19: `idct_blocks.jpg` (crafted quant-1 stream: an impulse of
//! ±1 / 7 / −100 / 1000 at every coefficient position plus 192 random
//! blocks — the blocks that pinned the integer IDCT), `idct_dc_sweep.jpg`
//! (`Q00 = 16` flat blocks reconstructing to `−1792 … 2304`: the range
//! limit), `own_*.jpg` (this crate's encoder: 17×15 / 37×29 / 3×5 at
//! 4:4:4 / 4:2:2 / 4:2:0 / 4:1:1 / grey, sequential / progressive /
//! restart) and `up_*.jpg` (`cjpeg -quality 100` noise of 2 to 7 pixels
//! at 2:1, 1:2 and 2 × 2: the chroma edge rules). Added for #21:
//! `ycck_*.jpg` (ImageMagick `-colorspace CMYK` of a 37×29 plasma frame:
//! Adobe APP14 `transform = 2`; `_444` at `-quality 95` 4:4:4, `_420` at
//! `-quality 50` with its default `2×2, 1×1, 1×1, 2×2` sampling, `_prog`
//! the same with `-interlace JPEG`, `_420_arith` its `jpegtran
//! -arithmetic` transcode) and `own_cmyk.jpg` (this crate's default
//! four-component encode, Adobe `transform = 0`); `djpeg -pnm` renders
//! CMYK as RGB.
//! `oracle.txt` lists, per file, the FNV-1a-64 hash of the sample bytes
//! `djpeg -pnm <file>` writes (default options: accurate-integer IDCT,
//! interpolating chroma upsampling). Regenerate a line with
//! `djpeg -pnm f.jpg | tail -c <w·h·channels> | <fnv1a64>`.
//! `p12_*.jpg` are `cjpeg -precision 12` streams; `oracle12.txt` hashes
//! the 16-bit luma samples of `djpeg -grayscale -pnm`.
//!
//! # Live oracle
//!
//! When libturbojpeg is installed it is loaded through `dlsym` (the same
//! black-box harness as `tests/external_roundtrip.rs`) and every fixture
//! plus a set of streams written by this crate's own encoder (every
//! sampling layout, odd sizes, progressive / restart) is decoded by
//! `tjDecompress2` (accurate DCT, default upsampling) and compared byte for
//! byte. Adobe CMYK and YCCK are compared as four channels of ink, with
//! the committed oracle covering their conversion to RGB. This live
//! check is optional when the library is missing.

use oxideav_mjpeg::{
    ChromaSubsampling, ChromaUpsampling, ConvertOptions, DecodeOptions, EncodeOptions, IdctMethod,
    JpegImage, MjpegPixelFormat, Plane, YcbcrKernel, decode, decode_rgb8, decode_rgb8_with,
    decode_with, encode_rgb8,
};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/libjpeg");

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct OracleRow {
    name: String,
    width: u32,
    height: u32,
    channels: usize,
    hash: u64,
}

fn oracle() -> Vec<OracleRow> {
    let text = std::fs::read_to_string(format!("{DIR}/oracle.txt")).unwrap();
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            OracleRow {
                name: f[0].to_string(),
                width: f[1].parse().unwrap(),
                height: f[2].parse().unwrap(),
                channels: f[3].parse().unwrap(),
                hash: u64::from_str_radix(f[4], 16).unwrap(),
            }
        })
        .collect()
}

/// What `djpeg -pnm` writes for this stream under `opts`: the grey plane
/// for one-component frames, packed RGB otherwise.
fn djpeg_like(jpeg: &[u8], opts: &DecodeOptions) -> (u32, u32, Vec<u8>) {
    let img = decode_with(jpeg, opts).unwrap();
    if img.format == MjpegPixelFormat::Gray8 {
        let p = &img.planes[0];
        let w = img.width as usize;
        let mut out = Vec::with_capacity(w * img.height as usize);
        for y in 0..img.height as usize {
            out.extend_from_slice(&p.data[y * p.stride..y * p.stride + w]);
        }
        (img.width, img.height, out)
    } else {
        let rgb = decode_rgb8_with(jpeg, opts).unwrap();
        (rgb.width, rgb.height, rgb.data)
    }
}

#[test]
fn compatible_mode_matches_the_committed_djpeg_oracle() {
    let rows = oracle();
    assert!(rows.len() >= 80, "oracle has {} rows", rows.len());
    let opts = DecodeOptions::new().with_reference_compat(true);
    let mut mismatched = Vec::new();
    for row in &rows {
        let jpeg = std::fs::read(format!("{DIR}/{}", row.name)).unwrap();
        let (w, h, px) = djpeg_like(&jpeg, &opts);
        assert_eq!((w, h), (row.width, row.height), "{}", row.name);
        assert_eq!(px.len(), (w * h) as usize * row.channels, "{}", row.name);
        if fnv1a64(&px) != row.hash {
            mismatched.push(row.name.clone());
        }
    }
    assert!(mismatched.is_empty(), "differs from djpeg: {mismatched:?}");
}

/// 12-bit frames: the integer IDCT (one fraction bit between the passes)
/// reproduces `djpeg -grayscale`'s luma samples — `oracle12.txt` hashes
/// them as 16-bit big-endian words, as the PNM carries them.
#[test]
fn twelve_bit_luma_matches_the_committed_djpeg_oracle() {
    let text = std::fs::read_to_string(format!("{DIR}/oracle12.txt")).unwrap();
    let opts = DecodeOptions::new().with_idct(IdctMethod::AccurateInteger);
    let mut rows = 0;
    for l in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let f: Vec<&str> = l.split_whitespace().collect();
        let (w, h): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
        let want = u64::from_str_radix(f[3], 16).unwrap();
        let img = decode_with(&std::fs::read(format!("{DIR}/{}", f[0])).unwrap(), &opts).unwrap();
        assert_eq!(img.precision, 12, "{}", f[0]);
        assert_eq!((img.width as usize, img.height as usize), (w, h));
        let p = &img.planes[0];
        let mut be = Vec::with_capacity(w * h * 2);
        for y in 0..h {
            for x in 0..w {
                let i = y * p.stride + 2 * x;
                be.extend_from_slice(&[p.data[i + 1], p.data[i]]);
            }
        }
        assert_eq!(fnv1a64(&be), want, "{}: luma differs from djpeg", f[0]);
        rows += 1;
    }
    assert_eq!(rows, 3);
}

/// The YCbCr → RGB kernel against `djpeg` over every `(Cb, Cr)` pair:
/// the committed hashes are of `djpeg -pnm`'s RGB for a crafted 4:4:4
/// stream of flat quant-1 blocks (one block per `(Cb, Cr)`, `Y = 0` and
/// `Y = 255`; DC-only blocks reconstruct exactly, so the samples entering
/// the conversion are known), one pixel per block, raster `(Cb, Cr)`.
/// The chroma offsets do not depend on `Y`, so the two luma levels see
/// every offset unclamped.
#[test]
fn ycbcr_kernel_matches_djpeg_over_every_chroma_pair() {
    for (y, want) in [
        (0u8, 0xd18c_07c5_0dde_2ed5u64),
        (255, 0xcc35_b53c_b93b_2304),
    ] {
        let plane = |f: &dyn Fn(usize, usize) -> u8| {
            Plane::new(256, (0..256 * 256).map(|i| f(i % 256, i / 256)).collect())
        };
        let grid = JpegImage::new(
            256,
            256,
            MjpegPixelFormat::YuvJ444P,
            vec![
                plane(&|_, _| y),
                plane(&|x, _| x as u8),
                plane(&|_, yy| yy as u8),
            ],
        )
        .unwrap();
        let rgb = grid.to_rgb8_with(&ConvertOptions::new().with_reference_compat(true));
        assert_eq!(fnv1a64(&rgb), want, "Y = {y}");
        // The exact T.871 kernel is a different function.
        assert_ne!(fnv1a64(&grid.to_rgb8()), want, "Y = {y}");
    }
}

/// `with_reference_compat` is the one switch: on = the three knobs,
/// off = the defaults; other fields are kept.
#[test]
fn reference_compat_switch() {
    let on = DecodeOptions::new()
        .with_strict(true)
        .with_reference_compat(true);
    assert!(on.is_reference_compat());
    assert!(on.strict);
    assert_eq!(
        on.clone().with_strict(false),
        DecodeOptions::libjpeg_compatible()
    );
    assert_eq!(on.convert_options(), ConvertOptions::libjpeg_compatible());
    assert!(on.convert_options().is_reference_compat());
    let off = on.with_reference_compat(false);
    assert!(!off.is_reference_compat());
    assert_eq!(off, DecodeOptions::new().with_strict(true));
    assert!(!DecodeOptions::new().is_reference_compat());
    assert_eq!(
        ConvertOptions::libjpeg_compatible().with_reference_compat(false),
        ConvertOptions::new()
    );
    // One knob off is not the compatible set.
    assert!(
        !DecodeOptions::new()
            .with_reference_compat(true)
            .with_idct(IdctMethod::Float)
            .is_reference_compat()
    );
}

#[test]
fn default_entry_points_agree_on_the_quality_defaults() {
    for row in oracle() {
        let jpeg = std::fs::read(format!("{DIR}/{}", row.name)).unwrap();
        let plain = decode_rgb8(&jpeg).unwrap();
        let with = decode_rgb8_with(&jpeg, &DecodeOptions::new()).unwrap();
        assert_eq!(plain, with, "{}", row.name);
        let img = decode(&jpeg).unwrap();
        assert_eq!(img.to_rgb8(), img.to_rgb8_with(&ConvertOptions::new()));
        assert_eq!(img.to_rgba8(), img.to_rgba8_with(&ConvertOptions::new()));
    }
    assert_eq!(DecodeOptions::new().idct, IdctMethod::Float);
    assert_eq!(
        DecodeOptions::new().upsampling,
        ChromaUpsampling::LumaGuided
    );
    assert_eq!(DecodeOptions::new().ycbcr, YcbcrKernel::Exact);
}

/// Each knob is independent and each one matters somewhere in the corpus.
#[test]
fn the_three_knobs_are_independent() {
    let read = |n: &str| std::fs::read(format!("{DIR}/{n}")).unwrap();
    let base = DecodeOptions::new();
    // IDCT alone: visible on grey (no conversion at all).
    let g = read("gray.jpg");
    let float = djpeg_like(&g, &base).2;
    let int = djpeg_like(&g, &base.clone().with_idct(IdctMethod::AccurateInteger)).2;
    assert_ne!(float, int);
    // Upsampling alone changes 4:2:0 but not 4:4:4.
    let tri = base.clone().with_upsampling(ChromaUpsampling::Triangular);
    let c420 = read("c420.jpg");
    assert_ne!(djpeg_like(&c420, &base).2, djpeg_like(&c420, &tri).2);
    let c444 = read("c444.jpg");
    assert_eq!(djpeg_like(&c444, &base).2, djpeg_like(&c444, &tri).2);
    // The YCbCr kernel alone never touches grey, and over every (Y, Cb)
    // pair (Cr varying too) it differs from the exact kernel by at most
    // one level — but it does differ.
    let fixed = base.clone().with_ycbcr(YcbcrKernel::FixedPoint16);
    assert_eq!(djpeg_like(&g, &base).2, djpeg_like(&g, &fixed).2);
    let plane = |f: &dyn Fn(usize, usize) -> u8| {
        let d: Vec<u8> = (0..256 * 256).map(|i| f(i % 256, i / 256)).collect();
        Plane::new(256, d)
    };
    let grid = JpegImage::new(
        256,
        256,
        MjpegPixelFormat::YuvJ444P,
        vec![
            plane(&|x, _| x as u8),
            plane(&|_, y| y as u8),
            plane(&|x, y| ((x * 7 + y * 3) % 256) as u8),
        ],
    )
    .unwrap();
    let exact = grid.to_rgb8();
    let fixed16 = grid.to_rgb8_with(&ConvertOptions::new().with_ycbcr(YcbcrKernel::FixedPoint16));
    assert_ne!(exact, fixed16);
    assert!(exact.iter().zip(&fixed16).all(|(a, b)| a.abs_diff(*b) <= 1));
    // The preset is exactly the three knobs together.
    let all = base
        .with_idct(IdctMethod::AccurateInteger)
        .with_upsampling(ChromaUpsampling::Triangular)
        .with_ycbcr(YcbcrKernel::FixedPoint16);
    assert_eq!(all, DecodeOptions::libjpeg_compatible());
    assert_eq!(
        DecodeOptions::libjpeg_compatible().convert_options(),
        ConvertOptions::libjpeg_compatible()
    );
}

/// A smooth RGB test card with hard edges (sharp chroma transitions).
fn card(w: u32, h: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let edge = (x / 5 + y / 3) % 2 == 0;
            v.push(((x * 255) / w.max(1)) as u8);
            v.push(if edge {
                230
            } else {
                ((y * 255) / h.max(1)) as u8
            });
            v.push(((x * 7 + y * 13) % 256) as u8);
        }
    }
    v
}

/// Streams from this crate's encoder covering every RGB-input layout.
fn own_streams() -> Vec<(String, u32, u32, Vec<u8>)> {
    let layouts = [
        ChromaSubsampling::Yuv444,
        ChromaSubsampling::Yuv422,
        ChromaSubsampling::Yuv420,
        ChromaSubsampling::Yuv411,
        ChromaSubsampling::GrayscaleOnly,
    ];
    let mut out = Vec::new();
    for (w, h) in [(1, 1), (3, 5), (2, 9), (37, 29), (64, 48)] {
        let rgb = card(w, h);
        for s in layouts {
            for (tag, opts) in [
                ("seq", EncodeOptions::new().with_quality(85)),
                (
                    "prog",
                    EncodeOptions::new().with_quality(60).with_progressive(true),
                ),
                (
                    "rst",
                    EncodeOptions::new()
                        .with_quality(95)
                        .with_restart_interval(1),
                ),
            ] {
                let opts = opts.with_chroma(s);
                let j = encode_rgb8(w, h, &rgb, &opts).unwrap();
                out.push((format!("{w}x{h} {s:?} {tag}"), w, h, j));
            }
        }
    }
    out
}

#[test]
fn compatible_mode_matches_libturbojpeg_live() {
    if !turbo::available() {
        eprintln!("libjpeg_compat: libturbojpeg not found; live comparison skipped");
        return;
    }
    let mut cases: Vec<_> = oracle()
        .into_iter()
        .map(|r| {
            (
                r.name.clone(),
                r.width,
                r.height,
                std::fs::read(format!("{DIR}/{}", r.name)).unwrap(),
            )
        })
        .collect();
    cases.extend(own_streams());
    assert!(cases.len() > 100);
    let opts = DecodeOptions::libjpeg_compatible();
    let mut bad = Vec::new();
    for (name, w, h, jpeg) in &cases {
        let img = decode_with(jpeg, &opts).unwrap();
        assert_eq!((img.width, img.height), (*w, *h), "{name}");
        let (bpp, ours) = match img.format {
            MjpegPixelFormat::Gray8 | MjpegPixelFormat::Cmyk => {
                let bpp = if img.format == MjpegPixelFormat::Gray8 {
                    1
                } else {
                    4
                };
                let plane = &img.planes[0];
                let mut packed = Vec::new();
                for row in plane.data.chunks_exact(plane.stride).take(*h as usize) {
                    packed.extend_from_slice(&row[..*w as usize * bpp]);
                }
                (bpp, packed)
            }
            _ => (3, img.to_rgb8_with(&opts.convert_options())),
        };
        let theirs =
            turbo::decode(jpeg, *w, *h, bpp).unwrap_or_else(|| panic!("{name}: tjDecompress2"));
        assert_eq!(theirs.len(), ours.len(), "{name}");
        if theirs != ours {
            let n = theirs.iter().zip(&ours).filter(|(a, b)| a != b).count();
            bad.push(format!("{name}: {n} bytes"));
        }
    }
    assert!(bad.is_empty(), "differs from libturbojpeg: {bad:#?}");
}

#[allow(unsafe_code)]
mod turbo {
    use dlsym::Library;
    use std::os::raw::{c_int, c_uchar, c_ulong};
    use std::sync::OnceLock;

    const CANDIDATES: &[&str] = &[
        "libturbojpeg.dylib",
        "libturbojpeg.0.dylib",
        "libturbojpeg.so.0",
        "libturbojpeg.so",
        "turbojpeg.dll",
    ];
    /// Pixel formats and flags of the TurboJPEG API (`TJPF_RGB`,
    /// `TJPF_GRAY`, `TJPF_CMYK`, `TJFLAG_ACCURATEDCT`).
    const PF_RGB: c_int = 0;
    const PF_GRAY: c_int = 6;
    const PF_CMYK: c_int = 11;
    const FLAG_ACCURATE_DCT: c_int = 4096;

    type Handle = *mut std::ffi::c_void;

    // The library lives in a never-closed `'static`, so the detached
    // function pointers below cannot dangle.
    fn lib() -> Option<&'static Library> {
        static LIB: OnceLock<Option<Library>> = OnceLock::new();
        LIB.get_or_init(|| {
            CANDIDATES
                .iter()
                // SAFETY: loading a system library may run its initialisers;
                // acceptable for black-box test tooling.
                .find_map(|n| unsafe { Library::open(n) }.ok())
        })
        .as_ref()
    }

    pub fn available() -> bool {
        lib().is_some()
    }

    /// Use dimensions from the oracle or the generated input. Some versions
    /// of the header API reject mixed sampling and 4x2 luma even though
    /// the pixel decoder handles both correctly.
    pub fn decode(data: &[u8], w: u32, h: u32, bpp: usize) -> Option<Vec<u8>> {
        let format = match bpp {
            1 => PF_GRAY,
            3 => PF_RGB,
            4 => PF_CMYK,
            _ => return None,
        };
        let width = c_int::try_from(w).ok()?;
        let height = c_int::try_from(h).ok()?;
        if width == 0 || height == 0 {
            return None;
        }
        let pitch = (w as usize).checked_mul(bpp)?;
        let mut buf = vec![0u8; pitch.checked_mul(h as usize)?];
        let pitch = c_int::try_from(pitch).ok()?;

        type InitFn = unsafe extern "C" fn() -> Handle;
        type DestroyFn = unsafe extern "C" fn(Handle) -> c_int;
        type DecompressFn = unsafe extern "C" fn(
            Handle,
            *const c_uchar,
            c_ulong,
            *mut c_uchar,
            c_int,
            c_int,
            c_int,
            c_int,
            c_int,
        ) -> c_int;
        let l = lib()?;
        // SAFETY: the symbols have the documented TurboJPEG signatures;
        // every buffer passed is sized for the reported geometry.
        unsafe {
            let init: InitFn = l.get::<InitFn>(c"tjInitDecompress").ok()?.into_inner();
            let destroy: DestroyFn = l.get::<DestroyFn>(c"tjDestroy").ok()?.into_inner();
            let decompress: DecompressFn =
                l.get::<DecompressFn>(c"tjDecompress2").ok()?.into_inner();
            let h = init();
            if h.is_null() {
                return None;
            }
            let rc = decompress(
                h,
                data.as_ptr(),
                data.len() as c_ulong,
                buf.as_mut_ptr(),
                width,
                pitch,
                height,
                format,
                FLAG_ACCURATE_DCT,
            );
            destroy(h);
            if format == PF_CMYK {
                // All four-component fixtures carry Adobe APP14. TurboJPEG
                // returns inverted samples and our CMYK uses 0 for no ink.
                buf.iter_mut().for_each(|v| *v = !*v);
            }
            (rc == 0).then_some(buf)
        }
    }
}
