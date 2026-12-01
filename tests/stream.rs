//! The streaming core (`oxideav_mjpeg::stream`) against the crate's
//! whole-picture decoder, and its own contracts: chunking invariance,
//! exact memory accounting, early stop, previews, damaged input.

use oxideav_mjpeg::stream::{
    Band, ByteSource, Decoder, Error, Flow, Header, Options, Outcome, Process, Scale, Unsupported,
    memory_needed,
};
use oxideav_mjpeg::{
    ChromaSubsampling, CoefficientComponent, DecodeOptions, DecodeScale, EncodeOptions,
    JpegCoefficients, JpegImage, decode_with, encode_coefficients, encode_rgb8, read_coefficients,
};

// ---------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------

/// Hands out at most `chunk` bytes per read and counts what it gave.
struct Chunked<'a> {
    data: &'a [u8],
    pos: usize,
    chunk: usize,
}

impl ByteSource for Chunked<'_> {
    type Error = core::convert::Infallible;

    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        let n = buf.len().min(self.chunk).min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// A picture assembled from bands: tight planes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Picture {
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    y: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
    /// Luma rows of the band delivered last.
    last_rows: usize,
}

/// Appends a band to a picture, checking the band contract.
fn collect(pic: &mut Picture, band: &Band<'_>) {
    assert_eq!(
        band.y0 as usize,
        pic.y.len() / pic.w,
        "bands are contiguous"
    );
    assert_eq!(band.width as usize, pic.w);
    assert!(band.rows > 0 && band.y0 + band.rows <= pic.h as u32);
    assert!(band.y_stride >= pic.w);
    // Only the last band delivered of a colour picture may be odd.
    assert!(
        pic.cw == 0 || pic.last_rows.is_multiple_of(2),
        "a band after an odd one"
    );
    pic.last_rows = band.rows as usize;
    for r in 0..band.rows as usize {
        pic.y
            .extend_from_slice(&band.y[r * band.y_stride..][..pic.w]);
    }
    if pic.cw == 0 {
        assert!(band.cb.is_empty() && band.cr.is_empty());
        assert_eq!((band.c_rows, band.c_width), (0, 0));
        return;
    }
    assert_eq!(band.c_width as usize, pic.cw);
    assert_eq!(band.c_y0, band.y0 / 2);
    assert_eq!(band.c_y0 as usize, pic.cb.len() / pic.cw);
    assert_eq!(band.c_rows, band.rows.div_ceil(2));
    assert!(band.c_stride >= pic.cw);
    for r in 0..band.c_rows as usize {
        pic.cb
            .extend_from_slice(&band.cb[r * band.c_stride..][..pic.cw]);
        pic.cr
            .extend_from_slice(&band.cr[r * band.c_stride..][..pic.cw]);
    }
}

fn blank(header: &Header, scale: Scale) -> Picture {
    let (w, h) = header.scaled_size(scale);
    let (cw, ch) = header.chroma_size(scale);
    Picture {
        w: w as usize,
        h: h as usize,
        cw: cw as usize,
        ch: ch as usize,
        ..Picture::default()
    }
}

type StreamError = Error<core::convert::Infallible>;

/// Decodes with a work buffer of exactly `memory_needed` bytes, the
/// source giving `chunk` bytes per read. Returns the final-pass
/// picture, the preview-pass picture and the result.
fn run(
    jpeg: &[u8],
    options: &Options,
    chunk: usize,
) -> (Picture, Picture, Result<Outcome, StreamError>) {
    let mut dec = Decoder::new(Chunked {
        data: jpeg,
        pos: 0,
        chunk,
    });
    let header = match dec.read_header() {
        Ok(h) => h,
        Err(e) => return (Picture::default(), Picture::default(), Err(e)),
    };
    let scale = options.scale();
    let mut work = vec![0xA5u8; memory_needed(&header, options)];
    let mut pic = blank(&header, scale);
    let mut pre = blank(&header, scale);
    let result = dec.decode(options, &mut work, |band| {
        collect(if band.preview { &mut pre } else { &mut pic }, band);
        Flow::Continue
    });
    (pic, pre, result)
}

fn stream(jpeg: &[u8], options: &Options) -> Picture {
    let (pic, _, result) = run(jpeg, options, 4096);
    assert_eq!(result, Ok(Outcome::Complete));
    assert_eq!(pic.y.len(), pic.w * pic.h);
    assert_eq!(pic.cb.len(), pic.cw * pic.ch);
    assert_eq!(pic.cr.len(), pic.cw * pic.ch);
    pic
}

fn header_of(jpeg: &[u8]) -> Header {
    Decoder::new(jpeg).read_header().expect("header")
}

const SCALES: [(Scale, DecodeScale); 4] = [
    (Scale::Full, DecodeScale::Full),
    (Scale::Half, DecodeScale::Half),
    (Scale::Quarter, DecodeScale::Quarter),
    (Scale::Eighth, DecodeScale::Eighth),
];

fn whole(jpeg: &[u8], scale: DecodeScale) -> JpegImage {
    decode_with(jpeg, &DecodeOptions::new().with_scale(scale)).expect("whole-picture decode")
}

/// A plane of the whole-picture decoder as `(width, height, samples)`.
fn plane(img: &JpegImage, i: usize) -> (usize, usize, Vec<u8>) {
    let p = &img.planes[i];
    (p.stride, p.data.len() / p.stride, p.data.clone())
}

/// What follows a block reconstruction along a chroma axis.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Post {
    None,
    Halve,
    Double,
}

/// The documented rule: for `n` luma points per block and luma `ratio`
/// times finer than chroma, the points a chroma block is reconstructed
/// at and what follows, so that chroma ends up half the luma size.
fn chroma_axis(n: usize, ratio: usize) -> (usize, Post) {
    match (ratio, n) {
        (1, 1) => (1, Post::Halve),
        (1, _) => (n / 2, Post::None),
        (2, _) => (n, Post::None),
        (4, 8) => (8, Post::Double),
        (4, _) => (2 * n, Post::None),
        _ => panic!("ratio {ratio}"),
    }
}

/// The picture the core is specified to produce, computed another way:
/// the stream's quantised coefficients through the `f64` evaluation of
/// the `nh × nv`-point form of §A.3.3, rounded, then the documented
/// pair averaging / repetition.
fn model(jpeg: &[u8], scale: Scale) -> Picture {
    let co = read_coefficients(jpeg).expect("coefficients");
    let n = 8 / scale.denominator() as usize;
    let d = scale.denominator();
    let (w, h) = (
        (co.width as u32).div_ceil(d) as usize,
        (co.height as u32).div_ceil(d) as usize,
    );
    let colour = co.components.len() == 3;
    let mut planes = Vec::new();
    for (i, comp) in co.components.iter().enumerate() {
        let (bw, bh) = co.block_grid(i);
        let q = co.quant_tables[comp.quant_id as usize].expect("quant table");
        let ((nh, post_h), (nv, post_v)) = if i == 0 {
            ((n, Post::None), (n, Post::None))
        } else {
            let y = &co.components[0];
            (
                chroma_axis(n, (y.h / comp.h) as usize),
                chroma_axis(n, (y.v / comp.v) as usize),
            )
        };
        // Reconstruction on the padded block grid.
        let (mw, mh) = (bw * nh, bh * nv);
        let mut made = vec![0u8; mw * mh];
        let c = |k: usize| if k == 0 { 0.5f64.sqrt() } else { 1.0 };
        let cosine = |x: usize, u: usize, n: usize| {
            ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / (2 * n) as f64).cos()
        };
        for by in 0..bh {
            for bx in 0..bw {
                let blk = &comp.blocks[by * bw + bx];
                for y in 0..nv {
                    for x in 0..nh {
                        let mut acc = 0.0;
                        for v in 0..nv {
                            for u in 0..nh {
                                let coef = (blk[v * 8 + u] * q[v * 8 + u] as i32) as f64;
                                acc += c(u) * c(v) * coef * cosine(x, u, nh) * cosine(y, v, nv);
                            }
                        }
                        let sample = (acc / 4.0 + 128.0 + 0.5).floor().clamp(0.0, 255.0);
                        made[(by * nv + y) * mw + bx * nh + x] = sample as u8;
                    }
                }
            }
        }
        // To the output grid.
        let (ow, oh) = if i == 0 {
            (w, h)
        } else {
            (w.div_ceil(2), h.div_ceil(2))
        };
        let (lim_w, lim_h) = (mw.min(w), mh.min(h));
        let mut out = Vec::with_capacity(ow * oh);
        for y in 0..oh {
            for x in 0..ow {
                let xs = match post_h {
                    Post::None => [x, x],
                    Post::Halve => [(2 * x).min(lim_w - 1), (2 * x + 1).min(lim_w - 1)],
                    Post::Double => [x / 2, x / 2],
                };
                let ys = match post_v {
                    Post::None => [y, y],
                    Post::Halve => [(2 * y).min(lim_h - 1), (2 * y + 1).min(lim_h - 1)],
                    Post::Double => [y / 2, y / 2],
                };
                let at = |x: usize, y: usize| made[y * mw + x] as u32;
                let sum = at(xs[0], ys[0]) + at(xs[1], ys[0]) + at(xs[0], ys[1]) + at(xs[1], ys[1]);
                // Two averaged axes round once; one rounds its pair.
                let v = if post_h == Post::Halve && post_v == Post::Halve {
                    (sum + 2) >> 2
                } else {
                    (sum / 2 + 1) >> 1
                };
                out.push(v as u8);
            }
        }
        planes.push(out);
    }
    let mut planes = planes.into_iter();
    Picture {
        w,
        h,
        cw: if colour { w.div_ceil(2) } else { 0 },
        ch: if colour { h.div_ceil(2) } else { 0 },
        y: planes.next().unwrap(),
        cb: planes.next().unwrap_or_default(),
        cr: planes.next().unwrap_or_default(),
        last_rows: 0,
    }
}

/// `(PSNR in dB, largest difference)` of two planes.
fn compare(a: &[u8], b: &[u8]) -> (f64, u32) {
    assert_eq!(a.len(), b.len());
    let (mut sq, mut worst) = (0u64, 0u32);
    for (&x, &y) in a.iter().zip(b) {
        let d = (x as i32 - y as i32).unsigned_abs();
        sq += (d * d) as u64;
        worst = worst.max(d);
    }
    if sq == 0 {
        return (f64::INFINITY, 0);
    }
    let mse = sq as f64 / a.len() as f64;
    (10.0 * (255.0 * 255.0 / mse).log10(), worst)
}

/// Photograph-like content: smooth ramps, a few edges, texture.
fn picture(w: u32, h: u32, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    let mut s = seed.wrapping_mul(2654435761).max(1);
    for y in 0..h {
        for x in 0..w {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let noise = (s % 17) as f32 - 8.0;
            let (fx, fy) = (x as f32 / w.max(2) as f32, y as f32 / h.max(2) as f32);
            let edge = if (x / 11 + y / 7) % 5 == 0 { 40.0 } else { 0.0 };
            let r = 120.0 + 80.0 * (fx * 5.1 + seed as f32).sin() * (fy * 3.3).cos() + edge + noise;
            let g = 128.0 + 70.0 * (fx * 2.7 + fy * 4.9).cos() - edge * 0.5 + noise;
            let b = 110.0 + 90.0 * (fy * 6.7 + fx).sin() + noise * 2.0;
            out.extend([r, g, b].map(|v| v.clamp(0.0, 255.0) as u8));
        }
    }
    out
}

/// `(H, V)` ratios of luma over chroma in the file.
fn ratios(header: &Header) -> (u8, u8) {
    if header.components() == 1 {
        return (1, 1);
    }
    let (y, c) = (header.sampling(0).unwrap(), header.sampling(1).unwrap());
    (y.h / c.h, y.v / c.v)
}

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// Totals over a set of streams.
#[derive(Default)]
struct Tally {
    samples: u64,
    /// Samples that differ from the rounded `f64` model.
    off_model: u64,
    /// Lowest luma PSNR against the whole-picture decoder.
    worst_psnr: f64,
}

// ---------------------------------------------------------------------
// Against the whole-picture decoder and the model
// ---------------------------------------------------------------------

/// One stream at every scale.
///
/// * Against the crate's whole-picture decoder at the same scale, where
///   both run the same transform (luma always; chroma of a 4:2:0
///   file): they differ by rounding only — integer against `f32` —
///   never by more than one level, and reach 50 dB.
/// * Against the model (every plane, every layout): never more than
///   one level from the rounded `f64` reconstruction.
fn check(tag: &str, jpeg: &[u8], tally: &mut Tally) {
    let header = header_of(jpeg);
    let same_transform = header.components() == 1 || ratios(&header) == (2, 2);
    for (scale, whole_scale) in SCALES {
        let d = scale.denominator();
        let pic = stream(jpeg, &Options::new(scale));

        let reference = whole(jpeg, whole_scale);
        let (w, h, y) = plane(&reference, 0);
        assert_eq!((pic.w, pic.h), (w, h), "{tag} 1/{d}: luma size");
        let luma = compare(&pic.y, &y);
        assert!(luma.1 <= 1 && luma.0 >= 50.0, "{tag} 1/{d}: luma {luma:?}");
        tally.worst_psnr = tally.worst_psnr.min(luma.0);
        if same_transform && header.components() == 3 {
            for (i, ours) in [(1, &pic.cb), (2, &pic.cr)] {
                let (cw, ch, want) = plane(&reference, i);
                assert_eq!((pic.cw, pic.ch), (cw, ch), "{tag} 1/{d}: chroma size");
                let chroma = compare(ours, &want);
                assert!(
                    chroma.1 <= 1 && chroma.0 >= 50.0,
                    "{tag} 1/{d}: chroma {chroma:?}"
                );
            }
        }

        let want = model(jpeg, scale);
        assert_eq!(
            (pic.w, pic.h, pic.cw, pic.ch),
            (want.w, want.h, want.cw, want.ch)
        );
        for (name, ours, theirs) in [
            ("Y", &pic.y, &want.y),
            ("Cb", &pic.cb, &want.cb),
            ("Cr", &pic.cr, &want.cr),
        ] {
            assert_eq!(ours.len(), theirs.len(), "{tag} 1/{d} {name}");
            for (i, (&a, &b)) in ours.iter().zip(theirs).enumerate() {
                assert!(
                    a.abs_diff(b) <= 1,
                    "{tag} 1/{d} {name}[{i}]: {a} vs model {b}"
                );
                tally.off_model += (a != b) as u64;
            }
            tally.samples += ours.len() as u64;
        }
    }
}

/// At most 3 % of all samples sit one level off the rounded model,
/// and luma never drops below 50 dB against the whole-picture decoder.
fn conclude(tally: &Tally) {
    assert!(tally.samples > 0);
    assert!(
        tally.off_model * 100 <= tally.samples * 3,
        "{} of {} samples off the model",
        tally.off_model,
        tally.samples
    );
    assert!(tally.worst_psnr >= 50.0);
}

fn tally() -> Tally {
    Tally {
        worst_psnr: f64::INFINITY,
        ..Tally::default()
    }
}

/// A coefficient record with the given sampling factors: decaying
/// pseudo-random coefficients, as a camera picture's would be.
fn synthetic(w: u16, h: u16, sampling: &[(u8, u8)], seed: u32) -> JpegCoefficients {
    let mut s = seed.wrapping_mul(747796405).max(1);
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    let mut table = [0u16; 64];
    for (i, q) in table.iter_mut().enumerate() {
        *q = (2 + (i % 8) + (i / 8)) as u16;
    }
    let mut co = JpegCoefficients::new(w, h, 8).with_quant_table(0, table);
    for (i, &(ch, cv)) in sampling.iter().enumerate() {
        co = co.with_component(CoefficientComponent::new(i as u8 + 1, ch, cv, 0));
    }
    for i in 0..sampling.len() {
        let (bw, bh) = co.block_grid(i);
        let mut blocks = vec![[0i32; 64]; bw * bh];
        for blk in blocks.iter_mut() {
            blk[0] = (next() % 400) as i32 - 200;
            for (k, coef) in blk.iter_mut().enumerate().skip(1) {
                let (u, v) = (k % 8, k / 8);
                let reach = 60 >> ((u + v) / 2).min(6);
                if next() % 3 == 0 {
                    *coef = (next() % (2 * reach as u32 + 1)) as i32 - reach;
                }
            }
        }
        co.components[i].blocks = blocks;
    }
    co
}

#[test]
fn own_encoder_matrix_agrees_at_every_scale() {
    let sizes = [
        (1u32, 1u32),
        (7, 5),
        (8, 8),
        (16, 16),
        (17, 9),
        (33, 31),
        (64, 48),
        (97, 61),
        (131, 77),
    ];
    let layouts = [
        ChromaSubsampling::Yuv444,
        ChromaSubsampling::Yuv422,
        ChromaSubsampling::Yuv420,
        ChromaSubsampling::Yuv411,
        ChromaSubsampling::GrayscaleOnly,
    ];
    let mut streams = 0;
    let mut t = tally();
    for (i, (w, h)) in sizes.into_iter().enumerate() {
        let rgb = picture(w, h, i as u32 + 1);
        for chroma in layouts {
            for progressive in [false, true] {
                for (restart, quality) in [(0u16, 85u8), (3, 40), (1, 97)] {
                    let opts = EncodeOptions::new()
                        .with_quality(quality)
                        .with_chroma(chroma)
                        .with_progressive(progressive)
                        .with_restart_interval(restart);
                    let jpeg = encode_rgb8(w, h, &rgb, &opts).unwrap();
                    check(
                        &format!("{w}x{h} {chroma:?} prog={progressive} ri={restart} q={quality}"),
                        &jpeg,
                        &mut t,
                    );
                    streams += 1;
                }
            }
        }
    }
    assert_eq!(streams, 270);
    conclude(&t);
}

/// Sampling factors beyond the five named layouts: 4:4:0, 4:1:0, and
/// multi-block forms of 4:4:4 / 4:2:2 / 4:4:0, from hand-built
/// coefficient records.
#[test]
fn other_sampling_factors_agree() {
    let mut t = tally();
    let mut streams = 0;
    for (n, sampling) in [
        [(1u8, 2u8), (1, 1), (1, 1)],
        [(4, 2), (1, 1), (1, 1)],
        [(2, 2), (1, 2), (1, 2)],
        [(2, 2), (2, 1), (2, 1)],
        [(4, 1), (2, 1), (2, 1)],
        [(2, 4), (1, 1), (1, 1)],
        [(1, 4), (1, 1), (1, 1)],
        [(1, 1), (1, 1), (1, 1)],
        [(2, 1), (1, 1), (1, 1)],
        [(4, 1), (1, 1), (1, 1)],
    ]
    .into_iter()
    .enumerate()
    {
        for (w, h) in [(75u16, 53u16), (9, 70), (1, 1)] {
            let co = synthetic(w, h, &sampling, n as u32 + 1);
            for (progressive, restart) in [(false, 0u16), (false, 2), (true, 0), (true, 3)] {
                let opts = EncodeOptions::new()
                    .with_progressive(progressive)
                    .with_restart_interval(restart);
                let jpeg = encode_coefficients(&co, &opts).unwrap();
                let header = header_of(&jpeg);
                for (i, (ch, cv)) in sampling.into_iter().enumerate() {
                    let s = header.sampling(i).unwrap();
                    assert_eq!((s.h, s.v), (ch, cv));
                }
                check(
                    &format!("{w}x{h} {sampling:?} prog={progressive} ri={restart}"),
                    &jpeg,
                    &mut t,
                );
                streams += 1;
            }
        }
    }
    assert_eq!(streams, 120);
    conclude(&t);
}

/// Grey frames from coefficient records whose component declares
/// factors other than 1 × 1 (the writer codes one component as 1 × 1;
/// `foreign_streams_agree` has files that keep such factors).
#[test]
fn grey_with_sampling_factors_agrees() {
    let mut t = tally();
    for sampling in [[(2u8, 2u8)], [(1, 2)], [(4, 1)], [(3, 3)]] {
        for (w, h) in [(45u16, 37u16), (8, 8), (100, 9)] {
            let co = synthetic(w, h, &sampling, 5);
            for progressive in [false, true] {
                let opts = EncodeOptions::new().with_progressive(progressive);
                let jpeg = encode_coefficients(&co, &opts).unwrap();
                check(
                    &format!("{w}x{h} grey {sampling:?} prog={progressive}"),
                    &jpeg,
                    &mut t,
                );
            }
        }
    }
    conclude(&t);
}

/// Chroma of a 4:4:4 file is reconstructed at half the points per
/// block: that is the whole-picture decoder's chroma one scale down,
/// to rounding.
#[test]
fn chroma_of_444_is_the_next_scale_down() {
    let rgb = picture(90, 70, 4);
    for progressive in [false, true] {
        let opts = EncodeOptions::new()
            .with_quality(90)
            .with_chroma(ChromaSubsampling::Yuv444)
            .with_progressive(progressive);
        let jpeg = encode_rgb8(90, 70, &rgb, &opts).unwrap();
        for (scale, below) in [
            (Scale::Full, DecodeScale::Half),
            (Scale::Half, DecodeScale::Quarter),
            (Scale::Quarter, DecodeScale::Eighth),
        ] {
            let pic = stream(&jpeg, &Options::new(scale));
            let reference = whole(&jpeg, below);
            for (i, ours) in [(1, &pic.cb), (2, &pic.cr)] {
                let (w, h, want) = plane(&reference, i);
                assert_eq!((pic.cw, pic.ch), (w, h));
                let (psnr, worst) = compare(ours, &want);
                assert!(worst <= 1 && psnr >= 50.0, "{scale:?}: {psnr} dB, {worst}");
            }
        }
    }
}

/// Streams other encoders wrote (the committed fixtures): sequential
/// in one scan, in one scan per component and as luma then both chroma
/// components; progressive with spectral selection only and with up to
/// three successive-approximation passes, DC interleaved and not;
/// restart intervals; 4:4:4 … 4:1:1 and 4:4:0; grey; tiny pictures.
#[test]
fn foreign_streams_agree() {
    let mut seen = 0;
    let mut t = tally();
    for name in [
        "libjpeg/c411.jpg",
        "libjpeg/c420.jpg",
        "libjpeg/c420_prog.jpg",
        "libjpeg/c420_q10.jpg",
        "libjpeg/c420_q100.jpg",
        "libjpeg/c422.jpg",
        "libjpeg/c422_rst.jpg",
        "libjpeg/c440.jpg",
        "libjpeg/c444.jpg",
        "libjpeg/ff420.jpg",
        "libjpeg/ff422.jpg",
        "libjpeg/gray.jpg",
        "libjpeg/gray_noise_prog.jpg",
        "libjpeg/gray_noise_q100_444.jpg",
        "libjpeg/idct_blocks.jpg",
        "libjpeg/idct_dc_sweep.jpg",
        "libjpeg/tiny_2x2_1x1.jpg",
        "libjpeg/tiny_2x2_3x5.jpg",
        "libjpeg/tiny_2x2_9x9.jpg",
        "arith/huff_prog_rst.jpg",
        "arith/huff_gray.jpg",
        "arith/huff_1x1.jpg",
        "arith/huff_2x1.jpg",
        "arith/huff_2x2.jpg",
        "stream/pic_420.jpg",
        "stream/pic_420_y_then_cbcr.jpg",
        "stream/pic_420_three_scans.jpg",
        "stream/pic_420_prog_a.jpg",
        "stream/pic_422_prog_c_rst.jpg",
        "stream/pic_444_prog_b.jpg",
        "stream/pic_411_prog_a_rst.jpg",
        "stream/pic_440_prog_c.jpg",
        "stream/pic_grey_prog_g_rst.jpg",
        "stream/grey_1x1.jpg",
        "stream/grey_2x2.jpg",
        "stream/grey_2x2_rst.jpg",
        "stream/grey_4x1.jpg",
        "stream/grey_1x2_prog.jpg",
    ] {
        check(name, &fixture(name), &mut t);
        seen += 1;
    }
    assert_eq!(seen, 38);
    conclude(&t);
}

/// Local measurement, skipped unless `OXIDEAV_MJPEG_STREAM_CORPUS`
/// names a directory: every `.jpg` in it goes through [`check`]. The
/// README's foreign-stream count comes from this.
#[test]
fn corpus_of_foreign_streams() {
    let Ok(dir) = std::env::var("OXIDEAV_MJPEG_STREAM_CORPUS") else {
        return;
    };
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .expect("corpus directory")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "jpg"))
        .collect();
    names.sort();
    let (mut pass, mut failed) = (0, Vec::new());
    let mut t = tally();
    for path in &names {
        let jpeg = std::fs::read(path).unwrap();
        let tag = path.file_name().unwrap().to_string_lossy().into_owned();
        let mut local = tally();
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            check(&tag, &jpeg, &mut local);
        }))
        .is_ok();
        if ok {
            pass += 1;
            t.samples += local.samples;
            t.off_model += local.off_model;
            t.worst_psnr = t.worst_psnr.min(local.worst_psnr);
        } else {
            failed.push(tag);
        }
    }
    println!(
        "corpus: {pass} of {} streams agree at all four scales; {} of {} samples one level off the model; lowest luma PSNR {:.2} dB",
        names.len(),
        t.off_model,
        t.samples,
        t.worst_psnr
    );
    assert!(failed.is_empty(), "{} failed: {failed:?}", failed.len());
}

// ---------------------------------------------------------------------
// The core's own contracts
// ---------------------------------------------------------------------

fn sample_streams() -> Vec<(String, Vec<u8>)> {
    let rgb = picture(83, 59, 3);
    let mut out = Vec::new();
    for chroma in [
        ChromaSubsampling::Yuv420,
        ChromaSubsampling::Yuv444,
        ChromaSubsampling::Yuv422,
        ChromaSubsampling::GrayscaleOnly,
    ] {
        for progressive in [false, true] {
            let opts = EncodeOptions::new()
                .with_quality(80)
                .with_chroma(chroma)
                .with_progressive(progressive)
                .with_restart_interval(if progressive { 0 } else { 4 });
            out.push((
                format!("{chroma:?} prog={progressive}"),
                encode_rgb8(83, 59, &rgb, &opts).unwrap(),
            ));
        }
    }
    out.push(("c420_prog".into(), fixture("libjpeg/c420_prog.jpg")));
    for name in [
        "pic_420_y_then_cbcr",
        "pic_422_prog_c_rst",
        "pic_411_prog_a_rst",
        "pic_grey_prog_g_rst",
    ] {
        out.push((name.into(), fixture(&format!("stream/{name}.jpg"))));
    }
    out.push(("c422_rst".into(), fixture("libjpeg/c422_rst.jpg")));
    out
}

#[test]
fn output_does_not_depend_on_how_the_source_chunks() {
    for (tag, jpeg) in sample_streams() {
        for (scale, _) in SCALES {
            let options = Options::new(scale);
            let reference = stream(&jpeg, &options);
            for chunk in [1usize, 7, 512, 65536] {
                let (pic, _, result) = run(&jpeg, &options, chunk);
                assert_eq!(
                    result,
                    Ok(Outcome::Complete),
                    "{tag} {scale:?} chunk {chunk}"
                );
                assert_eq!(pic, reference, "{tag} {scale:?} chunk {chunk}");
            }
        }
    }
}

#[test]
fn memory_needed_is_exact() {
    for (tag, jpeg) in sample_streams() {
        let header = header_of(&jpeg);
        for options in [
            Options::new(Scale::Full),
            Options::new(Scale::Half),
            Options::new(Scale::Quarter),
            Options::new(Scale::Eighth),
            Options::dc_only(),
            Options::new(Scale::Quarter).with_ac_refinement(false),
        ] {
            let need = memory_needed(&header, &options);
            assert!(need > 0, "{tag}");
            // `run` decodes with exactly `need` bytes; one fewer is refused
            // before anything is delivered.
            let (_, _, result) = run(&jpeg, &options, 4096);
            assert_eq!(result, Ok(Outcome::Complete), "{tag} {options:?}");
            let mut short = vec![0u8; need - 1];
            let mut bands = 0;
            let result = Decoder::new(&jpeg[..]).decode(&options, &mut short, |_| {
                bands += 1;
                Flow::Continue
            });
            assert_eq!(result, Err(Error::WorkBufferTooSmall), "{tag} {options:?}");
            assert_eq!(bands, 0);
            // A larger buffer is fine too.
            let mut long = vec![0u8; need + 1000];
            let result = Decoder::new(&jpeg[..]).decode(&options, &mut long, |_| Flow::Continue);
            assert_eq!(result, Ok(Outcome::Complete), "{tag} {options:?}");
        }
    }
}

/// The amounts the README tabulates.
#[test]
fn memory_for_camera_pictures() {
    let rgb = picture(16, 16, 1);
    for (progressive, want_12, want_50) in [
        (
            false,
            [96_000usize, 24_000, 6_000, 1_500],
            [195_840usize, 48_960, 12_240, 3_060],
        ),
        (
            true,
            [38_448_000, 11_304_000, 4_518_000, 565_500],
            [159_585_120, 46_928_160, 18_763_920, 2_347_020],
        ),
    ] {
        let opts = EncodeOptions::new()
            .with_chroma(ChromaSubsampling::Yuv420)
            .with_progressive(progressive);
        let mut jpeg = encode_rgb8(16, 16, &rgb, &opts).unwrap();
        // Rewrite the frame header's size: only the header is read here.
        let sof = jpeg
            .windows(2)
            .position(|w| w[0] == 0xFF && matches!(w[1], 0xC0 | 0xC2))
            .unwrap();
        for ((w, h), want) in [((4000u16, 3000u16), want_12), ((8160, 6120), want_50)] {
            jpeg[sof + 5..sof + 7].copy_from_slice(&h.to_be_bytes());
            jpeg[sof + 7..sof + 9].copy_from_slice(&w.to_be_bytes());
            let header = header_of(&jpeg);
            assert_eq!((header.width(), header.height()), (w as u32, h as u32));
            let got = [Scale::Full, Scale::Half, Scale::Quarter, Scale::Eighth]
                .map(|s| memory_needed(&header, &Options::new(s)));
            assert_eq!(got, want, "{w}x{h} progressive {progressive}");
        }
    }
}

#[test]
fn the_callback_can_stop_the_decode() {
    for (tag, jpeg) in sample_streams() {
        let header = header_of(&jpeg);
        let options = Options::new(Scale::Half);
        let full = stream(&jpeg, &options);
        let mut work = vec![0u8; memory_needed(&header, &options)];
        let mut pic = blank(&header, Scale::Half);
        let mut calls = 0;
        let result = Decoder::new(&jpeg[..]).decode(&options, &mut work, |band| {
            collect(&mut pic, band);
            calls += 1;
            if calls == 2 {
                Flow::Stop
            } else {
                Flow::Continue
            }
        });
        assert_eq!(result, Ok(Outcome::Stopped), "{tag}");
        assert_eq!(calls, 2, "{tag}");
        assert!(pic.y.len() < full.y.len());
        assert_eq!(pic.y, full.y[..pic.y.len()], "{tag}");
    }
}

/// The decoder's own size is fixed and small: tables and read buffer.
#[test]
fn the_decoder_is_under_nine_kilobytes() {
    let size = std::mem::size_of::<Decoder<&[u8]>>();
    assert!((8000..9000).contains(&size), "{size}");
}

/// A decoder decodes once.
#[test]
fn a_second_decode_is_refused() {
    let (_, jpeg) = sample_streams().swap_remove(0);
    let options = Options::new(Scale::Eighth);
    let mut dec = Decoder::new(&jpeg[..]);
    let header = dec.read_header().unwrap();
    assert_eq!(dec.read_header(), Ok(header));
    let mut work = vec![0u8; memory_needed(&header, &options)];
    assert_eq!(
        dec.decode(&options, &mut work, |_| Flow::Continue),
        Ok(Outcome::Complete)
    );
    assert_eq!(
        dec.decode(&options, &mut work, |_| Flow::Continue),
        Err(Error::Finished)
    );
}

/// DC-only on a sequential file, and on a progressive file whose DC
/// scan has no successive approximation, is the 1/8 picture.
#[test]
fn dc_only_is_the_eighth_picture() {
    for (tag, jpeg) in sample_streams() {
        // (Not the fixtures whose DC scan is refined later.)
        if tag == "c420_prog" || tag.contains("_prog_") {
            continue;
        }
        let eighth = stream(&jpeg, &Options::new(Scale::Eighth));
        let dc = stream(&jpeg, &Options::dc_only());
        assert_eq!(dc, eighth, "{tag}");
    }
}

/// On a progressive file DC-only stops after the first DC scan: most
/// of the file is never pulled from the source, and the picture is the
/// 1/8 one short of the DC refinement.
#[test]
fn dc_only_reads_only_the_first_dc_scan() {
    let jpeg = fixture("libjpeg/c420_prog.jpg");
    let header = header_of(&jpeg);
    assert_eq!(header.process(), Process::Progressive);
    let options = Options::dc_only();
    let mut src = Chunked {
        data: &jpeg,
        pos: 0,
        chunk: 64,
    };
    let mut work = vec![0u8; memory_needed(&header, &options)];
    let mut pic = blank(&header, Scale::Eighth);
    let result = Decoder::new(&mut src).decode(&options, &mut work, |band| {
        collect(&mut pic, band);
        Flow::Continue
    });
    assert_eq!(result, Ok(Outcome::Complete));
    assert!(
        src.pos * 3 < jpeg.len(),
        "{} of {} bytes read",
        src.pos,
        jpeg.len()
    );
    let eighth = stream(&jpeg, &Options::new(Scale::Eighth));
    let (psnr, worst) = compare(&pic.y, &eighth.y);
    assert!(psnr >= 38.0 && worst <= 4, "{psnr} dB, {worst}");
    assert_ne!(pic.y, eighth.y, "the fixture refines its DC");
}

/// The preview pass of a progressive file: the whole picture once from
/// DC alone, flagged, then the same bands a plain decode gives.
#[test]
fn preview_pass_then_the_full_picture() {
    for (tag, jpeg) in sample_streams() {
        let header = header_of(&jpeg);
        for (scale, _) in SCALES {
            let plain = stream(&jpeg, &Options::new(scale));
            let (pic, pre, result) = run(&jpeg, &Options::new(scale).with_preview_pass(true), 300);
            assert_eq!(result, Ok(Outcome::Complete));
            assert_eq!(pic, plain, "{tag} {scale:?}");
            if header.process() != Process::Progressive {
                assert!(pre.y.is_empty(), "{tag}");
                continue;
            }
            assert_eq!(pre.y.len(), plain.y.len(), "{tag} {scale:?}");
            assert_eq!(pre.cb.len(), plain.cb.len(), "{tag} {scale:?}");
            // DC alone is a coarse picture of the same scene.
            let (psnr, _) = compare(&pre.y, &plain.y);
            assert!(psnr >= 15.0, "{tag} {scale:?}: {psnr}");
        }
    }
}

/// Without AC refinement the picture is coarser, never broken, and the
/// work buffer is smaller.
#[test]
fn skipping_ac_refinement_is_an_approximation() {
    let jpeg = fixture("libjpeg/c420_prog.jpg");
    let header = header_of(&jpeg);
    for scale in [Scale::Full, Scale::Half, Scale::Quarter] {
        let exact = Options::new(scale);
        let lean = exact.with_ac_refinement(false);
        assert!(memory_needed(&header, &lean) < memory_needed(&header, &exact));
        let a = stream(&jpeg, &exact);
        let b = stream(&jpeg, &lean);
        let (psnr, _) = compare(&a.y, &b.y);
        println!("no AC refinement at {scale:?}: {psnr:.2} dB");
        assert!(psnr >= 24.0, "{scale:?}: {psnr}");
        assert_ne!(a.y, b.y, "the fixture has AC refinement scans");
    }
    // At 1/8 nothing is saved and nothing changes.
    let eighth = Options::new(Scale::Eighth);
    assert_eq!(
        memory_needed(&header, &eighth.with_ac_refinement(false)),
        memory_needed(&header, &eighth)
    );
    assert_eq!(
        stream(&jpeg, &Options::new(Scale::Eighth)),
        stream(
            &jpeg,
            &Options::new(Scale::Eighth).with_ac_refinement(false)
        )
    );
}

// ---------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------

#[test]
fn header_reports_the_frame() {
    let rgb = picture(83, 59, 3);
    let opts = EncodeOptions::new()
        .with_chroma(ChromaSubsampling::Yuv422)
        .with_restart_interval(7);
    let jpeg = encode_rgb8(83, 59, &rgb, &opts).unwrap();
    let h = header_of(&jpeg);
    assert_eq!((h.width(), h.height()), (83, 59));
    assert_eq!(h.components(), 3);
    assert_eq!(h.process(), Process::Baseline);
    assert_eq!(h.restart_interval(), 7);
    assert_eq!(h.orientation(), 1);
    assert!(!h.needs_coefficient_store());
    let s = h.sampling(0).unwrap();
    assert_eq!((s.h, s.v), (2, 1));
    assert!(h.sampling(3).is_none());
    assert_eq!(h.scaled_size(Scale::Quarter), (21, 15));
    assert_eq!(h.chroma_size(Scale::Quarter), (11, 8));

    let jpeg = encode_rgb8(83, 59, &rgb, &opts.clone().with_progressive(true)).unwrap();
    let h = header_of(&jpeg);
    assert_eq!(h.process(), Process::Progressive);
    assert!(h.needs_coefficient_store());

    let grey = EncodeOptions::new().with_chroma(ChromaSubsampling::GrayscaleOnly);
    let h = header_of(&encode_rgb8(83, 59, &rgb, &grey).unwrap());
    assert_eq!(h.components(), 1);
    assert_eq!(h.chroma_size(Scale::Full), (0, 0));
}

/// An Exif `APP1` whose 0th IFD holds `entries` and sits `gap` bytes
/// after the TIFF header.
fn exif_segment(little: bool, gap: usize, entries: &[(u16, u16, u32, [u8; 4])]) -> Vec<u8> {
    let s = |v: u16| {
        if little {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    };
    let l = |v: u32| {
        if little {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    };
    let mut tiff = Vec::new();
    tiff.extend(if little { *b"II" } else { *b"MM" });
    tiff.extend(s(42));
    tiff.extend(l(8 + gap as u32));
    tiff.extend(std::iter::repeat_n(0xEE, gap));
    tiff.extend(s(entries.len() as u16));
    for &(tag, kind, count, value) in entries {
        tiff.extend(s(tag));
        tiff.extend(s(kind));
        tiff.extend(l(count));
        tiff.extend(value);
    }
    tiff.extend(l(0));
    let mut seg = vec![0xFF, 0xE1];
    seg.extend(((tiff.len() + 8) as u16).to_be_bytes());
    seg.extend(b"Exif\0\0");
    seg.extend(tiff);
    seg
}

fn with_segment(jpeg: &[u8], seg: &[u8]) -> Vec<u8> {
    let mut out = jpeg[..2].to_vec();
    out.extend(seg);
    out.extend(&jpeg[2..]);
    out
}

#[test]
fn exif_orientation_is_reported_in_both_byte_orders() {
    let rgb = picture(24, 16, 2);
    let jpeg = encode_rgb8(24, 16, &rgb, &EncodeOptions::new()).unwrap();
    let plain = stream(&jpeg, &Options::new(Scale::Full));
    for little in [true, false] {
        for value in 1u16..=8 {
            for gap in [0usize, 5, 300] {
                let v = if little {
                    [value as u8, 0, 0, 0]
                } else {
                    [0, value as u8, 0, 0]
                };
                // Tags in ascending order around Orientation (0x0112).
                let seg = exif_segment(
                    little,
                    gap,
                    &[
                        (0x010F, 2, 4, *b"abc\0"),
                        (0x0112, 3, 1, v),
                        (0x0128, 3, 1, v),
                    ],
                );
                let tagged = with_segment(&jpeg, &seg);
                let h = header_of(&tagged);
                assert_eq!(h.orientation() as u16, value, "little {little} gap {gap}");
                // Reported only: the samples are the file's own.
                assert_eq!(stream(&tagged, &Options::new(Scale::Full)), plain);
            }
        }
    }
    // Not an orientation: out of range, wrong type, wrong count, a
    // different tag, a segment that is not Exif, a truncated IFD.
    for seg in [
        exif_segment(true, 0, &[(0x0112, 3, 1, [9, 0, 0, 0])]),
        exif_segment(true, 0, &[(0x0112, 3, 1, [0, 0, 0, 0])]),
        exif_segment(true, 0, &[(0x0112, 4, 1, [6, 0, 0, 0])]),
        exif_segment(true, 0, &[(0x0112, 3, 2, [6, 0, 6, 0])]),
        exif_segment(false, 0, &[(0x0113, 3, 1, [0, 6, 0, 0])]),
        {
            let mut s = exif_segment(true, 0, &[(0x0112, 3, 1, [6, 0, 0, 0])]);
            s[4] = b'X';
            s
        },
        {
            let mut s = exif_segment(true, 0, &[(0x0112, 3, 1, [6, 0, 0, 0])]);
            s.truncate(4 + 6 + 8 + 2 + 6);
            let len = (s.len() - 2) as u16;
            s[2..4].copy_from_slice(&len.to_be_bytes());
            s
        },
    ] {
        let tagged = with_segment(&jpeg, &seg);
        assert_eq!(header_of(&tagged).orientation(), 1);
        assert_eq!(stream(&tagged, &Options::new(Scale::Full)), plain);
    }
}

#[test]
fn for_target_mirrors_the_whole_picture_decoder() {
    for coded in [
        (4000u32, 3000u32),
        (8160, 6120),
        (1280, 720),
        (17, 9),
        (1, 1),
    ] {
        for target in [
            (1280u32, 720u32),
            (640, 480),
            (1, 1),
            (5000, 5000),
            (500, 375),
        ] {
            let ours = Scale::for_target(coded.0, coded.1, target.0, target.1);
            let theirs = DecodeScale::for_target(coded.0, coded.1, target.0, target.1);
            assert_eq!(
                ours.denominator(),
                theirs.denominator(),
                "{coded:?} {target:?}"
            );
        }
    }
    assert_eq!(Scale::for_target(4000, 3000, 1280, 720), Scale::Half);
    assert_eq!(Scale::for_target(8160, 6120, 1280, 720), Scale::Quarter);
}

// ---------------------------------------------------------------------
// What is refused, and damaged input
// ---------------------------------------------------------------------

#[test]
fn out_of_scope_streams_are_unsupported() {
    for (name, want) in [
        ("arith/arith_gray.jpg", Unsupported::Arithmetic),
        ("stream/pic_420_arith.jpg", Unsupported::Arithmetic),
        ("arith/arith_prog_rst.jpg", Unsupported::Arithmetic),
        ("arith/huff_p12_2x2.jpg", Unsupported::Precision),
        ("arith/huff_cmyk.jpg", Unsupported::Components),
        ("libjpeg/own_cmyk.jpg", Unsupported::Components),
    ] {
        let jpeg = fixture(name);
        assert_eq!(
            Decoder::new(&jpeg[..]).read_header(),
            Err(Error::Unsupported(want)),
            "{name}"
        );
    }
    let rgb = picture(16, 16, 1);
    let lossless = encode_rgb8(16, 16, &rgb, &EncodeOptions::new().with_lossless(1)).unwrap();
    assert_eq!(
        Decoder::new(&lossless[..]).read_header(),
        Err(Error::Unsupported(Unsupported::Lossless))
    );
    // Adobe transform 0 on three components: RGB samples.
    let jpeg = encode_rgb8(16, 16, &rgb, &EncodeOptions::new()).unwrap();
    let mut adobe = vec![0xFF, 0xEE, 0, 14];
    adobe.extend(b"Adobe\0\x64\0\0\0\0\0");
    assert_eq!(
        Decoder::new(&with_segment(&jpeg, &adobe)[..]).read_header(),
        Err(Error::Unsupported(Unsupported::ColorTransform))
    );
    *adobe.last_mut().unwrap() = 1;
    assert!(
        Decoder::new(&with_segment(&jpeg, &adobe)[..])
            .read_header()
            .is_ok()
    );
    assert_eq!(
        Decoder::new(&b"not a jpeg"[..]).read_header(),
        Err(Error::Malformed)
    );
    assert_eq!(Decoder::new(&b""[..]).read_header(), Err(Error::Truncated));
}

/// Every prefix of a file: an error or a picture, never a panic; what
/// was delivered before the error is the start of the full picture.
#[test]
fn truncated_files_give_what_they_hold() {
    for (tag, jpeg) in sample_streams() {
        let options = Options::new(Scale::Half);
        let full = stream(&jpeg, &options);
        let progressive = header_of(&jpeg).process() == Process::Progressive;
        let buffered = header_of(&jpeg).needs_coefficient_store();
        let step = (jpeg.len() / 97).max(1);
        let mut cut = 0;
        while cut < jpeg.len() {
            let (pic, _, result) = run(&jpeg[..cut], &options, 4096);
            match result {
                Ok(Outcome::Complete) => {
                    // Only the EOI (and trailing padding) was missing.
                    assert!(!progressive || cut + 2 >= jpeg.len(), "{tag} cut {cut}");
                }
                Err(Error::Truncated) => {}
                other => panic!("{tag} cut {cut}: {other:?}"),
            }
            if !buffered && pic.w > 0 {
                // Bands before the one that met the cut are the
                // picture's own rows.
                let good = pic.y.len() - pic.last_rows * pic.w;
                assert_eq!(pic.y[..good], full.y[..good], "{tag} cut {cut}");
            }
            cut += step;
        }
    }
}

/// A progressive file cut inside a late scan still yields a picture
/// close to the full one.
#[test]
fn truncated_progressive_file_renders_its_scans() {
    let jpeg = fixture("libjpeg/c420_prog.jpg");
    let options = Options::new(Scale::Full);
    let full = stream(&jpeg, &options);
    let (pic, _, result) = run(&jpeg[..jpeg.len() * 3 / 4], &options, 4096);
    assert_eq!(result, Err(Error::Truncated));
    assert_eq!(pic.y.len(), full.y.len());
    let (psnr, _) = compare(&pic.y, &full.y);
    assert!(psnr >= 25.0, "{psnr}");
}

/// Random damage: any result, no panic, and every band still obeys the
/// band contract (`collect` asserts it).
#[test]
fn damaged_files_do_not_panic() {
    let mut s = 0x1234_5678u32;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    for (_, jpeg) in sample_streams() {
        for round in 0..150 {
            let mut bad = jpeg.clone();
            for _ in 0..1 + round % 4 {
                let at = next() as usize % bad.len();
                bad[at] = match next() % 4 {
                    0 => 0xFF,
                    1 => 0,
                    2 => bad[at] ^ (1 << (next() % 8)),
                    _ => next() as u8,
                };
            }
            for options in [
                Options::new(Scale::Full),
                Options::new(Scale::Quarter),
                Options::dc_only(),
                Options::new(Scale::Half).with_ac_refinement(false),
            ] {
                let mut dec = Decoder::new(&bad[..]);
                let Ok(header) = dec.read_header() else {
                    continue;
                };
                let need = memory_needed(&header, &options);
                if need > 1 << 24 {
                    continue;
                }
                let mut work = vec![0u8; need];
                let mut pic = blank(&header, options.scale());
                let _ = dec.decode(&options, &mut work, |band| {
                    collect(&mut pic, band);
                    Flow::Continue
                });
            }
        }
    }
}

/// A failing source surfaces as `Error::Source` with its own value.
#[test]
fn source_errors_are_passed_through() {
    struct Failing<'a>(&'a [u8], usize);
    impl ByteSource for Failing<'_> {
        type Error = u32;
        fn read(&mut self, buf: &mut [u8]) -> Result<usize, u32> {
            if self.1 == 0 {
                return Err(77);
            }
            let n = buf.len().min(self.1).min(self.0.len());
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            self.1 -= n;
            Ok(n)
        }
    }
    for (tag, jpeg) in sample_streams() {
        for budget in [0usize, 100, jpeg.len() / 2, jpeg.len() - 30] {
            let mut dec = Decoder::new(Failing(&jpeg, budget));
            let options = Options::new(Scale::Half);
            let result = match dec.read_header() {
                Err(e) => Err(e),
                Ok(header) => {
                    let mut work = vec![0u8; memory_needed(&header, &options)];
                    dec.decode(&options, &mut work, |_| Flow::Continue)
                }
            };
            assert_eq!(result, Err(Error::Source(77)), "{tag} budget {budget}");
        }
    }
}

/// `ReadSource` adapts any `std::io::Read`.
#[test]
fn read_source_adapts_std_readers() {
    use oxideav_mjpeg::stream::ReadSource;
    let (_, jpeg) = sample_streams().swap_remove(1);
    let options = Options::new(Scale::Quarter);
    let want = stream(&jpeg, &options);
    let mut dec = Decoder::new(ReadSource(std::io::Cursor::new(&jpeg)));
    let header = dec.read_header().unwrap();
    let mut work = vec![0u8; memory_needed(&header, &options)];
    let mut pic = blank(&header, Scale::Quarter);
    let result = dec.decode(&options, &mut work, |band| {
        collect(&mut pic, band);
        Flow::Continue
    });
    assert!(matches!(result, Ok(Outcome::Complete)));
    pic.last_rows = want.last_rows;
    assert_eq!(pic, want);
}
