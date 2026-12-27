//! Criterion benchmarks for the oxideav-mjpeg encode + decode hot paths.
//!
//! Round 209 (depth-mode benchmarks): the codec has accumulated
//! several distinct entropy / coefficient paths (baseline SOF0
//! Huffman + 8x8 DCT-II/IDCT, progressive SOF2 multi-scan, lossless
//! SOF3 per-sample predictor) and the encoder runs each block
//! through `forward_dct` → `quantise` → Huffman, while the decoder
//! runs Huffman → `dequantise` → `inverse_dct` per block. This bench
//! file is the A/B harness for those hot paths, organised so any
//! future tuning (SIMD-able coefficient scaling, predictor-loop
//! tightening, Huffman-table layout tweaks) has a self-contained
//! reproducible reference.
//!
//! Every fixture is built deterministically in-bench from an
//! xorshift32 seed plus cheap arithmetic gradients — no committed
//! payload files, no `docs/` reads, no external library calls — so
//! the numbers are reproducible against any future tweak. Matches
//! the shape of the flac / tta / tiff / huffyuv / pcx benches so
//! cross-codec numbers stay comparable.
//!
//! Scenarios:
//!
//!   - **baseline_encode_yuv420_256x256_q75** — the canonical JPEG
//!     encode workload: 256x256 4:2:0 YUV at quality 75. Exercises
//!     the full SOF0 path (forward DCT, AAN-style quantise, Huffman
//!     run-length encode, marker emission). Sets the baseline for
//!     the encoder's per-MCU throughput.
//!   - **baseline_encode_yuv444_64x64_q75** — small 4:4:4 fixture;
//!     useful for measuring per-call overhead (header emission,
//!     Huffman-table construction) against the per-block cost.
//!   - **baseline_decode_yuv420_256x256_q75** — the inverse: parse
//!     SOI/DQT/SOF0/DHT/SOS, Huffman-decode each block, dequantise,
//!     inverse-DCT, reassemble planes. Driven by the public
//!     `Decoder` trait so the bench tracks the same code path
//!     application callers exercise.
//!   - **progressive_encode_yuv420_64x64_q75** — SOF2 spectral-
//!     selection decomposition. Exercises the 7-SOS scan emission
//!     and the per-scan coefficient walk.
//!   - **lossless_encode_gray_pred1_256x256** — SOF3 grayscale
//!     encode with the simplest predictor (Ra / left). Measures
//!     the per-sample residual + Huffman-magnitude path without
//!     the 2-D predictor overhead.
//!   - **lossless_encode_gray_pred4_256x256** — SOF3 grayscale
//!     encode with predictor 4 (Ra + Rb − Rc), the most expensive
//!     2-D variant in T.81 Table H.1. A/B against `pred1` measures
//!     the predictor-loop cost.
//!
//! Round 410 (performance depth round) adds full decode-side coverage,
//! all driven through the public `Decoder` trait (the per-packet MJPEG
//! consumer path, including per-frame table build):
//!
//!   - **baseline_decode/{yuv420,yuv444,gray,restart8,rgb24}** — the
//!     sequential Huffman path across chroma layouts, the RSTn resync
//!     path, and the packed-RGB copy-out.
//!   - **progressive_decode/yuv420_256x256_q75** — SOF2 multi-scan
//!     coefficient accumulation + shared render.
//!   - **arith_decode/yuv420_256x256_q75** — SOF9 Annex D Q-coder
//!     entropy path.
//!   - **lossless_decode/gray_pred{1,4}_256x256** — SOF3 per-sample
//!     predictor + wide-magnitude Huffman decode.
//!
//! Run with:
//!     cargo bench -p oxideav-mjpeg --bench codec

// The benches drive the framework `Decoder` / `Encoder` adapters, so
// they exist only with the `registry` feature; without it the harness
// is an empty `main` so `--all-targets --no-default-features` builds.
#[cfg(feature = "registry")]
mod registry_benches {

    use criterion::{Criterion, Throughput, black_box, criterion_group};

    use oxideav_core::frame::VideoPlane;
    use oxideav_core::{
        CodecId, CodecParameters, Frame, Packet, PixelFormat, TimeBase, VideoFrame,
    };
    use oxideav_mjpeg::encoder::{
        encode_arith_jpeg_yuv, encode_jpeg, encode_jpeg_grayscale, encode_jpeg_progressive,
        encode_jpeg_rgb24, encode_jpeg_with_opts, encode_lossless_jpeg_grayscale,
    };
    use oxideav_mjpeg::registry::make_decoder;

    /// Decode a standalone JPEG through the public `Decoder` trait — the same
    /// per-packet path MJPEG stream consumers run. Returns the frame so the
    /// caller can black-box it.
    fn decode_once(params: &CodecParameters, jpeg: &[u8]) -> Frame {
        let mut dec = make_decoder(params).expect("make_decoder");
        let pkt = Packet::new(0, TimeBase::new(1, 25), jpeg.to_vec());
        dec.send_packet(&pkt).expect("send_packet");
        dec.receive_frame().expect("receive_frame")
    }

    fn video_params(w: u32, h: u32) -> CodecParameters {
        let mut params = CodecParameters::video(CodecId::new("mjpeg"));
        params.width = Some(w);
        params.height = Some(h);
        params
    }

    // ---- deterministic fixtures -------------------------------------------

    /// xorshift32 — same shape as the flac/tta/tiff benches so
    /// cross-codec numbers stay comparable.
    fn xorshift32(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    /// Build a (width, height) 4:2:0 / 4:2:2 / 4:4:4 YUV frame whose
    /// luma is a gentle gradient + low-amplitude noise (closer to a
    /// natural image than pure random; the entropy coder gets meaningful
    /// run-length opportunities). Chroma planes carry slow ramps so the
    /// DC predictor sees realistic deltas. Strides are tight (= plane
    /// width).
    fn make_natural_frame(w: u32, h: u32, pix: PixelFormat) -> VideoFrame {
        let (cw, ch): (u32, u32) = match pix {
            PixelFormat::Yuv444P => (w, h),
            PixelFormat::Yuv422P => (w.div_ceil(2), h),
            PixelFormat::Yuv420P => (w.div_ceil(2), h.div_ceil(2)),
            _ => panic!("unsupported pixel format in bench fixture"),
        };
        let y_stride = w as usize;
        let mut y = vec![0u8; y_stride * h as usize];
        let mut rng = 0xA5A5_5A5Au32;
        for j in 0..h as usize {
            for i in 0..w as usize {
                // Gradient + horizontal triangle + small noise jitter.
                let base = ((i + j) as i32) & 0xFF;
                let phase = (i as i32) & 31;
                let tri = if phase < 16 { phase } else { 31 - phase };
                let noise = (xorshift32(&mut rng) & 0x07) as i32 - 4;
                let val = (base + tri + noise).clamp(0, 255) as u8;
                y[j * y_stride + i] = val;
            }
        }
        let cb_stride = cw as usize;
        let cr_stride = cw as usize;
        let mut cb = vec![0u8; cb_stride * ch as usize];
        let mut cr = vec![0u8; cr_stride * ch as usize];
        for j in 0..ch as usize {
            for i in 0..cw as usize {
                let cb_v = 128 + ((i as i32) - (cw as i32) / 2) / 4;
                let cr_v = 128 + ((j as i32) - (ch as i32) / 2) / 4;
                cb[j * cb_stride + i] = cb_v.clamp(0, 255) as u8;
                cr[j * cr_stride + i] = cr_v.clamp(0, 255) as u8;
            }
        }
        VideoFrame {
            pts: Some(0),
            planes: vec![
                VideoPlane {
                    stride: y_stride,
                    data: y,
                },
                VideoPlane {
                    stride: cb_stride,
                    data: cb,
                },
                VideoPlane {
                    stride: cr_stride,
                    data: cr,
                },
            ],
        }
    }

    /// Build a width*height 8-bit grayscale buffer that's a gentle
    /// gradient plus a low-amplitude horizontal sinusoid; tight stride
    /// (= width). The predictor-loop bench needs spatial correlation to
    /// produce small residuals — pure random input would degenerate the
    /// per-sample magnitude category to its worst case and stop measuring
    /// the predictor.
    fn make_natural_grayscale(w: u32, h: u32) -> Vec<u8> {
        let mut out = vec![0u8; (w as usize) * (h as usize)];
        let mut rng = 0x1234_ABCDu32;
        for j in 0..h as usize {
            for i in 0..w as usize {
                let base = ((i + j) as i32) & 0xFF;
                let phase = (i as i32) & 31;
                let tri = if phase < 16 { phase } else { 31 - phase };
                let noise = (xorshift32(&mut rng) & 0x07) as i32 - 4;
                let val = (base + tri + noise).clamp(0, 255) as u8;
                out[j * (w as usize) + i] = val;
            }
        }
        out
    }

    // ---- benches: baseline encode -----------------------------------------

    fn bench_baseline_encode(c: &mut Criterion) {
        let mut group = c.benchmark_group("baseline_encode");

        let (w, h) = (256u32, 256u32);
        let frame_420 = make_natural_frame(w, h, PixelFormat::Yuv420P);
        let pixels = (w as u64) * (h as u64);
        group.throughput(Throughput::Elements(pixels));
        group.bench_function("yuv420_256x256_q75", |b| {
            b.iter(|| {
                let out = encode_jpeg(
                    black_box(&frame_420),
                    black_box(w),
                    black_box(h),
                    black_box(PixelFormat::Yuv420P),
                    black_box(75),
                )
                .expect("baseline 4:2:0 encode");
                black_box(out);
            })
        });

        let (w_s, h_s) = (64u32, 64u32);
        let frame_444 = make_natural_frame(w_s, h_s, PixelFormat::Yuv444P);
        group.throughput(Throughput::Elements((w_s as u64) * (h_s as u64)));
        group.bench_function("yuv444_64x64_q75", |b| {
            b.iter(|| {
                let out = encode_jpeg(
                    black_box(&frame_444),
                    black_box(w_s),
                    black_box(h_s),
                    black_box(PixelFormat::Yuv444P),
                    black_box(75),
                )
                .expect("baseline 4:4:4 encode");
                black_box(out);
            })
        });

        group.finish();
    }

    // ---- benches: baseline decode -----------------------------------------

    fn bench_baseline_decode(c: &mut Criterion) {
        let mut group = c.benchmark_group("baseline_decode");

        let (w, h) = (256u32, 256u32);
        let pixels = (w as u64) * (h as u64);
        let params = video_params(w, h);

        // 4:2:0 — canonical decode workload (interleaved single-scan SOF0:
        // BitReader + Huffman + dequant + IDCT + planar copy-out).
        let frame_420 = make_natural_frame(w, h, PixelFormat::Yuv420P);
        let jpeg_420 = encode_jpeg(&frame_420, w, h, PixelFormat::Yuv420P, 75)
            .expect("baseline 4:2:0 encode for decode bench");
        group.throughput(Throughput::Elements(pixels));
        group.bench_function("yuv420_256x256_q75", |b| {
            b.iter(|| {
                let frame = decode_once(black_box(&params), black_box(&jpeg_420));
                if let Frame::Video(vf) = &frame {
                    black_box(vf.planes.len());
                }
                black_box(frame);
            })
        });

        // 4:4:4 — 3x the chroma block count of 4:2:0 at the same picture size;
        // isolates the per-block cost from the luma/chroma mix.
        let frame_444 = make_natural_frame(w, h, PixelFormat::Yuv444P);
        let jpeg_444 = encode_jpeg(&frame_444, w, h, PixelFormat::Yuv444P, 75)
            .expect("baseline 4:4:4 encode for decode bench");
        group.throughput(Throughput::Elements(pixels));
        group.bench_function("yuv444_256x256_q75", |b| {
            b.iter(|| {
                black_box(decode_once(black_box(&params), black_box(&jpeg_444)));
            })
        });

        // Grayscale — pure luma path: no chroma blocks, no MCU interleave.
        let gray = make_natural_grayscale(w, h);
        let jpeg_gray = encode_jpeg_grayscale(w, h, &gray, w as usize, 75)
            .expect("grayscale encode for decode bench");
        group.throughput(Throughput::Elements(pixels));
        group.bench_function("gray_256x256_q75", |b| {
            b.iter(|| {
                black_box(decode_once(black_box(&params), black_box(&jpeg_gray)));
            })
        });

        // Restart markers every 8 MCUs — exercises the RSTn resync path
        // (bit-buffer reset + DC predictor reseed) on top of the 4:2:0 load.
        let jpeg_rst = encode_jpeg_with_opts(&frame_420, w, h, PixelFormat::Yuv420P, 75, 8)
            .expect("restart-interval encode for decode bench");
        group.throughput(Throughput::Elements(pixels));
        group.bench_function("restart8_yuv420_256x256_q75", |b| {
            b.iter(|| {
                black_box(decode_once(black_box(&params), black_box(&jpeg_rst)));
            })
        });

        // RGB24 (Adobe transform=0, H=V=1) — packed-RGB copy-out instead of
        // planar; measures the interleave loop in render_from_coefs.
        let (wr, hr) = (128u32, 128u32);
        let mut rgb = vec![0u8; (wr * hr * 3) as usize];
        let rp = make_natural_grayscale(wr, hr);
        let gp = make_natural_grayscale(hr, wr);
        for k in 0..(wr * hr) as usize {
            rgb[k * 3] = rp[k];
            rgb[k * 3 + 1] = gp[k];
            rgb[k * 3 + 2] = rp[k].wrapping_add(gp[k]);
        }
        let jpeg_rgb =
            encode_jpeg_rgb24(wr, hr, &rgb, (wr * 3) as usize, 75).expect("rgb24 encode for bench");
        let params_rgb = video_params(wr, hr);
        group.throughput(Throughput::Elements((wr as u64) * (hr as u64)));
        group.bench_function("rgb24_128x128_q75", |b| {
            b.iter(|| {
                black_box(decode_once(black_box(&params_rgb), black_box(&jpeg_rgb)));
            })
        });

        group.finish();
    }

    // ---- benches: progressive + arithmetic + lossless decode ---------------

    fn bench_progressive_decode(c: &mut Criterion) {
        let mut group = c.benchmark_group("progressive_decode");

        let (w, h) = (256u32, 256u32);
        let frame = make_natural_frame(w, h, PixelFormat::Yuv420P);
        let jpeg = encode_jpeg_progressive(&frame, w, h, PixelFormat::Yuv420P, 75)
            .expect("progressive encode for decode bench");
        let params = video_params(w, h);
        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        group.bench_function("yuv420_256x256_q75", |b| {
            b.iter(|| {
                black_box(decode_once(black_box(&params), black_box(&jpeg)));
            })
        });

        group.finish();
    }

    fn bench_arith_decode(c: &mut Criterion) {
        let mut group = c.benchmark_group("arith_decode");

        let (w, h) = (256u32, 256u32);
        let frame = make_natural_frame(w, h, PixelFormat::Yuv420P);
        let jpeg = encode_arith_jpeg_yuv(&frame, w, h, PixelFormat::Yuv420P, 75, 0)
            .expect("arithmetic encode for decode bench");
        let params = video_params(w, h);
        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        group.bench_function("yuv420_256x256_q75", |b| {
            b.iter(|| {
                black_box(decode_once(black_box(&params), black_box(&jpeg)));
            })
        });

        group.finish();
    }

    fn bench_lossless_decode(c: &mut Criterion) {
        let mut group = c.benchmark_group("lossless_decode");

        let (w, h) = (256u32, 256u32);
        let samples = make_natural_grayscale(w, h);
        let params = video_params(w, h);
        group.throughput(Throughput::Elements((w as u64) * (h as u64)));

        for predictor in [1u8, 4u8] {
            let jpeg = encode_lossless_jpeg_grayscale(w, h, &samples, w as usize, 8, predictor)
                .expect("lossless encode for decode bench");
            let label = match predictor {
                1 => "gray_pred1_256x256",
                4 => "gray_pred4_256x256",
                _ => unreachable!(),
            };
            group.bench_function(label, |b| {
                b.iter(|| {
                    black_box(decode_once(black_box(&params), black_box(&jpeg)));
                })
            });
        }

        group.finish();
    }

    // ---- benches: progressive encode --------------------------------------

    fn bench_progressive_encode(c: &mut Criterion) {
        let mut group = c.benchmark_group("progressive_encode");

        let (w, h) = (64u32, 64u32);
        let frame = make_natural_frame(w, h, PixelFormat::Yuv420P);
        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        group.bench_function("yuv420_64x64_q75", |b| {
            b.iter(|| {
                let out = encode_jpeg_progressive(
                    black_box(&frame),
                    black_box(w),
                    black_box(h),
                    black_box(PixelFormat::Yuv420P),
                    black_box(75),
                )
                .expect("progressive encode");
                black_box(out);
            })
        });

        group.finish();
    }

    // ---- benches: lossless encode (predictor A/B) -------------------------

    fn bench_lossless_encode(c: &mut Criterion) {
        let mut group = c.benchmark_group("lossless_encode");

        let (w, h) = (256u32, 256u32);
        let samples = make_natural_grayscale(w, h);
        let stride = w as usize;
        let pixels = (w as u64) * (h as u64);
        group.throughput(Throughput::Elements(pixels));

        for predictor in [1u8, 4u8] {
            let label = match predictor {
                1 => "gray_pred1_256x256",
                4 => "gray_pred4_256x256",
                _ => unreachable!(),
            };
            group.bench_function(label, |b| {
                b.iter(|| {
                    let out = encode_lossless_jpeg_grayscale(
                        black_box(w),
                        black_box(h),
                        black_box(&samples),
                        black_box(stride),
                        black_box(8),
                        black_box(predictor),
                    )
                    .expect("lossless grayscale encode");
                    black_box(out);
                })
            });
        }

        group.finish();
    }

    /// Standalone RGB decode, default reconstruction vs the opt-in
    /// reference-compatible one (integer IDCT, triangular chroma,
    /// fixed-point YCbCr; #19) on the same 4:2:0 stream.
    fn bench_reference_compat_decode(c: &mut Criterion) {
        let mut group = c.benchmark_group("rgb_decode");
        let (w, h) = (256u32, 256u32);
        let frame = make_natural_frame(w, h, PixelFormat::Yuv420P);
        let jpeg = encode_jpeg(&frame, w, h, PixelFormat::Yuv420P, 75)
            .expect("baseline 4:2:0 encode for the RGB decode bench");
        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        for (label, opts) in [
            (
                "yuv420_256x256_q75_default",
                oxideav_mjpeg::DecodeOptions::new(),
            ),
            (
                "yuv420_256x256_q75_reference_compat",
                oxideav_mjpeg::DecodeOptions::new().with_reference_compat(true),
            ),
        ] {
            group.bench_function(label, |b| {
                b.iter(|| {
                    black_box(
                        oxideav_mjpeg::decode_rgb8_with(black_box(&jpeg), black_box(&opts))
                            .expect("decode"),
                    );
                })
            });
        }
        group.finish();
    }

    /// A 1600 × 1200 picture with smooth areas, texture and noise
    /// (multi-octave value noise per channel), as packed RGB.
    fn make_full_size_rgb(w: usize, h: usize) -> Vec<u8> {
        fn lattice(seed: u32, x: i32, y: i32) -> f32 {
            let mut v =
                seed ^ (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
            v ^= v >> 15;
            v = v.wrapping_mul(0x2C1B_3C6D);
            v ^= v >> 12;
            (v & 0xFFFF) as f32 / 65535.0
        }
        fn smooth(seed: u32, x: f32, y: f32) -> f32 {
            let (xi, yi) = (x.floor(), y.floor());
            let (fx, fy) = (x - xi, y - yi);
            let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
            let (xi, yi) = (xi as i32, yi as i32);
            let (a, b) = (lattice(seed, xi, yi), lattice(seed, xi + 1, yi));
            let (c, d) = (lattice(seed, xi, yi + 1), lattice(seed, xi + 1, yi + 1));
            a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy
        }
        fn octaves(seed: u32, x: f32, y: f32, n: u32) -> f32 {
            let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
            for o in 0..n {
                sum += amp * smooth(seed + o, x * freq, y * freq);
                norm += amp;
                amp *= 0.66;
                freq *= 2.0;
            }
            sum / norm
        }
        let mut out = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32 / 300.0, y as f32 / 300.0);
                let base = (octaves(1, fx, fy, 9) - 0.5) * 1.6 + 0.5;
                let r = base + (octaves(100, fx * 0.5, fy * 0.5, 6) - 0.5) * 0.6;
                let b = base + (octaves(200, fx * 0.5, fy * 0.5, 6) - 0.5) * 0.6;
                for (c, v) in [r, base, b].into_iter().enumerate() {
                    out[(y * w + x) * 3 + c] = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
        }
        out
    }

    /// Full-size pictures through the standalone API: `encode_rgb8` at
    /// quality 85 (defaults, and typical tables + nearest levels) and
    /// `decode` / `decode_rgb8` of the default stream, serial and on
    /// four workers.
    fn bench_full_size(c: &mut Criterion) {
        use oxideav_mjpeg::image::Plane;
        use oxideav_mjpeg::{
            ChromaSubsampling, ChromaUpsampling, DecodeOptions, DecodeScale, EncodeOptions,
            JpegImage, MjpegPixelFormat, PackedLayout, Quantisation,
        };
        let mut group = c.benchmark_group("full_size");
        group.sample_size(20);
        let (w, h) = (1600u32, 1200u32);
        let rgb = make_full_size_rgb(w as usize, h as usize);
        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        for (name, chroma) in [
            ("420", ChromaSubsampling::Yuv420),
            ("422", ChromaSubsampling::Yuv422),
            ("444", ChromaSubsampling::Yuv444),
        ] {
            let base = EncodeOptions::new().with_quality(85).with_chroma(chroma);
            let fast = base
                .clone()
                .with_optimal_tables(false)
                .with_quantisation(Quantisation::Nearest);
            for (label, opts) in [
                ("default", base.clone()),
                ("default_threads4", base.clone().with_threads(4)),
                ("typical_nearest", fast),
                ("progressive", base.clone().with_progressive(true)),
            ] {
                group.bench_function(format!("encode_rgb8_1600x1200_q85_{name}_{label}"), |b| {
                    b.iter(|| {
                        black_box(
                            oxideav_mjpeg::encode_rgb8(w, h, black_box(&rgb), &opts)
                                .expect("encode"),
                        );
                    })
                });
            }
            for (pname, progressive) in [("baseline", false), ("progressive", true)] {
                let jpeg = oxideav_mjpeg::encode_rgb8(
                    w,
                    h,
                    &rgb,
                    &base.clone().with_progressive(progressive),
                )
                .expect("encode for the decode bench");
                group.bench_function(format!("decode_1600x1200_{name}_{pname}"), |b| {
                    b.iter(|| black_box(oxideav_mjpeg::decode(black_box(&jpeg)).expect("decode")))
                });
                for (tname, threads) in [("", 1usize), ("_threads4", 4)] {
                    let opts = DecodeOptions::new().with_threads(threads);
                    group.bench_function(
                        format!("decode_rgb8_1600x1200_{name}_{pname}{tname}"),
                        |b| {
                            b.iter(|| {
                                black_box(
                                    oxideav_mjpeg::decode_rgb8_with(black_box(&jpeg), &opts)
                                        .expect("decode"),
                                )
                            })
                        },
                    );
                }
            }
        }
        // The cheapest conversion of a subsampled stream, and a grey
        // picture (no colour conversion at all).
        let jpeg = oxideav_mjpeg::encode_rgb8(
            w,
            h,
            &rgb,
            &EncodeOptions::new()
                .with_quality(85)
                .with_chroma(ChromaSubsampling::Yuv420),
        )
        .expect("encode for the decode bench");
        // The opt-in chroma reconstructions (the default, luma-guided,
        // is `decode_rgb8_1600x1200_420_baseline` above).
        for (uname, upsampling) in [
            ("replicate", ChromaUpsampling::Replicate),
            ("triangular", ChromaUpsampling::Triangular),
            ("linear", ChromaUpsampling::Linear),
        ] {
            let opts = DecodeOptions::new().with_upsampling(upsampling);
            group.bench_function(format!("decode_rgb8_1600x1200_420_baseline_{uname}"), |b| {
                b.iter(|| {
                    black_box(
                        oxideav_mjpeg::decode_rgb8_with(black_box(&jpeg), &opts).expect("decode"),
                    )
                })
            });
        }
        // Straight into a caller's BGRA buffer with a padded stride.
        let stride = w as usize * 4 + 64;
        let mut frame = vec![0u8; stride * h as usize];
        for (uname, upsampling) in [
            ("guided", ChromaUpsampling::LumaGuided),
            ("linear", ChromaUpsampling::Linear),
        ] {
            let opts = DecodeOptions::new().with_upsampling(upsampling);
            group.bench_function(format!("decode_bgra8_into_1600x1200_420_{uname}"), |b| {
                b.iter(|| {
                    oxideav_mjpeg::decode_packed_into(
                        black_box(&jpeg),
                        &opts,
                        PackedLayout::Bgra8,
                        &mut frame,
                        stride,
                    )
                    .expect("decode");
                    black_box(&frame);
                })
            });
        }
        // Reduced-size decode of the same stream, and its progressive
        // coding reconstructed on four workers.
        for (sname, scale) in [
            ("half", DecodeScale::Half),
            ("quarter", DecodeScale::Quarter),
            ("eighth", DecodeScale::Eighth),
        ] {
            let opts = DecodeOptions::new().with_scale(scale);
            group.bench_function(format!("decode_rgb8_1600x1200_420_baseline_{sname}"), |b| {
                b.iter(|| {
                    black_box(
                        oxideav_mjpeg::decode_rgb8_with(black_box(&jpeg), &opts).expect("decode"),
                    )
                })
            });
        }
        let luma: Vec<u8> = rgb.as_chunks::<3>().0.iter().map(|p| p[1]).collect();
        let grey = JpegImage::new(
            w,
            h,
            MjpegPixelFormat::Gray8,
            vec![Plane::new(w as usize, luma)],
        )
        .expect("grey image");
        for (pname, progressive) in [("baseline", false), ("progressive", true)] {
            let opts = EncodeOptions::new()
                .with_quality(85)
                .with_progressive(progressive);
            let jpeg = oxideav_mjpeg::encode(&grey, &opts).expect("encode grey");
            group.bench_function(format!("decode_1600x1200_grey_{pname}"), |b| {
                b.iter(|| black_box(oxideav_mjpeg::decode(black_box(&jpeg)).expect("decode")))
            });
            group.bench_function(format!("decode_rgb8_1600x1200_grey_{pname}"), |b| {
                b.iter(|| black_box(oxideav_mjpeg::decode_rgb8(black_box(&jpeg)).expect("decode")))
            });
        }
        group.finish();
    }

    /// Coefficient level on a 1600 × 1200 4:2:0 picture at quality 85:
    /// reading the record of a baseline stream, writing it back under
    /// every entropy coding and scan structure (the stream sizes are
    /// printed once), and decoding the successive-approximation
    /// progression.
    fn bench_coefficient_transcode(c: &mut Criterion) {
        use oxideav_mjpeg::{
            ChromaSubsampling, EncodeOptions, HuffmanTables, ScanScript, StreamLayout,
            encode_coefficients, read_coefficients,
        };
        let mut group = c.benchmark_group("coefficients");
        group.sample_size(20);
        let (w, h) = (1600u32, 1200u32);
        let rgb = make_full_size_rgb(w as usize, h as usize);
        group.throughput(Throughput::Elements((w as u64) * (h as u64)));
        let jpeg = oxideav_mjpeg::encode_rgb8(
            w,
            h,
            &rgb,
            &EncodeOptions::new()
                .with_quality(85)
                .with_chroma(ChromaSubsampling::Yuv420),
        )
        .expect("encode");
        group.bench_function("read_1600x1200_420_baseline", |b| {
            b.iter(|| black_box(read_coefficients(black_box(&jpeg)).expect("read")))
        });
        let coefs = read_coefficients(&jpeg).expect("read");
        let seq = EncodeOptions::new();
        let prog = EncodeOptions::new().with_progressive(true);
        let successive = prog
            .clone()
            .with_scans(Some(ScanScript::successive_ycbcr()));
        let mut successive_stream = Vec::new();
        for (label, opts) in [
            (
                "sequential_typical",
                seq.clone().with_tables(HuffmanTables::Typical),
            ),
            ("sequential_optimal", seq.clone()),
            ("sequential_arithmetic", seq.clone().with_arithmetic(true)),
            ("progressive_builtin", prog.clone()),
            (
                "progressive_spectral_runs",
                prog.clone().with_scans(Some(ScanScript::spectral(3))),
            ),
            ("progressive_successive", successive.clone()),
            (
                "progressive_successive_per_scan",
                successive.clone().with_tables(HuffmanTables::PerScan),
            ),
            (
                "progressive_libjpeg_layout",
                prog.clone().with_layout(StreamLayout::LibjpegCompatible),
            ),
            (
                "progressive_successive_arithmetic",
                successive.clone().with_arithmetic(true),
            ),
        ] {
            let out = encode_coefficients(&coefs, &opts).expect("write");
            eprintln!("coefficients/write_{label}: {} bytes", out.len());
            if label == "progressive_successive_per_scan" {
                successive_stream = out;
            }
            group.bench_function(format!("write_{label}"), |b| {
                b.iter(|| black_box(encode_coefficients(black_box(&coefs), &opts).expect("write")))
            });
        }
        group.bench_function("decode_1600x1200_420_successive", |b| {
            b.iter(|| {
                black_box(oxideav_mjpeg::decode(black_box(&successive_stream)).expect("decode"))
            })
        });
        group.finish();
    }

    criterion_group!(
        benches,
        bench_full_size,
        bench_coefficient_transcode,
        bench_reference_compat_decode,
        bench_baseline_encode,
        bench_baseline_decode,
        bench_progressive_decode,
        bench_arith_decode,
        bench_lossless_decode,
        bench_progressive_encode,
        bench_lossless_encode,
    );
}

#[cfg(feature = "registry")]
criterion::criterion_main!(registry_benches::benches);

#[cfg(not(feature = "registry"))]
fn main() {}
