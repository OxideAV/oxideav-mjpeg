//! Times the streaming core (`oxideav_mjpeg::stream`) against the
//! whole-picture decoder on one file, at every scale.
//!
//! ```sh
//! cargo run --release --example stream_bench -- photo.jpg [repeats] [case]
//! ```
//!
//! Each figure is the fastest of `repeats` (default 15) decodes of the
//! file held in memory, in milliseconds and in milliseconds per coded
//! megapixel (`case`, e.g. `1/4`, limits the run to the rows whose name
//! contains it) — CPU time of the calling thread where the platform has a
//! thread clock (Linux, macOS), elapsed time elsewhere, so other load
//! on the machine does not count. The streaming core's bands are
//! looked at, not stored, so its time is decode time alone; the
//! whole-picture decoder returns its planes.

#[allow(unused_imports)]
use std::time::Instant;

use oxideav_mjpeg::stream::{Decoder, Flow, Options, Scale, memory_needed};
use oxideav_mjpeg::{DecodeOptions, DecodeScale, decode_with};

/// Milliseconds on a clock that advances only while this thread runs.
#[cfg(all(
    any(target_os = "linux", target_os = "macos"),
    target_pointer_width = "64"
))]
fn now_ms() -> f64 {
    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
    }
    // CLOCK_THREAD_CPUTIME_ID.
    let clock = if cfg!(target_os = "macos") { 16 } else { 3 };
    let mut ts = Timespec { sec: 0, nsec: 0 };
    // SAFETY: `ts` is a valid `struct timespec` for the 64-bit ABI.
    let status = unsafe { clock_gettime(clock, &mut ts) };
    assert_eq!(status, 0, "clock_gettime");
    ts.sec as f64 * 1e3 + ts.nsec as f64 / 1e6
}

#[cfg(not(all(
    any(target_os = "linux", target_os = "macos"),
    target_pointer_width = "64"
)))]
fn now_ms() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
}

fn best(repeats: usize, mut run: impl FnMut()) -> f64 {
    (0..repeats)
        .map(|_| {
            let t = now_ms();
            run();
            now_ms() - t
        })
        .fold(f64::INFINITY, f64::min)
}

fn options_are_exact(name: &str) -> bool {
    !name.contains("no AC refinement")
}

/// The luma plane of a decode, rows packed.
fn luma(jpeg: &[u8], options: &Options) -> Vec<u8> {
    let mut decoder = Decoder::new(jpeg);
    let header = decoder.read_header().expect("header");
    let mut work = vec![0u8; memory_needed(&header, options)];
    let mut out = Vec::new();
    decoder
        .decode(options, &mut work, |band| {
            for row in 0..band.rows as usize {
                out.extend_from_slice(&band.y[row * band.y_stride..][..band.width as usize]);
            }
            Flow::Continue
        })
        .expect("stream decode");
    out
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let sq: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x as i64 - y as i64).pow(2) as u64)
        .sum();
    10.0 * (255.0 * 255.0 * a.len() as f64 / sq.max(1) as f64).log10()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .expect("usage: stream_bench <file.jpg> [repeats] [case]");
    let repeats: usize = args.next().map_or(15, |s| s.parse().expect("repeats"));
    let only = args.next();
    let jpeg = std::fs::read(&path).expect("read file");

    let header = Decoder::new(&jpeg[..]).read_header().expect("header");
    let megapixels = header.width() as f64 * header.height() as f64 / 1e6;
    println!(
        "{path}: {} x {}, {:?}, {} bytes, {megapixels:.2} MP",
        header.width(),
        header.height(),
        header.process(),
        jpeg.len()
    );
    println!(
        "{:<22} {:>10} {:>9} {:>12}   {:>10} {:>9}",
        "", "stream ms", "ms/MP", "work bytes", "whole ms", "ms/MP"
    );

    let mut checksum = 0u64;
    let cases = [
        ("1/1", Options::new(Scale::Full), Some(DecodeScale::Full)),
        ("1/2", Options::new(Scale::Half), Some(DecodeScale::Half)),
        (
            "1/4",
            Options::new(Scale::Quarter),
            Some(DecodeScale::Quarter),
        ),
        (
            "1/8",
            Options::new(Scale::Eighth),
            Some(DecodeScale::Eighth),
        ),
        ("DC only", Options::dc_only(), None),
        (
            "1/2, no AC refinement",
            Options::new(Scale::Half).with_ac_refinement(false),
            None,
        ),
        (
            "1/4, no AC refinement",
            Options::new(Scale::Quarter).with_ac_refinement(false),
            None,
        ),
    ];
    for (name, options, whole_scale) in cases {
        if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
            continue;
        }
        let need = memory_needed(&header, &options);
        let mut work = vec![0u8; need];
        let stream_ms = best(repeats, || {
            let mut decoder = Decoder::new(&jpeg[..]);
            decoder
                .decode(&options, &mut work, |band| {
                    checksum += band.y[0] as u64 + band.y[band.y.len() - 1] as u64;
                    Flow::Continue
                })
                .expect("stream decode");
        });
        print!(
            "{name:<22} {stream_ms:>10.1} {:>9.2} {need:>12}",
            stream_ms / megapixels
        );
        if !options_are_exact(name) {
            // How far the approximation is from the exact decode.
            let exact = luma(&jpeg, &Options::new(options.scale()));
            let approx = luma(&jpeg, &options);
            if exact == approx {
                print!("   identical to the exact decode");
            } else {
                print!(
                    "   luma PSNR {:.2} dB against the exact decode",
                    psnr(&exact, &approx)
                );
            }
        }
        if let Some(scale) = whole_scale {
            let opts = DecodeOptions::new()
                .with_scale(scale)
                .with_max_pixels(None)
                .with_max_bytes(None);
            if decode_with(&jpeg, &opts).is_ok() {
                let whole_ms = best(repeats, || {
                    let img = decode_with(&jpeg, &opts).expect("whole decode");
                    checksum += img.planes[0].data[0] as u64;
                });
                print!("   {whole_ms:>10.1} {:>9.2}", whole_ms / megapixels);
            } else {
                print!("   {:>10} {:>9}", "refused", "");
            }
        }
        println!();
    }
    println!("(checksum {checksum})");
}
