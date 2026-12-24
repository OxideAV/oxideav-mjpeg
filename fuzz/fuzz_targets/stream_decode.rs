#![no_main]

//! Arbitrary bytes through the streaming core
//! (`oxideav_mjpeg::stream`).
//!
//! The first two bytes choose the options (scale, DC-only, preview
//! pass, AC refinement), how many bytes the source hands out per read,
//! and after how many bands the callback stops; the rest is the
//! stream. The contract under test:
//!
//! * the call returns — no panic, no overflow trap, no out-of-bounds
//!   index, no unbounded loop — whatever the header claims and wherever
//!   the entropy-coded data breaks;
//! * a work buffer of exactly `memory_needed` bytes is enough, and one
//!   byte fewer is refused before any band is delivered;
//! * every band the callback sees is consistent: rows inside the
//!   reduced picture, contiguous from the top, slices long enough for
//!   `stride × rows`, chroma half the luma size.

use libfuzzer_sys::fuzz_target;
use oxideav_mjpeg::stream::{ByteSource, Decoder, Error, Flow, Options, Scale, memory_needed};

/// Work buffers above this are not allocated: the header alone decides
/// their size, and zeroing tens of megabytes per run only slows the
/// search.
const MAX_WORK: usize = 4 << 20;

struct Chunked<'a> {
    data: &'a [u8],
    chunk: usize,
}

impl ByteSource for Chunked<'_> {
    type Error = core::convert::Infallible;

    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        let n = buf.len().min(self.chunk).min(self.data.len());
        buf[..n].copy_from_slice(&self.data[..n]);
        self.data = &self.data[n..];
        Ok(n)
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 || data.len() > 64 * 1024 {
        return;
    }
    let (a, b) = (data[0], data[1]);
    let jpeg = &data[2..];
    let scale = [Scale::Full, Scale::Half, Scale::Quarter, Scale::Eighth][(a & 3) as usize];
    let options = if a & 4 != 0 {
        Options::dc_only()
    } else {
        Options::new(scale)
            .with_preview_pass(a & 8 != 0)
            .with_ac_refinement(a & 16 == 0)
    };
    let chunk = [1usize, 3, 64, 512, 4096, 70_000, 7, 511][(a >> 5) as usize];
    let stop_after = if b & 0x80 != 0 {
        (b & 0x7F) as u32
    } else {
        u32::MAX
    };

    let mut dec = Decoder::new(Chunked { data: jpeg, chunk });
    let Ok(header) = dec.read_header() else {
        return;
    };
    let need = memory_needed(&header, &options);
    assert!(need > 0);
    if need > MAX_WORK {
        return;
    }
    let (w, h) = header.scaled_size(options.scale());
    let (cw, ch) = header.chroma_size(options.scale());
    let mut work = vec![0u8; need];
    let (mut next_row, mut bands, mut in_preview) = (0u32, 0u32, false);
    let _ = dec.decode(&options, &mut work, |band| {
        if band.preview != in_preview || (band.y0 == 0 && bands > 0) {
            // The final pass starts over after the preview pass.
            assert!(band.y0 == 0);
            in_preview = band.preview;
            next_row = 0;
        }
        if bands == 0 {
            in_preview = band.preview;
        }
        assert_eq!(band.y0, next_row);
        assert!(band.rows > 0 && band.y0 + band.rows <= h);
        assert_eq!(band.width, w);
        assert!(band.y_stride >= w as usize);
        assert!(band.y.len() >= band.y_stride * (band.rows as usize - 1) + w as usize);
        assert_eq!(band.c_width, cw);
        if cw == 0 {
            assert!(band.cb.is_empty() && band.cr.is_empty() && band.c_rows == 0);
        } else {
            assert_eq!(band.c_y0, band.y0 / 2);
            assert_eq!(band.c_rows, band.rows.div_ceil(2));
            assert!(band.c_y0 + band.c_rows <= ch);
            assert!(band.c_stride >= cw as usize);
            let used = band.c_stride * (band.c_rows as usize - 1) + cw as usize;
            assert!(band.cb.len() >= used && band.cr.len() >= used);
        }
        next_row += band.rows;
        bands += 1;
        if bands >= stop_after {
            Flow::Stop
        } else {
            Flow::Continue
        }
    });

    // One byte fewer is refused up front.
    let mut dec = Decoder::new(Chunked { data: jpeg, chunk });
    let mut short = vec![0u8; need - 1];
    let result = dec.decode(&options, &mut short, |_| -> Flow {
        panic!("a band from a short work buffer")
    });
    assert_eq!(result, Err(Error::WorkBufferTooSmall));
});
