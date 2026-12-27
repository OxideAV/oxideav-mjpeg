//! General ITU-T T.81 | ISO/IEC 10918-1 JPEG datastream **writer** — the
//! one encoder surface sibling crates build on (`oxideav-tiff`'s
//! `Compression = 7` writer re-points here).
//!
//! Where the historical `encoder::encode_jpeg_*` entry points each fix
//! one layout, this module codes an arbitrary frame description:
//!
//! * **Sequential DCT** (`SOF0` baseline at `P = 8` with table
//!   destinations 0/1 and 8-bit `Qk`; `SOF1` extended sequential
//!   otherwise, including `P = 12`), T.81 Annex F.1.
//! * **Progressive DCT** (`SOF2`; by default spectral selection: one
//!   interleaved DC scan, then per component the AC bands `1..=5` and
//!   `6..=63`; with a [`ScanScript`] any progression, successive
//!   approximation included), T.81 Annex G.1 — `P = 8` or `12`.
//! * **Lossless** (`SOF3`, Table H.1 predictors 1..=7, point transform),
//!   T.81 Annex H.1 — `P ∈ 2..=16`.
//!
//! each Huffman-coded or, with [`EntropyCoding::Arithmetic`], coded by
//! the Annex D arithmetic coder (`SOF9` / `SOF10` / `SOF11`; F.1.4,
//! G.1.3, H.1.2.3),
//!
//! with 1..=4 components, per-component sampling factors `Hi, Vi ∈
//! 1..=4` (any §A.1.1 combination under the §B.2.3 `Σ Hi × Vi ≤ 10`
//! interleave bound — 4×2 luma included), per-component quantisation /
//! entropy table destinations, restart intervals on every process
//! (§B.2.4.4 / §E.1.3), Annex K.3 "typical" **or** Annex K.2 *optimal*
//! Huffman tables derived from the frame's own symbol statistics, and
//! the §B.5 abbreviated formats (a tables-only stream plus table-less
//! frame streams, the `JPEGTables` carriage of TIFF Technical Note 2).
//!
//! Clause map (all from the staged `docs/image/jpeg/T-REC-T.81-199209-I.pdf`):
//! A.1.1 (component dimensions), A.2.2 / A.2.3 (non-interleaved and
//! interleaved data-unit order), A.2.4 (partial-MCU completion by edge
//! replication), A.3.1 (level shift `2^(P−1)`), A.3.3 / A.3.4 (FDCT +
//! uniform quantiser), A.3.6 (zig-zag), B.1.1.5 (byte stuffing),
//! B.2.2 / B.2.3 (frame / scan headers, Tables B.2 / B.3), B.2.4.1 /
//! B.2.4.2 / B.2.4.4 (DQT / DHT / DRI), B.5 (abbreviated formats),
//! Annex C (code tables from `BITS` / `HUFFVAL`, §C.2 all-ones reserve),
//! E.1.3 / E.1.4 (restart interval control), F.1.1.5.1 (DC prediction
//! reset), F.1.2.1 / F.1.2.2 (DC / AC symbol coding, ZRL, EOB),
//! G.1.2 (progressive DC / AC-first scans), H.1.2.1 / H.1.2.2 (lossless
//! prediction incl. the first-line / restart rule, Table H.2 categories),
//! K.1 (Tables K.1 / K.2), K.2 (Figures K.1–K.4), K.3.3 (Tables K.3–K.6).
//! The numeric tables match the staged CSV transcriptions under
//! `docs/image/jpeg/tables/`.
//!
//! ```
//! use oxideav_mjpeg::t81::{HuffmanTables, EncodeOptions, JpegProcess};
//!
//! // 12-bit extended-sequential 4:2:0 with optimal tables and restarts.
//! let (w, h) = (16u32, 8u32);
//! let y: Vec<u16> = (0..w * h).map(|i| (i * 37 % 4096) as u16).collect();
//! let c: Vec<u16> = vec![2048; 8 * 4];
//! let opts = EncodeOptions::new()
//!     .with_precision(12)
//!     .with_tables(HuffmanTables::Optimal)
//!     .with_sampling(vec![(2, 2), (1, 1), (1, 1)])
//!     .with_restart_interval(2);
//! let out = opts.encode(w, h, &[&y, &c, &c]).unwrap();
//! assert!(out.data.windows(2).any(|m| m == [0xFF, 0xC1])); // SOF1
//! # let _ = JpegProcess::Sequential;
//! ```

use crate::error::{MjpegError as Error, Result};
use crate::image::Metadata;
use crate::jpeg::dct::fdct8x8;
use crate::jpeg::inspect::ChromaSubsampling;
use crate::jpeg::markers;
use crate::jpeg::zigzag::ZIGZAG;

mod progressive;
pub use crate::metadata::JfifPolicy;
pub use progressive::{ScanScript, ScanSpec, StreamLayout};

// ---------------------------------------------------------------------------
// Annex K.1 quantisation tables (natural row-major order).
// ---------------------------------------------------------------------------

/// T.81 Table K.1 — luminance quantisation table (natural order).
#[rustfmt::skip]
pub const QUANT_LUMINANCE_K1: [u16; 64] = [
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99,
];

/// T.81 Table K.2 — chrominance quantisation table (natural order).
#[rustfmt::skip]
pub const QUANT_CHROMINANCE_K2: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
];

// ---------------------------------------------------------------------------
// Annex K.3.3 "typical" Huffman table specifications (BITS / HUFFVAL).
// ---------------------------------------------------------------------------

/// Table K.3 (luminance DC) — K.3.3.1 `BITS`.
const BITS_DC_LUMINANCE: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
/// Table K.3 (luminance DC) — K.3.3.1 `HUFFVAL`.
const VAL_DC_LUMINANCE: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
/// Table K.4 (chrominance DC) — K.3.3.1 `BITS`.
const BITS_DC_CHROMINANCE: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
/// Table K.4 (chrominance DC) — K.3.3.1 `HUFFVAL`.
const VAL_DC_CHROMINANCE: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
/// Table K.5 (luminance AC) — K.3.3.2 `BITS`.
const BITS_AC_LUMINANCE: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
/// Table K.5 (luminance AC) — K.3.3.2 `HUFFVAL`.
#[rustfmt::skip]
const VAL_AC_LUMINANCE: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];
/// Table K.6 (chrominance AC) — K.3.3.2 `BITS`.
const BITS_AC_CHROMINANCE: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
/// Table K.6 (chrominance AC) — K.3.3.2 `HUFFVAL`.
#[rustfmt::skip]
const VAL_AC_CHROMINANCE: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];
/// Lossless DC-difference table covering every Table H.2 category
/// `SSSS ∈ 0..=16`: 14 four-bit codes + 3 five-bit codes (Kraft sum
/// 31/32, longest code `11110` — §C.2 reserves the all-ones word).
const BITS_DC_LOSSLESS: [u8; 16] = [0, 0, 0, 14, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const VAL_DC_LOSSLESS: [u8; 17] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

// ---------------------------------------------------------------------------
// Huffman table specification (B.2.4.2 BITS + HUFFVAL), Annex C encoder
// code tables, and the K.2 optimal-table procedure.
// ---------------------------------------------------------------------------

/// A Huffman table in its B.2.4.2 specification form: `bits[i]` is the
/// number of codes of length `i + 1` (`L1..L16`), `vals` the symbol
/// values in code order (`HUFFVAL`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HuffSpec {
    pub bits: [u8; 16],
    pub vals: Vec<u8>,
}

impl HuffSpec {
    fn new(bits: [u8; 16], vals: &[u8]) -> Self {
        HuffSpec {
            bits,
            vals: vals.to_vec(),
        }
    }

    /// Table K.3 — luminance DC differences.
    pub fn k3_dc_luminance() -> Self {
        Self::new(BITS_DC_LUMINANCE, &VAL_DC_LUMINANCE)
    }
    /// Table K.4 — chrominance DC differences.
    pub fn k4_dc_chrominance() -> Self {
        Self::new(BITS_DC_CHROMINANCE, &VAL_DC_CHROMINANCE)
    }
    /// Table K.5 — luminance AC coefficients.
    pub fn k5_ac_luminance() -> Self {
        Self::new(BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE)
    }
    /// Table K.6 — chrominance AC coefficients.
    pub fn k6_ac_chrominance() -> Self {
        Self::new(BITS_AC_CHROMINANCE, &VAL_AC_CHROMINANCE)
    }
    /// A DC-class table covering every lossless difference category
    /// `SSSS ∈ 0..=16` (Table H.2) — valid at every precision.
    pub fn lossless_dc() -> Self {
        Self::new(BITS_DC_LOSSLESS, &VAL_DC_LOSSLESS)
    }

    /// Byte length of this table inside a DHT segment: `17 + m_t`
    /// (Table B.5).
    fn dht_len(&self) -> usize {
        17 + self.vals.len()
    }

    /// Check the B.2.4.2 / Annex C constraints: `Σ BITS = |HUFFVAL| ≤
    /// 256`, a prefix-free (not over-subscribed) code, and the all-ones
    /// code word of every length left unused (§C.2).
    pub fn validate(&self) -> Result<()> {
        let total: usize = self.bits.iter().map(|&b| b as usize).sum();
        if total != self.vals.len() || total > 256 {
            return Err(Error::invalid(format!(
                "JPEG encode: Huffman table BITS sum {total} does not match {} HUFFVAL entries",
                self.vals.len()
            )));
        }
        // Kraft accounting over 2^16: the code space must not be
        // over-subscribed, and it must not be completely filled either
        // (a full code space means the last canonical code is all ones).
        let mut used: u32 = 0;
        for (l, &n) in self.bits.iter().enumerate() {
            used += u32::from(n) << (15 - l);
        }
        if used > 1 << 16 {
            return Err(Error::invalid(
                "JPEG encode: Huffman BITS list over-subscribes the code space",
            ));
        }
        if total > 0 && used == 1 << 16 {
            return Err(Error::invalid(
                "JPEG encode: Huffman BITS list fills the code space (T.81 §C.2 reserves the all-ones code word)",
            ));
        }
        Ok(())
    }
}

/// Encoder code tables `EHUFCO` / `EHUFSI` (Annex C, Figure C.3),
/// indexed by symbol value.
#[derive(Debug, Clone)]
struct HuffCodes {
    code: [u16; 256],
    size: [u8; 256],
    /// `code << 8 | size` per symbol (0 = no code), one load in the
    /// DCT emission loop.
    packed: [u32; 256],
}

impl HuffCodes {
    /// Annex C.2: Figures C.1 (HUFFSIZE), C.2 (HUFFCODE), C.3 (order by
    /// symbol value).
    fn from_spec(spec: &HuffSpec) -> Result<Self> {
        spec.validate()?;
        // Figure C.1 — Generate_size_table.
        let mut huffsize: Vec<u8> = Vec::with_capacity(spec.vals.len());
        for (i, &count) in spec.bits.iter().enumerate() {
            for _ in 0..count {
                huffsize.push(i as u8 + 1);
            }
        }
        // Figure C.2 — Generate_code_table.
        let mut huffcode: Vec<u16> = Vec::with_capacity(huffsize.len());
        let mut code: u32 = 0;
        let mut si = huffsize.first().copied().unwrap_or(0);
        for &size in &huffsize {
            while size != si {
                code <<= 1;
                si += 1;
            }
            huffcode.push(code as u16);
            code += 1;
        }
        // Figure C.3 — Order_codes.
        let mut out = HuffCodes {
            code: [0; 256],
            size: [0; 256],
            packed: [0; 256],
        };
        for (k, &v) in spec.vals.iter().enumerate() {
            if out.size[v as usize] != 0 {
                return Err(Error::invalid(format!(
                    "JPEG encode: Huffman HUFFVAL lists symbol {v:#04x} twice"
                )));
            }
            out.code[v as usize] = huffcode[k];
            out.size[v as usize] = huffsize[k];
            out.packed[v as usize] = (huffcode[k] as u32) << 8 | huffsize[k] as u32;
        }
        Ok(out)
    }
}

/// Symbol frequency counter for one Huffman table destination (K.2:
/// `FREQ(V)` for `V = 0..=255`; `FREQ(256)` is the reserved code point
/// that guarantees no all-ones code word).
#[derive(Debug, Clone)]
pub struct HuffStats {
    freq: [u32; 257],
}

impl Default for HuffStats {
    fn default() -> Self {
        HuffStats { freq: [0; 257] }
    }
}

/// K.2 tie-break helper: `v` displaces the current candidate when its
/// frequency is less than or equal (so the largest index wins ties).
fn least_so_far(best: Option<usize>, freq: &[u64; 257], v: usize) -> bool {
    match best {
        None => true,
        Some(b) => freq[v] <= freq[b],
    }
}

impl HuffStats {
    /// Count one occurrence of `symbol`.
    pub fn count(&mut self, symbol: u8) {
        self.freq[symbol as usize] = self.freq[symbol as usize].saturating_add(1);
    }

    /// Merge another counter into this one (statistics gathered over
    /// several frames sharing one table set).
    pub fn merge(&mut self, other: &HuffStats) {
        for (d, &s) in self.freq.iter_mut().zip(other.freq.iter()) {
            *d = d.saturating_add(s);
        }
    }

    /// True when no symbol was ever counted.
    pub fn is_empty(&self) -> bool {
        self.freq[..256].iter().all(|&f| f == 0)
    }

    /// K.2 Figures K.1–K.4: derive a table specification whose code
    /// lengths are optimal for the collected statistics, limited to
    /// 16 bits with the Figure K.3 adjustment.
    pub fn to_spec(&self) -> HuffSpec {
        let mut freq: [u64; 257] = [0; 257];
        for (d, &s) in freq.iter_mut().zip(self.freq.iter()) {
            *d = s as u64;
        }
        // Reserve one code point (K.2: "FREQ value for V = 256 is set to 1").
        freq[256] = 1;
        let mut codesize: [u32; 257] = [0; 257];
        let mut others: [i32; 257] = [-1; 257];

        // Figure K.1 — Code_size. "Find V1 for least value of FREQ(V1) > 0"
        // selects the largest V on ties; V2 is the next least, likewise.
        loop {
            let mut v1: Option<usize> = None;
            for v in 0..257 {
                if freq[v] > 0 && least_so_far(v1, &freq, v) {
                    v1 = Some(v);
                }
            }
            let Some(v1) = v1 else { break };
            let mut v2: Option<usize> = None;
            for v in 0..257 {
                if v != v1 && freq[v] > 0 && least_so_far(v2, &freq, v) {
                    v2 = Some(v);
                }
            }
            let Some(v2) = v2 else { break };
            freq[v1] += freq[v2];
            freq[v2] = 0;
            let mut a = v1;
            loop {
                codesize[a] += 1;
                if others[a] == -1 {
                    break;
                }
                a = others[a] as usize;
            }
            others[a] = v2 as i32;
            let mut b = v2;
            loop {
                codesize[b] += 1;
                if others[b] == -1 {
                    break;
                }
                b = others[b] as usize;
            }
        }

        // Figure K.2 — Count_BITS (lengths up to 32 before adjustment).
        let mut bits: [i32; 33] = [0; 33];
        for &cs in codesize.iter() {
            if cs != 0 {
                bits[cs.min(32) as usize] += 1;
            }
        }

        // Figure K.3 — Adjust_BITS: no code longer than 16 bits, then
        // drop the reserved code point from the longest length.
        let mut i = 32usize;
        while i > 16 {
            if bits[i] > 0 {
                // J starts at I − 1 and is decremented *before* each
                // BITS(J) > 0 test, so the search begins at I − 2.
                let mut j = i - 1;
                loop {
                    j -= 1;
                    if bits[j] > 0 {
                        break;
                    }
                }
                bits[i] -= 2;
                bits[i - 1] += 1;
                bits[j + 1] += 2;
                bits[j] -= 1;
            } else {
                i -= 1;
            }
        }
        while bits[i] == 0 {
            i -= 1;
        }
        bits[i] -= 1;

        // Figure K.4 — Sort_input (symbols 0..=255 by code size).
        let mut vals: Vec<u8> = Vec::new();
        for size in 1..=32u32 {
            for (j, &cs) in codesize.iter().enumerate().take(256) {
                if cs == size {
                    vals.push(j as u8);
                }
            }
        }
        let mut out_bits = [0u8; 16];
        for (k, slot) in out_bits.iter_mut().enumerate() {
            *slot = bits[k + 1].max(0) as u8;
        }
        HuffSpec {
            bits: out_bits,
            vals,
        }
    }
}

// ---------------------------------------------------------------------------
// Quantisation tables and the quality knob.
// ---------------------------------------------------------------------------

/// Scale a K.1 / K.2 table by the `quality` knob (1..=100).
///
/// Anchors follow the Annex K.1 guidance: `quality = 50` leaves the
/// printed table unchanged, `quality = 75` halves every step ("If these
/// quantization values are divided by 2, the resulting reconstructed
/// image is usually nearly indistinguishable from the source image"),
/// and `quality = 100` collapses every step to 1. The mapping is
/// `scale = 50 / q` below 50 and `scale = (100 − q) / 50` at or above
/// 50, applied as `max(1, round(Qk × scale))`. For 12-bit sample
/// precision every step is additionally multiplied by 16 so the
/// quantiser keeps the same *relative* coarseness the tables were
/// designed for on 8-bit data (12-bit coefficients carry four more
/// bits); the resulting entries exceed 255 and are written with
/// `Pq = 1` (16-bit `Qk`, Table B.4), which the extended and
/// progressive processes permit.
pub fn scaled_quant_table(base: &[u16; 64], quality: u8, precision: u8) -> [u16; 64] {
    let q = quality.clamp(1, 100) as u32;
    let scale_pct: u32 = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut out = [0u16; 64];
    let max = if precision > 8 { 65535u32 } else { 255u32 };
    let mul = if precision > 8 { 16u32 } else { 1u32 };
    for (o, &b) in out.iter_mut().zip(base.iter()) {
        let v = ((b as u32 * scale_pct + 50) / 100).max(1) * mul;
        *o = v.min(max) as u16;
    }
    out
}

// ---------------------------------------------------------------------------
// Table set.
// ---------------------------------------------------------------------------

/// The quantisation + Huffman table destinations a frame references.
/// Slot `i` of each array is destination `i` (`Tq` / `Th` = i); unused
/// slots stay `None` and are neither written nor referenced.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JpegTableSet {
    /// Quantisation tables, natural (row-major) order.
    pub quant: [Option<[u16; 64]>; 4],
    /// DC (or lossless) Huffman tables — `Tc = 0`.
    pub dc: [Option<HuffSpec>; 4],
    /// AC Huffman tables — `Tc = 1`.
    pub ac: [Option<HuffSpec>; 4],
}

impl JpegTableSet {
    /// The Annex K "typical" set: destination 0 = Table K.1 luminance
    /// quantiser + Tables K.3 / K.5, destination 1 (only when
    /// `components > 1`) = Table K.2 chrominance quantiser + Tables K.4 /
    /// K.6, every quantiser scaled per [`scaled_quant_table`]. For the
    /// lossless process the DC slots carry [`HuffSpec::lossless_dc`] and
    /// no quantiser / AC table is populated.
    pub fn typical(quality: u8, precision: u8, lossless: bool, components: usize) -> Self {
        let mut t = JpegTableSet::default();
        let slots = if components > 1 { 2 } else { 1 };
        for slot in 0..slots {
            if lossless {
                t.dc[slot] = Some(HuffSpec::lossless_dc());
            } else {
                let (q, dc, ac) = if slot == 0 {
                    (
                        &QUANT_LUMINANCE_K1,
                        HuffSpec::k3_dc_luminance(),
                        HuffSpec::k5_ac_luminance(),
                    )
                } else {
                    (
                        &QUANT_CHROMINANCE_K2,
                        HuffSpec::k4_dc_chrominance(),
                        HuffSpec::k6_ac_chrominance(),
                    )
                };
                t.quant[slot] = Some(scaled_quant_table(q, quality, precision));
                t.dc[slot] = Some(dc);
                t.ac[slot] = Some(ac);
            }
        }
        t
    }

    /// Replace the Huffman tables with K.2 optimal ones derived from
    /// `frame`'s own symbol statistics (one pass over the entropy coder
    /// in counting mode). Destinations no component references are
    /// left untouched; a referenced destination whose statistics are
    /// empty keeps its previous table.
    pub fn optimise_huffman(
        &mut self,
        frame: &JpegFrame,
        comps: &[JpegComponent<'_>],
    ) -> Result<()> {
        let mut dc: [HuffStats; 4] = Default::default();
        let mut ac: [HuffStats; 4] = Default::default();
        gather_stats(frame, comps, self, &mut dc, &mut ac)?;
        for t in 0..4 {
            if !dc[t].is_empty() {
                self.dc[t] = Some(dc[t].to_spec());
            }
            if !ac[t].is_empty() {
                self.ac[t] = Some(ac[t].to_spec());
            }
        }
        Ok(())
    }

    /// Serialise the DQT / DHT marker segments for every populated
    /// slot (B.2.4.1 / B.2.4.2). Quantisation tables go first, one
    /// table per DQT segment; then the DC tables, then the AC tables,
    /// one table per DHT segment. `dct = false` (lossless) suppresses
    /// the quantisation tables and the AC tables, neither of which the
    /// lossless process references.
    pub fn write_tables(&self, out: &mut Vec<u8>, dct: bool) {
        self.write_quant_tables(out, dct);
        for class in [0u8, 1u8] {
            if class == 1 && !dct {
                continue;
            }
            for th in 0..4 {
                self.write_huffman_table(out, class, th);
            }
        }
    }

    /// The DQT segments of [`JpegTableSet::write_tables`] alone (none
    /// for the lossless process).
    fn write_quant_tables(&self, out: &mut Vec<u8>, dct: bool) {
        if dct {
            for tq in 0..4 {
                self.write_quant_table(out, tq);
            }
        }
    }

    /// One DQT segment (B.2.4.1) for destination `tq`; nothing when the
    /// slot is empty. `Pq = 1` (16-bit entries) only when an entry
    /// exceeds 255.
    fn write_quant_table(&self, out: &mut Vec<u8>, tq: usize) {
        let Some(q) = &self.quant[tq] else {
            return;
        };
        let pq: u8 = if q.iter().any(|&v| v > 255) { 1 } else { 0 };
        let len = 2 + 1 + 64 * (1 + pq as usize);
        out.extend_from_slice(&[0xFF, markers::DQT]);
        out.extend_from_slice(&(len as u16).to_be_bytes());
        out.push((pq << 4) | tq as u8);
        for k in 0..64 {
            let v = q[ZIGZAG[k]];
            if pq == 1 {
                out.extend_from_slice(&v.to_be_bytes());
            } else {
                out.push(v as u8);
            }
        }
    }

    /// One DHT segment (B.2.4.2) for table class `class` (0 = DC /
    /// lossless, 1 = AC), destination `th`; nothing when the slot is
    /// empty.
    fn write_huffman_table(&self, out: &mut Vec<u8>, class: u8, th: usize) {
        let slot = if class == 0 {
            &self.dc[th]
        } else {
            &self.ac[th]
        };
        if let Some(h) = slot {
            write_huffman_spec(out, class, th, h);
        }
    }

    /// A complete §B.5 "abbreviated format for table-specification
    /// data" stream: `SOI`, the table segments, `EOI` — the payload of a
    /// TIFF `JPEGTables` field.
    pub fn tables_stream(&self, dct: bool) -> Vec<u8> {
        let mut out = vec![0xFF, markers::SOI];
        self.write_tables(&mut out, dct);
        out.extend_from_slice(&[0xFF, markers::EOI]);
        out
    }
}

/// One DHT segment (B.2.4.2) defining `spec` as table class `class`,
/// destination `th`.
fn write_huffman_spec(out: &mut Vec<u8>, class: u8, th: usize, spec: &HuffSpec) {
    let len = 2 + spec.dht_len();
    out.extend_from_slice(&[0xFF, markers::DHT]);
    out.extend_from_slice(&(len as u16).to_be_bytes());
    out.push((class << 4) | th as u8);
    out.extend_from_slice(&spec.bits);
    out.extend_from_slice(&spec.vals);
}

// ---------------------------------------------------------------------------
// Frame description.
// ---------------------------------------------------------------------------

/// One frame component: its samples at the component's own resolution
/// (A.1.1: `xi = ceil(X × Hi / Hmax)`, `yi = ceil(Y × Vi / Vmax)`), its
/// identifier, the sampling factors, and the table destinations it
/// selects.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct JpegComponent<'a> {
    /// Component identifier `Ci` (B.2.2) — distinct per component.
    pub id: u8,
    /// Row-major samples, `width × height`, each `< 2^precision`.
    pub samples: &'a [u16],
    pub width: usize,
    pub height: usize,
    /// Horizontal sampling factor `Hi` (1..=4).
    pub h: u8,
    /// Vertical sampling factor `Vi` (1..=4).
    pub v: u8,
    /// Quantisation table destination `Tqi` (DCT processes).
    pub quant_id: u8,
    /// Entropy table destination (`Tdj` and `Taj` — the same slot is
    /// used for both classes).
    pub huff_id: u8,
}

impl<'a> JpegComponent<'a> {
    /// Set `id`.
    #[must_use]
    pub fn with_id(mut self, v: u8) -> Self {
        self.id = v;
        self
    }

    /// Set `samples`.
    #[must_use]
    pub fn with_samples(mut self, v: &'a [u16]) -> Self {
        self.samples = v;
        self
    }

    /// Set `width`.
    #[must_use]
    pub fn with_width(mut self, v: usize) -> Self {
        self.width = v;
        self
    }

    /// Set `height`.
    #[must_use]
    pub fn with_height(mut self, v: usize) -> Self {
        self.height = v;
        self
    }

    /// Set `h`.
    #[must_use]
    pub fn with_h(mut self, v: u8) -> Self {
        self.h = v;
        self
    }

    /// Set `v`.
    #[must_use]
    pub fn with_v(mut self, v: u8) -> Self {
        self.v = v;
        self
    }

    /// Set `quant_id`.
    #[must_use]
    pub fn with_quant_id(mut self, v: u8) -> Self {
        self.quant_id = v;
        self
    }

    /// Set `huff_id`.
    #[must_use]
    pub fn with_huff_id(mut self, v: u8) -> Self {
        self.huff_id = v;
        self
    }
}

/// The coding process of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum JpegProcess {
    /// Sequential DCT, Huffman: `SOF0` (baseline) when `P = 8`, every
    /// table destination is 0 or 1 and every quantiser fits 8 bits;
    /// `SOF1` (extended sequential) otherwise.
    Sequential,
    /// Progressive DCT, Huffman (`SOF2`): one interleaved DC scan, then
    /// per component the AC bands `1..=5` and `6..=63` (spectral
    /// selection, `Ah = Al = 0`).
    Progressive,
    /// Lossless, Huffman (`SOF3`) with the Table H.1 predictor
    /// selection value (1..=7) and the point transform `Pt`
    /// (`0..precision`).
    Lossless { predictor: u8, point_transform: u8 },
}

impl JpegProcess {
    /// True for the two DCT-based processes.
    pub fn is_dct(self) -> bool {
        !matches!(self, JpegProcess::Lossless { .. })
    }
}

/// Where the table segments sit relative to the frame header.
///
/// T.81 §B.2.1 places "tables / miscellaneous" segments both ahead of
/// the frame header and ahead of every scan header, so a `DQT` or
/// `DHT` is legal anywhere before the first scan that needs it. Readers
/// that process a stream in one pass sometimes want a particular
/// layout, e.g. the frame geometry before any Huffman table, or every
/// table before the frame header. The entropy-coded data is the same
/// for every order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum MarkerOrder {
    /// `DQT… SOFn DHT… [DRI] SOS` (the default): quantisation tables
    /// ahead of the frame header that names their destinations, each
    /// Huffman table ahead of the first scan that uses it.
    #[default]
    QuantFrameHuffman,
    /// `DQT… DHT… SOFn [DRI] SOS`: every table of the frame (all scans
    /// of a progressive frame) ahead of the frame header.
    TablesBeforeFrame,
    /// `SOFn DQT… DHT… [DRI] SOS`: the frame header first, directly
    /// after the `APPn` / `COM` segments; every quantisation table ahead
    /// of the first scan, each Huffman table ahead of the first scan
    /// that uses it.
    FrameBeforeTables,
}

impl MarkerOrder {
    /// Parse the registry option spelling: `quant_frame_huffman` (or
    /// empty), `tables_first`, `frame_first`.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "" | "quant_frame_huffman" => Ok(MarkerOrder::QuantFrameHuffman),
            "tables_first" => Ok(MarkerOrder::TablesBeforeFrame),
            "frame_first" => Ok(MarkerOrder::FrameBeforeTables),
            other => Err(Error::invalid(format!(
                "JPEG encode: marker order '{other}' (quant_frame_huffman / tables_first / frame_first)"
            ))),
        }
    }

    /// The registry option spelling of this order.
    pub fn as_str(self) -> &'static str {
        match self {
            MarkerOrder::QuantFrameHuffman => "quant_frame_huffman",
            MarkerOrder::TablesBeforeFrame => "tables_first",
            MarkerOrder::FrameBeforeTables => "frame_first",
        }
    }
}

/// Entropy coding of the DCT processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum EntropyCoding {
    /// Huffman coding (Annex F.1.2 / G.1.2): `SOF0` / `SOF1` / `SOF2`.
    #[default]
    Huffman,
    /// Arithmetic coding (Annex D, F.1.4, G.1.3, H.1.2.3) with the
    /// default conditioning (`L = 0`, `U = 1`, `Kx = 5`; no `DAC`
    /// segment): `SOF9` for the sequential process, `SOF10` for the
    /// progressive one, `SOF11` for the lossless one. No `DHT` segment
    /// is written.
    Arithmetic,
}

impl EntropyCoding {
    /// Parse the registry option spelling: `huffman` (or empty),
    /// `arithmetic`.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "" | "huffman" => Ok(EntropyCoding::Huffman),
            "arithmetic" => Ok(EntropyCoding::Arithmetic),
            other => Err(Error::invalid(format!(
                "JPEG encode: entropy coding '{other}' (huffman / arithmetic)"
            ))),
        }
    }

    /// The registry option spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            EntropyCoding::Huffman => "huffman",
            EntropyCoding::Arithmetic => "arithmetic",
        }
    }
}

/// Conditioning of the arithmetic statistical models (T.81 §B.2.4.3,
/// §F.1.4.4.1.4, §F.1.4.4.2.1), applied to every table destination the
/// frame uses. The default (`L = 0`, `U = 1`, `Kx = 5`) is what `SOI`
/// establishes and needs no segment; any other value is written as a
/// `DAC` segment ahead of the first scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ArithConditioning {
    /// Lower DC conditioning bound `L` (`0 ≤ L ≤ U`).
    pub dc_lower: u8,
    /// Upper DC conditioning bound `U` (`L ≤ U ≤ 15`).
    pub dc_upper: u8,
    /// AC magnitude-context threshold `Kx` (`1..=63`).
    pub ac_kx: u8,
}

impl Default for ArithConditioning {
    fn default() -> Self {
        ArithConditioning {
            dc_lower: 0,
            dc_upper: 1,
            ac_kx: 5,
        }
    }
}

impl ArithConditioning {
    /// The default conditioning.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the DC bounds `L` and `U`.
    #[must_use]
    pub fn with_dc_bounds(mut self, lower: u8, upper: u8) -> Self {
        self.dc_lower = lower;
        self.dc_upper = upper;
        self
    }

    /// Set the AC threshold `Kx`.
    #[must_use]
    pub fn with_ac_kx(mut self, kx: u8) -> Self {
        self.ac_kx = kx;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.dc_lower > self.dc_upper || self.dc_upper > 15 || !(1..=63).contains(&self.ac_kx) {
            return Err(Error::invalid(format!(
                "JPEG encode: arithmetic conditioning L={} U={} Kx={} (Table B.6: 0 ≤ L ≤ U ≤ 15, 1 ≤ Kx ≤ 63)",
                self.dc_lower, self.dc_upper, self.ac_kx
            )));
        }
        Ok(())
    }
}

/// Frame-level parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct JpegFrame {
    /// Frame width `X` (samples per line of the highest-resolution
    /// component).
    pub width: u16,
    /// Frame height `Y`.
    pub height: u16,
    /// Sample precision `P`: 8 or 12 for the DCT processes, 2..=16 for
    /// [`JpegProcess::Lossless`].
    pub precision: u8,
    pub process: JpegProcess,
    /// Restart interval `Ri` in MCUs (B.2.4.4); 0 disables restarts.
    /// When enabled a `DRI` segment precedes the first scan and an
    /// `RSTm` marker (`m` cycling 0..=7, restarting at 0 for every
    /// scan) terminates every interval but the last (E.1.3 / E.1.4:
    /// the entropy-coded segment is padded with 1-bits, the DC
    /// predictions — or the lossless predictor state — are reset). For
    /// the lossless process Table B.7 requires `Ri` to be an integer
    /// multiple of the number of MCUs in an MCU-row.
    pub restart_interval: u16,
    /// Placement of `DQT` / `DHT` relative to `SOFn` (default
    /// [`MarkerOrder::QuantFrameHuffman`]).
    pub marker_order: MarkerOrder,
    /// Huffman (default) or arithmetic entropy coding.
    pub entropy: EntropyCoding,
    /// Conditioning of the arithmetic models (ignored under Huffman
    /// coding).
    pub conditioning: ArithConditioning,
}

impl JpegFrame {
    /// Build a `JpegFrame` from every field.
    pub fn new(
        width: u16,
        height: u16,
        precision: u8,
        process: JpegProcess,
        restart_interval: u16,
    ) -> Self {
        Self {
            width,
            height,
            precision,
            process,
            restart_interval,
            marker_order: MarkerOrder::default(),
            entropy: EntropyCoding::default(),
            conditioning: ArithConditioning::default(),
        }
    }

    /// Set `conditioning`.
    #[must_use]
    pub fn with_conditioning(mut self, v: ArithConditioning) -> Self {
        self.conditioning = v;
        self
    }

    /// Set `entropy`.
    #[must_use]
    pub fn with_entropy(mut self, v: EntropyCoding) -> Self {
        self.entropy = v;
        self
    }

    /// Set `marker_order`.
    #[must_use]
    pub fn with_marker_order(mut self, v: MarkerOrder) -> Self {
        self.marker_order = v;
        self
    }

    /// Set `width`.
    #[must_use]
    pub fn with_width(mut self, v: u16) -> Self {
        self.width = v;
        self
    }

    /// Set `height`.
    #[must_use]
    pub fn with_height(mut self, v: u16) -> Self {
        self.height = v;
        self
    }

    /// Set `precision`.
    #[must_use]
    pub fn with_precision(mut self, v: u8) -> Self {
        self.precision = v;
        self
    }

    /// Set `process`.
    #[must_use]
    pub fn with_process(mut self, v: JpegProcess) -> Self {
        self.process = v;
        self
    }

    /// Set `restart_interval`.
    #[must_use]
    pub fn with_restart_interval(mut self, v: u16) -> Self {
        self.restart_interval = v;
        self
    }
}

// ---------------------------------------------------------------------------
// Entropy-coded segment sink: either emits bits or counts symbols.
// ---------------------------------------------------------------------------

/// Bit writer implementing C.3 (MSB-first) and F.1.2.3 / B.1.1.5 (byte
/// stuffing, 1-bit padding).
struct BitWriter {
    out: Vec<u8>,
    /// Pending bits, right-aligned (`nbits < 32` between calls).
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter {
            out: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    /// Append the low `size` bits of `code` (`size ≤ 32`), MSB first.
    #[inline(always)]
    fn put(&mut self, code: u32, size: u32) {
        debug_assert!(size <= 32);
        // `nbits < 32` on entry, so the accumulator never overflows.
        self.acc = (self.acc << size) | (code as u64 & ((1u64 << size) - 1));
        self.nbits += size;
        if self.nbits >= 32 {
            // Four whole bytes; a byte-stuffing pass only when one of
            // them is `X'FF'` (F.1.2.3).
            self.nbits -= 32;
            let w = (self.acc >> self.nbits) as u32;
            self.acc &= (1u64 << self.nbits) - 1;
            self.word(w);
        }
    }

    /// Append four whole bytes, stuffing a zero after each `X'FF'`.
    #[inline(always)]
    fn word(&mut self, w: u32) {
        // A byte of `w` is X'FF' exactly when the same byte of `!w` is
        // zero: the classic "has a zero byte" test, which has no false
        // positives.
        let inv = !w;
        if inv.wrapping_sub(0x0101_0101) & !inv & 0x8080_8080 != 0 {
            self.stuffed(w);
        } else {
            self.out.extend_from_slice(&w.to_be_bytes());
        }
    }

    /// Four bytes of which at least one is `X'FF'`: each gets its
    /// stuffed zero.
    #[cold]
    fn stuffed(&mut self, w: u32) {
        for b in w.to_be_bytes() {
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    /// Emit the whole bytes still pending (leaving `nbits < 8`).
    fn flush_bytes(&mut self) {
        while self.nbits >= 8 {
            self.nbits -= 8;
            let b = (self.acc >> self.nbits) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00);
            }
        }
        self.acc &= (1u64 << self.nbits) - 1;
    }

    /// F.1.2.3: pad the current byte with 1-bits (stuffing a zero
    /// after an `X'FF'` produced by the padding) — E.1.4
    /// "Prepare_for_marker".
    fn pad_to_byte(&mut self) {
        self.flush_bytes();
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            self.put((1u32 << pad) - 1, pad);
        }
        self.flush_bytes();
    }

    /// Terminate the current restart interval with `RSTm` (E.1.3).
    fn restart(&mut self, m: u8) {
        self.pad_to_byte();
        self.out.extend_from_slice(&[0xFF, markers::RST0 + (m & 7)]);
    }

    fn finish(mut self) -> Vec<u8> {
        self.pad_to_byte();
        self.out
    }
}

/// Per-scan entropy tables (up to four destinations of each class).
struct ScanTables {
    dc: [Option<HuffCodes>; 4],
    ac: [Option<HuffCodes>; 4],
}

enum Sink<'a> {
    Emit {
        writer: &'a mut BitWriter,
        tables: &'a ScanTables,
    },
    Count {
        dc: &'a mut [HuffStats; 4],
        ac: &'a mut [HuffStats; 4],
    },
}

impl Sink<'_> {
    /// Code one DC-class symbol (`SSSS` category for DC differences and
    /// lossless differences) followed by `extra_bits` additional bits.
    fn dc_symbol(&mut self, table: u8, symbol: u8, extra: u32, extra_bits: u32) -> Result<()> {
        match self {
            Sink::Emit { writer, tables } => {
                let codes = tables.dc[table as usize].as_ref().ok_or_else(|| {
                    Error::invalid(format!("JPEG encode: DC table {table} not defined"))
                })?;
                let size = codes.size[symbol as usize];
                if size == 0 {
                    return Err(Error::invalid(format!(
                        "JPEG encode: DC table {table} has no code for category {symbol}"
                    )));
                }
                writer.put(codes.code[symbol as usize] as u32, size as u32);
                writer.put(extra, extra_bits);
            }
            Sink::Count { dc, .. } => dc[table as usize].count(symbol),
        }
        Ok(())
    }

    /// E.1.3: end the current restart interval with `RSTm` (the
    /// statistics sink has nothing to emit).
    fn restart(&mut self, m: u8) {
        if let Sink::Emit { writer, .. } = self {
            writer.restart(m);
        }
    }
}

/// Destination of the symbol stream of a DCT scan. The two
/// implementations are the two arms of [`Sink`], so the block coders
/// are compiled once per arm with nothing to dispatch (or to fail) per
/// symbol.
trait SymbolSink {
    /// A DC-class symbol with `nbits` additional bits `extra`.
    fn dc(&mut self, table: u8, symbol: u8, extra: u32, nbits: u32);
    /// An AC-class symbol with `nbits` additional bits `extra`.
    fn ac(&mut self, table: u8, symbol: u8, extra: u32, nbits: u32);
    /// End the restart interval with `RSTm`.
    fn restart(&mut self, m: u8);
    /// `n` bits that follow no code of their own (G.1.2: DC refinement
    /// bits, correction bits).
    fn bits(&mut self, value: u32, n: u32);
}

/// K.2 statistics gathering.
struct CountSink<'a> {
    dc: &'a mut [HuffStats; 4],
    ac: &'a mut [HuffStats; 4],
}

impl SymbolSink for CountSink<'_> {
    #[inline(always)]
    fn dc(&mut self, table: u8, symbol: u8, _extra: u32, _nbits: u32) {
        self.dc[table as usize & 3].count(symbol);
    }

    #[inline(always)]
    fn ac(&mut self, table: u8, symbol: u8, _extra: u32, _nbits: u32) {
        self.ac[table as usize & 3].count(symbol);
    }

    fn restart(&mut self, _m: u8) {}

    fn bits(&mut self, _value: u32, _n: u32) {}
}

/// A table without any code: what an undefined destination looks like
/// to [`EmitSink`].
static NO_CODES: [u32; 256] = [0; 256];

/// Bit emission. A symbol without a code is remembered (`missing` =
/// class, destination, symbol) instead of failing in the loop;
/// [`EmitSink::check`] reports the first one. The pending bits live in
/// the sink itself while a scan is coded (so the compiler can keep them
/// in registers across the inlined block coders) and go back to the
/// writer in [`EmitSink::sync`].
struct EmitSink<'a> {
    writer: &'a mut BitWriter,
    acc: u64,
    nbits: u32,
    dc: [&'a [u32; 256]; 4],
    ac: [&'a [u32; 256]; 4],
    defined: [[bool; 4]; 2],
    missing: Option<(u8, u8, u8)>,
}

impl<'a> EmitSink<'a> {
    fn new(writer: &'a mut BitWriter, tables: &'a ScanTables) -> Self {
        let pick = |t: &'a Option<HuffCodes>| t.as_ref().map_or(&NO_CODES, |c| &c.packed);
        EmitSink {
            acc: writer.acc,
            nbits: writer.nbits,
            writer,
            dc: std::array::from_fn(|i| pick(&tables.dc[i])),
            ac: std::array::from_fn(|i| pick(&tables.ac[i])),
            defined: [
                std::array::from_fn(|i| tables.dc[i].is_some()),
                std::array::from_fn(|i| tables.ac[i].is_some()),
            ],
            missing: None,
        }
    }

    /// Hand the pending bits back to the writer.
    fn sync(&mut self) {
        self.writer.acc = self.acc;
        self.writer.nbits = self.nbits;
    }

    #[inline(always)]
    fn put(&mut self, packed: u32, class: u8, table: u8, symbol: u8, extra: u32, nbits: u32) {
        let size = packed & 0xFF;
        if size == 0 {
            self.missing.get_or_insert((class, table, symbol));
            return;
        }
        // Code and additional bits in one append (≤ 16 + 16 bits; the
        // additional bits are already masked to `nbits`): the same
        // steps as `BitWriter::put`.
        let size = size + nbits;
        self.acc = (self.acc << size) | (((packed >> 8) as u64) << nbits) | extra as u64;
        self.nbits += size;
        if self.nbits >= 32 {
            self.nbits -= 32;
            let w = (self.acc >> self.nbits) as u32;
            self.acc &= (1u64 << self.nbits) - 1;
            self.writer.word(w);
        }
    }

    /// The first symbol that had no code, as the error the loop would
    /// have raised.
    fn check(&self) -> Result<()> {
        let Some((class, table, symbol)) = self.missing else {
            return Ok(());
        };
        let name = if class == 0 { "DC" } else { "AC" };
        Err(if !self.defined[class as usize][table as usize & 3] {
            Error::invalid(format!("JPEG encode: {name} table {table} not defined"))
        } else if class == 0 {
            Error::invalid(format!(
                "JPEG encode: DC table {table} has no code for category {symbol}"
            ))
        } else {
            Error::invalid(format!(
                "JPEG encode: AC table {table} has no code for run/size {symbol:#04x}"
            ))
        })
    }
}

impl SymbolSink for EmitSink<'_> {
    #[inline(always)]
    fn dc(&mut self, table: u8, symbol: u8, extra: u32, nbits: u32) {
        let packed = self.dc[table as usize & 3][symbol as usize];
        self.put(packed, 0, table, symbol, extra, nbits);
    }

    #[inline(always)]
    fn ac(&mut self, table: u8, symbol: u8, extra: u32, nbits: u32) {
        let packed = self.ac[table as usize & 3][symbol as usize];
        self.put(packed, 1, table, symbol, extra, nbits);
    }

    fn restart(&mut self, m: u8) {
        self.sync();
        self.writer.restart(m);
        self.acc = self.writer.acc;
        self.nbits = self.writer.nbits;
    }

    #[inline(always)]
    fn bits(&mut self, value: u32, n: u32) {
        self.acc = (self.acc << n) | value as u64;
        self.nbits += n;
        if self.nbits >= 32 {
            self.nbits -= 32;
            let w = (self.acc >> self.nbits) as u32;
            self.acc &= (1u64 << self.nbits) - 1;
            self.writer.word(w);
        }
    }
}

// ---------------------------------------------------------------------------
// Magnitude categories and additional bits (F.1.2.1.1 / F.1.2.2.1).
// ---------------------------------------------------------------------------

/// `SSSS` for a two's-complement value: the number of bits needed for
/// its magnitude (Tables F.1 / F.2 / F.6 / F.7 / H.2).
#[inline(always)]
fn category(v: i32) -> u32 {
    let m = v.unsigned_abs();
    32 - m.leading_zeros()
}

/// The additional bits: "When DIFF is positive, the SSSS low order bits
/// of DIFF are appended. When DIFF is negative, the SSSS low order bits
/// of (DIFF – 1) are appended."
#[inline(always)]
fn extra_bits(v: i32, ssss: u32) -> u32 {
    // `v − 1` for a negative value, `v` otherwise, without a branch on
    // the (unpredictable) sign; `ssss ≤ 16`, and a zero category masks
    // everything away.
    let raw = v.wrapping_add(v >> 31);
    (raw as u32) & ((1u32 << ssss) - 1)
}

// ---------------------------------------------------------------------------
// Validation (A.1.1, B.2.2 / B.2.3).
// ---------------------------------------------------------------------------

/// Geometry of the frame's MCU grid.
struct Geometry {
    h_max: usize,
    v_max: usize,
    /// True when the scan is interleaved (`Nf > 1`; A.2.3). A single
    /// component is always coded non-interleaved (A.2.2).
    interleaved: bool,
}

/// Validate the component geometry against the frame per A.1.1 and the
/// interleave rule of B.2.3 (`Σ Hj × Vj ≤ 10` when `Ns > 1`).
fn validate(frame: &JpegFrame, comps: &[JpegComponent<'_>]) -> Result<Geometry> {
    validate_geometry(frame, comps, true)
}

/// [`validate`], optionally without the sample checks (the coefficient
/// writer has no samples).
fn validate_geometry(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    check_samples: bool,
) -> Result<Geometry> {
    if comps.is_empty() || comps.len() > 4 {
        return Err(Error::invalid(format!(
            "JPEG encode: {} components (a single interleaved scan carries 1..=4)",
            comps.len()
        )));
    }
    if frame.width == 0 || frame.height == 0 {
        return Err(Error::invalid(
            "JPEG encode: frame dimensions must be non-zero (B.2.2: X ≥ 1)",
        ));
    }
    if frame.entropy == EntropyCoding::Arithmetic {
        frame.conditioning.validate()?;
    }
    match frame.process {
        JpegProcess::Sequential | JpegProcess::Progressive => {
            if frame.precision != 8 && frame.precision != 12 {
                return Err(Error::invalid(format!(
                    "JPEG encode: DCT sample precision {} (Table B.2 allows 8 or 12)",
                    frame.precision
                )));
            }
        }
        JpegProcess::Lossless {
            predictor,
            point_transform,
        } => {
            if !(2..=16).contains(&frame.precision) {
                return Err(Error::invalid(format!(
                    "JPEG encode: lossless sample precision {} (Table B.2 allows 2..=16)",
                    frame.precision
                )));
            }
            if !(1..=7).contains(&predictor) {
                return Err(Error::invalid(format!(
                    "JPEG encode: lossless predictor selection {predictor} (Table H.1 defines 1..=7 for non-differential frames)"
                )));
            }
            if point_transform >= frame.precision || point_transform > 15 {
                return Err(Error::invalid(format!(
                    "JPEG encode: point transform {point_transform} must be below the precision {} (and ≤ 15, Table B.3)",
                    frame.precision
                )));
            }
        }
    }
    let h_max = comps.iter().map(|c| c.h).max().unwrap_or(1);
    let v_max = comps.iter().map(|c| c.v).max().unwrap_or(1);
    let mut hv_sum = 0u32;
    for (i, c) in comps.iter().enumerate() {
        if !(1..=4).contains(&c.h) || !(1..=4).contains(&c.v) {
            return Err(Error::invalid(format!(
                "JPEG encode: component {i} sampling factors {}x{} (Table B.2 allows 1..=4)",
                c.h, c.v
            )));
        }
        if c.quant_id > 3 || c.huff_id > 3 {
            return Err(Error::invalid(format!(
                "JPEG encode: component {i} table destination out of range (0..=3)"
            )));
        }
        if comps.iter().filter(|o| o.id == c.id).count() != 1 {
            return Err(Error::invalid(format!(
                "JPEG encode: component identifier {} is not unique",
                c.id
            )));
        }
        let want_w = (frame.width as usize * c.h as usize).div_ceil(h_max as usize);
        let want_h = (frame.height as usize * c.v as usize).div_ceil(v_max as usize);
        if c.width != want_w || c.height != want_h {
            return Err(Error::invalid(format!(
                "JPEG encode: component {i} is {}x{} but A.1.1 requires {want_w}x{want_h} (X={} Y={} H={} V={} Hmax={h_max} Vmax={v_max})",
                c.width, c.height, frame.width, frame.height, c.h, c.v
            )));
        }
        if check_samples && c.samples.len() != c.width * c.height {
            return Err(Error::invalid(format!(
                "JPEG encode: component {i} carries {} samples for {}x{}",
                c.samples.len(),
                c.width,
                c.height
            )));
        }
        let limit = 1u32 << frame.precision;
        // (A maximum over the whole plane vectorises; an early-exit
        // search does not.)
        if check_samples && c.samples.iter().fold(0u16, |m, &s| m.max(s)) as u32 >= limit {
            return Err(Error::invalid(format!(
                "JPEG encode: component {i} has a sample outside 0..2^{}",
                frame.precision
            )));
        }
        hv_sum += c.h as u32 * c.v as u32;
    }
    if comps.len() > 1 && hv_sum > 10 {
        return Err(Error::invalid(format!(
            "JPEG encode: Σ Hj × Vj = {hv_sum} exceeds the B.2.3 interleave limit of 10"
        )));
    }
    if comps.len() == 1 && (comps[0].h != 1 || comps[0].v != 1) {
        return Err(Error::invalid(
            "JPEG encode: a single-component frame must use sampling factors 1x1 (A.2.2 orders its data units independently of H/V)",
        ));
    }
    Ok(Geometry {
        h_max: h_max as usize,
        v_max: v_max as usize,
        interleaved: comps.len() > 1,
    })
}

// ---------------------------------------------------------------------------
// Marker segment writers.
// ---------------------------------------------------------------------------

/// Baseline (`SOF0`) needs `P = 8`, table destinations ≤ 1 and 8-bit
/// quantisers (Tables B.2 / B.3 / B.4); anything else in the sequential
/// process is `SOF1`.
fn sequential_is_baseline(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    tables: &JpegTableSet,
) -> bool {
    frame.precision == 8
        && comps.iter().all(|c| {
            c.quant_id <= 1
                && c.huff_id <= 1
                && tables.quant[c.quant_id as usize]
                    .map(|q| q.iter().all(|&v| v <= 255))
                    .unwrap_or(true)
        })
}

/// Write the frame header (B.2.2, Figure B.3).
fn write_sof(
    out: &mut Vec<u8>,
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    tables: &JpegTableSet,
) {
    let arith = frame.entropy == EntropyCoding::Arithmetic;
    let marker = match frame.process {
        JpegProcess::Sequential if arith => markers::SOF9,
        JpegProcess::Progressive if arith => markers::SOF10,
        JpegProcess::Sequential if sequential_is_baseline(frame, comps, tables) => markers::SOF0,
        JpegProcess::Sequential => markers::SOF1,
        JpegProcess::Progressive => markers::SOF2,
        JpegProcess::Lossless { .. } if arith => markers::SOF11,
        JpegProcess::Lossless { .. } => markers::SOF3,
    };
    out.extend_from_slice(&[0xFF, marker]);
    let lf = 8 + 3 * comps.len();
    out.extend_from_slice(&(lf as u16).to_be_bytes());
    out.push(frame.precision);
    out.extend_from_slice(&frame.height.to_be_bytes());
    out.extend_from_slice(&frame.width.to_be_bytes());
    out.push(comps.len() as u8);
    for c in comps {
        out.push(c.id);
        out.push((c.h << 4) | c.v);
        out.push(if frame.process.is_dct() {
            c.quant_id
        } else {
            0
        });
    }
}

/// Write a scan header (B.2.3, Figure B.4) for the listed components.
fn write_sos(
    out: &mut Vec<u8>,
    comps: &[&JpegComponent<'_>],
    dct: bool,
    ss: u8,
    se: u8,
    ah_al: u8,
    zero_unused: bool,
) {
    out.extend_from_slice(&[0xFF, markers::SOS]);
    let ls = 6 + 2 * comps.len();
    out.extend_from_slice(&(ls as u16).to_be_bytes());
    out.push(comps.len() as u8);
    for c in comps {
        out.push(c.id);
        let ta = if dct { c.huff_id } else { 0 };
        if zero_unused && dct {
            // `Td` selects nothing in an AC scan or a DC refinement
            // scan, `Ta` nothing in a DC scan.
            let td = if ss == 0 && ah_al >> 4 == 0 {
                c.huff_id
            } else {
                0
            };
            let ta = if se > 0 { c.huff_id } else { 0 };
            out.push((td << 4) | ta);
            continue;
        }
        out.push((c.huff_id << 4) | ta);
    }
    out.extend_from_slice(&[ss, se, ah_al]);
}

fn write_dri(out: &mut Vec<u8>, ri: u16) {
    out.extend_from_slice(&[0xFF, markers::DRI, 0, 4]);
    out.extend_from_slice(&ri.to_be_bytes());
}

// ---------------------------------------------------------------------------
// Sample preparation: quantised DCT blocks / padded lossless grids.
// ---------------------------------------------------------------------------

/// One component's quantised coefficient blocks on the MCU-padded block
/// grid (`bx_pad × by_pad`); `bx_true × by_true` is the A.2.2
/// non-interleaved extent `ceil(xi / 8) × ceil(yi / 8)`.
struct DctComponent {
    /// Levels in zig-zag order within a block (index `k` of Figure A.6),
    /// the order every entropy coder walks. A level fits 16 bits: the
    /// orthonormal transform bounds `|S| ≤ 8 · 2^(P−1)` and `Q ≥ 1`.
    blocks: Vec<[i16; 64]>,
    /// Per block: bit `k` set when level `k` is non-zero.
    nz: Vec<u64>,
    bx_pad: usize,
    bx_true: usize,
    by_true: usize,
}

/// Bit `k` set for every non-zero level `k`.
#[inline]
fn nonzero_mask(q: &[i16; 64]) -> u64 {
    let mut m = 0u64;
    for (k, &v) in q.iter().enumerate() {
        m |= u64::from(v != 0) << k;
    }
    m
}

/// What the block loop of one component needs besides its samples.
struct BlockQuantiser<'a> {
    c: &'a JpegComponent<'a>,
    level: i32,
    /// `1 / Q` in zig-zag order.
    inv_q: [f32; 64],
    /// `Q` in zig-zag order.
    step: [f32; 64],
    rdo: Option<crate::jpeg::rdq::ScaledRate>,
    bx_pad: usize,
}

impl BlockQuantiser<'_> {
    /// A.2.4 + A.3.1 + A.3.3 + A.3.4 for the block rows `by0..` that
    /// `blocks` / `nz` hold (whole rows of `bx_pad` blocks).
    fn rows(&self, by0: usize, blocks: &mut [[i16; 64]], nz: &mut [u64]) {
        let c = self.c;
        let mut block = [0f32; 64];
        for (i, (dst, mask)) in blocks.iter_mut().zip(nz.iter_mut()).enumerate() {
            let (by, bx) = (by0 + i / self.bx_pad, i % self.bx_pad);
            if bx * 8 + 8 <= c.width && by * 8 + 8 <= c.height {
                for y in 0..8 {
                    let o = (by * 8 + y) * c.width + bx * 8;
                    let row = &c.samples[o..o + 8];
                    for x in 0..8 {
                        block[y * 8 + x] = (row[x] as i32 - self.level) as f32;
                    }
                }
            } else {
                // A.2.4: complete partial blocks / MCUs by replicating the
                // right-most column and the bottom line.
                for y in 0..8 {
                    let sy = (by * 8 + y).min(c.height - 1);
                    let row = &c.samples[sy * c.width..(sy + 1) * c.width];
                    for x in 0..8 {
                        let sx = (bx * 8 + x).min(c.width - 1);
                        block[y * 8 + x] = (row[sx] as i32 - self.level) as f32;
                    }
                }
            }
            fdct8x8(&mut block);
            // Zig-zag order from here on; `S / Q` as `S · (1 / Q)`.
            let mut ratio = [0f32; 64];
            for k in 0..64 {
                ratio[k] = block[ZIGZAG[k]];
            }
            let mut q = [0i32; 64];
            for k in 0..64 {
                ratio[k] *= self.inv_q[k];
                // A.3.4: Sq = round(S / Q), half away from zero.
                // (|S / Q| ≤ 8 · 2^12 here, far inside the helper's range.)
                q[k] = crate::jpeg::fround::round_half_away(ratio[k]);
            }
            if let Some(rate) = &self.rdo {
                let nearest = q;
                crate::jpeg::rdq::quantise_ac(&ratio, &self.step, &nearest, rate, &mut q);
            }
            for k in 0..64 {
                dst[k] = q[k] as i16;
            }
            *mask = nonzero_mask(dst);
        }
    }
}

/// A.2.4 + A.3.1 + A.3.3 + A.3.4: level-shift, transform and quantise
/// every block of every component once; the scan coders then only walk
/// the block grid (statistics pass and emission pass see identical
/// coefficients). With `threads > 1` the block rows of a component are
/// split between that many workers; every block is computed on its own,
/// so the result does not depend on the split.
fn prepare_dct(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    geo: &Geometry,
    tables: &JpegTableSet,
    quantisation: Quantisation,
    threads: usize,
) -> Result<Vec<DctComponent>> {
    let level = 1i32 << (frame.precision - 1);
    let mcus_x = (frame.width as usize).div_ceil(8 * geo.h_max);
    let mcus_y = (frame.height as usize).div_ceil(8 * geo.v_max);
    let mut out = Vec::with_capacity(comps.len());
    for c in comps {
        let quant = tables.quant[c.quant_id as usize].ok_or_else(|| {
            Error::invalid(format!(
                "JPEG encode: quantisation table {} not defined",
                c.quant_id
            ))
        })?;
        let inv_q: [f32; 64] = std::array::from_fn(|k| 1.0 / quant[ZIGZAG[k]].max(1) as f32);
        let step: [f32; 64] = std::array::from_fn(|k| quant[ZIGZAG[k]] as f32);
        // Rate model of the rate-distortion quantiser: the Annex K typical
        // AC table of the component's class (destination 0 luminance, the
        // others chrominance), whatever table the frame ends up coded
        // with, so the levels — and therefore K.2 statistics derived from
        // them — do not depend on the table they are measured against.
        // P = 8 only: the typical tables cannot code the larger 12-bit
        // categories.
        let rdo =
            (quantisation == Quantisation::RateDistortion && frame.precision == 8).then(|| {
                let spec = if c.huff_id == 0 {
                    HuffSpec::k5_ac_luminance()
                } else {
                    HuffSpec::k6_ac_chrominance()
                };
                let mean = quant[1..].iter().map(|&q| q as f32).sum::<f32>() / 63.0;
                crate::jpeg::rdq::AcRate::new(&spec.bits, &spec.vals)
                    .scaled(crate::jpeg::rdq::LAMBDA_SCALE * mean * mean)
            });
        let (bx_pad, by_pad) = if geo.interleaved {
            (mcus_x * c.h as usize, mcus_y * c.v as usize)
        } else {
            (c.width.div_ceil(8), c.height.div_ceil(8))
        };
        let (bx_true, by_true) = (c.width.div_ceil(8), c.height.div_ceil(8));
        let mut blocks = vec![[0i16; 64]; bx_pad * by_pad];
        let mut nz = vec![0u64; bx_pad * by_pad];
        let bq = BlockQuantiser {
            c,
            level,
            inv_q,
            step,
            rdo,
            bx_pad,
        };
        let workers = threads.clamp(1, by_pad.max(1));
        if workers <= 1 {
            bq.rows(0, &mut blocks, &mut nz);
        } else {
            let rows_per = by_pad.div_ceil(workers);
            let chunk = rows_per * bx_pad;
            std::thread::scope(|sc| {
                for (i, (b, m)) in blocks
                    .chunks_mut(chunk)
                    .zip(nz.chunks_mut(chunk))
                    .enumerate()
                {
                    let bq = &bq;
                    sc.spawn(move || bq.rows(i * rows_per, b, m));
                }
            });
        }
        out.push(DctComponent {
            blocks,
            nz,
            bx_pad,
            bx_true,
            by_true,
        });
    }
    Ok(out)
}

/// One component's point-transformed samples on the MCU-padded sample
/// grid (`w_pad × h_pad`, A.2.4 edge replication).
struct LosslessComponent {
    grid: Vec<i32>,
    w_pad: usize,
    h_pad: usize,
}

fn prepare_lossless(
    comps: &[JpegComponent<'_>],
    geo: &Geometry,
    mcus_x: usize,
    mcus_y: usize,
    pt: u8,
) -> Vec<LosslessComponent> {
    comps
        .iter()
        .map(|c| {
            let (w_pad, h_pad) = if geo.interleaved {
                (mcus_x * c.h as usize, mcus_y * c.v as usize)
            } else {
                (c.width, c.height)
            };
            let mut grid = vec![0i32; w_pad * h_pad];
            for y in 0..h_pad {
                let sy = y.min(c.height - 1);
                let row = &c.samples[sy * c.width..(sy + 1) * c.width];
                for x in 0..w_pad {
                    let sx = x.min(c.width - 1);
                    grid[y * w_pad + x] = (row[sx] >> pt) as i32;
                }
            }
            LosslessComponent { grid, w_pad, h_pad }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Block coders (F.1.2 / G.1.2).
// ---------------------------------------------------------------------------

/// F.1.2.1.3: code the DC difference of one block.
#[inline(always)]
fn code_dc<S: SymbolSink>(q: &[i16; 64], pred: &mut i32, table: u8, sink: &mut S) {
    let dc = q[0] as i32;
    let diff = dc - *pred;
    *pred = dc;
    let ssss = category(diff);
    sink.dc(table, ssss as u8, extra_bits(diff, ssss), ssss);
}

/// F.1.2.2.3 (Figures F.2 / F.3) restricted to the zig-zag band
/// `ss..=se` (G.1.2.2 AC first scans with `Al = 0`; the full `1..=63`
/// band is the sequential case): run/size composites in zig-zag order,
/// `ZRL = X'F0'` for 16 zeros, `EOB = X'00'` when the band ends in
/// zeros. `nz` is the block's non-zero mask, so only the non-zero
/// levels are visited and each run is the gap between two set bits.
#[inline(always)]
fn code_ac_band<S: SymbolSink>(
    q: &[i16; 64],
    nz: u64,
    ss: usize,
    se: usize,
    table: u8,
    sink: &mut S,
) {
    // Bits ss..=se.
    let band = (u64::MAX >> (63 - se)) & (u64::MAX << ss);
    let mut m = nz & band;
    let mut next = ss;
    while m != 0 {
        let k = m.trailing_zeros() as usize;
        m &= m - 1;
        let mut run = (k - next) as u32;
        while run > 15 {
            sink.ac(table, 0xF0, 0, 0);
            run -= 16;
        }
        let coef = q[k] as i32;
        let ssss = category(coef);
        let rs = ((run << 4) | ssss) as u8;
        sink.ac(table, rs, extra_bits(coef, ssss), ssss);
        next = k + 1;
    }
    if next <= se {
        sink.ac(table, 0x00, 0, 0);
    }
}

/// Restart-interval bookkeeping shared by every scan coder (E.1.3):
/// after `ri` data units (with more to come) close the interval with
/// `RSTm`, `m` cycling 0..=7 from 0 at the start of the scan.
struct Restarts {
    ri: usize,
    done: usize,
    m: u8,
}

impl Restarts {
    fn new(ri: u16) -> Self {
        Restarts {
            ri: ri as usize,
            done: 0,
            m: 0,
        }
    }

    /// Call before coding the next unit; returns the `m` of the `RSTm`
    /// that closes the previous interval when this unit opens a new one
    /// (the caller emits it and resets its predictions).
    #[inline]
    fn boundary(&mut self) -> Option<u8> {
        let hit = self.ri > 0 && self.done > 0 && self.done.is_multiple_of(self.ri);
        self.done += 1;
        if !hit {
            return None;
        }
        let m = self.m;
        self.m = (self.m + 1) & 7;
        Some(m)
    }
}

/// A.2.3 interleaved MCU walk over the padded block grids: sequential
/// scans code DC + AC of every block, progressive DC scans (`dc_only`)
/// code DC only.
#[inline(always)]
fn code_dct_interleaved<S: SymbolSink>(
    comps: &[JpegComponent<'_>],
    dct: &[DctComponent],
    mcus_x: usize,
    mcus_y: usize,
    ri: u16,
    dc_only: bool,
    sink: &mut S,
) {
    let mut pred = [0i32; 4];
    let mut restarts = Restarts::new(ri);
    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            if let Some(m) = restarts.boundary() {
                sink.restart(m);
                pred = [0; 4];
            }
            for (ci, c) in comps.iter().enumerate() {
                let d = &dct[ci];
                for v in 0..c.v as usize {
                    let row = (my * c.v as usize + v) * d.bx_pad + mx * c.h as usize;
                    for bi in row..row + c.h as usize {
                        let q = &d.blocks[bi];
                        code_dc(q, &mut pred[ci], c.huff_id, sink);
                        if !dc_only {
                            code_ac_band(q, d.nz[bi], 1, 63, c.huff_id, sink);
                        }
                    }
                }
            }
        }
    }
}

/// A.2.2 non-interleaved walk over one component's true block extent.
#[inline(always)]
fn code_dct_single<S: SymbolSink>(
    c: &JpegComponent<'_>,
    d: &DctComponent,
    ri: u16,
    ss: usize,
    se: usize,
    sink: &mut S,
) {
    let mut pred = 0i32;
    let mut restarts = Restarts::new(ri);
    for by in 0..d.by_true {
        for bx in 0..d.bx_true {
            if let Some(m) = restarts.boundary() {
                sink.restart(m);
                pred = 0;
            }
            let bi = by * d.bx_pad + bx;
            let q = &d.blocks[bi];
            if ss == 0 {
                code_dc(q, &mut pred, c.huff_id, sink);
            }
            if se >= 1 {
                code_ac_band(q, d.nz[bi], ss.max(1), se, c.huff_id, sink);
            }
        }
    }
}

/// One DCT scan into a concrete sink.
#[inline(always)]
fn code_dct_scan<S: SymbolSink>(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    geo: &Geometry,
    dct: &[DctComponent],
    plan: &ScanPlan,
    sink: &mut S,
) {
    if plan.comps.len() > 1 {
        let mcus_x = (frame.width as usize).div_ceil(8 * geo.h_max);
        let mcus_y = (frame.height as usize).div_ceil(8 * geo.v_max);
        code_dct_interleaved(
            comps,
            dct,
            mcus_x,
            mcus_y,
            frame.restart_interval,
            plan.se == 0,
            sink,
        );
    } else {
        let ci = plan.comps[0];
        code_dct_single(
            &comps[ci],
            &dct[ci],
            frame.restart_interval,
            plan.ss as usize,
            plan.se as usize,
            sink,
        );
    }
}

/// Annex H lossless scan (interleaved when `Nf > 1`), with the
/// §H.1.2.1 prediction rules: the first sample of the scan and of every
/// restart interval is predicted as `2^(P − Pt − 1)`, the rest of that
/// first line uses `Ra`, later lines use `Rb` at the line start and the
/// selected predictor elsewhere; differences are taken modulo `2^16`
/// and coded per Table H.2 (`SSSS = 16` carries no extra bits).
fn code_lossless(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    geo: &Geometry,
    predictor: u8,
    pt: u8,
    sink: &mut Sink<'_>,
) -> Result<()> {
    let (mcus_x, mcus_y) = if geo.interleaved {
        (
            (frame.width as usize).div_ceil(geo.h_max),
            (frame.height as usize).div_ceil(geo.v_max),
        )
    } else {
        (comps[0].width, comps[0].height)
    };
    let ri = frame.restart_interval as usize;
    if ri > 0 && !ri.is_multiple_of(mcus_x) {
        return Err(Error::invalid(format!(
            "JPEG encode: lossless restart interval {ri} is not a multiple of the {mcus_x} MCUs per MCU-row (T.81 Table B.7)"
        )));
    }
    let grids = prepare_lossless(comps, geo, mcus_x, mcus_y, pt);
    let initial = 1i32 << (frame.precision - pt - 1);
    let mut restarts = Restarts::new(frame.restart_interval);
    // Grid row on which the current interval began, per component.
    let mut first_row: Vec<usize> = vec![0; comps.len()];
    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            let boundary = restarts.boundary();
            if let Some(m) = boundary {
                sink.restart(m);
            }
            if boundary.is_some() {
                for (ci, c) in comps.iter().enumerate() {
                    first_row[ci] = if geo.interleaved {
                        my * c.v as usize
                    } else {
                        my
                    };
                }
            }
            for (ci, c) in comps.iter().enumerate() {
                let g = &grids[ci];
                let (bh, bv) = if geo.interleaved {
                    (c.h as usize, c.v as usize)
                } else {
                    (1, 1)
                };
                for v in 0..bv {
                    for h in 0..bh {
                        let x = mx * bh + h;
                        let y = my * bv + v;
                        let at = |xx: usize, yy: usize| g.grid[yy * g.w_pad + xx];
                        let cur = at(x, y);
                        let px = if y == first_row[ci] {
                            if x == 0 { initial } else { at(x - 1, y) }
                        } else if x == 0 {
                            at(x, y - 1)
                        } else {
                            let ra = at(x - 1, y);
                            let rb = at(x, y - 1);
                            let rc = at(x - 1, y - 1);
                            match predictor {
                                1 => ra,
                                2 => rb,
                                3 => rc,
                                4 => ra + rb - rc,
                                5 => ra + ((rb - rc) >> 1),
                                6 => rb + ((ra - rc) >> 1),
                                _ => (ra + rb) >> 1,
                            }
                        };
                        let diff = ((cur - px) as i64).rem_euclid(65536) as i32;
                        let diff = if diff >= 32768 { diff - 65536 } else { diff };
                        if diff == -32768 {
                            sink.dc_symbol(c.huff_id, 16, 0, 0)?;
                        } else {
                            let ssss = category(diff);
                            sink.dc_symbol(c.huff_id, ssss as u8, extra_bits(diff, ssss), ssss)?;
                        }
                    }
                }
            }
        }
        debug_assert!(grids.iter().all(|g| g.h_pad >= mcus_y));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Arithmetic-coded scans (Annex D, F.1.4, G.1.3).
// ---------------------------------------------------------------------------

/// Statistics and prediction state of one arithmetic-coded scan: one DC
/// and one AC statistics area per table destination (§B.2.3: the scan
/// header's `Td` / `Ta` select the area), one DC prediction per
/// component. Default conditioning (no `DAC`).
struct ArithScan {
    enc: crate::jpeg::arith::ArithEncoder,
    dc: [crate::jpeg::arith::DcStats; 4],
    ac: [crate::jpeg::arith::AcStats; 4],
    /// The statistics areas of AC refinement scans (Table G.2).
    refine: [crate::jpeg::arith::AcRefineStats; 4],
    pred: Vec<crate::jpeg::arith::DcPredictor>,
    out: Vec<u8>,
    restarts: Restarts,
    cond: ArithConditioning,
}

impl ArithScan {
    fn new(ncomp: usize, ri: u16, cond: ArithConditioning) -> Self {
        use crate::jpeg::arith::{ArithEncoder, DcPredictor};
        ArithScan {
            enc: ArithEncoder::new(),
            dc: std::array::from_fn(|_| Self::fresh_dc(cond)),
            ac: std::array::from_fn(|_| Self::fresh_ac(cond)),
            refine: std::array::from_fn(|_| crate::jpeg::arith::AcRefineStats::new()),
            pred: vec![DcPredictor::new(); ncomp],
            out: Vec::new(),
            restarts: Restarts::new(ri),
            cond,
        }
    }

    /// A DC statistics area in its initial state under `cond`.
    fn fresh_dc(cond: ArithConditioning) -> crate::jpeg::arith::DcStats {
        let mut d = crate::jpeg::arith::DcStats::new();
        d.l = cond.dc_lower;
        d.u = cond.dc_upper;
        d
    }

    /// An AC statistics area in its initial state under `cond`.
    fn fresh_ac(cond: ArithConditioning) -> crate::jpeg::arith::AcStats {
        let mut a = crate::jpeg::arith::AcStats::new();
        a.kx = cond.ac_kx;
        a
    }

    /// E.1.3 / F.1.4.3: at a restart boundary flush the coder, write
    /// `RSTm` and re-initialise the statistics areas and predictions.
    fn before_unit(&mut self) {
        let r = &mut self.restarts;
        if r.ri > 0 && r.done > 0 && r.done.is_multiple_of(r.ri) {
            let done = std::mem::take(&mut self.enc).finish();
            self.out.extend_from_slice(&done);
            self.out.extend_from_slice(&[0xFF, markers::RST0 + r.m]);
            r.m = (r.m + 1) & 7;
            for d in &mut self.dc {
                *d = Self::fresh_dc(self.cond);
            }
            for a in &mut self.ac {
                *a = Self::fresh_ac(self.cond);
            }
            for r in &mut self.refine {
                *r = crate::jpeg::arith::AcRefineStats::new();
            }
            for p in &mut self.pred {
                *p = crate::jpeg::arith::DcPredictor::new();
            }
        }
        self.restarts.done += 1;
    }

    /// One block of component `ci` (table destination `dest`): the DC
    /// difference when `ss == 0`, then the zig-zag band `max(ss, 1)..=se`
    /// when `se ≥ 1`. Under a scan script (`ah` / `al`, §G.1.3) the
    /// levels pass through the §A.4 point transform, and a later scan
    /// of a band codes its next bit: the DC bit at the fixed estimate,
    /// the AC band by Figures G.10 / G.11.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &mut self,
        q: &[i16; 64],
        ci: usize,
        dest: usize,
        ss: usize,
        se: usize,
        ah: u8,
        al: u8,
    ) -> Result<()> {
        use crate::jpeg::arith::{Context, encode_ac, encode_ac_refine, encode_dc_diff};
        if ah != 0 {
            if ss == 0 {
                let mut fixed = Context { idx: 0, mps: 0 };
                self.enc
                    .code_bit(&mut fixed, (((q[0] as i32) >> al) & 1) as u8);
            } else {
                let zz: [i32; 64] = std::array::from_fn(|k| q[k] as i32);
                encode_ac_refine(&mut self.enc, &mut self.refine[dest], &zz, ss, se, al);
            }
            return Ok(());
        }
        if ss == 0 {
            let pr = &mut self.pred[ci];
            let dc = (q[0] as i32) >> al;
            let diff = dc - pr.pred;
            // Figure F.8 ends its magnitude categories at X15: `Sz =
            // |diff| − 1` must stay below 2^15.
            if diff.unsigned_abs() > 1 << 15 {
                return Err(Error::invalid(format!(
                    "JPEG encode: DC difference {diff} outside the ±32768 the arithmetic DC model codes"
                )));
            }
            encode_dc_diff(&mut self.enc, &mut self.dc[dest], pr, diff);
            pr.pred = dc;
        }
        if se >= 1 {
            // (An AC level is 16 bits wide: its `Sz` is within X15.)
            let zz: [i32; 64] = if al == 0 {
                std::array::from_fn(|k| q[k] as i32)
            } else {
                std::array::from_fn(|k| progressive::ac_point(q[k], al))
            };
            encode_ac(&mut self.enc, &mut self.ac[dest], &zz, ss.max(1), se);
        }
        Ok(())
    }

    fn finish(mut self) -> Vec<u8> {
        let tail = self.enc.finish();
        self.out.extend_from_slice(&tail);
        self.out
    }
}

/// The entropy-coded segments (with their `RSTm` markers) of one
/// arithmetic-coded DCT scan: the same block walks as the Huffman
/// coders (A.2.3 interleaved MCUs, A.2.2 single-component extent).
fn code_scan_arith(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    geo: &Geometry,
    dct: &[DctComponent],
    plan: &ScanPlan,
) -> Result<Vec<u8>> {
    let mut scan = ArithScan::new(comps.len(), frame.restart_interval, frame.conditioning);
    let (ss, se) = (plan.ss as usize, plan.se as usize);
    let (ah, al) = (plan.ah, plan.al);
    if plan.comps.len() > 1 {
        let mcus_x = (frame.width as usize).div_ceil(8 * geo.h_max);
        let mcus_y = (frame.height as usize).div_ceil(8 * geo.v_max);
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                scan.before_unit();
                for &ci in &plan.comps {
                    let (c, d) = (&comps[ci], &dct[ci]);
                    for v in 0..c.v as usize {
                        for h in 0..c.h as usize {
                            let q = &d.blocks
                                [(my * c.v as usize + v) * d.bx_pad + mx * c.h as usize + h];
                            scan.block(q, ci, c.huff_id as usize, ss, se, ah, al)?;
                        }
                    }
                }
            }
        }
    } else {
        let ci = plan.comps[0];
        let (c, d) = (&comps[ci], &dct[ci]);
        for by in 0..d.by_true {
            for bx in 0..d.bx_true {
                scan.before_unit();
                scan.block(
                    &d.blocks[by * d.bx_pad + bx],
                    ci,
                    c.huff_id as usize,
                    ss,
                    se,
                    ah,
                    al,
                )?;
            }
        }
    }
    Ok(scan.finish())
}

/// The entropy-coded segments (with their `RSTm` markers) of an Annex H
/// lossless scan under arithmetic coding (§H.1.2.3): the sample walk
/// and the §H.1.2.1 predictions of [`code_lossless`], each difference
/// coded by the Table H.3 decision tree in the statistics area of the
/// component's table destination, conditioned on the differences coded
/// for the sample to its left (`Da`) and above it (`Db`) in the
/// component — zero where there is none in the scan or restart interval
/// (§H.1.2.3.1) — under the frame's `L` / `U` bounds.
fn code_lossless_arith(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    geo: &Geometry,
    predictor: u8,
    pt: u8,
) -> Result<Vec<u8>> {
    use crate::jpeg::arith::{ArithEncoder, LosslessStats, encode_lossless_diff};
    let (mcus_x, mcus_y) = if geo.interleaved {
        (
            (frame.width as usize).div_ceil(geo.h_max),
            (frame.height as usize).div_ceil(geo.v_max),
        )
    } else {
        (comps[0].width, comps[0].height)
    };
    let ri = frame.restart_interval as usize;
    if ri > 0 && !ri.is_multiple_of(mcus_x) {
        return Err(Error::invalid(format!(
            "JPEG encode: lossless restart interval {ri} is not a multiple of the {mcus_x} MCUs per MCU-row (T.81 Table B.7)"
        )));
    }
    let grids = prepare_lossless(comps, geo, mcus_x, mcus_y, pt);
    let initial = 1i32 << (frame.precision - pt - 1);
    let cond = frame.conditioning;
    let mut stats: [LosslessStats; 4] = std::array::from_fn(|_| {
        let mut s = LosslessStats::new();
        (s.l, s.u) = (cond.dc_lower, cond.dc_upper);
        s
    });
    // The differences coded so far, on each component's sample grid.
    let mut coded: Vec<Vec<i32>> = grids.iter().map(|g| vec![0i32; g.grid.len()]).collect();
    let mut enc = ArithEncoder::new();
    let mut out = Vec::new();
    let mut restarts = Restarts::new(frame.restart_interval);
    // Grid row on which the current interval began, per component.
    let mut first_row: Vec<usize> = vec![0; comps.len()];
    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            if let Some(m) = restarts.boundary() {
                // E.1.3 / H.1.2.3.4: flush the coder, write `RSTm`, and
                // start over with fresh statistics and no history.
                out.extend_from_slice(&std::mem::take(&mut enc).finish());
                out.extend_from_slice(&[0xFF, markers::RST0 + m]);
                for s in &mut stats {
                    s.reset();
                }
                for d in &mut coded {
                    d.fill(0);
                }
                for (ci, c) in comps.iter().enumerate() {
                    first_row[ci] = if geo.interleaved {
                        my * c.v as usize
                    } else {
                        my
                    };
                }
            }
            for (ci, c) in comps.iter().enumerate() {
                let g = &grids[ci];
                let (bh, bv) = if geo.interleaved {
                    (c.h as usize, c.v as usize)
                } else {
                    (1, 1)
                };
                for v in 0..bv {
                    for h in 0..bh {
                        let x = mx * bh + h;
                        let y = my * bv + v;
                        let at = |xx: usize, yy: usize| g.grid[yy * g.w_pad + xx];
                        let cur = at(x, y);
                        let px = if y == first_row[ci] {
                            if x == 0 { initial } else { at(x - 1, y) }
                        } else if x == 0 {
                            at(x, y - 1)
                        } else {
                            let ra = at(x - 1, y);
                            let rb = at(x, y - 1);
                            let rc = at(x - 1, y - 1);
                            match predictor {
                                1 => ra,
                                2 => rb,
                                3 => rc,
                                4 => ra + rb - rc,
                                5 => ra + ((rb - rc) >> 1),
                                6 => rb + ((ra - rc) >> 1),
                                _ => (ra + rb) >> 1,
                            }
                        };
                        // Modulo 2^16, as the representative in
                        // −32768..=32767 (`Sz = |diff| − 1 < 2^15`).
                        let diff = ((cur - px) as i64).rem_euclid(65536) as i32;
                        let diff = if diff >= 32768 { diff - 65536 } else { diff };
                        let d = &mut coded[ci];
                        let i = y * g.w_pad + x;
                        let da = if x == 0 { 0 } else { d[i - 1] };
                        // (Rows of an earlier interval were cleared.)
                        let db = if y == 0 { 0 } else { d[i - g.w_pad] };
                        encode_lossless_diff(
                            &mut enc,
                            &mut stats[c.huff_id as usize],
                            da,
                            db,
                            diff,
                        )?;
                        d[i] = diff;
                    }
                }
            }
        }
    }
    out.extend_from_slice(&enc.finish());
    Ok(out)
}

// ---------------------------------------------------------------------------
// Scan plans.
// ---------------------------------------------------------------------------

/// One scan of the frame: which components, and the spectral band.
struct ScanPlan {
    comps: Vec<usize>,
    ss: u8,
    se: u8,
    /// Successive approximation bit positions (0 / 0 outside a script).
    ah: u8,
    al: u8,
    /// A scan of a [`ScanScript`]: coded by the §G.1.2 / §G.1.3
    /// procedures with point transform, refinement and end-of-band runs.
    scripted: bool,
    /// The Huffman tables of the scan come from its statistics, so they
    /// carry the `EOBn` codes of the runs that occur (Table G.1).
    eob_runs: bool,
    /// Close an end-of-band run of a refinement scan once more than
    /// this many correction bits are buffered for it (`usize::MAX`: the
    /// run is limited by Table G.1 alone).
    correction_limit: usize,
}

/// The scan structure of a frame beyond what [`JpegFrame`] carries.
#[derive(Clone, Copy, Default)]
struct ScanControl<'a> {
    /// The scans of a progressive frame (`None`: the built-in spectral
    /// selection, coded without end-of-band runs).
    script: Option<&'a ScanScript>,
    /// [`StreamLayout::LibjpegCompatible`].
    compat: bool,
    /// Fit and define the Huffman tables scan by scan.
    per_scan: bool,
    /// Scripted AC scans may use end-of-band runs.
    eob_runs: bool,
}

/// The scans of a frame in emission order (G.1.1.1.1: the first scan of
/// every component in a progressive frame is a DC scan; AC scans are
/// non-interleaved).
fn scan_plans(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    ctl: &ScanControl<'_>,
) -> Vec<ScanPlan> {
    let all: Vec<usize> = (0..comps.len()).collect();
    let plain = |comps: Vec<usize>, ss: u8, se: u8| ScanPlan {
        comps,
        ss,
        se,
        ah: 0,
        al: 0,
        scripted: false,
        eob_runs: false,
        correction_limit: usize::MAX,
    };
    match frame.process {
        JpegProcess::Sequential => vec![plain(all, 0, 63)],
        JpegProcess::Lossless { predictor, .. } => vec![plain(all, predictor, 0)],
        JpegProcess::Progressive => {
            if let Some(script) = ctl.script {
                return script
                    .scans
                    .iter()
                    .map(|s| ScanPlan {
                        comps: s.components.iter().map(|&c| c as usize).collect(),
                        ss: s.ss,
                        se: s.se,
                        ah: s.ah,
                        al: s.al,
                        scripted: true,
                        eob_runs: ctl.eob_runs,
                        correction_limit: if ctl.compat {
                            progressive::COMPAT_CORRECTION_LIMIT
                        } else {
                            usize::MAX
                        },
                    })
                    .collect();
            }
            let mut plans = vec![plain(all, 0, 0)];
            for ci in 0..comps.len() {
                plans.push(plain(vec![ci], 1, 5));
                plans.push(plain(vec![ci], 6, 63));
            }
            plans
        }
    }
}

/// Drive the entropy coder over one scan, feeding `sink`.
fn code_scan(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    geo: &Geometry,
    dct: Option<&[DctComponent]>,
    plan: &ScanPlan,
    sink: &mut Sink<'_>,
) -> Result<()> {
    match frame.process {
        JpegProcess::Lossless {
            predictor,
            point_transform,
        } => code_lossless(frame, comps, geo, predictor, point_transform, sink),
        JpegProcess::Sequential | JpegProcess::Progressive => {
            let dct = dct.expect("DCT blocks prepared");
            match sink {
                Sink::Count { dc, ac } => {
                    let mut s = CountSink { dc, ac };
                    if plan.scripted {
                        progressive::code_scripted_scan(frame, comps, geo, dct, plan, &mut s);
                    } else {
                        code_dct_scan(frame, comps, geo, dct, plan, &mut s);
                    }
                    Ok(())
                }
                Sink::Emit { writer, tables } => {
                    let mut s = EmitSink::new(writer, tables);
                    if plan.scripted {
                        progressive::code_scripted_scan(frame, comps, geo, dct, plan, &mut s);
                    } else {
                        code_dct_scan(frame, comps, geo, dct, plan, &mut s);
                    }
                    s.sync();
                    s.check()
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public frame API.
// ---------------------------------------------------------------------------

/// Gather the DC / AC symbol statistics of one frame (K.2 input) into
/// `dc_stats` / `ac_stats` (indexed by table destination), so that
/// optimal tables can be derived — possibly across many frames sharing
/// one table set. `tables` only needs its quantisation tables populated.
pub fn gather_stats(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    tables: &JpegTableSet,
    dc_stats: &mut [HuffStats; 4],
    ac_stats: &mut [HuffStats; 4],
) -> Result<()> {
    let geo = validate(frame, comps)?;
    let dct = if frame.process.is_dct() {
        Some(prepare_dct(
            frame,
            comps,
            &geo,
            tables,
            Quantisation::Nearest,
            1,
        )?)
    } else {
        None
    };
    let mut sink = Sink::Count {
        dc: dc_stats,
        ac: ac_stats,
    };
    for plan in scan_plans(frame, comps, &ScanControl::default()) {
        code_scan(frame, comps, &geo, dct.as_deref(), &plan, &mut sink)?;
    }
    Ok(())
}

/// Encode one complete frame as a JPEG datastream: `SOI`, the `DQT`
/// segments (only when `emit_tables`), `SOFn`, then per scan the `DHT`
/// segments of the destinations it is the first to use (only when
/// `emit_tables`), `DRI` ahead of the first scan (when a restart
/// interval is set), `SOS` + entropy-coded segment; finally `EOI`.
/// With `emit_tables = false` the stream is a §B.5 abbreviated image
/// segment that relies on the same [`JpegTableSet`] having been
/// installed from a [`JpegTableSet::tables_stream`] (TIFF `JPEGTables`).
pub fn encode_frame(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    tables: &JpegTableSet,
    emit_tables: bool,
) -> Result<Vec<u8>> {
    encode_frame_with_meta(frame, comps, tables, emit_tables, &[])
}

/// [`encode_frame`] with caller-supplied marker segments (`APPn` /
/// `COM`, already framed as `FF xx Lp …`) inserted directly after `SOI`.
pub fn encode_frame_with_meta(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    tables: &JpegTableSet,
    emit_tables: bool,
    meta: &[u8],
) -> Result<Vec<u8>> {
    let geo = validate(frame, comps)?;
    let dct = frame.process.is_dct();
    let scan_tables = build_scan_tables(comps, tables, dct)?;
    let blocks = if dct {
        Some(prepare_dct(
            frame,
            comps,
            &geo,
            tables,
            Quantisation::Nearest,
            1,
        )?)
    } else {
        None
    };
    emit_frame(
        frame,
        comps,
        &geo,
        blocks.as_deref(),
        tables,
        &scan_tables,
        emit_tables,
        meta,
        &ScanControl::default(),
    )
}

/// The options-level encode: quantise every block once (`quantisation`),
/// optionally replace the Huffman tables by K.2 optimal ones derived from
/// those very levels (`optimise`), then emit the frame (`emit` = `false`:
/// derive the tables only). Returns the stream and the tables it uses.
#[allow(clippy::too_many_arguments)]
fn encode_frame_opts(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    tables: &JpegTableSet,
    optimise: bool,
    emit: bool,
    emit_tables: bool,
    meta: &[u8],
    quantisation: Quantisation,
    threads: usize,
    ctl: &ScanControl<'_>,
) -> Result<(Vec<u8>, JpegTableSet)> {
    let geo = validate(frame, comps)?;
    let dct = frame.process.is_dct();
    let blocks = if dct {
        Some(prepare_dct(
            frame,
            comps,
            &geo,
            tables,
            quantisation,
            threads,
        )?)
    } else {
        None
    };
    let mut t = tables.clone();
    // (Tables fitted scan by scan are derived where they are written.)
    let per_scan = ctl.per_scan && dct;
    if optimise && frame.entropy == EntropyCoding::Huffman && !per_scan {
        let mut dc: [HuffStats; 4] = Default::default();
        let mut ac: [HuffStats; 4] = Default::default();
        let mut sink = Sink::Count {
            dc: &mut dc,
            ac: &mut ac,
        };
        for plan in scan_plans(frame, comps, ctl) {
            code_scan(frame, comps, &geo, blocks.as_deref(), &plan, &mut sink)?;
        }
        for i in 0..4 {
            if !dc[i].is_empty() {
                t.dc[i] = Some(dc[i].to_spec());
            }
            if !ac[i].is_empty() {
                t.ac[i] = Some(ac[i].to_spec());
            }
        }
    }
    if !emit {
        return Ok((Vec::new(), t));
    }
    let scan_tables = build_scan_tables(comps, &t, dct)?;
    let data = emit_frame(
        frame,
        comps,
        &geo,
        blocks.as_deref(),
        &t,
        &scan_tables,
        emit_tables,
        meta,
        ctl,
    )?;
    Ok((data, t))
}

/// The code tables of every destination `comps` reference.
fn build_scan_tables(
    comps: &[JpegComponent<'_>],
    tables: &JpegTableSet,
    dct: bool,
) -> Result<ScanTables> {
    let mut scan_tables = ScanTables {
        dc: [None, None, None, None],
        ac: [None, None, None, None],
    };
    for c in comps {
        let id = c.huff_id as usize;
        if scan_tables.dc[id].is_none() {
            let spec = tables.dc[id].as_ref().ok_or_else(|| {
                Error::invalid(format!("JPEG encode: DC Huffman table {id} not defined"))
            })?;
            scan_tables.dc[id] = Some(HuffCodes::from_spec(spec)?);
        }
        if dct && scan_tables.ac[id].is_none() {
            let spec = tables.ac[id].as_ref().ok_or_else(|| {
                Error::invalid(format!("JPEG encode: AC Huffman table {id} not defined"))
            })?;
            scan_tables.ac[id] = Some(HuffCodes::from_spec(spec)?);
        }
    }
    Ok(scan_tables)
}

/// Entropy-code a validated coefficient record
/// ([`crate::encode_coefficients`]): the record's quantisation tables,
/// Annex K typical (or K.2 optimal, from a counting pass over the very
/// blocks) Huffman tables, the given DCT process and restart interval;
/// a JFIF `APP0` when `jfif`, the record's Adobe `APP14` flag when set,
/// then `meta` under `policy`.
pub(crate) fn encode_coefficient_frame(
    coefs: &crate::coefficients::JpegCoefficients,
    opts: &EncodeOptions,
    optimal: bool,
    jfif: bool,
    meta: &Metadata,
) -> Result<Vec<u8>> {
    let (entropy, policy) = (opts.entropy, opts.jfif);
    let nf = coefs.components.len();
    let compat = opts.layout == StreamLayout::LibjpegCompatible;
    // A luma + chroma frame: three components that are not flagged or
    // named as R, G, B.
    let ycbcr = nf == 3
        && coefs.adobe_transform != Some(0)
        && !coefs.components.iter().map(|c| c.id).eq(*b"RGB");
    let setup = opts.scan_setup(nf, ycbcr, optimal, false)?;
    let ctl = setup.ctl();
    let frame = JpegFrame::new(
        coefs.width,
        coefs.height,
        coefs.precision,
        opts.process,
        opts.restart_interval,
    )
    .with_marker_order(opts.marker_order)
    .with_entropy(entropy)
    .with_conditioning(opts.conditioning);
    let comps: Vec<JpegComponent<'static>> = coefs
        .components
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (xi, yi) = component_extent(coefs, i);
            // §A.2.2: a single-component frame is coded non-interleaved
            // whatever its sampling factors, so it is written as `1 × 1`
            // (the blocks over real samples are the same).
            let (h, v) = if coefs.components.len() == 1 {
                (1, 1)
            } else {
                (c.h, c.v)
            };
            JpegComponent {
                id: c.id,
                samples: &[],
                width: xi,
                height: yi,
                h,
                v,
                quant_id: c.quant_id,
                huff_id: if let (true, Some(t)) = (compat, coefs.entropy_tables.get(i)) {
                    t.0
                } else if i == 0 {
                    0
                } else {
                    1
                },
            }
        })
        .collect();
    let geo = validate_geometry(&frame, &comps, false)?;
    let blocks: Vec<DctComponent> = coefs
        .components
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (bx_pad, _) = coefs.block_grid(i);
            let (bx_true, by_true) = coefs.block_extent(i);
            // Natural order → zig-zag (`validate` bounds every level
            // within 16 bits).
            let blocks: Vec<[i16; 64]> = c
                .blocks
                .iter()
                .map(|b| std::array::from_fn(|k| b[ZIGZAG[k]] as i16))
                .collect();
            let nz = blocks.iter().map(nonzero_mask).collect();
            DctComponent {
                blocks,
                nz,
                bx_pad,
                bx_true,
                by_true,
            }
        })
        .collect();
    let mut tables = JpegTableSet::typical(50, coefs.precision, false, comps.len());
    tables.quant = coefs.quant_tables;
    for th in 2..4 {
        // Destinations past the two of Annex K start from the chroma
        // tables.
        if comps.iter().any(|c| c.huff_id as usize == th) {
            tables.dc[th] = tables.dc[1].clone().or_else(|| tables.dc[0].clone());
            tables.ac[th] = tables.ac[1].clone().or_else(|| tables.ac[0].clone());
        }
    }
    if comps.iter().any(|c| c.huff_id == 1) && tables.dc[1].is_none() {
        tables.dc[1] = Some(HuffSpec::k4_dc_chrominance());
        tables.ac[1] = Some(HuffSpec::k6_ac_chrominance());
    }
    if optimal && entropy == EntropyCoding::Huffman && !ctl.per_scan {
        let mut dc: [HuffStats; 4] = Default::default();
        let mut ac: [HuffStats; 4] = Default::default();
        {
            let mut sink = Sink::Count {
                dc: &mut dc,
                ac: &mut ac,
            };
            for plan in scan_plans(&frame, &comps, &ctl) {
                code_scan(&frame, &comps, &geo, Some(&blocks), &plan, &mut sink)?;
            }
        }
        for t in 0..4 {
            if !dc[t].is_empty() {
                tables.dc[t] = Some(dc[t].to_spec());
            }
            if !ac[t].is_empty() {
                tables.ac[t] = Some(ac[t].to_spec());
            }
        }
    }
    let scan_tables = build_scan_tables(&comps, &tables, true)?;
    let mut head = Vec::new();
    if jfif {
        write_jfif_app0(&mut head);
    }
    if let Some(t) = coefs.adobe_transform {
        write_adobe_app14(&mut head, t);
    }
    let mut data = emit_frame(
        &frame,
        &comps,
        &geo,
        Some(&blocks),
        &tables,
        &scan_tables,
        true,
        &head,
        &ctl,
    )?;
    if !meta.is_empty() || policy != JfifPolicy::Auto {
        data = crate::metadata::embed_metadata(&data, meta, policy)?;
    }
    Ok(data)
}

/// §A.1.1 component dimensions `(xi, yi)` of a coefficient record.
fn component_extent(coefs: &crate::coefficients::JpegCoefficients, ci: usize) -> (usize, usize) {
    let hm = coefs
        .components
        .iter()
        .map(|c| c.h)
        .max()
        .unwrap_or(1)
        .max(1) as usize;
    let vm = coefs
        .components
        .iter()
        .map(|c| c.v)
        .max()
        .unwrap_or(1)
        .max(1) as usize;
    let c = &coefs.components[ci];
    (
        (coefs.width as usize * c.h as usize).div_ceil(hm),
        (coefs.height as usize * c.v as usize).div_ceil(vm),
    )
}

/// The marker segments and entropy-coded segments of one frame whose
/// blocks (DCT) or samples (lossless) are ready.
#[allow(clippy::too_many_arguments)]
fn emit_frame(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    geo: &Geometry,
    blocks: Option<&[DctComponent]>,
    tables: &JpegTableSet,
    scan_tables: &ScanTables,
    emit_tables: bool,
    meta: &[u8],
    ctl: &ScanControl<'_>,
) -> Result<Vec<u8>> {
    let dct = frame.process.is_dct();
    // Marker order (B.2.4 / B.2.1 allow tables anywhere before the scan
    // that uses them). Default: DQT ahead of the frame header, which
    // references the quantisation destinations; then SOFn; then, ahead
    // of each scan, the DHT segments of the destinations that scan is
    // the first to use; DRI once, ahead of the first SOS. A sequential
    // or lossless frame therefore reads `DQT… SOFn DHT… [DRI] SOS`, and
    // a progressive one carries its AC tables in front of the first AC
    // scan of each destination. `MarkerOrder` moves the frame header to
    // either end of the table segments.
    let order = frame.marker_order;
    let arith = frame.entropy == EntropyCoding::Arithmetic;
    // Tables fitted to each scan are (re)defined ahead of that scan.
    let per_scan = ctl.per_scan && dct && !arith;
    if per_scan && (!emit_tables || order == MarkerOrder::TablesBeforeFrame) {
        return Err(Error::unsupported(
            "JPEG encode: Huffman tables fitted scan by scan are defined ahead of each scan (not with an abbreviated stream or the tables-first marker order)",
        ));
    }
    let mut out = vec![0xFF, markers::SOI];
    out.extend_from_slice(meta);
    let write_dqt = |out: &mut Vec<u8>| {
        if emit_tables && dct {
            for tq in 0..4u8 {
                if comps.iter().any(|c| c.quant_id == tq) {
                    tables.write_quant_table(out, tq as usize);
                }
            }
        }
    };
    let plans = scan_plans(frame, comps, ctl);
    let uses_dc = |plan: &ScanPlan| (plan.ss == 0 && plan.ah == 0) || !dct;
    let uses_ac = |plan: &ScanPlan| dct && plan.se > 0;
    // The (class, destination) pairs scan `plan` codes with, in the
    // order their segments are written: by class in the native layout,
    // by destination (in component order) in the compatible one.
    let scan_dests = |plan: &ScanPlan| -> Vec<(u8, usize)> {
        let mut v: Vec<(u8, usize)> = Vec::new();
        let mut push = |class: u8, th: usize| {
            if !v.contains(&(class, th)) {
                v.push((class, th));
            }
        };
        if ctl.compat {
            for &ci in &plan.comps {
                let th = comps[ci].huff_id as usize;
                if uses_dc(plan) {
                    push(0, th);
                }
                if uses_ac(plan) {
                    push(1, th);
                }
            }
        } else {
            for class in [0u8, 1u8] {
                let used = if class == 0 {
                    uses_dc(plan)
                } else {
                    uses_ac(plan)
                };
                if used {
                    for &ci in &plan.comps {
                        push(class, comps[ci].huff_id as usize);
                    }
                }
            }
        }
        v
    };
    let mut emitted = [[false; 4]; 2];
    // The DHT segments scan `plan` is the first to need.
    let mut write_dht = |out: &mut Vec<u8>, plan: &ScanPlan| {
        if !emit_tables || arith || per_scan {
            return;
        }
        for (class, th) in scan_dests(plan) {
            if !emitted[class as usize][th] {
                emitted[class as usize][th] = true;
                tables.write_huffman_table(out, class, th);
            }
        }
    };
    // B.2.4.3: non-default arithmetic conditioning of every destination
    // the frame names, DC entries (`Tc = 0`, `Cs = L + 16 U`) then AC
    // ones (`Tc = 1`, `Cs = Kx`).
    let write_dac = |out: &mut Vec<u8>| {
        if !arith || ctl.compat || frame.conditioning == ArithConditioning::default() {
            return;
        }
        let mut dests: Vec<u8> = comps.iter().map(|c| c.huff_id).collect();
        dests.sort_unstable();
        dests.dedup();
        let cond = frame.conditioning;
        // The lossless process has one statistics area per destination,
        // conditioned by the `Tc = 0` bounds (H.1.2.3.3); `Kx` has no
        // meaning there. Nothing to write when only `Kx` is non-default.
        let dc_default = ArithConditioning::default();
        if !dct && (cond.dc_lower, cond.dc_upper) == (dc_default.dc_lower, dc_default.dc_upper) {
            return;
        }
        let entries = if dct { 2 } else { 1 };
        out.extend_from_slice(&[0xFF, markers::DAC]);
        out.extend_from_slice(&((2 + 2 * entries * dests.len()) as u16).to_be_bytes());
        for &tb in &dests {
            out.extend_from_slice(&[tb, cond.dc_lower | (cond.dc_upper << 4)]);
        }
        if dct {
            for &tb in &dests {
                out.extend_from_slice(&[0x10 | tb, cond.ac_kx]);
            }
        }
    };
    // The compatible layout states the conditioning of the statistics a
    // scan codes with ahead of that scan, default or not.
    let write_scan_dac = |out: &mut Vec<u8>, plan: &ScanPlan| {
        if !arith || !ctl.compat || !emit_tables {
            return;
        }
        let cond = frame.conditioning;
        let mut body: Vec<u8> = Vec::new();
        for (class, th) in scan_dests(plan) {
            // An AC refinement scan has its own statistics area but is
            // announced like any AC scan.
            if class == 0 {
                body.extend_from_slice(&[th as u8, cond.dc_lower | (cond.dc_upper << 4)]);
            } else {
                body.extend_from_slice(&[0x10 | th as u8, cond.ac_kx]);
            }
        }
        if body.is_empty() {
            return;
        }
        out.extend_from_slice(&[0xFF, markers::DAC]);
        out.extend_from_slice(&((2 + body.len()) as u16).to_be_bytes());
        out.extend_from_slice(&body);
    };
    match order {
        MarkerOrder::QuantFrameHuffman => {
            write_dqt(&mut out);
            write_sof(&mut out, frame, comps, tables);
            write_dac(&mut out);
        }
        MarkerOrder::TablesBeforeFrame => {
            write_dqt(&mut out);
            for plan in &plans {
                write_dht(&mut out, plan);
            }
            write_dac(&mut out);
            write_sof(&mut out, frame, comps, tables);
        }
        MarkerOrder::FrameBeforeTables => {
            write_sof(&mut out, frame, comps, tables);
            write_dqt(&mut out);
            write_dac(&mut out);
        }
    }
    let lossless_pt = match frame.process {
        JpegProcess::Lossless {
            point_transform, ..
        } => point_transform & 0x0F,
        _ => 0,
    };
    for (si, plan) in plans.into_iter().enumerate() {
        let scan_comps: Vec<&JpegComponent<'_>> = plan.comps.iter().map(|&i| &comps[i]).collect();
        // Tables for this scan alone (K.2 over its own symbols).
        let mut fitted: Option<ScanTables> = None;
        if per_scan {
            let dests = scan_dests(&plan);
            if !dests.is_empty() {
                let mut dc: [HuffStats; 4] = Default::default();
                let mut ac: [HuffStats; 4] = Default::default();
                {
                    let mut sink = Sink::Count {
                        dc: &mut dc,
                        ac: &mut ac,
                    };
                    code_scan(frame, comps, geo, blocks, &plan, &mut sink)?;
                }
                let mut local = ScanTables {
                    dc: [None, None, None, None],
                    ac: [None, None, None, None],
                };
                for (class, th) in dests {
                    let spec = if class == 0 {
                        dc[th].to_spec()
                    } else {
                        ac[th].to_spec()
                    };
                    write_huffman_spec(&mut out, class, th, &spec);
                    let codes = Some(HuffCodes::from_spec(&spec)?);
                    if class == 0 {
                        local.dc[th] = codes;
                    } else {
                        local.ac[th] = codes;
                    }
                }
                fitted = Some(local);
            }
        } else {
            write_dht(&mut out, &plan);
        }
        write_scan_dac(&mut out, &plan);
        if si == 0 && frame.restart_interval > 0 {
            write_dri(&mut out, frame.restart_interval);
        }
        let ah_al = if dct {
            (plan.ah << 4) | plan.al
        } else {
            lossless_pt
        };
        write_sos(
            &mut out,
            &scan_comps,
            dct,
            plan.ss,
            plan.se,
            ah_al,
            ctl.compat,
        );
        if arith {
            let segment = match frame.process {
                JpegProcess::Lossless {
                    predictor,
                    point_transform,
                } => code_lossless_arith(frame, comps, geo, predictor, point_transform)?,
                _ => {
                    let dct_blocks = blocks.expect("DCT blocks prepared");
                    code_scan_arith(frame, comps, geo, dct_blocks, &plan)?
                }
            };
            out.extend_from_slice(&segment);
            continue;
        }
        let mut writer = BitWriter::new();
        {
            let mut sink = Sink::Emit {
                writer: &mut writer,
                tables: fitted.as_ref().unwrap_or(scan_tables),
            };
            code_scan(frame, comps, geo, blocks, &plan, &mut sink)?;
        }
        out.extend_from_slice(&writer.finish());
    }
    out.extend_from_slice(&[0xFF, markers::EOI]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Typed options driver.
// ---------------------------------------------------------------------------

/// How the DCT processes choose the quantised level of each coefficient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Quantisation {
    /// T.81 §A.3.4 as written: `Sq = Round(S / Q)` for every coefficient.
    Nearest,
    /// The DC level as §A.3.4; the AC levels of each block chosen
    /// together to minimise squared error plus `λ ×` the bits the
    /// sequential Huffman coding of the block takes. Each level may keep
    /// its rounded value, move one step towards zero, or become zero,
    /// so the decoder sees ordinary levels (any T.81 decoder reads the
    /// stream). For the same `quality` the file is smaller and the PSNR
    /// slightly lower; at equal PSNR the file is about 3.5 % smaller
    /// (README, *Encoder quality*). The default.
    #[default]
    RateDistortion,
}

/// Which Huffman tables the frame is coded with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum HuffmanTables {
    /// Annex K.3 "typical" tables (K.3–K.6; the lossless DC table for
    /// `SOF3`). At `P = 12` the DC / AC categories exceed the alphabet
    /// of the typical tables (Tables F.6 / F.7), so the DCT processes
    /// fall back to [`HuffmanTables::Optimal`] there.
    #[default]
    Typical,
    /// Annex K.2 optimal tables derived from the frame's own symbol
    /// statistics (a counting pass precedes the emission pass).
    Optimal,
    /// K.2 optimal tables fitted to each scan of a progressive frame
    /// and defined ahead of that scan (the bands and bit planes of a
    /// progression have very different statistics); the same as
    /// [`HuffmanTables::Optimal`] for the single scan of the other
    /// processes. Not available with `abbreviated` streams or
    /// [`MarkerOrder::TablesBeforeFrame`].
    PerScan,
}

/// How the colour space is signalled in the stream (marker segments +
/// component identifiers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ColorSignalling {
    /// One component → JFIF grayscale; three → JFIF YCbCr (ids 1/2/3);
    /// four → Adobe CMYK (APP14 `transform = 0`, samples inverted on
    /// the wire; `Cmyk { adobe_transform: Some(0) }`).
    #[default]
    Auto,
    /// JFIF APP0 (T.871): grayscale or YCbCr with ids 1 / 2 / 3.
    Jfif,
    /// Three components of untransformed R/G/B: Adobe APP14
    /// `transform = 0` and component ids `'R' / 'G' / 'B'`, no JFIF.
    Rgb,
    /// Four components. `adobe_transform = None` writes no APP14
    /// ("regular" CMYK, samples coded as given); `Some(0)` writes Adobe
    /// APP14 `transform = 0` and inverts every sample on the wire;
    /// `Some(2)` writes `transform = 2` (YCCK — the caller supplies
    /// `Y / Cb / Cr / K`) and inverts only the fourth component.
    Cmyk { adobe_transform: Option<u8> },
    /// No colour-signalling segment at all; component ids 1..=Nf.
    None,
}

/// Typed encoder options — the single knob set behind the root
/// [`crate::encode`] / [`crate::encode_rgb8`] entry points, the
/// plane-level [`EncodeOptions::encode`] writer and the registry
/// encoder's `CodecOptions`.
///
/// Construct with [`EncodeOptions::default`] / [`EncodeOptions::new`]
/// and the `with_*` builders; the fields stay readable. `precision`,
/// `sampling` and `table_ids` describe caller-supplied planes for the
/// plane-level writer — the root [`crate::encode`] derives precision
/// and sampling from the [`JpegImage`](crate::JpegImage) it is given
/// and ignores those two fields, [`crate::encode_rgb8`] takes its
/// chroma layout from [`EncodeOptions::chroma`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EncodeOptions {
    /// Quality factor 1..=100 (DCT processes; see [`scaled_quant_table`]).
    pub quality: u8,
    /// Typical (Annex K.3) or optimal (Annex K.2, the default) Huffman
    /// tables.
    pub tables: HuffmanTables,
    /// Sequential / progressive / lossless.
    pub process: JpegProcess,
    /// Sample precision `P`: 8 or 12 for the DCT processes, 2..=16 for
    /// lossless.
    pub precision: u8,
    /// Restart interval in MCUs (0 = none). Lossless: a multiple of the
    /// MCUs per MCU-row (Table B.7).
    pub restart_interval: u16,
    /// Emit the §B.5 abbreviated pair: a table-less frame stream plus a
    /// separate tables-only stream (TIFF `JPEGTables`).
    pub abbreviated: bool,
    /// Colour-space signalling (markers + component ids).
    pub signalling: ColorSignalling,
    /// Per-component sampling factors `(Hi, Vi)`; empty = every
    /// component `1×1`. Any §A.1.1 combination under the §B.2.3 bound.
    pub sampling: Vec<(u8, u8)>,
    /// Per-component table destinations `(Tq, Td = Ta)`; empty = the
    /// first component uses destination 0 and the others 1.
    pub table_ids: Vec<(u8, u8)>,
    /// Chroma layout the RGB entry points ([`crate::encode_rgb8`] /
    /// [`crate::encode_rgba8`]) convert to: 4:2:0 by default
    /// (`ChromaSubsampling::Yuv420`); `Yuv422` / `Yuv444` / `Yuv411`
    /// select the other planar layouts, `GrayscaleOnly` keeps luma only.
    /// Ignored by [`crate::encode`] (the image's own layout rules) and
    /// by the plane-level writer (use `sampling`).
    pub chroma: ChromaSubsampling,
    /// Metadata to embed: ICC profile (`APP2 "ICC_PROFILE\0"` chunks),
    /// Exif (`APP1 "Exif\0\0"`), XMP (`APP1` with the XMP namespace),
    /// in the segment order [`crate::metadata`] documents (Exif first
    /// when present, then JFIF per `jfif`, XMP, ICC, Adobe `APP14`). [`crate::encode`] merges the image's own
    /// [`JpegImage::metadata`](crate::JpegImage::metadata) with this
    /// field (the option wins where both set the same blob).
    pub metadata: Metadata,
    /// How a JFIF `APP0` and an Exif `APP1` share the slot after
    /// `SOI` (see [`crate::metadata`]): `Auto` drops the JFIF segment
    /// when an Exif block is written, `Always` keeps it after the Exif
    /// segment, `Never` writes none.
    pub jfif: JfifPolicy,
    /// How the DCT processes pick quantised levels (default
    /// [`Quantisation::RateDistortion`]).
    pub quantisation: Quantisation,
    /// Placement of `DQT` / `DHT` relative to `SOFn` (default
    /// [`MarkerOrder::QuantFrameHuffman`]).
    pub marker_order: MarkerOrder,
    /// Huffman (default) or arithmetic entropy coding
    /// ([`EntropyCoding::Arithmetic`]: `SOF9` / `SOF10` / `SOF11` for
    /// the sequential / progressive / lossless process; `tables` is
    /// then irrelevant).
    pub entropy: EntropyCoding,
    /// Conditioning of the arithmetic models (default `L = 0`, `U = 1`,
    /// `Kx = 5`; anything else is written as a `DAC` segment). Ignored
    /// under Huffman coding.
    pub conditioning: ArithConditioning,
    /// Workers for one picture (default 1 = serial). With more, the
    /// colour conversion of the RGB entry points and the transform +
    /// quantisation of the DCT processes are split between that many
    /// scoped threads; the entropy coding stays serial. The stream is
    /// byte-identical for every value. The registry encoder takes it
    /// from `Encoder::set_execution_context`.
    pub threads: usize,
    /// The scans of a progressive frame (default `None`: one interleaved
    /// DC scan, then per component the bands `1..=5` and `6..=63` at
    /// full precision, each block's band closed by its own end-of-band
    /// code). A [`ScanScript`] chooses the components, band and bit
    /// positions of every scan — successive approximation included —
    /// and, when the Huffman tables are fitted to the frame
    /// ([`HuffmanTables::Optimal`] / [`HuffmanTables::PerScan`]), codes
    /// end-of-band runs (Table G.1). Ignored by the other processes.
    pub scans: Option<ScanScript>,
    /// Placement of the entropy-table segments and scan-header
    /// selectors (default [`StreamLayout::Native`]).
    pub layout: StreamLayout,
}

/// Historical name of [`EncodeOptions`].
#[deprecated(since = "0.1.10", note = "renamed to `EncodeOptions`")]
pub type JpegEncodeOptions = EncodeOptions;

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions {
            quality: crate::encoder::DEFAULT_QUALITY,
            tables: HuffmanTables::Optimal,
            process: JpegProcess::Sequential,
            precision: 8,
            restart_interval: 0,
            abbreviated: false,
            signalling: ColorSignalling::Auto,
            sampling: Vec::new(),
            table_ids: Vec::new(),
            chroma: ChromaSubsampling::Yuv420,
            metadata: Metadata::new(),
            jfif: JfifPolicy::Auto,
            quantisation: Quantisation::RateDistortion,
            marker_order: MarkerOrder::QuantFrameHuffman,
            entropy: EntropyCoding::Huffman,
            conditioning: ArithConditioning::default(),
            threads: 1,
            scans: None,
            layout: StreamLayout::Native,
        }
    }
}

/// The scan structure a set of options resolves to (the owner of what
/// [`ScanControl`] borrows).
struct ScanSetup {
    script: Option<ScanScript>,
    compat: bool,
    per_scan: bool,
    eob_runs: bool,
}

impl ScanSetup {
    fn ctl(&self) -> ScanControl<'_> {
        ScanControl {
            script: self.script.as_ref(),
            compat: self.compat,
            per_scan: self.per_scan,
            eob_runs: self.eob_runs,
        }
    }
}

impl EncodeOptions {
    /// The defaults: quality 75, K.2 optimal tables, rate-distortion
    /// levels, sequential, `P = 8`, no restarts, interchange stream,
    /// automatic signalling, 4:2:0 for the RGB entry points, no
    /// metadata.
    pub fn new() -> Self {
        Self::default()
    }

    /// Quality factor `1..=100` (DCT processes).
    pub fn with_quality(mut self, quality: u8) -> Self {
        self.quality = quality;
        self
    }

    /// Typical (Annex K.3) or optimal (Annex K.2) Huffman tables.
    pub fn with_tables(mut self, tables: HuffmanTables) -> Self {
        self.tables = tables;
        self
    }

    /// Optimal (`true`) or typical (`false`) Huffman tables.
    pub fn with_optimal_tables(mut self, optimal: bool) -> Self {
        self.tables = if optimal {
            HuffmanTables::Optimal
        } else {
            HuffmanTables::Typical
        };
        self
    }

    /// The coding process (sequential / progressive / lossless).
    pub fn with_process(mut self, process: JpegProcess) -> Self {
        self.process = process;
        self
    }

    /// Progressive (`SOF2`, `true`) or sequential (`SOF0` / `SOF1`,
    /// `false`) DCT coding.
    pub fn with_progressive(mut self, progressive: bool) -> Self {
        self.process = if progressive {
            JpegProcess::Progressive
        } else {
            JpegProcess::Sequential
        };
        self
    }

    /// Lossless coding (`SOF3`) with the Table H.1 predictor `1..=7`
    /// and no point transform.
    pub fn with_lossless(mut self, predictor: u8) -> Self {
        self.process = JpegProcess::Lossless {
            predictor,
            point_transform: 0,
        };
        self
    }

    /// Sample precision `P` of caller-supplied planes (plane-level
    /// writer only).
    pub fn with_precision(mut self, precision: u8) -> Self {
        self.precision = precision;
        self
    }

    /// Restart interval in MCUs (`0` = none).
    pub fn with_restart_interval(mut self, mcus: u16) -> Self {
        self.restart_interval = mcus;
        self
    }

    /// Emit the §B.5 abbreviated pair (tables stream + table-less frame).
    pub fn with_abbreviated(mut self, abbreviated: bool) -> Self {
        self.abbreviated = abbreviated;
        self
    }

    /// Colour-space signalling (markers + component ids).
    pub fn with_signalling(mut self, signalling: ColorSignalling) -> Self {
        self.signalling = signalling;
        self
    }

    /// Per-component sampling factors of caller-supplied planes
    /// (plane-level writer only).
    pub fn with_sampling(mut self, sampling: Vec<(u8, u8)>) -> Self {
        self.sampling = sampling;
        self
    }

    /// Per-component table destinations `(Tq, Td = Ta)`.
    pub fn with_table_ids(mut self, table_ids: Vec<(u8, u8)>) -> Self {
        self.table_ids = table_ids;
        self
    }

    /// Chroma layout for the RGB entry points (default 4:2:0).
    pub fn with_chroma(mut self, chroma: ChromaSubsampling) -> Self {
        self.chroma = chroma;
        self
    }

    /// Metadata blobs to embed.
    pub fn with_metadata(mut self, metadata: Metadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// JFIF / Exif slot policy (default [`JfifPolicy::Auto`]).
    pub fn with_jfif(mut self, jfif: JfifPolicy) -> Self {
        self.jfif = jfif;
        self
    }

    /// Select how quantised levels are chosen.
    pub fn with_quantisation(mut self, quantisation: Quantisation) -> Self {
        self.quantisation = quantisation;
        self
    }

    /// Set the entropy coding of the DCT processes.
    #[must_use]
    pub fn with_entropy(mut self, entropy: EntropyCoding) -> Self {
        self.entropy = entropy;
        self
    }

    /// Set the worker count for one picture (0 is read as 1).
    #[must_use]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// Set the conditioning of the arithmetic models.
    #[must_use]
    pub fn with_conditioning(mut self, conditioning: ArithConditioning) -> Self {
        self.conditioning = conditioning;
        self
    }

    /// Arithmetic (`true`) or Huffman (`false`) entropy coding.
    #[must_use]
    pub fn with_arithmetic(mut self, arithmetic: bool) -> Self {
        self.entropy = if arithmetic {
            EntropyCoding::Arithmetic
        } else {
            EntropyCoding::Huffman
        };
        self
    }

    /// Set the scan script of the progressive process
    /// ([`EncodeOptions::scans`]).
    #[must_use]
    pub fn with_scans(mut self, scans: Option<ScanScript>) -> Self {
        self.scans = scans;
        self
    }

    /// Set the stream layout ([`EncodeOptions::layout`]).
    #[must_use]
    pub fn with_layout(mut self, layout: StreamLayout) -> Self {
        self.layout = layout;
        self
    }

    /// Resolve the scan structure for a frame of `nf` components:
    /// `ycbcr` says the frame is luma + two chroma, `fitted` that the
    /// Huffman tables come from the frame's statistics, `caller_tables`
    /// that the caller supplies the table set.
    fn scan_setup(
        &self,
        nf: usize,
        ycbcr: bool,
        fitted: bool,
        caller_tables: bool,
    ) -> Result<ScanSetup> {
        let progressive = self.process == JpegProcess::Progressive;
        let compat = self.layout == StreamLayout::LibjpegCompatible;
        let script = if !progressive {
            None
        } else if let Some(s) = &self.scans {
            s.validate(nf)?;
            Some(s.clone())
        } else if compat {
            Some(if ycbcr && nf == 3 {
                ScanScript::successive_ycbcr()
            } else {
                ScanScript::successive(nf)
            })
        } else {
            None
        };
        let per_scan = progressive
            && self.entropy == EntropyCoding::Huffman
            && !caller_tables
            && (compat || self.tables == HuffmanTables::PerScan);
        Ok(ScanSetup {
            script,
            compat,
            per_scan,
            eob_runs: per_scan || (fitted && !caller_tables),
        })
    }

    /// Set the placement of `DQT` / `DHT` relative to `SOFn`.
    #[must_use]
    pub fn with_marker_order(mut self, order: MarkerOrder) -> Self {
        self.marker_order = order;
        self
    }
}

/// The output of [`EncodeOptions::encode`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct EncodedJpeg {
    /// The frame stream (`SOI … EOI`). Complete interchange format
    /// unless `abbreviated` was set, in which case it carries no table
    /// segments.
    pub data: Vec<u8>,
    /// The §B.5 tables-only stream (`SOI`, DQT / DHT, `EOI`) when
    /// `abbreviated` was set, `None` otherwise.
    pub tables: Option<Vec<u8>>,
}

impl EncodedJpeg {
    /// Set `data`.
    #[must_use]
    pub fn with_data(mut self, v: Vec<u8>) -> Self {
        self.data = v;
        self
    }

    /// Set `tables`.
    #[must_use]
    pub fn with_tables(mut self, v: Option<Vec<u8>>) -> Self {
        self.tables = v;
        self
    }
}

/// JFIF APP0 (T.871 §10.1): version 1.01, no density, no thumbnail.
fn write_jfif_app0(out: &mut Vec<u8>) {
    out.extend_from_slice(&[
        0xFF,
        markers::APP0,
        0,
        16,
        b'J',
        b'F',
        b'I',
        b'F',
        0,
        1,
        1,
        0,
        0,
        1,
        0,
        1,
        0,
        0,
    ]);
}

/// Adobe APP14: `"Adobe"`, version 100, flags 0, `transform`.
fn write_adobe_app14(out: &mut Vec<u8>, transform: u8) {
    out.extend_from_slice(&[0xFF, markers::APP14, 0, 14]);
    out.extend_from_slice(b"Adobe");
    out.extend_from_slice(&[0, 100, 0, 0, 0, 0, transform]);
}

/// One component of a [`Prepared`] frame minus its sample slice.
struct ComponentSpec {
    id: u8,
    width: usize,
    height: usize,
    h: u8,
    v: u8,
    quant_id: u8,
    huff_id: u8,
}

/// A frame description resolved from [`EncodeOptions`] + planes.
struct Prepared<'a> {
    frame: JpegFrame,
    planes: Vec<&'a [u16]>,
    /// Ink-inverted copies for Adobe-flagged CMYK components.
    owned: Vec<Option<Vec<u16>>>,
    spec: Vec<ComponentSpec>,
    meta: Vec<u8>,
}

impl Prepared<'_> {
    fn comps(&self) -> Vec<JpegComponent<'_>> {
        self.spec
            .iter()
            .enumerate()
            .map(|(i, c)| JpegComponent {
                id: c.id,
                samples: self.owned[i].as_deref().unwrap_or(self.planes[i]),
                width: c.width,
                height: c.height,
                h: c.h,
                v: c.v,
                quant_id: c.quant_id,
                huff_id: c.huff_id,
            })
            .collect()
    }
}

impl EncodeOptions {
    /// The effective signalling for `nf` components.
    fn resolve_signalling(&self, nf: usize) -> Result<ColorSignalling> {
        let s = match self.signalling {
            ColorSignalling::Auto => match nf {
                1 | 3 => ColorSignalling::Jfif,
                // #21: Adobe APP14 `transform = 0`, all four samples
                // complemented on the wire (T.872 §6.5.3). T.872 §6.1
                // reads a marker-less four-component stream as plain
                // CMYK, but `djpeg` and ImageMagick (observed
                // black-box) read it as complemented, so only the
                // flagged form comes back as the given ink everywhere.
                4 => ColorSignalling::Cmyk {
                    adobe_transform: Some(0),
                },
                _ => ColorSignalling::None,
            },
            other => other,
        };
        let ok = match s {
            ColorSignalling::Jfif => nf == 1 || nf == 3,
            ColorSignalling::Rgb => nf == 3,
            ColorSignalling::Cmyk { adobe_transform } => {
                nf == 4 && matches!(adobe_transform, None | Some(0) | Some(2))
            }
            ColorSignalling::None | ColorSignalling::Auto => true,
        };
        if !ok {
            return Err(Error::invalid(format!(
                "JPEG encode: colour signalling {s:?} does not fit {nf} component(s) (JFIF: 1 or 3, RGB: 3, CMYK: 4 with Adobe transform 0 / 2)"
            )));
        }
        Ok(s)
    }

    /// Build the table set these options imply for `frame` / `comps`:
    /// the typical set, with the Huffman tables replaced by K.2 optimal
    /// ones when requested (or required, at `P = 12` on the DCT
    /// processes).
    pub fn tables_for(
        &self,
        frame: &JpegFrame,
        comps: &[JpegComponent<'_>],
    ) -> Result<JpegTableSet> {
        let (t, optimise) = self.base_tables(frame, comps);
        if !optimise {
            return Ok(t);
        }
        // (The set is for `encode_with_tables`: counted as that codes.)
        let setup = self.scan_setup(comps.len(), self.is_ycbcr(comps.len()), true, true)?;
        let (_, t) = encode_frame_opts(
            frame,
            comps,
            &t,
            true,
            false,
            false,
            &[],
            self.quantisation,
            self.threads,
            &setup.ctl(),
        )?;
        Ok(t)
    }

    /// Whether a frame of `nf` components is luma + two chroma under
    /// these options.
    fn is_ycbcr(&self, nf: usize) -> bool {
        nf == 3 && self.signalling != ColorSignalling::Rgb
    }

    /// The typical table set for `frame`, and whether K.2 optimal tables
    /// replace its Huffman tables (requested, or required at `P = 12` on
    /// the DCT processes).
    fn base_tables(&self, frame: &JpegFrame, comps: &[JpegComponent<'_>]) -> (JpegTableSet, bool) {
        let lossless = !frame.process.is_dct();
        let t = JpegTableSet::typical(self.quality, frame.precision, lossless, comps.len());
        let need_optimal =
            self.tables != HuffmanTables::Typical || (!lossless && frame.precision > 8);
        (t, need_optimal)
    }

    /// Resolve the frame description these options imply for `planes`
    /// (validation, A.1.1 component geometry, table destinations, Adobe
    /// ink inversion, colour-signalling segments).
    fn prepare<'a>(&self, width: u32, height: u32, planes: &[&'a [u16]]) -> Result<Prepared<'a>> {
        let nf = planes.len();
        if !matches!(nf, 1 | 3 | 4) {
            return Err(Error::invalid(format!(
                "JPEG encode: {nf} planes (1, 3 or 4 components are supported)"
            )));
        }
        if width == 0 || width > 65535 || height == 0 || height > 65535 {
            return Err(Error::invalid(
                "JPEG encode: frame dimensions must be in 1..=65535 (B.2.2)",
            ));
        }
        if !self.sampling.is_empty() && self.sampling.len() != nf {
            return Err(Error::invalid(format!(
                "JPEG encode: {} sampling entries for {nf} components",
                self.sampling.len()
            )));
        }
        if !self.table_ids.is_empty() && self.table_ids.len() != nf {
            return Err(Error::invalid(format!(
                "JPEG encode: {} table-id entries for {nf} components",
                self.table_ids.len()
            )));
        }
        let signalling = self.resolve_signalling(nf)?;
        let frame = JpegFrame {
            width: width as u16,
            height: height as u16,
            precision: self.precision,
            process: self.process,
            restart_interval: self.restart_interval,
            marker_order: self.marker_order,
            entropy: self.entropy,
            conditioning: self.conditioning,
        };
        let sampling: Vec<(u8, u8)> = if self.sampling.is_empty() {
            vec![(1, 1); nf]
        } else {
            self.sampling.clone()
        };
        let h_max = sampling.iter().map(|s| s.0).max().unwrap_or(1).max(1) as usize;
        let v_max = sampling.iter().map(|s| s.1).max().unwrap_or(1).max(1) as usize;
        let ids: Vec<u8> = match signalling {
            ColorSignalling::Rgb => b"RGB".to_vec(),
            _ => (1..=nf as u8).collect(),
        };
        // Wire representation of Adobe-flagged CMYK (inverted ink).
        let max = (1u32 << self.precision.min(16)) - 1;
        let invert: [bool; 4] = match signalling {
            ColorSignalling::Cmyk {
                adobe_transform: Some(0),
            } => [true; 4],
            ColorSignalling::Cmyk {
                adobe_transform: Some(2),
            } => [false, false, false, true],
            _ => [false; 4],
        };
        let owned: Vec<Option<Vec<u16>>> = planes
            .iter()
            .enumerate()
            .map(|(i, p)| {
                invert[i].then(|| {
                    p.iter()
                        .map(|&v| (max - u32::from(v).min(max)) as u16)
                        .collect()
                })
            })
            .collect();
        let spec: Vec<ComponentSpec> = (0..nf)
            .map(|i| {
                let (h, v) = sampling[i];
                let (quant_id, huff_id) = if self.table_ids.is_empty() {
                    let (q, th) = if i == 0 { (0, 0) } else { (1, 1) };
                    // The compatible layout shares entropy-table
                    // destination 0 among the components that are not
                    // chroma: all of R, G, B, and the K of YCCK. (The
                    // quantisation destination is not a matter of
                    // layout and stays.)
                    let shared = self.layout == StreamLayout::LibjpegCompatible
                        && match signalling {
                            ColorSignalling::Rgb => true,
                            ColorSignalling::Cmyk {
                                adobe_transform: Some(2),
                            } => i == 3,
                            _ => false,
                        };
                    (q, if shared { 0 } else { th })
                } else {
                    self.table_ids[i]
                };
                ComponentSpec {
                    id: ids[i],
                    width: (width as usize * h.max(1) as usize).div_ceil(h_max),
                    height: (height as usize * v.max(1) as usize).div_ceil(v_max),
                    h,
                    v,
                    quant_id,
                    huff_id,
                }
            })
            .collect();
        let mut meta = Vec::new();
        match signalling {
            ColorSignalling::Jfif => write_jfif_app0(&mut meta),
            ColorSignalling::Rgb => write_adobe_app14(&mut meta, 0),
            ColorSignalling::Cmyk {
                adobe_transform: Some(t),
            } => write_adobe_app14(&mut meta, t),
            _ => {}
        }
        Ok(Prepared {
            frame,
            planes: planes.to_vec(),
            owned,
            spec,
            meta,
        })
    }

    /// The table set these options derive for `planes` (typical, or K.2
    /// optimal from the frame's own statistics) — the set to install as
    /// a shared `JPEGTables` when several frames are coded abbreviated
    /// with [`EncodeOptions::encode_with_tables`].
    pub fn tables_for_planes(
        &self,
        width: u32,
        height: u32,
        planes: &[&[u16]],
    ) -> Result<JpegTableSet> {
        let prep = self.prepare(width, height, planes)?;
        self.tables_for(&prep.frame, &prep.comps())
    }

    /// Encode `planes` — one row-major `u16` plane per component at the
    /// component's own A.1.1 resolution (`ceil(width × Hi / Hmax) ×
    /// ceil(height × Vi / Vmax)`), samples below `2^precision` — as one
    /// JPEG frame. 1, 3 or 4 planes.
    pub fn encode(&self, width: u32, height: u32, planes: &[&[u16]]) -> Result<EncodedJpeg> {
        let prep = self.prepare(width, height, planes)?;
        let comps = prep.comps();
        let (t, optimise) = self.base_tables(&prep.frame, &comps);
        let setup = self.scan_setup(comps.len(), self.is_ycbcr(comps.len()), optimise, false)?;
        // One transform + quantisation pass serves both the statistics
        // and the emission.
        let (data, tables) = encode_frame_opts(
            &prep.frame,
            &comps,
            &t,
            optimise,
            true,
            !self.abbreviated,
            &prep.meta,
            self.quantisation,
            self.threads,
            &setup.ctl(),
        )?;
        self.wrap(&prep, data, &tables)
    }

    /// [`EncodeOptions::encode`] with a caller-supplied table set
    /// (no statistics pass; `tables` must define every destination the
    /// components reference). With `abbreviated` set the frame stream
    /// carries no table segments and `tables` is returned as the §B.5
    /// tables-only stream, so a sequence of frames can share one
    /// `JPEGTables`.
    pub fn encode_with_tables(
        &self,
        width: u32,
        height: u32,
        planes: &[&[u16]],
        tables: &JpegTableSet,
    ) -> Result<EncodedJpeg> {
        let prep = self.prepare(width, height, planes)?;
        self.finish(&prep, tables)
    }

    fn finish(&self, prep: &Prepared<'_>, tables: &JpegTableSet) -> Result<EncodedJpeg> {
        let comps = prep.comps();
        let setup = self.scan_setup(comps.len(), self.is_ycbcr(comps.len()), false, true)?;
        let (data, _) = encode_frame_opts(
            &prep.frame,
            &comps,
            tables,
            false,
            true,
            !self.abbreviated,
            &prep.meta,
            self.quantisation,
            self.threads,
            &setup.ctl(),
        )?;
        self.wrap(prep, data, tables)
    }

    /// Metadata and the abbreviated tables stream around an encoded frame.
    fn wrap(
        &self,
        prep: &Prepared<'_>,
        data: Vec<u8>,
        tables: &JpegTableSet,
    ) -> Result<EncodedJpeg> {
        let mut data = data;
        // The metadata segments and the JFIF / Exif slot rule come from
        // one place for every writer in the crate.
        if !self.metadata.is_empty() || self.jfif != JfifPolicy::Auto {
            data = crate::metadata::embed_metadata(&data, &self.metadata, self.jfif)?;
        }
        let tables_stream = self
            .abbreviated
            .then(|| tables.tables_stream(prep.frame.process.is_dct()));
        Ok(EncodedJpeg {
            data,
            tables: tables_stream,
        })
    }

    /// [`EncodeOptions::encode`] for 8-bit planes (`precision` must
    /// be 8, or at most 8 for the lossless process).
    pub fn encode_u8(&self, width: u32, height: u32, planes: &[&[u8]]) -> Result<EncodedJpeg> {
        if self.precision > 8 {
            return Err(Error::invalid(format!(
                "JPEG encode: 8-bit planes cannot carry precision {}",
                self.precision
            )));
        }
        let wide: Vec<Vec<u16>> = planes
            .iter()
            .map(|p| p.iter().map(|&v| u16::from(v)).collect())
            .collect();
        let refs: Vec<&[u16]> = wide.iter().map(|v| v.as_slice()).collect();
        self.encode(width, height, &refs)
    }
}

// ---------------------------------------------------------------------------
// Tests: table transcription cross-checks + structural properties.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typical_tables_match_the_crate_decoder_constants() {
        use crate::jpeg::huffman as h;
        use crate::jpeg::quant as q;
        assert_eq!(QUANT_LUMINANCE_K1, q::DEFAULT_LUMA_Q50);
        assert_eq!(QUANT_CHROMINANCE_K2, q::DEFAULT_CHROMA_Q50);
        assert_eq!(BITS_DC_LUMINANCE, h::STD_DC_LUMA_BITS);
        assert_eq!(VAL_DC_LUMINANCE, h::STD_DC_LUMA_VALS);
        assert_eq!(BITS_DC_CHROMINANCE, h::STD_DC_CHROMA_BITS);
        assert_eq!(VAL_DC_CHROMINANCE, h::STD_DC_CHROMA_VALS);
        assert_eq!(BITS_AC_LUMINANCE, h::STD_AC_LUMA_BITS);
        assert_eq!(VAL_AC_LUMINANCE, h::STD_AC_LUMA_VALS);
        assert_eq!(BITS_AC_CHROMINANCE, h::STD_AC_CHROMA_BITS);
        assert_eq!(VAL_AC_CHROMINANCE, h::STD_AC_CHROMA_VALS);
    }

    /// Table K.3 prints the luminance DC code words: category 0 =
    /// `00` (2 bits), 1..=5 = `010`..`110` (3 bits), 6 = `1110`, …,
    /// 11 = `111111110` (9 bits); Table K.4: 0 = `00`, 2 = `10`,
    /// 3 = `110`, 11 = `11111111110`.
    #[test]
    fn k3_k4_code_words_match_the_printed_tables() {
        let codes = HuffCodes::from_spec(&HuffSpec::k3_dc_luminance()).unwrap();
        assert_eq!((codes.code[0], codes.size[0]), (0b00, 2));
        assert_eq!((codes.code[1], codes.size[1]), (0b010, 3));
        assert_eq!((codes.code[5], codes.size[5]), (0b110, 3));
        assert_eq!((codes.code[6], codes.size[6]), (0b1110, 4));
        assert_eq!((codes.code[11], codes.size[11]), (0b111111110, 9));
        let codes = HuffCodes::from_spec(&HuffSpec::k4_dc_chrominance()).unwrap();
        assert_eq!((codes.code[0], codes.size[0]), (0b00, 2));
        assert_eq!((codes.code[2], codes.size[2]), (0b10, 2));
        assert_eq!((codes.code[3], codes.size[3]), (0b110, 3));
        assert_eq!((codes.code[11], codes.size[11]), (0b11111111110, 11));
    }

    /// No code word may be all ones (§C.2) in any built-in table.
    #[test]
    fn builtin_tables_reserve_the_all_ones_code() {
        for spec in [
            HuffSpec::k3_dc_luminance(),
            HuffSpec::k4_dc_chrominance(),
            HuffSpec::k5_ac_luminance(),
            HuffSpec::k6_ac_chrominance(),
            HuffSpec::lossless_dc(),
        ] {
            let codes = HuffCodes::from_spec(&spec).unwrap();
            for v in 0..256 {
                let s = codes.size[v] as u32;
                if s > 0 {
                    assert_ne!(codes.code[v] as u32, (1u32 << s) - 1, "symbol {v}");
                }
            }
        }
        // A Kraft-complete list is rejected outright.
        let full = HuffSpec {
            bits: [0, 0, 0, 15, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            vals: (0..17).collect(),
        };
        assert!(full.validate().is_err());
    }

    #[test]
    fn quality_scaling_anchors() {
        let q50 = scaled_quant_table(&QUANT_LUMINANCE_K1, 50, 8);
        assert_eq!(q50, QUANT_LUMINANCE_K1);
        let q75 = scaled_quant_table(&QUANT_LUMINANCE_K1, 75, 8);
        assert_eq!(q75[0], 8);
        assert_eq!(q75[63], 50);
        let q100 = scaled_quant_table(&QUANT_LUMINANCE_K1, 100, 8);
        assert!(q100.iter().all(|&v| v == 1));
        let q1 = scaled_quant_table(&QUANT_LUMINANCE_K1, 1, 8);
        assert!(q1.iter().all(|&v| v == 255));
        let q12 = scaled_quant_table(&QUANT_LUMINANCE_K1, 50, 12);
        assert_eq!(q12[0], 16 * 16);
    }

    #[test]
    fn categories_and_extra_bits() {
        assert_eq!(category(0), 0);
        assert_eq!(category(1), 1);
        assert_eq!(category(-1), 1);
        assert_eq!(category(3), 2);
        assert_eq!(category(-4), 3);
        assert_eq!(category(2047), 11);
        assert_eq!(category(-32767), 15);
        assert_eq!(extra_bits(5, 3), 0b101);
        assert_eq!(extra_bits(-5, 3), 0b010);
        assert_eq!(extra_bits(-1, 1), 0);
        assert_eq!(extra_bits(1, 1), 1);
    }

    #[test]
    fn bit_writer_stuffs_ff_and_pads_with_ones() {
        let mut w = BitWriter::new();
        w.put(0xFF, 8);
        w.put(0b101, 3);
        assert_eq!(w.finish(), vec![0xFF, 0x00, 0b1011_1111]);
        let mut w = BitWriter::new();
        w.put(0b111_1111, 7);
        assert_eq!(w.finish(), vec![0xFF, 0x00]);
    }

    #[test]
    fn optimal_tables_cover_every_counted_symbol_and_limit_lengths() {
        let mut st = HuffStats::default();
        for v in 0..=255u32 {
            for _ in 0..(1 << (v % 12)) {
                st.count(v as u8);
            }
        }
        let spec = st.to_spec();
        spec.validate().unwrap();
        assert_eq!(spec.vals.len(), 256);
        let codes = HuffCodes::from_spec(&spec).unwrap();
        for v in 0..256 {
            assert!(codes.size[v] >= 1 && codes.size[v] <= 16);
            let s = codes.size[v] as u32;
            assert_ne!(codes.code[v] as u32, (1u32 << s) - 1);
        }
        let kraft: f64 = (0..256).map(|v| 2f64.powi(-(codes.size[v] as i32))).sum();
        assert!(kraft < 1.0);
        // Single-symbol alphabet degenerates to one 1-bit code.
        let mut st = HuffStats::default();
        st.count(0);
        let spec = st.to_spec();
        assert_eq!(spec.bits[0], 1);
        assert_eq!(spec.vals, vec![0]);
        // Steep geometric statistics force the K.3 length limiting.
        let mut st = HuffStats::default();
        let mut n: u64 = 1 << 40;
        for v in 0..40u8 {
            for _ in 0..(n.min(1 << 20)) {
                st.count(v);
            }
            n >>= 1;
        }
        let spec = st.to_spec();
        spec.validate().unwrap();
        assert_eq!(spec.vals.len(), 40);
    }

    fn gray_frame(w: u16, h: u16) -> (Vec<u16>, JpegFrame) {
        let mut s = Vec::with_capacity(w as usize * h as usize);
        for y in 0..h {
            for x in 0..w {
                s.push((x * 3 + y * 5) % 256);
            }
        }
        (
            s,
            JpegFrame {
                width: w,
                height: h,
                precision: 8,
                process: JpegProcess::Sequential,
                restart_interval: 0,
                marker_order: MarkerOrder::default(),
                entropy: EntropyCoding::default(),
                conditioning: ArithConditioning::default(),
            },
        )
    }

    fn comp(s: &[u16], w: usize, h: usize) -> JpegComponent<'_> {
        JpegComponent {
            id: 1,
            samples: s,
            width: w,
            height: h,
            h: 1,
            v: 1,
            quant_id: 0,
            huff_id: 0,
        }
    }

    #[test]
    fn frame_stream_has_the_b2_marker_skeleton() {
        let (s, frame) = gray_frame(13, 9);
        let c = comp(&s, 13, 9);
        let t = JpegTableSet::typical(75, 8, false, 3);
        let out = encode_frame(&frame, std::slice::from_ref(&c), &t, true).unwrap();
        assert_eq!(&out[..2], &[0xFF, markers::SOI]);
        assert_eq!(&out[out.len() - 2..], &[0xFF, markers::EOI]);
        let mut i = 2;
        let mut seen = Vec::new();
        while i + 4 <= out.len() {
            assert_eq!(out[i], 0xFF);
            let m = out[i + 1];
            seen.push(m);
            if m == markers::SOS {
                break;
            }
            let len = u16::from_be_bytes([out[i + 2], out[i + 3]]) as usize;
            i += 2 + len;
        }
        use markers::{DHT, DQT, SOF0, SOS};
        // #21: tables the frame references only, DQT ahead of the frame
        // header and DHT after it.
        assert_eq!(seen, vec![DQT, SOF0, DHT, DHT, SOS]);
        // Abbreviated form drops the table segments.
        let abbr = encode_frame(&frame, &[c], &t, false).unwrap();
        assert_eq!(&abbr[2..4], &[0xFF, SOF0]);
        assert!(abbr.len() < out.len());
        // No unstuffed FF inside the entropy segment except the EOI.
        let sos_at = out.windows(2).position(|w| w == [0xFF, SOS]).unwrap();
        let body = &out[sos_at + 2 + 6 + 2..out.len() - 2];
        for w in body.windows(2) {
            if w[0] == 0xFF {
                assert_eq!(w[1], 0x00);
            }
        }
    }

    #[test]
    fn geometry_validation_rejects_a1_1_mismatch() {
        let (s, frame) = gray_frame(16, 16);
        let c = comp(&s[..15 * 16], 15, 16);
        let t = JpegTableSet::typical(75, 8, false, 1);
        assert!(encode_frame(&frame, &[c], &t, true).is_err());
    }

    #[test]
    fn twelve_bit_frames_are_sof1_with_16_bit_quantisers() {
        let (s, mut frame) = gray_frame(24, 17);
        let s12: Vec<u16> = s.iter().map(|&v| v * 16).collect();
        frame.precision = 12;
        let c = comp(&s12, 24, 17);
        let opts = EncodeOptions {
            precision: 12,
            quality: 90,
            ..Default::default()
        };
        let t = opts.tables_for(&frame, std::slice::from_ref(&c)).unwrap();
        let out = encode_frame(&frame, &[c], &t, true).unwrap();
        assert!(out.windows(2).any(|w| w == [0xFF, markers::SOF1]));
        let dqt = out
            .windows(2)
            .position(|w| w == [0xFF, markers::DQT])
            .unwrap();
        assert_eq!(out[dqt + 4] >> 4, 1);
    }

    #[test]
    fn lossless_stream_uses_sof3_and_predictor_in_sos() {
        let (s, mut frame) = gray_frame(7, 5);
        frame.process = JpegProcess::Lossless {
            predictor: 4,
            point_transform: 0,
        };
        let c = comp(&s, 7, 5);
        let mut t = JpegTableSet::default();
        let mut dc: [HuffStats; 4] = Default::default();
        let mut ac: [HuffStats; 4] = Default::default();
        gather_stats(&frame, std::slice::from_ref(&c), &t, &mut dc, &mut ac).unwrap();
        assert!(ac[0].is_empty());
        t.dc[0] = Some(dc[0].to_spec());
        let out = encode_frame(&frame, &[c], &t, true).unwrap();
        let sof = out
            .windows(2)
            .position(|w| w == [0xFF, markers::SOF3])
            .unwrap();
        assert_eq!(out[sof + 4], 8);
        let sos = out
            .windows(2)
            .position(|w| w == [0xFF, markers::SOS])
            .unwrap();
        // FF DA | Ls (2) | Ns (1) | Cs1 Td/Ta (2) | Ss | Se | Ah/Al.
        assert_eq!(out[sos + 7], 4);
        assert_eq!(out[sos + 8], 0);
        assert!(!out.windows(2).any(|w| w == [0xFF, markers::DQT]));
    }

    #[test]
    fn lossless_restart_interval_must_be_row_aligned() {
        let (s, mut frame) = gray_frame(7, 5);
        frame.process = JpegProcess::Lossless {
            predictor: 1,
            point_transform: 0,
        };
        frame.restart_interval = 5;
        let c = comp(&s, 7, 5);
        let t = JpegTableSet::typical(75, 8, true, 1);
        assert!(encode_frame(&frame, std::slice::from_ref(&c), &t, true).is_err());
        frame.restart_interval = 14;
        assert!(encode_frame(&frame, &[c], &t, true).is_ok());
    }

    #[test]
    fn options_reject_bad_signalling_and_plane_counts() {
        let p = [0u16; 4];
        let o = EncodeOptions {
            signalling: ColorSignalling::Rgb,
            ..Default::default()
        };
        assert!(o.encode(2, 2, &[&p]).is_err());
        assert!(EncodeOptions::default().encode(2, 2, &[&p, &p]).is_err());
        let o = EncodeOptions {
            signalling: ColorSignalling::Cmyk {
                adobe_transform: Some(1),
            },
            ..Default::default()
        };
        assert!(o.encode(2, 2, &[&p, &p, &p, &p]).is_err());
    }
}
