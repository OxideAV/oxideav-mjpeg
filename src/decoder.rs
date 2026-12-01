//! JPEG packet decoder — baseline (SOF0) and progressive (SOF2).

use crate::error::{MjpegError as Error, Result};

// The decoder produces the crate-local [`JpegImage`] whatever the
// feature set — the return type never depends on `registry`. The
// framework adapter in [`crate::registry`] converts to
// `oxideav_core::VideoFrame` (same plane shape); the deprecated
// `decode_jpeg` wrappers below do that conversion for callers of the
// historical API.
use crate::image::{
    ChromaUpsampling, IdctMethod, JpegImage, MjpegPixelFormat as PixelFormat, Plane as VideoPlane,
};

// Re-export the framework-side `Decoder` factory at its historical
// path so consumers (and integration tests) that import
// `oxideav_mjpeg::decoder::make_decoder` keep compiling.
#[cfg(feature = "registry")]
pub use crate::registry::make_decoder;

use crate::jpeg::arith::{
    AcRefineStats, AcStats, ArithDecoder, DcPredictor, DcStats, LosslessStats,
    decode_ac as arith_decode_ac, decode_ac_refine as arith_decode_ac_refine,
    decode_dc_diff as arith_decode_dc_diff, decode_fixed_bit as arith_decode_fixed_bit,
    decode_lossless_diff as arith_decode_lossless_diff,
    settled_lossless_diff as arith_settled_lossless_diff,
};
use crate::jpeg::dct::{
    Extent, ZIGZAG_EXTENT_UP_TO, extent_bit, extent_of, idct_reduced, idct8x8, idct8x8_within,
};
use crate::jpeg::huffman::{HuffTable, parse_dht};
use crate::jpeg::markers::{self, *};
use crate::jpeg::parser::{
    MarkerWalker, SofInfo, SosComponent, SosInfo, parse_dac, parse_dnl, parse_dri, parse_sof,
    parse_sos,
};
use crate::jpeg::quant::{QuantTable, parse_dqt};
use crate::jpeg::zigzag::ZIGZAG;

// ---- Decoding state ------------------------------------------------------

#[derive(Clone)]
struct JpegState {
    quant: [Option<QuantTable>; 4],
    dc_huff: [Option<HuffTable>; 4],
    ac_huff: [Option<HuffTable>; 4],
    restart_interval: u16,
    sof: Option<SofInfo>,
    /// True when SOF2 (progressive) was parsed.
    progressive: bool,
    /// True when a baseline/extended-sequential scan has been accumulated
    /// into the coefficient buffer because it was non-interleaved. Once set,
    /// all subsequent scans also accumulate and we render at EOI (same path
    /// as progressive, just with single-pass coefficients).
    seq_accum: bool,
    /// True when SOF3 or SOF11 (lossless) was parsed. Mutually exclusive
    /// with `progressive` / `seq_accum` — lossless JPEGs use
    /// predictor-based coding rather than DCT and take their own scan
    /// decoder. SOF11 additionally sets `lossless_arith`.
    lossless: bool,
    /// True when SOF11 (lossless, arithmetic-coded) was parsed. The
    /// lossless scan dispatcher takes the §H.1.2.3 Q-coder path instead
    /// of the Annex H Huffman path.
    lossless_arith: bool,
    /// Adobe APP14 transform flag. `None` if no Adobe marker was seen;
    /// `Some(0)` for direct (CMYK / RGB, samples stored as-is but
    /// Adobe-inverted for CMYK); `Some(1)` for YCbCr (3-component);
    /// `Some(2)` for YCCK (4-component Adobe colour transform).
    adobe_transform: Option<u8>,
    /// True when SOF9 (extended sequential, arithmetic-coded) was parsed.
    /// Mutually exclusive with `progressive` / `lossless`. The scan
    /// dispatcher takes the arithmetic Q-coder path instead of Huffman.
    arithmetic: bool,
    /// True when SOF10 (progressive, arithmetic-coded) was parsed. The
    /// scan dispatcher takes the §G.1.3 progressive Q-coder path; the
    /// coefficient accumulator + EOI render are shared with SOF2.
    progressive_arith: bool,
    /// Per-destination DC arithmetic conditioning (L/U bounds + per-scan
    /// statistics). Indexed by Tb (0..3). Defaults are L=0, U=1.
    arith_dc: [Option<ArithDcConditioning>; 4],
    /// Per-destination AC arithmetic conditioning (Kx threshold + stats).
    /// Indexed by Tb (0..3). Default Kx=5.
    arith_ac: [Option<ArithAcConditioning>; 4],
    /// Caller-supplied geometry limits, checked on every frame header.
    limits: DecodeLimits,
    /// Inverse-DCT kernel for 8-bit DCT frames ([`crate::DecodeOptions`]).
    idct: IdctMethod,
    /// Chroma reconstruction used when a frame is resampled to 4:4:4
    /// (layouts without a planar format).
    upsampling: ChromaUpsampling,
    /// Worker budget for restart-interval-parallel scans.
    threads: usize,
    /// Smooth block edges after rendering ([`crate::DecodeOptions::deblock`]).
    deblock: bool,
    /// Divisor of the decoded size ([`crate::DecodeOptions::scale`]): 1,
    /// 2, 4 or 8; a block is reconstructed as `8 / scale` samples a side.
    scale: usize,
    /// Collect the quantised coefficients instead of rendering
    /// ([`read_coefficients`]): every DCT scan accumulates, EOI returns
    /// the coefficient planes.
    coefficients_only: bool,
    /// Second byte of the frame's SOF marker (0 before the frame header).
    sof_marker: u8,
}

/// Container holding both the conditioning parameters (L, U) and the live
/// statistics-bin storage that persists across blocks within a scan.
#[derive(Clone, Debug)]
struct ArithDcConditioning {
    pub l: u8,
    pub u: u8,
}

#[derive(Clone, Debug)]
struct ArithAcConditioning {
    pub kx: u8,
}

impl JpegState {
    fn new() -> Self {
        Self {
            quant: Default::default(),
            dc_huff: Default::default(),
            ac_huff: Default::default(),
            restart_interval: 0,
            sof: None,
            progressive: false,
            seq_accum: false,
            lossless: false,
            lossless_arith: false,
            adobe_transform: None,
            arithmetic: false,
            progressive_arith: false,
            limits: DecodeLimits::default(),
            idct: IdctMethod::default(),
            upsampling: ChromaUpsampling::default(),
            threads: 1,
            deblock: false,
            scale: 1,
            coefficients_only: false,
            sof_marker: 0,
            arith_dc: Default::default(),
            arith_ac: Default::default(),
        }
    }
}

/// Bound the total number of luma samples a single frame may declare
/// in its SOF. T.81 nominally permits 65535 × 65535 × Nf, which a
/// naive implementation would happily attempt to allocate as
/// `width × height × Nf × per-sample-size` bytes — easily tens of
/// gigabytes from a 16-byte SOF segment. The cap here is generous
/// enough to cover any realistic JPEG (8K = 33 Mpx) while keeping the
/// largest possible decoder allocation in the low hundreds of MiB.
const MAX_PIXEL_BUDGET: u64 = 64 * 1024 * 1024;

/// Caller-supplied geometry limits ([`crate::DecodeOptions`]), checked
/// against every frame header before any sample buffer is allocated —
/// including the per-frame headers of a hierarchical sequence.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeLimits {
    pub(crate) max_width: u32,
    pub(crate) max_height: u32,
    pub(crate) max_pixels: u64,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        DecodeLimits {
            max_width: u32::MAX,
            max_height: u32::MAX,
            max_pixels: u64::MAX,
        }
    }
}

/// Centralised SOF validator. Run on every freshly-parsed SOF before
/// it's stored as `state.sof`. Enforces the caller's [`DecodeLimits`]
/// first, then catches the panic surfaces a SOF can open downstream:
///   * `Nf = 0` → empty component list → divisions by zero / empty
///     vec indexing.
///   * `Hi / Vi` outside `1..=4` (T.81 §B.2.2) → MCU geometry
///     arithmetic overflows + zero-MCU loops.
///   * `Tq > 3` → out-of-bounds index into the 4-wide quant table.
///   * `Wt × Ht × Nf > MAX_PIXEL_BUDGET` → unbounded
///     `vec![0u8; W × H]` allocation.
fn validate_sof(sof: &SofInfo, limits: &DecodeLimits) -> Result<()> {
    let (w, h) = (sof.width as u32, sof.height as u32);
    if w > limits.max_width || h > limits.max_height {
        return Err(Error::limit(format!(
            "JPEG: frame {w}×{h} exceeds max_width × max_height = {}×{}",
            limits.max_width, limits.max_height
        )));
    }
    if u64::from(w) * u64::from(h) > limits.max_pixels {
        return Err(Error::limit(format!(
            "JPEG: frame {w}×{h} = {} pixels exceeds max_pixels = {}",
            u64::from(w) * u64::from(h),
            limits.max_pixels
        )));
    }
    if sof.components.is_empty() {
        return Err(Error::invalid("SOF: Nf = 0"));
    }
    if sof.components.len() > 4 {
        return Err(Error::unsupported("SOF: Nf > 4"));
    }
    for c in &sof.components {
        if !(1..=4).contains(&c.h_factor) || !(1..=4).contains(&c.v_factor) {
            return Err(Error::invalid("SOF: Hi/Vi outside 1..=4"));
        }
        if c.qt_id >= 4 {
            return Err(Error::invalid("SOF: Tq > 3"));
        }
    }
    let w = sof.width as u64;
    let h = sof.height as u64;
    let nf = sof.components.len() as u64;
    if w.saturating_mul(h).saturating_mul(nf) > MAX_PIXEL_BUDGET {
        return Err(Error::unsupported("SOF: pixel budget exceeded"));
    }
    Ok(())
}

/// Shared frame-header constraints for the lossless processes (SOF3
/// Huffman and SOF11 arithmetic — T.81 Annex H):
///   * precision 2..=16 (§H.1.1);
///   * single-component grayscale, three-component RGB-class /
///     subsampled YUV-class, and four-component CMYK-class interleaved
///     frames. Annex H pairs lossless with `data unit = one sample`
///     (E.1.1), so subsampling is expressed as the §A.2.3 interleaved-MCU
///     ordering: a three-component scan may oversample the luma component
///     (`1×1` / `2×1` / `2×2` / `4×1`) with both chroma at `1×1`; every
///     other component must be `1×1` (a four-component scan is all-1×1);
///   * the four-component path is `P = 8` only because the workspace
///     `PixelFormat` enum has no high-bit-depth CMYK variant.
fn validate_lossless_sof(sof: &SofInfo) -> Result<()> {
    if !(2..=16).contains(&sof.precision) {
        return Err(Error::unsupported(format!(
            "lossless JPEG: precision {} out of range 2..=16",
            sof.precision
        )));
    }
    if !matches!(sof.components.len(), 1 | 3 | 4) {
        return Err(Error::unsupported(format!(
            "lossless JPEG: {} component(s) — only 1 (grayscale), 3 (RGB-class) and 4 (CMYK-class) are supported",
            sof.components.len()
        )));
    }
    if sof.components.len() == 4 && sof.precision != 8 {
        return Err(Error::unsupported(format!(
            "lossless JPEG: 4-component scans require precision 8, got {}",
            sof.precision
        )));
    }
    // Sampling-factor policy for the multi-component lossless processes:
    //   * Four-component (CMYK-class) scans require `H_i = V_i = 1` on
    //     every component. The packed `PixelFormat::Cmyk` output is one
    //     byte-quadruple per pixel with no subsampled variant, so a
    //     subsampled fourth component would have nowhere to land.
    //   * Three-component (YUV-class) scans permit non-unit sampling on
    //     the *first* (luma) component, with both chroma components held
    //     at `H = V = 1` — exactly the convention the baseline/extended-
    //     sequential decoders enforce (A.2.3 interleaved MCU ordering, luma
    //     carries the oversampling). The supported luma factors are 1×1,
    //     2×1, 2×2 and 4×1, mapping to `Yuv444P` / `Yuv422P` / `Yuv420P` /
    //     `Yuv411P`. The all-1×1 RGB-class case keeps its packed `Rgb24`
    //     (P=8) / `Gbrp*Le` / `Rgb48Le` output unchanged.
    if sof.components.len() == 4 {
        for c in &sof.components {
            if c.h_factor != 1 || c.v_factor != 1 {
                return Err(Error::unsupported(
                    "lossless JPEG: four-component scans require H_i = V_i = 1",
                ));
            }
        }
    } else if sof.components.len() == 3 {
        // Every §A.1.1 sampling combination is accepted (`validate_sof`
        // has bounded the factors to 1..=4); the output layout is chosen
        // by `yuv_layout` — a native planar format when luma carries the
        // maximum factors over 1×1 chroma, nearest-neighbour 4:4:4
        // otherwise.
        //
        // Subsampled (non-1×1) YUV-class output is planar `Yuv*P`, which
        // the workspace `PixelFormat` enum only models at 8-bit precision.
        // The all-1×1 RGB-class case keeps its existing P ∈ 2..=16
        // support (packed Rgb24 / planar Gbrp*Le / Rgb48Le).
        let subsampled = sof
            .components
            .iter()
            .any(|c| c.h_factor != 1 || c.v_factor != 1);
        if subsampled && sof.precision != 8 {
            return Err(Error::unsupported(format!(
                "lossless JPEG: subsampled three-component scans require precision 8, got {}",
                sof.precision
            )));
        }
    }
    Ok(())
}

/// Centralised SOS validator. Run on every freshly-parsed SOS before
/// dispatch to the scan decoder. Catches the panic surfaces a SOS
/// can open:
///   * `Ns = 0` → empty scan-component list → empty `prev_dc` /
///     `dc_tables` and out-of-bounds Tdj/Taj indexing later.
///   * `Ns > 4` → larger than the spec's 4-component cap; the per-MCU
///     accumulator loops assume at most 4 components.
///   * `Tdj / Taj > 3` → out-of-bounds index into the 4-wide DC / AC
///     Huffman table arrays.
fn validate_sos(sos: &SosInfo) -> Result<()> {
    if sos.components.is_empty() {
        return Err(Error::invalid("SOS: Ns = 0"));
    }
    if sos.components.len() > 4 {
        return Err(Error::invalid("SOS: Ns > 4"));
    }
    for sc in &sos.components {
        if sc.dc_table >= 4 {
            return Err(Error::invalid("SOS: Tdj > 3"));
        }
        if sc.ac_table >= 4 {
            return Err(Error::invalid("SOS: Taj > 3"));
        }
    }
    Ok(())
}

/// Resolve a frame's number of lines when the SOF header coded `Y = 0`
/// (T.81 §B.2.2 / §B.2.5).
///
/// When `Y = 0` the real line count is carried by a mandatory DNL
/// segment that "shall immediately follow the first scan" (§B.2.5). This
/// helper performs an independent forward walk over the marker stream —
/// `data` is the post-SOI byte slice (the same slice the main
/// [`decode_jpeg`] walker sees) — to recover `NL` without disturbing the
/// primary decode loop's position. It:
///
///   * finds the SOFn segment and reads its `Y` field; if `Y != 0` there
///     is nothing to resolve and it returns `Ok(None)`;
///   * otherwise consumes segments up to and including the first SOS plus
///     that scan's entropy-coded data, then reads the next marker, which
///     must be DNL, and returns `Ok(Some(NL))`.
///
/// Returns `Err(Invalid)` when `Y = 0` but no well-formed DNL follows the
/// first scan (the segment is mandatory in that case), matching the
/// spec's "this marker segment is mandatory if the number of lines (Y)
/// specified in the frame header has the value zero".
pub(crate) fn resolve_dnl_height(data: &[u8]) -> Result<Option<u16>> {
    let mut walker = MarkerWalker::new(data);
    // Walk to the SOFn to read Y. Skip table / misc segments along the way.
    loop {
        let Some(marker) = walker.next_marker()? else {
            // No SOF at all — let the main loop report the real error.
            return Ok(None);
        };
        match marker {
            markers::SOI => continue,
            m if markers::is_rst(m) => continue,
            markers::EOI => return Ok(None),
            // Hierarchical / unsupported SOFs (SOF5..7, SOF13..15) are
            // left entirely to the main loop, which rejects them with
            // `Unsupported`. Resolving DNL for them would be pointless and
            // could surface a spurious error ahead of that rejection.
            0xC5..=0xC7 | 0xCD..=0xCF => return Ok(None),
            m if markers::is_sof(m) => {
                // This pre-pass never reports SOF errors itself — a
                // malformed SOF (e.g. a truncated component list) is left
                // for the main decode loop to classify with its canonical
                // error. We only need a *parseable* SOF here to read `Y`;
                // if it doesn't parse, there is nothing to resolve and we
                // defer.
                let Ok(p) = walker.read_segment_payload() else {
                    return Ok(None);
                };
                let Ok(sof) = parse_sof(p) else {
                    return Ok(None);
                };
                if sof.height != 0 {
                    // Y is already known; no DNL resolution needed.
                    return Ok(None);
                }
                break;
            }
            markers::SOS => {
                // SOS before any SOF — malformed, but not our concern here.
                return Ok(None);
            }
            _ => {
                // Any other length-prefixed segment: skip it.
                let _ = walker.read_segment_payload()?;
            }
        }
    }
    // Y = 0: advance to the first SOS, consume its scan data, then the
    // DNL segment must follow (T.81 §B.2.5).
    loop {
        let Some(marker) = walker.next_marker()? else {
            return Err(Error::invalid(
                "JPEG: SOF Y = 0 but stream ended before the first scan",
            ));
        };
        match marker {
            markers::SOI => continue,
            m if markers::is_rst(m) => continue,
            markers::EOI => {
                return Err(Error::invalid(
                    "JPEG: SOF Y = 0 but no scan precedes EOI (DNL required)",
                ));
            }
            markers::SOS => {
                let _ = walker.read_segment_payload()?;
                let _ = walker.read_scan_data()?;
                break;
            }
            _ => {
                let _ = walker.read_segment_payload()?;
            }
        }
    }
    // The marker immediately after the first scan must be DNL.
    let Some(marker) = walker.next_marker()? else {
        return Err(Error::invalid(
            "JPEG: SOF Y = 0 but no DNL marker follows the first scan",
        ));
    };
    if marker != markers::DNL {
        return Err(Error::invalid(
            "JPEG: SOF Y = 0 but the marker after the first scan is not DNL",
        ));
    }
    let p = walker.read_segment_payload()?;
    let nl = parse_dnl(p)?;
    Ok(Some(nl))
}

/// Apply a DNL-recovered line count to a freshly-parsed SOF whose `Y`
/// field was coded as 0 (T.81 §B.2.5). When `dnl_height` is `Some`, the
/// SOF's height is replaced by `NL`; when it is `None` the SOF is left
/// untouched. A `Some` patch is only meaningful for an SOF with
/// `height == 0`, but applying it unconditionally to a `height == 0` SOF
/// keeps the call-sites uniform.
fn apply_dnl_height(sof: &mut SofInfo, dnl_height: Option<u16>) {
    if sof.height == 0
        && let Some(nl) = dnl_height
    {
        sof.height = nl;
    }
}

/// Decode one complete JPEG interchange stream (`SOI … EOI`) into the
/// native-layout planes: geometry + pixel format + planes, no colour /
/// metadata (the root [`crate::decode`] fills those in). Shared core
/// of every decode entry point, with or without the `registry` feature.
#[doc(hidden)]
pub fn decode_planes(data: &[u8]) -> Result<JpegImage> {
    decode_jpeg_inner(JpegState::new(), data)
}

/// [`decode_planes`] for a T.81 §B.5 **abbreviated image** stream
/// (`SOI`, frame, `EOI` without its table segments) against a
/// separately supplied **abbreviated table-specification** stream
/// (`SOI`, DQT / DHT / DAC / DRI …, `EOI`) — the TIFF Technical Note 2
/// `JPEGTables` carriage. Tables the image stream defines itself
/// override the preloaded ones (B.2.4.1 / B.2.4.2 "replaces the
/// previous tables stored in that destination"). A complete
/// interchange stream decodes unchanged.
#[doc(hidden)]
pub fn decode_planes_with_tables(tables: &[u8], data: &[u8]) -> Result<JpegImage> {
    let mut state = JpegState::new();
    load_table_stream(&mut state, tables)?;
    decode_jpeg_inner(state, data)
}

/// [`decode_planes`] / [`decode_planes_with_tables`] with geometry
/// limits enforced on every frame header (the `decode_with` core).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_planes_limited(
    tables: Option<&[u8]>,
    data: &[u8],
    limits: DecodeLimits,
    idct: IdctMethod,
    upsampling: ChromaUpsampling,
    threads: usize,
    deblock: bool,
    scale: usize,
) -> Result<JpegImage> {
    let mut state = JpegState::new();
    state.limits = limits;
    state.idct = idct;
    state.upsampling = upsampling;
    state.threads = threads.max(1);
    state.deblock = deblock;
    state.scale = scale;
    if let Some(t) = tables {
        load_table_stream(&mut state, t)?;
    }
    decode_jpeg_inner(state, data)
}

/// The quantised coefficients of one DCT-based interchange stream (the
/// [`crate::read_coefficients`] core): every scan accumulates into the
/// coefficient planes, nothing is dequantised or transformed. Fills
/// geometry, tables, components, the SOF kind and the Adobe flag; the
/// caller adds the header metadata.
pub(crate) fn read_coefficients_raw(
    tables: Option<&[u8]>,
    data: &[u8],
    limits: DecodeLimits,
) -> Result<crate::coefficients::JpegCoefficients> {
    let mut state = JpegState::new();
    state.limits = limits;
    state.coefficients_only = true;
    if let Some(t) = tables {
        load_table_stream(&mut state, t)?;
    }
    let Walked::Coefficients(state, planes) = walk_stream(state, data)? else {
        return Err(Error::invalid("JPEG coefficients: stream rendered instead"));
    };
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("JPEG coefficients: no frame header"))?;
    let mut out = crate::coefficients::JpegCoefficients::new(sof.width, sof.height, sof.precision);
    out.kind = crate::jpeg::inspect::SofKind::from_marker(state.sof_marker);
    for (tq, q) in state.quant.iter().enumerate() {
        out.quant_tables[tq] = q.as_ref().map(|q| q.values);
    }
    out.adobe_transform = state.adobe_transform;
    for (c, blocks) in sof.components.iter().zip(planes) {
        out.components.push(
            crate::coefficients::CoefficientComponent::new(c.id, c.h_factor, c.v_factor, c.qt_id)
                .with_blocks(blocks),
        );
    }
    Ok(out)
}

/// Dequantise + inverse-DCT a coefficient record into the native
/// layout ([`crate::decode_coefficients`]); the record has been
/// validated.
pub(crate) fn render_coefficients(
    coefs: &crate::coefficients::JpegCoefficients,
    idct: IdctMethod,
    upsampling: ChromaUpsampling,
) -> Result<JpegImage> {
    let mut state = JpegState::new();
    state.idct = idct;
    state.upsampling = upsampling;
    state.adobe_transform = coefs.adobe_transform;
    for (tq, q) in coefs.quant_tables.iter().enumerate() {
        state.quant[tq] = q.map(|values| QuantTable { values });
    }
    let sof = SofInfo {
        precision: coefs.precision,
        height: coefs.height,
        width: coefs.width,
        components: coefs
            .components
            .iter()
            .map(|c| crate::jpeg::parser::SofComponent {
                id: c.id,
                h_factor: c.h,
                v_factor: c.v,
                qt_id: c.quant_id,
            })
            .collect(),
    };
    validate_sof(&sof, &state.limits)?;
    if sof.components.len() == 4 && sof.precision != 8 {
        return Err(Error::unsupported(
            "JPEG coefficients: 4-component frames render only at P = 8",
        ));
    }
    state.sof = Some(sof);
    let planes: Vec<Vec<[i32; 64]>> = coefs.components.iter().map(|c| c.blocks.clone()).collect();
    render_from_coefs(&state, &planes)
}

/// Decode one complete JPEG interchange stream (`SOI … EOI`) into a
/// framework `VideoFrame`; `pts` is passed through.
///
/// Historical entry point of the Motion-JPEG video path. New code uses
/// [`crate::decode`] (returns a [`JpegImage`] with geometry, colour and
/// metadata, whatever the feature set) and converts with
/// `VideoFrame::from(image)` when it needs a framework frame.
#[cfg(feature = "registry")]
#[deprecated(
    since = "0.1.10",
    note = "use `oxideav_mjpeg::decode` (returns `JpegImage`); convert with `VideoFrame::from`"
)]
pub fn decode_jpeg(data: &[u8], pts: Option<i64>) -> Result<oxideav_core::VideoFrame> {
    let mut vf = oxideav_core::VideoFrame::from(decode_planes(data)?);
    vf.pts = pts;
    Ok(vf)
}

/// Decode one complete JPEG interchange stream (`SOI … EOI`) into a
/// crate-local [`MjpegFrame`](crate::MjpegFrame); `pts` is passed
/// through. New code uses [`crate::decode`].
#[cfg(not(feature = "registry"))]
#[deprecated(
    since = "0.1.10",
    note = "use `oxideav_mjpeg::decode` (returns `JpegImage`); convert with `MjpegFrame::from`"
)]
pub fn decode_jpeg(data: &[u8], pts: Option<i64>) -> Result<crate::MjpegFrame> {
    let mut f = crate::MjpegFrame::from(decode_planes(data)?);
    f.pts = pts;
    Ok(f)
}

/// Decode a §B.5 abbreviated image stream against a tables-only stream
/// into a framework `VideoFrame` (see [`decode_planes_with_tables`]).
/// New code uses [`crate::decode_with`] with
/// [`DecodeOptions::with_tables`](crate::DecodeOptions::with_tables).
#[cfg(feature = "registry")]
#[deprecated(
    since = "0.1.10",
    note = "use `oxideav_mjpeg::decode_with(bytes, &DecodeOptions::new().with_tables(tables))`"
)]
pub fn decode_jpeg_with_tables(
    tables: &[u8],
    data: &[u8],
    pts: Option<i64>,
) -> Result<oxideav_core::VideoFrame> {
    let mut vf = oxideav_core::VideoFrame::from(decode_planes_with_tables(tables, data)?);
    vf.pts = pts;
    Ok(vf)
}

/// Decode a §B.5 abbreviated image stream against a tables-only stream
/// into a crate-local [`MjpegFrame`](crate::MjpegFrame). New code uses
/// [`crate::decode_with`] with
/// [`DecodeOptions::with_tables`](crate::DecodeOptions::with_tables).
#[cfg(not(feature = "registry"))]
#[deprecated(
    since = "0.1.10",
    note = "use `oxideav_mjpeg::decode_with(bytes, &DecodeOptions::new().with_tables(tables))`"
)]
pub fn decode_jpeg_with_tables(
    tables: &[u8],
    data: &[u8],
    pts: Option<i64>,
) -> Result<crate::MjpegFrame> {
    let mut f = crate::MjpegFrame::from(decode_planes_with_tables(tables, data)?);
    f.pts = pts;
    Ok(f)
}

/// Apply a DAC segment payload (B.2.4.3) to the arithmetic conditioning
/// state.
fn apply_dac(state: &mut JpegState, payload: &[u8]) -> Result<()> {
    for e in parse_dac(payload)? {
        if e.tc == 0 {
            // DC conditioning: cs packs L (low nibble) and U (high nibble).
            let l = e.cs & 0x0F;
            let u = e.cs >> 4;
            if l > u || u > 15 {
                return Err(Error::invalid("DAC: invalid L/U bounds"));
            }
            state.arith_dc[e.tb as usize] = Some(ArithDcConditioning { l, u });
        } else {
            // AC conditioning: cs is Kx in 1..=63.
            state.arith_ac[e.tb as usize] = Some(ArithAcConditioning { kx: e.cs });
        }
    }
    Ok(())
}

/// Preload the table segments of a §B.5 abbreviated table-specification
/// stream. Only DQT / DHT / DAC / DRI carry state; APPn / COM segments
/// are skipped; a frame or scan header is rejected (the stream "conveys
/// table specifications or miscellaneous marker segments" only).
fn load_table_stream(state: &mut JpegState, tables: &[u8]) -> Result<()> {
    if tables.len() < 2 || tables[0] != 0xFF || tables[1] != markers::SOI {
        return Err(Error::invalid("JPEG tables stream: missing SOI"));
    }
    let mut walker = MarkerWalker::new(&tables[2..]);
    while let Some(marker) = walker.next_marker()? {
        match marker {
            EOI => return Ok(()),
            SOI => {}
            m if markers::is_rst(m) => {}
            DQT => parse_dqt(walker.read_segment_payload()?, &mut state.quant)?,
            DHT => parse_dht(
                walker.read_segment_payload()?,
                &mut state.dc_huff,
                &mut state.ac_huff,
            )?,
            DAC => {
                let p = walker.read_segment_payload()?;
                apply_dac(state, p)?;
            }
            DRI => state.restart_interval = parse_dri(walker.read_segment_payload()?)?,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF | SOS | markers::DHP => {
                return Err(Error::invalid(
                    "JPEG tables stream: carries a frame or scan header (T.81 §B.5 allows table / miscellaneous segments only)",
                ));
            }
            _ => {
                let _ = walker.read_segment_payload()?;
            }
        }
    }
    // A missing EOI is tolerated: every table segment was consumed.
    Ok(())
}

/// What a walk over one interchange stream produced: the rendered
/// picture, or (in `coefficients_only` mode) the final table state and
/// the coefficient planes.
enum Walked {
    Image(JpegImage),
    Coefficients(Box<JpegState>, Vec<Vec<[i32; 64]>>),
}

fn decode_jpeg_inner(state: JpegState, data: &[u8]) -> Result<JpegImage> {
    match walk_stream(state, data)? {
        Walked::Image(img) => Ok(img),
        Walked::Coefficients(..) => Err(Error::invalid(
            "JPEG: coefficient walk in a rendering decode",
        )),
    }
}

fn walk_stream(mut state: JpegState, data: &[u8]) -> Result<Walked> {
    // Verify SOI.
    if data.len() < 2 || data[0] != 0xFF || data[1] != markers::SOI {
        return Err(Error::invalid("JPEG: missing SOI"));
    }

    // T.81 §B.2.2: a frame header may code Y = 0, in which case the real
    // line count is supplied by a mandatory DNL segment immediately after
    // the first scan (§B.2.5). Resolve it up-front so every downstream
    // scan decoder works against a concrete height; the per-SOF handlers
    // below patch `sof.height` with the recovered value.
    let dnl_height = resolve_dnl_height(&data[2..])?;

    let mut walker = MarkerWalker::new(&data[2..]);

    // Coefficient accumulator, populated on progressive (SOF2) or when a
    // baseline scan turns out to be non-interleaved. One [i32;64] per block
    // per component, in natural order.
    let mut coef_buf: Vec<Vec<[i32; 64]>> = Vec::new();
    // Progressive Huffman frames: per block, the zig-zag positions of its
    // non-zero AC coefficients (`NzMasks`), kept current scan after scan.
    let mut nz_masks: NzMasks = Vec::new();

    loop {
        let Some(marker) = walker.next_marker()? else {
            return Err(Error::invalid("JPEG: unexpected EOF before EOI"));
        };
        match marker {
            EOI => {
                if state.progressive
                    || state.seq_accum
                    || state.arithmetic
                    || state.progressive_arith
                {
                    if state.coefficients_only {
                        return Ok(Walked::Coefficients(Box::new(state), coef_buf));
                    }
                    return render_from_coefs(&state, &coef_buf).map(Walked::Image);
                }
                return Err(Error::invalid("JPEG: EOI before SOS"));
            }
            SOI => continue,
            m if markers::is_rst(m) => continue,
            DQT => {
                let p = walker.read_segment_payload()?;
                parse_dqt(p, &mut state.quant)?;
            }
            DHT => {
                let p = walker.read_segment_payload()?;
                parse_dht(p, &mut state.dc_huff, &mut state.ac_huff)?;
            }
            DAC => {
                let p = walker.read_segment_payload()?;
                apply_dac(&mut state, p)?;
            }
            DRI => {
                let p = walker.read_segment_payload()?;
                state.restart_interval = parse_dri(p)?;
            }
            // SOF0 (baseline) and SOF1 (extended sequential) share the same
            // Huffman sequential scan structure; for 8-bit precision the
            // decode path is identical, and the extended-sequential
            // allowance of up to 4 DC/AC Huffman tables falls out of our
            // existing 4-entry table arrays. Treat SOF1 as SOF0.
            SOF0 | SOF1 => {
                if state.sof.is_some() {
                    return Err(Error::invalid("JPEG: multiple SOF segments"));
                }
                let p = walker.read_segment_payload()?;
                let mut sof = parse_sof(p)?;
                apply_dnl_height(&mut sof, dnl_height);
                validate_sof(&sof, &state.limits)?;
                state.sof = Some(sof);
                state.sof_marker = marker;
            }
            SOF2 => {
                if state.sof.is_some() {
                    return Err(Error::invalid("JPEG: multiple SOF segments"));
                }
                let p = walker.read_segment_payload()?;
                let mut sof = parse_sof(p)?;
                apply_dnl_height(&mut sof, dnl_height);
                validate_sof(&sof, &state.limits)?;
                // T.81 §G.1.1 permits SOF2 at P = 8 or P = 12. The progressive
                // scan path operates on i32 coefficient planes, so the
                // increased magnitude range from a 12-bit DC/AC residual fits
                // without code changes; the coefficient accumulator + the
                // EOI render dispatcher both branch on `sof.precision` and
                // already handle the 12-bit case (`render_from_coefs_12bit`).
                //
                // 4-component progressive (CMYK / YCCK) is permitted at
                // `P = 8`: `decode_progressive_scan` is component-count
                // agnostic (interleaved DC walks every SOS component,
                // AC scans are always non-interleaved), the coefficient
                // accumulator already sizes for up to 4 components, and the
                // EOI render path (`render_from_coefs`) already produces a
                // packed `Cmyk` plane for 4-component scans (honouring the
                // Adobe APP14 transform flag for plain CMYK / inverted CMYK /
                // YCCK). 4-component progressive at `P = 12` stays
                // unsupported because the workspace `PixelFormat` enum has
                // no 12-bit CMYK variant.
                if sof.precision != 8 && sof.precision != 12 {
                    return Err(Error::unsupported(format!(
                        "progressive JPEG: precision {} (only 8 and 12 are supported)",
                        sof.precision
                    )));
                }
                if sof.components.len() == 4 && sof.precision != 8 {
                    return Err(Error::unsupported(
                        "progressive JPEG: 4-component scans only at P = 8",
                    ));
                }
                coef_buf = init_coef_buffers(&sof)?;
                nz_masks = coef_buf.iter().map(|c| vec![0u64; c.len()]).collect();
                state.sof = Some(sof);
                state.sof_marker = marker;
                state.progressive = true;
            }
            // SOF3 — lossless, Huffman-coded; SOF11 — lossless,
            // arithmetic-coded (T.81 §H.1.2.3 two-dimensional statistical
            // model over the Annex D Q-coder). Both share the Annex H
            // predictor-based coding model and the same frame-header
            // constraints; only the entropy layer of the scan decoder
            // differs.
            SOF3 | markers::SOF11 => {
                if state.sof.is_some() {
                    return Err(Error::invalid("JPEG: multiple SOF segments"));
                }
                let p = walker.read_segment_payload()?;
                let mut sof = parse_sof(p)?;
                apply_dnl_height(&mut sof, dnl_height);
                validate_sof(&sof, &state.limits)?;
                validate_lossless_sof(&sof)?;
                if state.scale != 1 {
                    return Err(Error::unsupported(
                        "reduced-size decode: a lossless frame has no DCT blocks to reduce",
                    ));
                }
                state.sof = Some(sof);
                state.sof_marker = marker;
                state.lossless = true;
                state.lossless_arith = marker == markers::SOF11;
            }
            // SOF9 — extended sequential, arithmetic-coded (T.81 §F.1.4).
            // Same DCT machinery as SOF1, but the entropy coder is the
            // Q-coder from Annex D instead of Huffman. Coefficients are
            // accumulated into the same per-block buffer as the
            // progressive / non-interleaved baseline path so that
            // `render_from_coefs` can do the dequant + IDCT pass at EOI.
            SOF9 => {
                if state.sof.is_some() {
                    return Err(Error::invalid("JPEG: multiple SOF segments"));
                }
                let p = walker.read_segment_payload()?;
                let mut sof = parse_sof(p)?;
                apply_dnl_height(&mut sof, dnl_height);
                validate_sof(&sof, &state.limits)?;
                // Same frame constraints as SOF1 / SOF10: P = 8 or 12
                // (Table B.2, processes 2 and 6), 4-component CMYK / YCCK
                // at P = 8 (no 12-bit CMYK output format). The §F.1.4
                // models code magnitude categories up to 2^15 (Figure
                // F.23 X1..X15), so the 12-bit coefficient range needs no
                // separate entropy path.
                if sof.precision != 8 && sof.precision != 12 {
                    return Err(Error::unsupported(format!(
                        "arithmetic JPEG: precision {} (only 8 and 12 are supported)",
                        sof.precision
                    )));
                }
                if sof.components.len() == 4 && sof.precision != 8 {
                    return Err(Error::unsupported(
                        "arithmetic JPEG: 4-component scans only at P = 8",
                    ));
                }
                coef_buf = init_coef_buffers(&sof)?;
                state.sof = Some(sof);
                state.sof_marker = marker;
                state.arithmetic = true;
            }
            // SOF10 — progressive, arithmetic-coded (T.81 §G.1.3). The
            // SOF2 multi-scan spectral-selection / successive-approximation
            // structure with the Annex D Q-coder as the entropy layer.
            // Same frame constraints as SOF2: P = 8 or P = 12 (Annex G
            // processes 4 and 8), 4-component CMYK / YCCK at P = 8 only
            // (no 12-bit CMYK `PixelFormat` variant in the workspace).
            markers::SOF10 => {
                if state.sof.is_some() {
                    return Err(Error::invalid("JPEG: multiple SOF segments"));
                }
                let p = walker.read_segment_payload()?;
                let mut sof = parse_sof(p)?;
                apply_dnl_height(&mut sof, dnl_height);
                validate_sof(&sof, &state.limits)?;
                if sof.precision != 8 && sof.precision != 12 {
                    return Err(Error::unsupported(format!(
                        "progressive arithmetic JPEG: precision {} (only 8 and 12 are supported)",
                        sof.precision
                    )));
                }
                if sof.components.len() == 4 && sof.precision != 8 {
                    return Err(Error::unsupported(
                        "progressive arithmetic JPEG: 4-component scans only at P = 8",
                    ));
                }
                coef_buf = init_coef_buffers(&sof)?;
                state.sof = Some(sof);
                state.sof_marker = marker;
                state.progressive_arith = true;
            }
            // DHP (T.81 §B.3.2) — Define Hierarchical Progression. Its
            // presence before the first SOF selects the hierarchical
            // decoder (§J.2.1 "hierarchical?" decision point). Hand the
            // remaining stream to the dedicated control loop, inheriting
            // any table-specification segments already parsed into `state`.
            markers::DHP => {
                if state.sof.is_some() {
                    return Err(Error::invalid("JPEG: DHP after first SOF"));
                }
                let dhp_payload = walker.read_segment_payload()?;
                if state.coefficients_only {
                    return Err(Error::unsupported(
                        "JPEG coefficients: hierarchical (DHP) sequences are not exposed at the coefficient level",
                    ));
                }
                if state.scale != 1 {
                    return Err(Error::unsupported(
                        "reduced-size decode: hierarchical (DHP) sequences decode at full size only",
                    ));
                }
                return decode_hierarchical(dhp_payload, &mut walker, state).map(Walked::Image);
            }
            0xC5..=0xC7 | 0xCD..=0xCF => {
                let _ = walker.read_segment_payload();
                return Err(Error::unsupported(
                    "JPEG: hierarchical and SOF13..15 arithmetic variants are not supported",
                ));
            }
            SOS => {
                let p = walker.read_segment_payload()?;
                let sos = parse_sos(p)?;
                validate_sos(&sos)?;
                let scan = walker.read_scan_data()?;
                if state.lossless {
                    if state.coefficients_only {
                        return Err(Error::unsupported(
                            "JPEG coefficients: a lossless (SOF3 / SOF11) frame carries no DCT coefficients",
                        ));
                    }
                    if state.lossless_arith {
                        return decode_lossless_arith_scan(&state, &sos, scan).map(Walked::Image);
                    }
                    return decode_lossless_scan(&state, &sos, scan).map(Walked::Image);
                }
                if state.progressive_arith {
                    decode_progressive_arith_scan(&state, &sos, scan, &mut coef_buf)?;
                    // Continue — more scans or EOI follow.
                } else if state.arithmetic {
                    decode_arith_scan(&state, &sos, scan, &mut coef_buf)?;
                    // Continue — more scans or EOI follow.
                } else if state.progressive {
                    decode_progressive_scan(&state, &sos, scan, &mut coef_buf, &mut nz_masks)?;
                    // Continue — more scans or EOI follow.
                } else {
                    let sof = state
                        .sof
                        .as_ref()
                        .ok_or_else(|| Error::invalid("SOS before SOF"))?;
                    let fully_interleaved = sos.components.len() == sof.components.len();
                    // decode_scan only knows 1-3 components at 8-bit
                    // precision. 4-component (CMYK/YCCK) and 12-bit
                    // sample precision must take the accumulator path,
                    // where the wider output machinery (packed CMYK / u16
                    // sample buffers) lives.
                    // A frame of one component is never interleaved
                    // (§A.2.2): its blocks are in raster order whatever
                    // sampling factors it declares. `decode_scan` walks
                    // `Hi × Vi` block groups, which is that order only
                    // for `1 × 1`; other factors take the accumulator
                    // path, which walks the component's own block grid.
                    let single_plain = sof.components.len() > 1
                        || (sof.components[0].h_factor == 1 && sof.components[0].v_factor == 1);
                    let fast_path_ok = fully_interleaved
                        && single_plain
                        && !state.seq_accum
                        && !state.coefficients_only
                        && sof.components.len() <= 3
                        && sof.precision == 8;
                    if fast_path_ok {
                        return decode_scan(&state, &sos, scan).map(Walked::Image);
                    }
                    if !state.seq_accum {
                        coef_buf = init_coef_buffers(sof)?;
                        state.seq_accum = true;
                    }
                    decode_sequential_scan_accum(&state, &sos, scan, &mut coef_buf)?;
                }
            }
            COM => {
                let _ = walker.read_segment_payload()?;
            }
            // DNL (T.81 §B.2.5): the number-of-lines value was already
            // recovered up-front by `resolve_dnl_height` and patched into
            // the SOF, so here the segment is consumed and discarded. We
            // still skip its payload via the length field to keep the
            // walker aligned for any trailing markers.
            markers::DNL => {
                let _ = walker.read_segment_payload()?;
            }
            // APP14 "Adobe" marker: `"Adobe"` magic + 5 bytes of metadata
            // whose last byte is the colour-transform flag (0, 1, or 2).
            // Needed to disambiguate 3-component RGB from YCbCr and
            // 4-component CMYK from YCCK.
            markers::APP14 => {
                let p = walker.read_segment_payload()?;
                if p.len() >= 12 && &p[0..5] == b"Adobe" {
                    state.adobe_transform = Some(p[11]);
                }
            }
            m if markers::is_app(m) => {
                let _ = walker.read_segment_payload()?;
            }
            _ => {
                // Ignore unknown length-prefixed markers but still skip the segment.
                let _ = walker.read_segment_payload();
            }
        }
    }
}

/// Data-unit extent of a non-interleaved scan (`Ns = 1`) of a component
/// with sampling factors `h × v`: T.81 §A.2.2 walks the component's own
/// blocks in raster order, and §A.2.4 only pads a component to a whole
/// number of `Hi × Vi` block groups "if the component is to be
/// interleaved" — so the scan covers `ceil(xi / 8) × ceil(yi / 8)` with
/// `xi = ceil(X × Hi / Hmax)`, `yi = ceil(Y × Vi / Vmax)` (§A.1.1), which
/// is fewer blocks than the MCU-padded grid whenever `ceil(xi / 8) <
/// mcus_x × Hi`. The coefficient buffers keep the padded row pitch; only
/// the walk is bounded.
fn non_interleaved_extent(sof: &SofInfo, h: u8, v: u8) -> (usize, usize) {
    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1) as usize;
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1) as usize;
    let xi = (sof.width as usize * h as usize).div_ceil(h_max);
    let yi = (sof.height as usize * v as usize).div_ceil(v_max);
    (xi.div_ceil(8), yi.div_ceil(8))
}

/// Allocate a coefficient-accumulator plane for each component in the SOF.
/// Dimensions match the MCU grid so that blocks line up with decoded scans.
/// Shared by progressive (SOF2, multi-scan successive-approximation) and
/// non-interleaved baseline (SOF0/SOF1 with ns < nf) code paths.
fn init_coef_buffers(sof: &SofInfo) -> Result<Vec<Vec<[i32; 64]>>> {
    if sof.precision != 8 && sof.precision != 12 {
        return Err(Error::unsupported(format!(
            "coef accumulator: precision {} (only 8 and 12 are supported)",
            sof.precision
        )));
    }
    if sof.components.is_empty() {
        return Err(Error::invalid("SOF: no components"));
    }
    if sof.components.len() > 4 {
        return Err(Error::unsupported("coef accumulator: >4 components"));
    }
    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1);
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1);
    if h_max == 0 || v_max == 0 {
        return Err(Error::invalid("SOF: sampling factor = 0"));
    }
    let width = sof.width as usize;
    let height = sof.height as usize;
    let mcu_w_px = 8 * h_max as usize;
    let mcu_h_px = 8 * v_max as usize;
    let mcus_x = width.div_ceil(mcu_w_px);
    let mcus_y = height.div_ceil(mcu_h_px);

    let mut out = Vec::with_capacity(sof.components.len());
    for c in &sof.components {
        let blocks_x = mcus_x * c.h_factor as usize;
        let blocks_y = mcus_y * c.v_factor as usize;
        out.push(vec![[0i32; 64]; blocks_x * blocks_y]);
    }
    Ok(out)
}

// ---- Bit reader with 0xFF00 stuff handling -------------------------------

struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
    /// 64-bit bit-buffer (MSB-aligned).
    bits: u64,
    /// Number of valid bits currently in `bits`.
    nbits: u32,
    /// Set when we hit a restart marker while refilling.
    pub saw_rst: Option<u8>,
    /// Set when a read ran past the real data and was padded with zeros.
    padded: bool,
}

/// Mask of the high bit of every byte of `w` that equals `0xFF`, exact
/// per byte (no borrow crosses a byte boundary).
#[inline(always)]
fn ff_bytes(w: u64) -> u64 {
    const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    let x = !w; // 0xFF → 0x00
    !(((x & LO7) + LO7) | x | LO7)
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            bits: 0,
            nbits: 0,
            saw_rst: None,
            padded: false,
        }
    }

    /// Bulk refill: append the run of plain entropy bytes (none `0xFF`, so
    /// no stuffing / marker / fill-run logic applies) that starts at `pos`,
    /// as many whole bytes as the buffer has room for, from one 8-byte
    /// load. Byte-for-byte what the single-byte paths would append.
    #[inline(always)]
    fn refill_plain(&mut self) {
        if let Some(chunk) = self.buf.get(self.pos..self.pos + 8) {
            let w = u64::from_be_bytes(chunk.try_into().unwrap());
            let ff = ff_bytes(w);
            let plain = if ff == 0 { 8 } else { ff.leading_zeros() / 8 };
            let k = plain.min((64 - self.nbits) / 8);
            if k > 0 {
                let take = w >> (64 - 8 * k);
                self.bits |= take << (64 - self.nbits - 8 * k);
                self.nbits += 8 * k;
                self.pos += k as usize;
            }
        }
    }

    fn next_byte_with_stuff(&mut self) -> Result<Option<u8>> {
        if self.pos >= self.buf.len() {
            return Ok(None);
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        if b == 0xFF {
            // Collapse any run of 0xFF fill bytes.
            while self.pos < self.buf.len() && self.buf[self.pos] == 0xFF {
                self.pos += 1;
            }
            if self.pos >= self.buf.len() {
                return Err(Error::invalid("scan: 0xFF at end without followup"));
            }
            let next = self.buf[self.pos];
            self.pos += 1;
            if next == 0x00 {
                // Stuffed zero → literal 0xFF.
                return Ok(Some(0xFF));
            }
            if markers::is_rst(next) {
                self.saw_rst = Some(next);
                // Stop feeding bits; caller must handle restart.
                return Ok(None);
            }
            // Any other marker means scan ended. Back up and stop.
            self.pos -= 2;
            return Ok(None);
        }
        Ok(Some(b))
    }

    fn fill(&mut self, needed: u32) -> Result<()> {
        // JPEG entropy tokens never need more than 16 bits at a time
        // (`extend` symbols cap at 16, and the Annex F lossless residual
        // is the only 16-bit slot — handled out-of-band), so requesting
        // more than 24 here is always a caller bug. Refuse rather than
        // misbehave.
        if needed > 24 {
            return Err(Error::invalid("BitReader: requested > 24 bits"));
        }
        if self.nbits < needed {
            self.refill_plain();
        }
        while self.nbits < needed {
            match self.next_byte_with_stuff()? {
                Some(b) => {
                    self.bits |= (b as u64) << (56 - self.nbits);
                    self.nbits += 8;
                }
                None => {
                    // If we ran out of bits mid-decode, pad with zeros —
                    // a conventional tolerance at scan end. The caller is
                    // responsible for noticing `saw_rst` / EOI and stopping.
                    self.nbits = needed;
                    self.padded = true;
                    break;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn get_bits(&mut self, n: u32) -> Result<u32> {
        // `n == 0` would shift by the full width. Both fuzz and real-world
        // Huffman tables can decode a SSSS of 0 ("magnitude zero" → no
        // extra bits to read), so short-circuit cleanly here rather
        // than push the guard onto every caller.
        if n == 0 {
            return Ok(0);
        }
        if n > 24 {
            return Err(Error::invalid("BitReader: get_bits(n > 24)"));
        }
        if self.nbits < n {
            self.fill(n)?;
        }
        let v = (self.bits >> (64 - n)) as u32;
        self.bits <<= n;
        self.nbits -= n;
        Ok(v)
    }

    /// `get_bits(1)`, with the buffered case inline.
    #[inline(always)]
    fn get_bit(&mut self) -> Result<u32> {
        if self.nbits == 0 {
            self.fill(1)?;
        }
        let v = (self.bits >> 63) as u32;
        self.bits <<= 1;
        self.nbits -= 1;
        Ok(v)
    }

    fn reset_at_restart(&mut self) {
        self.bits = 0;
        self.nbits = 0;
        self.saw_rst = None;
    }

    /// Look at the next `n` bits (MSB-first) without consuming them.
    ///
    /// Unlike `fill`, this is **non-destructive with respect to marker
    /// state**: it only pulls *plain* entropy bytes into the buffer and
    /// stops the moment the next byte would be a marker (a non-stuffed
    /// `0xFF xx`), padding the remaining low-order bits with zero and
    /// leaving `pos` / `saw_rst` exactly as they were. That matters on the
    /// last symbol before a restart marker: the bit-by-bit `get_bits(1)`
    /// walk only ever consumes the marker once it genuinely runs out of
    /// real bits *for the current symbol*, never speculatively. An eager
    /// lookahead peek must mirror that — it must not consume the
    /// `RSTn` (and reset DC prediction / desync the AC run that follows)
    /// just because it looked one byte too far ahead. The peeked high bits
    /// that correspond to real buffered data are still exact, so the fast
    /// table resolves the same symbol; the slow path then re-reads the same
    /// bytes destructively when (and only when) a code actually needs them.
    /// `n` must be ≤ 24 (same window cap as `get_bits`).
    #[inline(always)]
    fn peek_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 24 {
            return Err(Error::invalid("BitReader: peek_bits(n > 24)"));
        }
        if self.nbits < n {
            self.refill_plain();
            if self.nbits < n {
                self.peek_refill_slow(n);
            }
        }
        Ok((self.bits >> (64 - n)) as u32)
    }

    /// The byte-at-a-time tail of [`Self::peek_bits`]: stuffed bytes and
    /// the stop at a marker.
    #[inline(never)]
    fn peek_refill_slow(&mut self, n: u32) {
        while self.nbits < n {
            // Only consume a *plain* byte (or a stuffed 0xFF00 → 0xFF). A
            // run-collapsed marker leaves `pos` untouched and pads.
            if self.pos >= self.buf.len() {
                break;
            }
            let b = self.buf[self.pos];
            if b == 0xFF {
                // Peek past any 0xFF fill run to classify the marker without
                // committing to it.
                let mut p = self.pos + 1;
                while p < self.buf.len() && self.buf[p] == 0xFF {
                    p += 1;
                }
                if p >= self.buf.len() {
                    break;
                }
                if self.buf[p] == 0x00 {
                    // Stuffed zero → literal 0xFF byte. Safe to commit.
                    self.bits |= 0xFFu64 << (56 - self.nbits);
                    self.nbits += 8;
                    self.pos = p + 1;
                    continue;
                }
                // Real marker (RSTn or otherwise): do not consume it here.
                break;
            }
            self.bits |= (b as u64) << (56 - self.nbits);
            self.nbits += 8;
            self.pos += 1;
        }
    }

    /// Top the buffer up from entropy bytes ([`Self::refill_plain`], then
    /// byte by byte across stuffed pairs) until it holds at least `want`
    /// (≤ 57) bits; `false` when a marker or the end of the data is in
    /// the way. Every
    /// buffered bit is a bit of the stream (padding is only ever handed
    /// out by [`Self::fill`], which leaves none behind), so on `true` the
    /// next `want` bits can be taken with no further check. Reading ahead
    /// over plain bytes moves `pos` and `nbits` together: the sequence of
    /// bits the reader goes on to deliver is the same.
    ///
    /// One state does depend on how far ahead the reader has loaded:
    /// after a restart marker was consumed inside an interval (a damaged
    /// stream), the next interval starts at `pos`, whatever is buffered.
    /// So from a consumed marker to that restart nothing is loaded here,
    /// and the reader loads exactly what the checked steps load.
    #[inline(always)]
    fn ensure_plain(&mut self, want: u32) -> bool {
        if self.nbits < want {
            if self.saw_rst.is_some() {
                return false;
            }
            self.refill_plain();
            if self.nbits < want {
                // A stuffed `0xFF 0x00` is data too; a marker is left alone.
                self.peek_refill_slow(want);
            }
        }
        self.nbits >= want
    }

    /// Drop the next `n` bits that a prior `peek_bits` already validated as
    /// available. `n` must be ≤ `self.nbits`.
    #[inline]
    fn consume(&mut self, n: u32) {
        self.bits <<= n;
        self.nbits -= n;
    }
}

/// A [`BitReader`]'s buffer taken into locals for a run of symbols away
/// from stuffed bytes and markers, topped up with no decision to
/// predict.
///
/// [`Self::top_up`] ORs the next eight bytes in below the buffered bits
/// — the ones they overlap are the same stream bits — and counts the
/// whole bytes that fit, which leaves at least 56 bits. A symbol and
/// what follows it take at most 31, so after it at least 25 remain: the
/// next table index (and a code of up to 16 bits) can be read off the
/// buffer as it stands, before the next top-up, and the load that
/// fetches the next table entry does not wait for the bytes being
/// merged in.
struct Ahead<'a> {
    buf: &'a [u8],
    pos: usize,
    /// MSB-aligned; below the counted bits, either zeros or the stream
    /// bits that follow them.
    bits: u64,
    nbits: u32,
}

impl<'a> Ahead<'a> {
    /// Bits left after a top-up and the longest symbol: enough for the
    /// next code.
    const AFTER_SYMBOL: u32 = 25;

    /// `None` once a restart marker was consumed inside an interval
    /// (see [`BitReader::ensure_plain`]) or when the buffer is full.
    #[inline(always)]
    fn open(br: &BitReader<'a>) -> Option<Self> {
        (br.saw_rst.is_none() && br.nbits < 64).then_some(Self {
            buf: br.buf,
            pos: br.pos,
            bits: br.bits,
            nbits: br.nbits,
        })
    }

    /// Merge the next eight bytes in; `false` (nothing changed) unless
    /// all eight are plain entropy bytes.
    #[inline(always)]
    fn top_up(&mut self) -> bool {
        let Some(chunk) = self.buf.get(self.pos..self.pos + 8) else {
            return false;
        };
        let w = u64::from_be_bytes(chunk.try_into().unwrap());
        if ff_bytes(w) != 0 {
            return false;
        }
        self.bits |= w >> self.nbits;
        self.pos += ((63 - self.nbits) >> 3) as usize;
        self.nbits |= 56;
        true
    }

    /// Drop `n` buffered bits.
    #[inline(always)]
    fn take(&mut self, n: u32) {
        self.bits <<= n;
        self.nbits -= n;
    }

    /// Hand the buffer back to the reader, with nothing below its
    /// counted bits.
    #[inline(always)]
    fn close(self, br: &mut BitReader<'a>) {
        br.pos = self.pos;
        br.nbits = self.nbits;
        br.bits = if self.nbits == 0 {
            0
        } else {
            self.bits & (u64::MAX << (64 - self.nbits))
        };
    }
}

/// Read a Huffman symbol. Fast path: peek `FAST_BITS` bits and resolve any
/// code of length ≤ `FAST_BITS` in a single table load, then consume exactly
/// that many bits. Slow path (codes longer than `FAST_BITS`, or scan-end
/// padding the fast table can't classify): the canonical length walk up the
/// `min_code`/`max_code` tables. Both paths observe the identical
/// zero-padded bitstream at scan end, so the decoded symbol is bit-identical
/// to the pure length-walk decoder this replaced.
#[inline]
fn decode_huff(br: &mut BitReader<'_>, t: &HuffTable) -> Result<u8> {
    let peek = br.peek_bits(crate::jpeg::huffman::FAST_BITS)?;
    let entry = t.fast[peek as usize];
    if entry != 0 {
        let len = (entry >> 8) as u32;
        // Only commit the fast result when the matched code is fully backed
        // by real (non-padded) buffered bits. If `peek_bits` stopped short
        // at a marker and padded, a code that reaches into the padding must
        // go through the slow path, which consumes the marker correctly when
        // (and only when) it truly runs out of bits.
        if len <= br.nbits {
            br.consume(len);
            return Ok(entry as u8);
        }
    }
    decode_huff_slow(br, t)
}

/// Canonical length-walk Huffman decode for codes longer than `FAST_BITS`
/// (and for the scan-end padding case the fast table leaves unresolved).
#[cold]
fn decode_huff_slow(br: &mut BitReader<'_>, t: &HuffTable) -> Result<u8> {
    let mut code: i32 = 0;
    for l in 0..16 {
        let bit = br.get_bits(1)? as i32;
        code = (code << 1) | bit;
        if code <= t.max_code[l] {
            let idx = (t.val_offset[l] + code) as usize;
            if idx >= t.values.len() {
                return Err(Error::invalid("huffman: value index OOB"));
            }
            return Ok(t.values[idx]);
        }
    }
    Err(Error::invalid("huffman: no matching code (length > 16)"))
}

/// Read `size` bits and sign-extend per JPEG Annex F rules.
fn extend(value: i32, size: u32) -> i32 {
    if size == 0 {
        return 0;
    }
    let vt = 1 << (size - 1);
    if value < vt {
        value - ((1 << size) - 1)
    } else {
        value
    }
}

/// A quantisation table as the float IDCT path multiplies by it.
struct QuantF32 {
    /// The table in `f32` (exact: every `u16` is representable).
    q: [f32; 64],
    /// The table has a zero entry (outside T.81 §B.2.4.1's `1..`). A
    /// coefficient under one dequantises to zero, so where the coded
    /// coefficients lie no longer tells which dequantised ones are zero.
    has_zero: bool,
}

/// Convert a quant table to f32 once per scan so the per-block dequantise
/// loop skips the u16 → f32 conversion. The conversion is exact (every u16
/// is representable in f32), so hoisting it cannot change any product.
fn quant_to_f32(qt: &QuantTable) -> QuantF32 {
    QuantF32 {
        q: std::array::from_fn(|k| qt.values[k] as f32),
        has_zero: qt.values.contains(&0),
    }
}

/// Dequantise one natural-order coefficient block, inverse-DCT it, and
/// store the level-shifted clamped 8-bit samples into `buf` at
/// `(dst_x0, dst_y0)`. Shared by the interleaved sequential path
/// (`decode_scan`) and the coefficient-accumulator render
/// (`render_from_coefs`).
///
/// The arithmetic is the historical sequence — dequantise in f32 (avoids
/// i32 overflow when a Pq=1 16-bit quantiser meets a coefficient at the
/// top of its range), the §A.3.3 IDCT, `+ 128.0` level shift, limit to
/// `0.0..=255.0`, round half away from zero — so the output is
/// bit-identical. `extent` says where the block's non-zero coefficients
/// are ([`crate::jpeg::dct::Extent`]): a block with only its DC
/// coefficient is one sample value written 64 times, and the transform
/// leaves out the passes' zero terms.
///
/// With [`IdctMethod::AccurateInteger`] the block goes through the
/// fixed-point transform of [`crate::jpeg::idct_int`] instead (dequantised
/// with the integer table `qt`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn render_block_8bit(
    block: &[i32; 64],
    extent: Extent,
    qtf: &QuantF32,
    qt: &QuantTable,
    idct: IdctMethod,
    buf: &mut [u8],
    stride: usize,
    dst_x0: usize,
    dst_y0: usize,
) {
    use crate::jpeg::fround::round_clamped;
    if idct == IdctMethod::AccurateInteger {
        // A zero quantiser entry only turns coefficients into zeros, so
        // the extent of the coded block still bounds the dequantised one.
        crate::jpeg::idct_int::idct8x8_store_u8(
            block, extent, &qt.values, buf, stride, dst_x0, dst_y0,
        );
        return;
    }
    if extent & !extent_bit(0) == 0 && !qtf.has_zero {
        // Every sample is `S(0, 0) / 8`, as `idct8x8` makes it.
        let v = (block[0] as f32 * qtf.q[0]) * 0.125;
        let sample = round_clamped(v + 128.0, 255.0) as u8;
        for j in 0..8 {
            buf[(dst_y0 + j) * stride + dst_x0..][..8].fill(sample);
        }
        return;
    }
    let mut fblock = [0.0f32; 64];
    if extent & 0xF0F0 == 0 && !qtf.has_zero {
        // Everything outside the low-frequency corner is zero, and
        // stays zero when dequantised: only the corner is multiplied.
        for v in 0..4 {
            for u in 0..4 {
                fblock[v * 8 + u] = block[v * 8 + u] as f32 * qtf.q[v * 8 + u];
            }
        }
    } else {
        for k in 0..64 {
            fblock[k] = block[k] as f32 * qtf.q[k];
        }
    }
    if qtf.has_zero {
        idct8x8(&mut fblock);
    } else {
        idct8x8_within(&mut fblock, extent);
    }
    for j in 0..8 {
        let dst = &mut buf[(dst_y0 + j) * stride + dst_x0..][..8];
        let src = &fblock[j * 8..j * 8 + 8];
        // `(f + 128).clamp(0, 255).round()`, without a rounding call.
        for (out, &f) in dst.iter_mut().zip(src) {
            *out = round_clamped(f + 128.0, 255.0) as u8;
        }
    }
}

/// [`render_block_8bit`] at a reduced size: the block's `n × n` samples
/// (`n = 4, 2, 1`) from the low-frequency corner of its dequantised
/// coefficients ([`idct_reduced`]), level-shifted, limited and rounded
/// as the full-size samples are, stored at `(dst_x0, dst_y0)`.
#[inline]
fn render_block_reduced(
    block: &[i32; 64],
    qtf: &QuantF32,
    n: usize,
    buf: &mut [u8],
    stride: usize,
    dst_x0: usize,
    dst_y0: usize,
) {
    // One body per size, so every loop has a constant length.
    #[inline(always)]
    fn reduce<const N: usize>(
        block: &[i32; 64],
        qtf: &QuantF32,
        buf: &mut [u8],
        stride: usize,
        dst_x0: usize,
        dst_y0: usize,
    ) {
        use crate::jpeg::fround::round_clamped;
        let mut corner = [0.0f32; 64];
        for v in 0..N {
            for u in 0..N {
                corner[v * 8 + u] = block[v * 8 + u] as f32 * qtf.q[v * 8 + u];
            }
        }
        let mut samples = [0.0f32; 16];
        idct_reduced(&corner, N, &mut samples);
        for j in 0..N {
            let dst = &mut buf[(dst_y0 + j) * stride + dst_x0..][..N];
            for (out, &f) in dst.iter_mut().zip(&samples[j * N..j * N + N]) {
                *out = round_clamped(f + 128.0, 255.0) as u8;
            }
        }
    }
    match n {
        1 => reduce::<1>(block, qtf, buf, stride, dst_x0, dst_y0),
        2 => reduce::<2>(block, qtf, buf, stride, dst_x0, dst_y0),
        _ => reduce::<4>(block, qtf, buf, stride, dst_x0, dst_y0),
    }
}

/// [`crate::DecodeOptions::deblock`]: smooth the block edges of every
/// rendered 8-bit component grid (its real `⌈X · Hi / Hmax⌉ ×
/// ⌈Y · Vi / Vmax⌉` extent), each with its own quantisation table.
fn deblock_components(
    state: &JpegState,
    sof: &SofInfo,
    quant: &[&QuantTable],
    comp_buf: &mut [Vec<u8>],
    comp_stride: &[usize],
) {
    // A reduced picture has no 8 × 8 block edges to smooth.
    if !state.deblock || state.scale != 1 {
        return;
    }
    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1) as usize;
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1) as usize;
    for (ci, c) in sof.components.iter().enumerate() {
        let w = (sof.width as usize * c.h_factor as usize).div_ceil(h_max);
        let h = (sof.height as usize * c.v_factor as usize).div_ceil(v_max);
        let q = &quant[ci].values;
        crate::jpeg::deblock::deblock_u8(
            &mut comp_buf[ci],
            comp_stride[ci],
            w,
            h,
            q[1] as f32,
            q[8] as f32,
        );
    }
}

/// Byte ranges of the restart intervals of an entropy-coded segment: the
/// data before, between and after its `RSTm` markers (§B.1.1.5; a stuffed
/// `0xFF 0x00` is data). `None` unless there are exactly `expected`
/// intervals.
fn restart_segments(scan: &[u8], expected: usize) -> Option<Vec<(usize, usize)>> {
    let mut segs = Vec::with_capacity(expected);
    let (mut start, mut i) = (0usize, 0usize);
    while let Some(off) = scan[i..].iter().position(|&b| b == 0xFF) {
        let at = i + off;
        let m = *scan.get(at + 1)?;
        if m == 0x00 {
            i = at + 2;
            continue;
        }
        if !markers::is_rst(m) || segs.len() + 1 >= expected {
            return None;
        }
        segs.push((start, at));
        start = at + 2;
        i = start;
    }
    segs.push((start, scan.len()));
    (segs.len() == expected).then_some(segs)
}

/// Decode an interleaved sequential Huffman scan with a restart interval
/// one group of intervals per worker (T.81 §E.1.4: DC prediction and the
/// entropy coder restart at every `RSTm`), rendering into `comp_buf`.
/// Returns `false` — leaving `comp_buf` for the serial decoder to fill —
/// when the markers do not delimit the frame's intervals exactly, when
/// any interval fails to decode, or when an interval needed bits past
/// its own data (the serial reader would have read on into the next
/// interval): the parallel result is used only when it is the serial
/// one.
#[allow(clippy::too_many_arguments)]
fn decode_scan_parallel(
    state: &JpegState,
    scan: &[u8],
    sos_map: &[usize],
    dc_tables: &[&HuffTable],
    ac_tables: &[&HuffTable],
    quant_f32: &[QuantF32],
    quant_tables: &[&QuantTable],
    (mcus_x, mcus_y): (usize, usize),
    comp_buf: &mut [Vec<u8>],
    comp_stride: &[usize],
) -> bool {
    let Some(sof) = state.sof.as_ref() else {
        return false;
    };
    let total = mcus_x * mcus_y;
    let ri = state.restart_interval as usize;
    let nseg = total.div_ceil(ri);
    if nseg < 2 {
        return false;
    }
    let Some(segs) = restart_segments(scan, nseg) else {
        return false;
    };
    // Blocks of one MCU, in scan order: (scan component, frame
    // component, bx, by).
    let layout: Vec<(usize, usize, usize, usize)> = sos_map
        .iter()
        .enumerate()
        .flat_map(|(si, &ci)| {
            let c = sof.components[ci];
            (0..c.v_factor as usize)
                .flat_map(move |by| (0..c.h_factor as usize).map(move |bx| (si, ci, bx, by)))
        })
        .collect();
    let per_mcu = layout.len() * 64;
    let workers = state.threads.min(nseg);
    let per_worker = nseg.div_ceil(workers);
    let n_comp = sof.components.len();
    // Each worker renders its intervals' blocks, MCU after MCU, into a
    // block-major buffer (8 × 8 samples per block, stride 8).
    let run = |first: usize, last: usize| -> Option<Vec<u8>> {
        let m0 = first * ri;
        let m1 = (last * ri).min(total);
        let mut out = vec![0u8; (m1 - m0) * per_mcu];
        let mut block = [0i32; 64];
        for (seg, &(a, b)) in segs.iter().enumerate().take(last).skip(first) {
            let mut br = BitReader::new(&scan[a..b]);
            let mut prev_dc = vec![0i32; n_comp];
            for m in seg * ri..((seg + 1) * ri).min(total) {
                for (bi, &(sidx, ci, _, _)) in layout.iter().enumerate() {
                    block.fill(0);
                    let extent = decode_block(
                        &mut br,
                        dc_tables[sidx],
                        ac_tables[sidx],
                        &mut prev_dc[ci],
                        &mut block,
                    )
                    .ok()?;
                    let base = ((m - m0) * layout.len() + bi) * 64;
                    render_block_8bit(
                        &block,
                        extent,
                        &quant_f32[ci],
                        quant_tables[ci],
                        state.idct,
                        &mut out[base..base + 64],
                        8,
                        0,
                        0,
                    );
                }
            }
            if br.padded {
                return None;
            }
        }
        Some(out)
    };
    let results: Vec<Option<Vec<u8>>> = std::thread::scope(|sc| {
        let handles: Vec<_> = (1..workers)
            .map(|w| {
                let run = &run;
                let first = w * per_worker;
                let last = ((w + 1) * per_worker).min(nseg);
                sc.spawn(move || {
                    if first < last {
                        run(first, last)
                    } else {
                        Some(Vec::new())
                    }
                })
            })
            .collect();
        let mut r = vec![run(0, per_worker.min(nseg))];
        r.extend(handles.into_iter().map(|h| h.join().ok().flatten()));
        r
    });
    if results.iter().any(Option::is_none) {
        return false;
    }
    for (w, out) in results.iter().enumerate() {
        let out = out.as_deref().unwrap_or_default();
        let m0 = (w * per_worker * ri).min(total);
        for (k, mcu) in out.chunks_exact(per_mcu).enumerate() {
            let m = m0 + k;
            let (mx, my) = (m % mcus_x, m / mcus_x);
            for (&(_, ci, bx, by), blk) in layout.iter().zip(mcu.as_chunks::<64>().0) {
                let c = sof.components[ci];
                let x0 = mx * 8 * c.h_factor as usize + bx * 8;
                let y0 = my * 8 * c.v_factor as usize + by * 8;
                let stride = comp_stride[ci];
                for (j, row) in blk.as_chunks::<8>().0.iter().enumerate() {
                    comp_buf[ci][(y0 + j) * stride + x0..][..8].copy_from_slice(row);
                }
            }
        }
    }
    true
}

fn decode_scan(state: &JpegState, sos: &SosInfo, scan: &[u8]) -> Result<JpegImage> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("SOS before SOF"))?;
    if sof.precision != 8 {
        return Err(Error::unsupported("precision != 8"));
    }
    if sof.components.is_empty() {
        return Err(Error::invalid("SOF: no components"));
    }
    if sof.components.len() > 3 {
        return Err(Error::unsupported("4+ components"));
    }
    // We only handle an SOS that lists every SOF component (interleaved scan).
    if sos.components.len() != sof.components.len() {
        return Err(Error::unsupported("non-interleaved scan"));
    }

    let n_comp = sof.components.len();
    let grayscale = n_comp == 1;
    let is_rgb = detect_rgb_3comp(sof, state.adobe_transform);

    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1);
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1);
    if h_max == 0 || v_max == 0 {
        return Err(Error::invalid("SOF: sampling factor = 0"));
    }

    // Output pixel format (subsampling is implied).
    let pix_fmt = if grayscale {
        PixelFormat::Gray8
    } else if is_rgb {
        // 3-component RGB baseline: every component is sampled at
        // `H = V = 1` (no chroma subsampling concept), output is packed
        // `Rgb24`. The encoder we ship enforces 1×1 on every component;
        // reject any conformant-but-exotic RGB JPEG that mixes
        // sampling factors so we never silently reinterpret a
        // subsampled "RGB" stream as 1:1.
        for c in &sof.components {
            if c.h_factor != 1 || c.v_factor != 1 {
                return Err(Error::unsupported(
                    "RGB baseline JPEG: every component must declare H = V = 1",
                ));
            }
        }
        PixelFormat::Rgb24
    } else if n_comp == 3 {
        // Every §A.1.1 sampling combination decodes; see `yuv_layout`.
        yuv_layout(sof, sof.width as usize, sof.height as usize, false).format()
    } else {
        return Err(Error::unsupported("2-component JPEG"));
    };

    let width = sof.width as usize;
    let height = sof.height as usize;
    let mcu_w_px = 8 * h_max as usize;
    let mcu_h_px = 8 * v_max as usize;
    let mcus_x = width.div_ceil(mcu_w_px);
    let mcus_y = height.div_ceil(mcu_h_px);

    // Component-level output buffers sized to full MCU coverage.
    let mut comp_buf: Vec<Vec<u8>> = Vec::with_capacity(n_comp);
    let mut comp_stride: Vec<usize> = Vec::with_capacity(n_comp);
    let mut comp_w_full: Vec<usize> = Vec::with_capacity(n_comp);
    let mut comp_h_full: Vec<usize> = Vec::with_capacity(n_comp);
    // Samples per block side: 8, or fewer for a reduced-size decode.
    let bs = 8 / state.scale;
    for c in &sof.components {
        let w_full = mcus_x * bs * c.h_factor as usize;
        let h_full = mcus_y * bs * c.v_factor as usize;
        comp_buf.push(vec![0u8; w_full * h_full]);
        comp_stride.push(w_full);
        comp_w_full.push(w_full);
        comp_h_full.push(h_full);
    }

    // Map SOS component id → index in SOF component vector.
    let sos_map: Vec<usize> = sos
        .components
        .iter()
        .map(|sc| {
            sof.components
                .iter()
                .position(|fc| fc.id == sc.id)
                .ok_or_else(|| Error::invalid("SOS: component id not in SOF"))
        })
        .collect::<Result<Vec<_>>>()?;

    // Resolve Huffman tables.
    let dc_tables: Vec<&HuffTable> = sos
        .components
        .iter()
        .map(|sc| {
            state.dc_huff[sc.dc_table as usize]
                .as_ref()
                .ok_or_else(|| Error::invalid("SOS: DC Huffman table missing"))
        })
        .collect::<Result<Vec<_>>>()?;
    let ac_tables: Vec<&HuffTable> = sos
        .components
        .iter()
        .map(|sc| {
            state.ac_huff[sc.ac_table as usize]
                .as_ref()
                .ok_or_else(|| Error::invalid("SOS: AC Huffman table missing"))
        })
        .collect::<Result<Vec<_>>>()?;

    let quant_tables: Vec<&QuantTable> = sof
        .components
        .iter()
        .map(|c| {
            state.quant[c.qt_id as usize]
                .as_ref()
                .ok_or_else(|| Error::invalid("quant table missing for component"))
        })
        .collect::<Result<Vec<_>>>()?;
    // Per-component quantisers in f32, converted once for the whole scan.
    let quant_f32: Vec<QuantF32> = quant_tables.iter().map(|qt| quant_to_f32(qt)).collect();

    let parallel = state.threads > 1
        && state.scale == 1
        && state.restart_interval != 0
        && decode_scan_parallel(
            state,
            scan,
            &sos_map,
            &dc_tables,
            &ac_tables,
            &quant_f32,
            &quant_tables,
            (mcus_x, mcus_y),
            &mut comp_buf,
            &comp_stride,
        );

    let mut br = BitReader::new(scan);
    let mut prev_dc = vec![0i32; n_comp];
    let mut mcus_since_restart: u32 = 0;
    let mut expected_rst: u8 = RST0;

    for my in 0..if parallel { 0 } else { mcus_y } {
        for mx in 0..mcus_x {
            if state.restart_interval != 0
                && mcus_since_restart != 0
                && mcus_since_restart.is_multiple_of(state.restart_interval as u32)
            {
                // Expect a restart marker before this MCU.
                // Drain bits until the reader hits one. If we already consumed
                // the marker during fill, br.saw_rst is set.
                // Drain any partial bits (align to byte).
                br.bits = 0;
                br.nbits = 0;
                // Scan forward for a marker byte.
                while br.saw_rst.is_none() {
                    // Try to pull one byte; if it's a restart, next_byte records it.
                    let prev = br.pos;
                    match br.next_byte_with_stuff()? {
                        Some(_) => {
                            // Plain byte — unexpected, but keep looking.
                            // (Some encoders pad with zeros before the RST marker.)
                        }
                        None => {
                            if br.saw_rst.is_none() {
                                // No marker visible; maybe off the end.
                                if prev == br.pos {
                                    break;
                                }
                            }
                            break;
                        }
                    }
                }
                if let Some(m) = br.saw_rst {
                    if m != expected_rst {
                        // Some encoders mis-order; accept anyway but warn with InvalidData
                        // only if you want strictness. We'll accept silently.
                    }
                    expected_rst = if expected_rst == RST7 {
                        RST0
                    } else {
                        expected_rst + 1
                    };
                    for p in prev_dc.iter_mut() {
                        *p = 0;
                    }
                    br.reset_at_restart();
                }
            }

            // For each component, decode H*V blocks.
            for (sidx, sof_idx) in sos_map.iter().enumerate() {
                let c = sof.components[*sof_idx];
                for by in 0..c.v_factor as usize {
                    for bx in 0..c.h_factor as usize {
                        let mut block = [0i32; 64];
                        let extent = decode_block(
                            &mut br,
                            dc_tables[sidx],
                            ac_tables[sidx],
                            &mut prev_dc[*sof_idx],
                            &mut block,
                        )?;
                        // Dequantise + IDCT + store 8×8 at (mx * H + bx, my * V + by).
                        let dst_x0 = (mx * c.h_factor as usize + bx) * bs;
                        let dst_y0 = (my * c.v_factor as usize + by) * bs;
                        if bs != 8 {
                            render_block_reduced(
                                &block,
                                &quant_f32[*sof_idx],
                                bs,
                                &mut comp_buf[*sof_idx],
                                comp_stride[*sof_idx],
                                dst_x0,
                                dst_y0,
                            );
                            continue;
                        }
                        render_block_8bit(
                            &block,
                            extent,
                            &quant_f32[*sof_idx],
                            quant_tables[*sof_idx],
                            state.idct,
                            &mut comp_buf[*sof_idx],
                            comp_stride[*sof_idx],
                            dst_x0,
                            dst_y0,
                        );
                    }
                }
            }
            mcus_since_restart += 1;
        }
    }

    deblock_components(state, sof, &quant_tables, &mut comp_buf, &comp_stride);

    // Build output VideoFrame, at the decoded size.
    let (width, height) = (width.div_ceil(state.scale), height.div_ceil(state.scale));
    let out_format = pix_fmt;
    let mut planes: Vec<VideoPlane> = Vec::new();
    match out_format {
        PixelFormat::Gray8 => {
            planes.push(into_plane_8bit(
                std::mem::take(&mut comp_buf[0]),
                comp_stride[0],
                width,
                height,
            ));
        }
        PixelFormat::Rgb24 => {
            // Pack the three full-resolution component buffers into a
            // single packed-RGB output plane (`stride = width * 3`).
            // Sample ordering is `byte 0 = R`, `byte 1 = G`, `byte 2 = B`
            // — i.e. the SOS scan order from the encoder, which writes
            // components 1/2/3 = R/G/B. Per the SOF validation above
            // every component is sampled at H = V = 1, so no upsampling
            // is required.
            let stride = width * 3;
            let mut data = vec![0u8; stride * height];
            let src_strides = [comp_stride[0], comp_stride[1], comp_stride[2]];
            for y in 0..height {
                let off = y * stride;
                for x in 0..width {
                    data[off + x * 3] = comp_buf[0][y * src_strides[0] + x];
                    data[off + x * 3 + 1] = comp_buf[1][y * src_strides[1] + x];
                    data[off + x * 3 + 2] = comp_buf[2][y * src_strides[2] + x];
                }
            }
            planes.push(VideoPlane { stride, data });
        }
        PixelFormat::Yuv444P
        | PixelFormat::Yuv422P
        | PixelFormat::Yuv420P
        | PixelFormat::Yuv411P => {
            let layout = yuv_layout(sof, width, height, false);
            if let YuvLayout::Native { c_w, c_h, .. } = layout {
                // The component grids become the planes.
                for (ci, (w, h)) in [(width, height), (c_w, c_h), (c_w, c_h)]
                    .into_iter()
                    .enumerate()
                {
                    planes.push(into_plane_8bit(
                        std::mem::take(&mut comp_buf[ci]),
                        comp_stride[ci],
                        w,
                        h,
                    ));
                }
            } else {
                planes.extend(shape_yuv_planes(
                    sof,
                    &comp_buf,
                    &comp_stride,
                    width,
                    height,
                    layout,
                    state.upsampling,
                    emit_plane_8bit,
                ));
            }
        }
        _ => unreachable!(),
    }

    Ok(JpegImage::new_unchecked(
        width as u32,
        height as u32,
        out_format,
        planes,
    ))
}

/// Output layout of a three-component YCbCr frame. T.81 §A.1.1 allows
/// every `Hi, Vi ∈ 1..=4` (subject only to the §B.2.3 interleave bound
/// `Σ Hi × Vi ≤ 10`); only a handful of those combinations have a planar
/// `PixelFormat`, the rest are resampled to 4:4:4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum YuvLayout {
    /// Luma carries `(Hmax, Vmax)`, both chroma components share one
    /// factor pair dividing it, and the luma : chroma ratio has a planar
    /// pixel format: the chroma planes are emitted at their coded
    /// resolution `c_w × c_h`.
    Native {
        format: PixelFormat,
        c_w: usize,
        c_h: usize,
    },
    /// Any other legal combination (4×2 or 1×2 luma, mixed chroma
    /// factors, chroma oversampled relative to luma, …): every component
    /// is resampled onto the frame grid by nearest-neighbour replication
    /// (`sx = x × Hi / Hmax`, `sy = y × Vi / Vmax` — the inverse of the
    /// §A.1.1 component-dimension expressions) and the frame is emitted
    /// as 4:4:4.
    Upsampled444 { format: PixelFormat },
}

impl YuvLayout {
    fn format(self) -> PixelFormat {
        match self {
            YuvLayout::Native { format, .. } | YuvLayout::Upsampled444 { format } => format,
        }
    }
}

/// Classify the sampling layout of a three-component (non-RGB) frame.
///
/// The planar format is decided by the luma : chroma sampling **ratio**,
/// not by the absolute factors: luma must carry `(Hmax, Vmax)`, both chroma
/// components must share one `(Hc, Vc)` that divides it, and
/// `(Hmax / Hc, Vmax / Vc)` must be a ratio with a planar format — so
/// `Y 2×2, C 1×2` (an encoding of 4:2:2 some Motion-JPEG writers use) is
/// `Yuv422P` exactly like `Y 2×1, C 1×1`. Chroma planes are emitted at
/// their coded extent `⌈X · Hc / Hmax⌉ × ⌈Y · Vc / Vmax⌉` (§A.1.1).
fn yuv_layout(sof: &SofInfo, width: usize, height: usize, twelve_bit: bool) -> YuvLayout {
    let cb = sof.components[1];
    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1);
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1);
    match native_yuv_format(sof, twelve_bit) {
        Some(format) => YuvLayout::Native {
            format,
            c_w: (width * cb.h_factor as usize).div_ceil(h_max as usize),
            c_h: (height * cb.v_factor as usize).div_ceil(v_max as usize),
        },
        None => YuvLayout::Upsampled444 {
            format: if twelve_bit {
                PixelFormat::Yuv444P12Le
            } else {
                PixelFormat::Yuv444P
            },
        },
    }
}

/// The planar format a three-component YCbCr frame decodes to natively,
/// from the luma : chroma sampling ratio (see [`yuv_layout`]); `None` when
/// the combination has no planar format and is resampled to 4:4:4.
pub(crate) fn native_yuv_format(sof: &SofInfo, twelve_bit: bool) -> Option<PixelFormat> {
    let y = sof.components[0];
    let cb = sof.components[1];
    let cr = sof.components[2];
    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1);
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1);
    let chroma_equal = cb.h_factor == cr.h_factor && cb.v_factor == cr.v_factor;
    let luma_max = y.h_factor == h_max && y.v_factor == v_max;
    if !(chroma_equal && luma_max) || h_max % cb.h_factor != 0 || v_max % cb.v_factor != 0 {
        return None;
    }
    match (h_max / cb.h_factor, v_max / cb.v_factor, twelve_bit) {
        (1, 1, false) => Some(PixelFormat::Yuv444P),
        (2, 1, false) => Some(PixelFormat::Yuv422P),
        (2, 2, false) => Some(PixelFormat::Yuv420P),
        (4, 1, false) => Some(PixelFormat::Yuv411P),
        (1, 1, true) => Some(PixelFormat::Yuv444P12Le),
        (2, 1, true) => Some(PixelFormat::Yuv422P12Le),
        (2, 2, true) => Some(PixelFormat::Yuv420P12Le),
        _ => None,
    }
}

/// Shape three component sample grids into the planes of `layout`.
/// `comp[ci]` is component `ci`'s (MCU-padded) grid with row pitch
/// `stride[ci]` samples; `emit(grid, pitch, w, h)` copies the top-left
/// `w × h` window of a grid into an output plane.
///
/// In the `Upsampled444` case a component whose ratio to the frame grid is
/// 2:1, 1:2 or 2 × 2 goes through the triangular kernel when `upsampling`
/// asks for it (and the component is wide enough); everything else is
/// replicated.
#[allow(clippy::too_many_arguments)]
fn shape_yuv_planes<T: Copy + Default + Into<u32> + TryFrom<u32>>(
    sof: &SofInfo,
    comp: &[Vec<T>],
    stride: &[usize],
    width: usize,
    height: usize,
    layout: YuvLayout,
    upsampling: ChromaUpsampling,
    emit: impl Fn(&[T], usize, usize, usize) -> VideoPlane,
) -> Vec<VideoPlane> {
    match layout {
        YuvLayout::Native { c_w, c_h, .. } => vec![
            emit(&comp[0], stride[0], width, height),
            emit(&comp[1], stride[1], c_w, c_h),
            emit(&comp[2], stride[2], c_w, c_h),
        ],
        YuvLayout::Upsampled444 { .. } => {
            let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1) as usize;
            let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1) as usize;
            (0..3)
                .map(|ci| {
                    let hi = sof.components[ci].h_factor as usize;
                    let vi = sof.components[ci].v_factor as usize;
                    let get = |x: usize, y: usize| -> u32 { comp[ci][y * stride[ci] + x].into() };
                    let (cw, ch) = ((width * hi).div_ceil(h_max), (height * vi).div_ceil(v_max));
                    let interpolated: Option<Vec<u32>> = match upsampling {
                        _ if (hi, vi) == (h_max, v_max) => None,
                        ChromaUpsampling::Triangular
                            if h_max.is_multiple_of(hi) && v_max.is_multiple_of(vi) =>
                        {
                            let c = crate::jpeg::upsample::Component {
                                width: cw,
                                height: ch,
                                get: &get,
                            };
                            crate::jpeg::upsample::triangular(
                                &c,
                                h_max / hi,
                                v_max / vi,
                                width,
                                height,
                            )
                        }
                        ChromaUpsampling::Linear | ChromaUpsampling::LumaGuided => {
                            let luma0 = sof.components[0].h_factor as usize == h_max
                                && sof.components[0].v_factor as usize == v_max;
                            let gy =
                                |x: usize, y: usize| -> u32 { comp[0][y * stride[0] + x].into() };
                            let guide = (upsampling == ChromaUpsampling::LumaGuided
                                && ci > 0
                                && luma0
                                && h_max.is_multiple_of(hi)
                                && v_max.is_multiple_of(vi))
                            .then_some((
                                &gy as &dyn Fn(usize, usize) -> u32,
                                (h_max / hi, v_max / vi),
                            ));
                            Some(crate::jpeg::resample::reconstruct(
                                &get,
                                cw,
                                ch,
                                (hi, h_max),
                                (vi, v_max),
                                width,
                                height,
                                (1u32 << sof.precision.clamp(1, 16)) - 1,
                                guide,
                            ))
                        }
                        _ => None,
                    };
                    if let Some(v) = interpolated {
                        let full: Vec<T> = v
                            .into_iter()
                            .map(|s| T::try_from(s).unwrap_or_default())
                            .collect();
                        return emit(&full, width, width, height);
                    }
                    let mut full = vec![T::default(); width * height];
                    for y in 0..height {
                        let sy = y * vi / v_max;
                        let row = &comp[ci][sy * stride[ci]..];
                        let dst = &mut full[y * width..(y + 1) * width];
                        for (x, d) in dst.iter_mut().enumerate() {
                            *d = row[x * hi / h_max];
                        }
                    }
                    emit(&full, width, width, height)
                })
                .collect()
        }
    }
}

/// The top-left `w × h` window of an owned 8-bit sample grid as a plane:
/// the grid itself, cut to length, when its rows are `w` samples wide
/// (a picture whose width is a whole number of MCUs), a copy otherwise.
fn into_plane_8bit(mut src: Vec<u8>, src_stride: usize, w: usize, h: usize) -> VideoPlane {
    if src_stride == w && src.len() >= w * h {
        src.truncate(w * h);
        return VideoPlane {
            stride: w,
            data: src,
        };
    }
    emit_plane_8bit(&src, src_stride, w, h)
}

/// Copy the top-left `w × h` window of an 8-bit sample grid into a plane.
fn emit_plane_8bit(src: &[u8], src_stride: usize, w: usize, h: usize) -> VideoPlane {
    let mut data = vec![0u8; w * h];
    for y in 0..h {
        data[y * w..(y + 1) * w].copy_from_slice(&src[y * src_stride..y * src_stride + w]);
    }
    VideoPlane { stride: w, data }
}

/// True when a 3-component baseline / sequential SOF should be decoded as
/// packed RGB (`PixelFormat::Rgb24`) instead of planar YCbCr. RGB is
/// signalled in either of two ways:
///
/// * Adobe APP14 segment with `transform = 0` — declares "no colour
///   transform applied", i.e. samples are R/G/B in scan order.
/// * Component IDs `'R' / 'G' / 'B'` (`82 / 71 / 66`) in the SOF, the
///   convention exercised by the `baseline-rgb-32x32` clean-room fixture
///   under `docs/image/jpeg/fixtures/baseline-rgb-32x32/`. The encoder's
///   `encode_jpeg_rgb24_*` entry points also emit this pair.
///
/// Returns `false` for every YUV / monochrome / unknown shape so the
/// existing YCbCr path stays the default.
fn detect_rgb_3comp(sof: &SofInfo, adobe_transform: Option<u8>) -> bool {
    if sof.components.len() != 3 {
        return false;
    }
    if adobe_transform == Some(0) {
        return true;
    }
    let ids: [u8; 3] = [
        sof.components[0].id,
        sof.components[1].id,
        sof.components[2].id,
    ];
    ids == *b"RGB"
}

/// One combined-lookahead Huffman step: `(symbol, value)` where `value`
/// is the symbol's `EXTEND`ed magnitude when the next code and its
/// magnitude bits (low nibble of the symbol) are real buffered bits —
/// all consumed — and `None` when the magnitude still has to be read.
/// Codes the lookahead cannot settle take the canonical path, exactly as
/// [`decode_huff`] would.
#[inline(always)]
fn huff_step(br: &mut BitReader<'_>, t: &HuffTable) -> Result<(u8, Option<i32>)> {
    use crate::jpeg::huffman::{LUT_BITS, LUT_RESOLVED};
    let e = t.lut[br.peek_bits(LUT_BITS)? as usize];
    let code_len = (e >> 8) & 0x0F;
    if e & LUT_RESOLVED != 0 {
        let total = (e >> 12) & 0x1F;
        if total <= br.nbits {
            br.consume(total);
            return Ok((e as u8, Some((e as i32) >> 18)));
        }
    }
    if code_len != 0 && code_len <= br.nbits {
        br.consume(code_len);
        return Ok((e as u8, None));
    }
    Ok((decode_huff(br, t)?, None))
}

/// The code at the top of `top` (MSB first, at least 16 real bits) by
/// the canonical length walk of [`decode_huff_slow`], not consumed:
/// `(symbol, code length)`, or `None` where that walk fails.
#[inline(never)]
fn long_code_ahead(t: &HuffTable, top: u64) -> Option<(u32, u32)> {
    for l in 0..16u32 {
        let code = (top >> (63 - l)) as i32;
        if code <= t.max_code[l as usize] {
            let idx = (t.val_offset[l as usize] + code) as usize;
            return t.values.get(idx).map(|&sym| (sym as u32, l + 1));
        }
    }
    None
}

/// The symbol at the top of `top` (at least 16 real bits), not
/// consumed: `(symbol, code length)`. One table load for a code of up
/// to [`crate::jpeg::huffman::LUT_BITS`] bits, [`long_code_ahead`] for
/// a longer one. `None` when no code matches (the caller then takes the
/// checked path, which reports it).
#[inline(always)]
fn symbol_ahead(t: &HuffTable, top: u64) -> Option<(u32, u32)> {
    let e = t.lut[(top >> (64 - crate::jpeg::huffman::LUT_BITS)) as usize];
    if e & 0xF00 != 0 {
        Some((e & 0xFF, (e >> 8) & 0x0F))
    } else {
        long_code_ahead(t, top)
    }
}

/// The next symbol of `t` once it and the `extra(symbol)` (≤ 16) bits
/// that follow its code are buffered as real bits
/// ([`BitReader::ensure_plain`]): `(symbol, code length, the buffer from
/// the end of the code on)`, nothing consumed. `None` next to a marker
/// or the end of the data, or when no code matches: the caller takes
/// the checked steps from the same position.
///
/// The code itself needs 16 bits at most, so the buffer is only topped
/// up below that, or when the symbol at hand turns out to need more
/// than is left.
#[inline(always)]
fn buffered_symbol(
    br: &mut BitReader<'_>,
    t: &HuffTable,
    extra: impl Fn(u32) -> u32,
) -> Option<(u32, u32, u64)> {
    if !br.ensure_plain(16) {
        return None;
    }
    let (sym, len) = symbol_ahead(t, br.bits)?;
    let need = len + extra(sym);
    if br.nbits < need && !br.ensure_plain(need) {
        return None;
    }
    Some((sym, len, br.bits << len))
}

/// §F.2.2.1 `EXTEND` of the `size` (`1..=16`) bits at the top of `top`.
#[inline(always)]
fn magnitude_ahead(top: u64, size: u32) -> i32 {
    let v = (top >> (64 - size)) as i32;
    // A leading 0 bit marks a negative value: `v − (2^size − 1)`.
    let negative = (top >> 63) as i32 ^ 1;
    v - (((1 << size) - 1) & -negative)
}

/// Decode one sequential block into `out_natural` (zeroed by the
/// caller); returns the [`Extent`] of what was placed.
///
/// While a symbol and its magnitude (at most 16 + 15 bits) are buffered
/// as real bits a coefficient is one table load, one magnitude
/// extraction off the buffered word and one shift, with nothing to
/// check; next to a stuffed byte, a marker or the
/// end of the data (and for anything irregular: an undecodable code, a
/// run past the block) the checked steps below take over at the same
/// position, so the bits consumed and the values placed are those of the
/// checked steps alone.
fn decode_block(
    br: &mut BitReader<'_>,
    dc: &HuffTable,
    ac: &HuffTable,
    prev_dc: &mut i32,
    out_natural: &mut [i32; 64],
) -> Result<Extent> {
    use crate::jpeg::huffman::LUT_BITS;
    // DC.
    let dc_diff = 'dc: {
        if let Some((t, len, after)) = buffered_symbol(br, dc, |t| t.min(16)) {
            if t == 0 {
                br.consume(len);
                break 'dc 0;
            }
            if t <= 15 {
                br.consume(len + t);
                break 'dc magnitude_ahead(after, t);
            }
        }
        let (t, v) = huff_step(br, dc)?;
        match v {
            Some(v) => v,
            None if t == 0 => 0,
            None => {
                let t = t as u32;
                let bits = br.get_bits(t)? as i32;
                extend(bits, t)
            }
        }
    };
    *prev_dc = prev_dc.wrapping_add(dc_diff);
    out_natural[0] = *prev_dc;
    // AC: zigzag run-length decode into natural order. `last` is the
    // zig-zag position of the last coefficient placed (a placed value is
    // never zero: `EXTEND` of `size ≥ 1` bits is not); the DC position
    // always counts, so a block with no AC coefficient keeps `last = 0`,
    // which is what a DC-only block is recognised by.
    let mut k: usize = 1;
    let mut last: usize = 0;
    'block: {
        // Away from stuffed bytes and markers: the buffer in locals
        // ([`Ahead`]), topped up on every coefficient, the table index
        // read before the top-up.
        if let Some(mut ahead) = Ahead::open(br) {
            let mut ended = false;
            let ready = ahead.nbits >= Ahead::AFTER_SYMBOL || ahead.top_up();
            while ready && k < 64 {
                let e = ac.lut[(ahead.bits >> (64 - LUT_BITS)) as usize];
                if !ahead.top_up() {
                    break;
                }
                let (rs, len, total) = if e & 0xF00 != 0 {
                    (e & 0xFF, (e >> 8) & 0x0F, (e >> 12) & 0x1F)
                } else {
                    match long_code_ahead(ac, ahead.bits) {
                        Some((rs, len)) => (rs, len, len + (rs & 0x0F)),
                        None => break,
                    }
                };
                let size = rs & 0x0F;
                if size == 0 {
                    ahead.take(len);
                    if rs == 0xF0 {
                        // ZRL — 16 zeros.
                        k += 16;
                        continue;
                    }
                    // EOB.
                    ended = true;
                    break;
                }
                let at = k + (rs >> 4) as usize;
                if at >= 64 {
                    break;
                }
                out_natural[ZIGZAG[at]] = magnitude_ahead(ahead.bits << len, size);
                ahead.take(total);
                last = at;
                k = at + 1;
            }
            ahead.close(br);
            if ended {
                break 'block;
            }
        }
        // Next to a stuffed byte: the same steps on the reader itself,
        // topped up when it runs low.
        while k < 64 {
            let Some((rs, len, after)) = buffered_symbol(br, ac, |rs| rs & 0x0F) else {
                break;
            };
            let size = rs & 0x0F;
            if size == 0 {
                br.consume(len);
                if rs == 0xF0 {
                    // ZRL — 16 zeros.
                    k += 16;
                    continue;
                }
                // EOB.
                break 'block;
            }
            let at = k + (rs >> 4) as usize;
            if at >= 64 {
                break;
            }
            out_natural[ZIGZAG[at]] = magnitude_ahead(after, size);
            br.consume(len + size);
            last = at;
            k = at + 1;
        }
        // At a marker, at the end of the data, or on anything irregular:
        // the checked steps.
        while k < 64 {
            let (rs, v) = huff_step(br, ac)?;
            let run = (rs >> 4) as usize;
            let size = (rs & 0x0F) as u32;
            if size == 0 {
                if run == 15 {
                    // ZRL — 16 zeros.
                    k += 16;
                    continue;
                }
                // EOB.
                break;
            }
            k += run;
            if k >= 64 {
                return Err(Error::invalid("JPEG AC: run out of block"));
            }
            let val = match v {
                Some(v) => v,
                None => {
                    let bits = br.get_bits(size)? as i32;
                    extend(bits, size)
                }
            };
            out_natural[ZIGZAG[k]] = val;
            last = k;
            k += 1;
        }
    }
    Ok(ZIGZAG_EXTENT_UP_TO[last])
}

/// The checked steps of [`decode_block`] alone (every symbol through
/// [`huff_step`], the last coefficient found by reading the block back),
/// kept as the oracle of its differential test.
#[cfg(test)]
fn decode_block_reference(
    br: &mut BitReader<'_>,
    dc: &HuffTable,
    ac: &HuffTable,
    prev_dc: &mut i32,
    out_natural: &mut [i32; 64],
) -> Result<Extent> {
    let (t, v) = huff_step(br, dc)?;
    let dc_diff = match v {
        Some(v) => v,
        None if t == 0 => 0,
        None => {
            let t = t as u32;
            let bits = br.get_bits(t)? as i32;
            extend(bits, t)
        }
    };
    *prev_dc = prev_dc.wrapping_add(dc_diff);
    out_natural[0] = *prev_dc;
    let mut k: usize = 1;
    while k < 64 {
        let (rs, v) = huff_step(br, ac)?;
        let run = (rs >> 4) as usize;
        let size = (rs & 0x0F) as u32;
        if size == 0 {
            if run == 15 {
                k += 16;
                continue;
            }
            break;
        }
        k += run;
        if k >= 64 {
            return Err(Error::invalid("JPEG AC: run out of block"));
        }
        let val = match v {
            Some(v) => v,
            None => {
                let bits = br.get_bits(size)? as i32;
                extend(bits, size)
            }
        };
        out_natural[ZIGZAG[k]] = val;
        k += 1;
    }
    let mut last = k.min(64) - 1;
    while last > 0 && out_natural[ZIGZAG[last]] == 0 {
        last -= 1;
    }
    Ok(ZIGZAG_EXTENT_UP_TO[last])
}

// ---- Non-interleaved baseline / extended-sequential ---------------------
//
// Sequential JPEGs may split their components across multiple SOS segments
// — one per component, each a full `[0..=63]` Ah=Al=0 scan. Decode each
// segment's blocks into the per-component coefficient accumulator, same
// shape as the progressive path. DC prediction runs independently within
// each scan (reset at the start of every SOS and at each RSTn). Once EOI
// arrives the shared `render_from_coefs` path emits the frame.
fn decode_sequential_scan_accum(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    coefs: &mut [Vec<[i32; 64]>],
) -> Result<()> {
    decode_sequential_scan_accum_diff(state, sos, scan, coefs, false)
}

/// Sequential-scan coefficient accumulator with an optional differential
/// (§J.2.3.1) DC model. When `differential` is true the DC coefficient of
/// every block is decoded directly — the inter-block predictor is reset to
/// zero before each block instead of carried — as required for the SOF5
/// differential frames of a DCT hierarchical progression. The
/// non-differential case (`differential = false`) is the ordinary
/// baseline / extended-sequential / non-interleaved accumulator.
fn decode_sequential_scan_accum_diff(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    coefs: &mut [Vec<[i32; 64]>],
    differential: bool,
) -> Result<()> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("SOS before SOF"))?;
    if sof.precision != 8 && sof.precision != 12 {
        return Err(Error::unsupported(format!(
            "scan: unsupported precision {}",
            sof.precision
        )));
    }

    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1) as usize;
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1) as usize;
    if h_max == 0 || v_max == 0 {
        return Err(Error::invalid("SOF: sampling factor = 0"));
    }
    let width = sof.width as usize;
    let height = sof.height as usize;
    let mcus_x = width.div_ceil(8 * h_max);
    let mcus_y = height.div_ceil(8 * v_max);

    let sos_map: Vec<usize> = sos
        .components
        .iter()
        .map(|sc| {
            sof.components
                .iter()
                .position(|fc| fc.id == sc.id)
                .ok_or_else(|| Error::invalid("SOS: component id not in SOF"))
        })
        .collect::<Result<Vec<_>>>()?;

    let dc_tables: Vec<&HuffTable> = sos
        .components
        .iter()
        .map(|sc| {
            state.dc_huff[sc.dc_table as usize]
                .as_ref()
                .ok_or_else(|| Error::invalid("SOS: DC Huffman table missing"))
        })
        .collect::<Result<Vec<_>>>()?;
    let ac_tables: Vec<&HuffTable> = sos
        .components
        .iter()
        .map(|sc| {
            state.ac_huff[sc.ac_table as usize]
                .as_ref()
                .ok_or_else(|| Error::invalid("SOS: AC Huffman table missing"))
        })
        .collect::<Result<Vec<_>>>()?;

    // §A.2: a scan of more than one component is interleaved — also when
    // it leaves components of the frame out (`1 < Ns < Nf`): its MCU then
    // holds the `Hi × Vi` data units of the components it names, on the
    // frame's MCU grid.
    let interleaved = sos.components.len() > 1;

    // For an interleaved scan iterate the MCU grid; a non-interleaved scan
    // iterates the single component's full block grid — per T.81 E.1.4 the
    // scan's MCU is then a single data unit.
    let (scan_mcus_x, scan_mcus_y) = if interleaved {
        (mcus_x, mcus_y)
    } else {
        let sof_idx = sos_map[0];
        let c = sof.components[sof_idx];
        non_interleaved_extent(sof, c.h_factor, c.v_factor)
    };

    let mut br = BitReader::new(scan);
    let mut prev_dc = vec![0i32; sos.components.len()];
    let mut mcus_since_restart: u32 = 0;
    let mut expected_rst: u8 = RST0;

    for my in 0..scan_mcus_y {
        for mx in 0..scan_mcus_x {
            if state.restart_interval != 0
                && mcus_since_restart != 0
                && mcus_since_restart.is_multiple_of(state.restart_interval as u32)
            {
                br.bits = 0;
                br.nbits = 0;
                while br.saw_rst.is_none() {
                    let prev = br.pos;
                    match br.next_byte_with_stuff()? {
                        Some(_) => {}
                        None => {
                            if prev == br.pos {
                                break;
                            }
                            break;
                        }
                    }
                }
                if br.saw_rst.is_some() {
                    expected_rst = if expected_rst == RST7 {
                        RST0
                    } else {
                        expected_rst + 1
                    };
                    for p in prev_dc.iter_mut() {
                        *p = 0;
                    }
                    br.reset_at_restart();
                }
            }

            if interleaved {
                for (sidx, &sof_idx) in sos_map.iter().enumerate() {
                    let c = sof.components[sof_idx];
                    let blocks_x = mcus_x * c.h_factor as usize;
                    for by in 0..c.v_factor as usize {
                        for bx in 0..c.h_factor as usize {
                            let bidx_x = mx * c.h_factor as usize + bx;
                            let bidx_y = my * c.v_factor as usize + by;
                            let bi = bidx_y * blocks_x + bidx_x;
                            // §J.2.3.1: differential DCT frames decode the DC
                            // coefficient directly, with no inter-block
                            // prediction.
                            if differential {
                                prev_dc[sidx] = 0;
                            }
                            decode_block(
                                &mut br,
                                dc_tables[sidx],
                                ac_tables[sidx],
                                &mut prev_dc[sidx],
                                &mut coefs[sof_idx][bi],
                            )?;
                        }
                    }
                }
            } else {
                // Non-interleaved: one block per "MCU" in this component's grid.
                let sof_idx = sos_map[0];
                let c = sof.components[sof_idx];
                let blocks_x = mcus_x * c.h_factor as usize;
                let bi = my * blocks_x + mx;
                if differential {
                    prev_dc[0] = 0;
                }
                decode_block(
                    &mut br,
                    dc_tables[0],
                    ac_tables[0],
                    &mut prev_dc[0],
                    &mut coefs[sof_idx][bi],
                )?;
            }
            mcus_since_restart += 1;
        }
    }
    Ok(())
}

// ---- SOF9 (extended sequential, arithmetic-coded) -----------------------
//
// Same MCU/component layout as Huffman SOF1, but the entropy coder is the
// Q-coder from T.81 Annex D and the per-coefficient binary-decision trees
// from §F.1.4.3 / decode procedures from §F.2.4. We accumulate the decoded
// DCT coefficients into the shared `coef_buf` (one [i32;64] per block) so
// that `render_from_coefs` handles dequant + IDCT at EOI.
//
// Restart intervals: at each RSTn boundary the spec mandates re-initialising
// both the arithmetic decoder (Initdec) and the per-component statistics
// areas, plus zeroing the DC predictor. We honour that by re-creating the
// `ArithDecoder` with a fresh slice positioned past the marker.
fn decode_arith_scan(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    coefs: &mut [Vec<[i32; 64]>],
) -> Result<()> {
    decode_arith_scan_diff(state, sos, scan, coefs, false)
}

/// Sequential arithmetic-coded scan with an optional differential (§J.2.3.1)
/// DC model. When `differential` is true the DC coefficient of every block
/// is decoded **directly** — the per-component DC prediction is zeroed before
/// each block so the stored coefficient is the two's-complement difference of
/// a SOF13 differential-sequential-DCT hierarchical-mode frame. §J.2.4: the
/// arithmetic coding models themselves already carry the precision the
/// differential frame needs, so only the prediction is suppressed; the
/// per-coefficient binary-decision trees are unchanged. The non-differential
/// case (`differential = false`) is the ordinary SOF9 sequential scan.
fn decode_arith_scan_diff(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    coefs: &mut [Vec<[i32; 64]>],
    differential: bool,
) -> Result<()> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("SOS before SOF"))?;
    if sof.precision != 8 && sof.precision != 12 {
        return Err(Error::unsupported(format!(
            "arithmetic scan: precision {} (only 8 and 12 supported)",
            sof.precision
        )));
    }

    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1) as usize;
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1) as usize;
    if h_max == 0 || v_max == 0 {
        return Err(Error::invalid("SOF: sampling factor = 0"));
    }
    let width = sof.width as usize;
    let height = sof.height as usize;
    let mcus_x = width.div_ceil(8 * h_max);
    let mcus_y = height.div_ceil(8 * v_max);

    let sos_map: Vec<usize> = sos
        .components
        .iter()
        .map(|sc| {
            sof.components
                .iter()
                .position(|fc| fc.id == sc.id)
                .ok_or_else(|| Error::invalid("SOS: component id not in SOF"))
        })
        .collect::<Result<Vec<_>>>()?;

    // §A.2: interleaved when the scan names more than one component,
    // whether or not it names all of the frame's.
    let interleaved = sos.components.len() > 1;

    // Statistics areas are bound to the table destinations the scan's
    // Td / Ta selectors name (T.81 §B.2.3: the selector "specifies both an
    // arithmetic coding conditioning table destination and an associated
    // statistics area"), so components sharing a destination — the usual
    // `Cb → 1, Cr → 1` — share the area. They are reset only at RSTn
    // (F.1.4.4.1.5 / F.2.4.4). The DC prediction (`Pred`, `Da`) is per
    // component (F.1.4.4.1.2).
    let n_comp = sof.components.len();
    let mut dc_areas = arith_dc_areas(state);
    let mut ac_areas = arith_ac_areas(state);
    let (dc_dest, ac_dest) = arith_destinations(sof, sos);
    let mut preds = vec![DcPredictor::new(); n_comp];

    // The arithmetic decoder owns its byte source (with 0xFF 0x00 unstuff
    // and marker trapping baked in). When we hit a restart boundary, we
    // need to advance the source past the RSTn marker and re-Initdec.
    // We track the byte offset within `scan` ourselves and rebuild the
    // decoder as needed.
    let mut scan_pos = 0usize;
    let mut decoder = ArithDecoder::new(&scan[scan_pos..]);

    let mut mcus_since_restart: u32 = 0;

    let (scan_mcus_x, scan_mcus_y) = if interleaved {
        (mcus_x, mcus_y)
    } else {
        let sof_idx = sos_map[0];
        let c = sof.components[sof_idx];
        non_interleaved_extent(sof, c.h_factor, c.v_factor)
    };

    for my in 0..scan_mcus_y {
        for mx in 0..scan_mcus_x {
            // Restart-interval boundary?
            if state.restart_interval != 0
                && mcus_since_restart != 0
                && mcus_since_restart.is_multiple_of(state.restart_interval as u32)
            {
                // The decoder may already have consumed the RSTn during a
                // Byte_in (decoder.marker() is set), or we may need to
                // scan ahead from the current cursor to find it. Either
                // way the next byte after the marker pair is the start
                // of fresh entropy data — so advance `scan_pos` and
                // re-Initdec there. Statistics + DC predictor are reset
                // per F.1.4.4.1.5 / F.2.4.4.
                scan_pos = locate_next_marker_after(scan, scan_pos).ok_or_else(|| {
                    Error::invalid("arithmetic scan: missing restart marker mid-scan")
                })?;
                for a in dc_areas.iter_mut() {
                    a.reset();
                }
                for a in ac_areas.iter_mut() {
                    a.reset();
                }
                for p in preds.iter_mut() {
                    p.reset();
                }
                decoder = ArithDecoder::new(&scan[scan_pos..]);
            }

            if interleaved {
                for &sof_idx in sos_map.iter() {
                    let c = sof.components[sof_idx];
                    let blocks_x = mcus_x * c.h_factor as usize;
                    for by in 0..c.v_factor as usize {
                        for bx in 0..c.h_factor as usize {
                            let bidx_x = mx * c.h_factor as usize + bx;
                            let bidx_y = my * c.v_factor as usize + by;
                            let bi = bidx_y * blocks_x + bidx_x;
                            // §J.2.3.1: a differential DCT frame decodes the DC
                            // coefficient directly — zero the prediction state
                            // before each block so no inter-block carry happens.
                            if differential {
                                preds[sof_idx].pred = 0;
                            }
                            decode_arith_block(
                                &mut decoder,
                                &mut dc_areas[dc_dest[sof_idx]],
                                &mut ac_areas[ac_dest[sof_idx]],
                                &mut preds[sof_idx],
                                &mut coefs[sof_idx][bi],
                            )?;
                        }
                    }
                }
            } else {
                let sof_idx = sos_map[0];
                let c = sof.components[sof_idx];
                let blocks_x = mcus_x * c.h_factor as usize;
                let bi = my * blocks_x + mx;
                if differential {
                    preds[sof_idx].pred = 0;
                }
                decode_arith_block(
                    &mut decoder,
                    &mut dc_areas[dc_dest[sof_idx]],
                    &mut ac_areas[ac_dest[sof_idx]],
                    &mut preds[sof_idx],
                    &mut coefs[sof_idx][bi],
                )?;
            }
            mcus_since_restart += 1;
        }
    }
    Ok(())
}

/// Decode one DCT block (DC diff + AC zigzag) using the arithmetic Q-coder,
/// the DC / AC statistics areas of the component's table destinations and
/// the component's prediction state. Writes natural-order dequant-input
/// coefficients into `block`.
fn decode_arith_block(
    d: &mut ArithDecoder<'_>,
    dc: &mut DcStats,
    ac: &mut AcStats,
    pr: &mut DcPredictor,
    block: &mut [i32; 64],
) -> Result<()> {
    // Zero-fill — the AC band may exit early via EOB.
    for v in block.iter_mut() {
        *v = 0;
    }
    let diff = arith_decode_dc_diff(d, dc, pr)?;
    pr.pred = pr.pred.wrapping_add(diff);
    block[0] = pr.pred;
    arith_decode_ac(d, ac, block, 1, 63)?;
    Ok(())
}

/// The four DC statistics areas of a scan, one per table destination,
/// carrying the DAC `L` / `U` conditioning bounds of each destination
/// (defaults `L = 0`, `U = 1`).
fn arith_dc_areas(state: &JpegState) -> [DcStats; 4] {
    std::array::from_fn(|tb| {
        let mut s = DcStats::new();
        if let Some(cond) = state.arith_dc[tb].as_ref() {
            s.l = cond.l;
            s.u = cond.u;
        }
        s
    })
}

/// The four AC statistics areas of a scan, one per table destination,
/// carrying the DAC `Kx` conditioning threshold (default 5).
fn arith_ac_areas(state: &JpegState) -> [AcStats; 4] {
    std::array::from_fn(|tb| {
        let mut s = AcStats::new();
        if let Some(cond) = state.arith_ac[tb].as_ref() {
            s.kx = cond.kx;
        }
        s
    })
}

/// The four lossless statistics areas of a scan, one per DC table
/// destination (§H.1.2.3.3 bounds from the DAC `Tc = 0` entries).
fn arith_lossless_areas(state: &JpegState) -> [LosslessStats; 4] {
    std::array::from_fn(|tb| {
        let mut s = LosslessStats::new();
        if let Some(cond) = state.arith_dc[tb].as_ref() {
            s.l = cond.l;
            s.u = cond.u;
        }
        s
    })
}

/// `(Td, Ta)` per **SOF** component for `sos` (validated `< 4` by
/// `validate_sos`); components the scan does not cover get destination 0,
/// which is never consulted for them.
fn arith_destinations(sof: &SofInfo, sos: &SosInfo) -> (Vec<usize>, Vec<usize>) {
    let lookup = |pick: fn(&SosComponent) -> u8| -> Vec<usize> {
        sof.components
            .iter()
            .map(|fc| {
                sos.components
                    .iter()
                    .find(|sc| sc.id == fc.id)
                    .map_or(0, |sc| pick(sc) as usize)
            })
            .collect()
    };
    (lookup(|sc| sc.dc_table), lookup(|sc| sc.ac_table))
}

/// Locate the next non-stuff JPEG marker in `scan` starting at `from`.
/// Returns the byte offset just AFTER the marker pair (i.e. past 0xFF Mn).
/// Used by the arithmetic-scan restart handler to position the decoder for
/// a fresh Initdec.
fn locate_next_marker_after(scan: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    while i + 1 < scan.len() {
        if scan[i] == 0xFF && scan[i + 1] != 0x00 {
            // Skip 0xFF runs (fill bytes before the marker code,
            // §B.1.1.2).
            let mut j = i + 1;
            while j < scan.len() && scan[j] == 0xFF {
                j += 1;
            }
            if j < scan.len() {
                // Byte AFTER the marker code. This may equal
                // `scan.len()`: a marker terminating the scan leaves an
                // *empty* entropy segment behind it, which is legal —
                // §D.1.8 lets the encoder discard trailing zero bytes
                // before a marker, so a restart interval whose data
                // compresses to all-zero bytes occupies zero bytes on
                // the wire. Callers must treat `Some(scan.len())` as
                // "restart found, next segment empty", not as a missing
                // marker.
                return Some(j + 1);
            }
            // 0xFF fill run reaches the end of the scan without a
            // marker-code byte — no complete marker.
            return None;
        }
        i += 1;
    }
    None
}

// ---- Progressive arithmetic JPEG (SOF10) ---------------------------------
//
// T.81 Annex G pairs the SOF2 progressive scan structure (spectral
// selection within successive approximation, §G.1.1) with the Annex D
// Q-coder:
//
//   * DC first scans (Ss = Se = 0, Ah = 0) use the sequential DC
//     statistical model of §F.1.4.1 on the point-transformed values; the
//     decoded difference accumulates into the per-component prediction and
//     lands left-shifted by Al (§G.1.3.1).
//   * DC refinement scans (Ah > 0) code one binary decision per block with
//     the fixed 0.5 probability estimate; the decoded bit is ORed into the
//     existing DC value at bit position Al (§G.1.3.1).
//   * AC first scans (Ss > 0, Ah = 0) are the §F.1.4 sequential AC
//     procedure with Kmin = Ss and "EOB" meaning end-of-band rather than
//     end-of-block (§G.1.3.2); decoded values land left-shifted by Al.
//     Kx conditioning comes from the DAC marker (default 5).
//   * AC refinement scans (Ah > 0) follow the §G.1.3.3 coding model
//     (Figures G.10 / G.11, Table G.2) — see `arith::decode_ac_refine`.
//
// Statistics are re-initialised at scan start and at every restart marker;
// the coefficient accumulator + EOI render path are shared with SOF2.

fn decode_progressive_arith_scan(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    coefs: &mut [Vec<[i32; 64]>],
) -> Result<()> {
    decode_progressive_arith_scan_diff(state, sos, scan, coefs, false)
}

/// Progressive arithmetic-coded scan with an optional differential
/// (§J.2.3.1) DC model. When `differential` is true the first DC scan
/// (`Ah = 0`) decodes the DC coefficient **directly** — the per-component DC
/// prediction is zeroed before each block — so the stored value is the
/// two's-complement difference of a SOF14 differential-progressive-DCT
/// hierarchical-mode frame. DC successive-approximation refinement scans
/// (`Ah > 0`) and all AC scans are unaffected; §J.2.3.1 modifies only the
/// first DC pass. §J.2.4: the arithmetic models already carry the needed
/// precision, so only the prediction is suppressed.
fn decode_progressive_arith_scan_diff(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    coefs: &mut [Vec<[i32; 64]>],
    differential: bool,
) -> Result<()> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("SOS before SOF"))?;

    // Same scan-header constraints as the Huffman progressive path.
    if sos.ss > 63 || sos.se > 63 || sos.ss > sos.se {
        return Err(Error::invalid("progressive arith: invalid Ss/Se"));
    }
    let is_dc_scan = sos.ss == 0;
    if is_dc_scan && sos.se != 0 {
        return Err(Error::invalid("progressive arith: DC scan must have Se=0"));
    }
    if !is_dc_scan && sos.components.len() != 1 {
        return Err(Error::invalid(
            "progressive arith: AC scans must be non-interleaved",
        ));
    }
    if sos.ah > 13 || sos.al > 13 {
        return Err(Error::invalid("progressive arith: Ah/Al out of range"));
    }

    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1) as usize;
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1) as usize;
    let width = sof.width as usize;
    let height = sof.height as usize;
    let mcus_x = width.div_ceil(8 * h_max);
    let mcus_y = height.div_ceil(8 * v_max);

    // Map SOS component id → SOF index.
    let sos_map: Vec<usize> = sos
        .components
        .iter()
        .map(|sc| {
            sof.components
                .iter()
                .position(|fc| fc.id == sc.id)
                .ok_or_else(|| Error::invalid("progressive arith SOS: unknown component"))
        })
        .collect::<Result<Vec<_>>>()?;

    // Per-SOS-component statistics areas, re-initialised at scan start and
    // every restart. DC conditioning (L, U) and AC conditioning (Kx) come
    // from the DAC destinations named by this scan's Tdj / Taj selectors.
    // Refinement scans track their own bins (DC refinement none at all —
    // the fixed estimate is stateless).
    // DC areas per table destination (§B.2.3), shared by the scan
    // components naming the same Td; the prediction state is per scan
    // component. AC scans cover one component, so a single area suffices.
    let mut dc_areas = arith_dc_areas(state);
    let dc_dest: Vec<usize> = sos
        .components
        .iter()
        .map(|sc| sc.dc_table as usize)
        .collect();
    let mut preds = vec![DcPredictor::new(); sos.components.len()];
    let mut ac_stats = AcStats::new();
    if let Some(sc) = sos.components.first()
        && let Some(cond) = state.arith_ac[sc.ac_table as usize].as_ref()
    {
        ac_stats.kx = cond.kx;
    }
    let mut ac_refine_stats = AcRefineStats::new();

    let mut scan_pos = 0usize;
    let mut decoder = ArithDecoder::new(scan);
    let mut mcus_since_restart: u32 = 0;

    // Scan-MCU grid: interleaved DC scans step the frame MCU grid; all
    // other scans step the selected component's own block grid.
    let interleaved = is_dc_scan && sos.components.len() > 1;
    let (scan_mcus_x, scan_mcus_y) = if interleaved {
        (mcus_x, mcus_y)
    } else {
        let c = sof.components[sos_map[0]];
        non_interleaved_extent(sof, c.h_factor, c.v_factor)
    };

    for my in 0..scan_mcus_y {
        for mx in 0..scan_mcus_x {
            if state.restart_interval != 0
                && mcus_since_restart != 0
                && mcus_since_restart.is_multiple_of(state.restart_interval as u32)
            {
                // Advance past the RSTn marker and re-Initdec there.
                // Statistics + DC predictors reset per F.1.4.4.1.5.
                scan_pos = locate_next_marker_after(scan, scan_pos).ok_or_else(|| {
                    Error::invalid("progressive arith: missing restart marker mid-scan")
                })?;
                for a in dc_areas.iter_mut() {
                    a.reset();
                }
                for p in preds.iter_mut() {
                    p.reset();
                }
                ac_stats.restart_reset();
                ac_refine_stats.restart_reset();
                decoder = ArithDecoder::new(&scan[scan_pos..]);
            }

            if is_dc_scan {
                if interleaved {
                    for (sidx, &sof_idx) in sos_map.iter().enumerate() {
                        let c = sof.components[sof_idx];
                        let blocks_x = mcus_x * c.h_factor as usize;
                        for by in 0..c.v_factor as usize {
                            for bx in 0..c.h_factor as usize {
                                let bidx_x = mx * c.h_factor as usize + bx;
                                let bidx_y = my * c.v_factor as usize + by;
                                let bi = bidx_y * blocks_x + bidx_x;
                                // §J.2.3.1: a differential frame's first DC
                                // pass decodes the DC directly; zero the
                                // prediction state before each block.
                                if differential && sos.ah == 0 {
                                    preds[sidx].pred = 0;
                                }
                                prog_arith_decode_dc(
                                    &mut decoder,
                                    &mut dc_areas[dc_dest[sidx]],
                                    &mut preds[sidx],
                                    &mut coefs[sof_idx][bi],
                                    sos.ah,
                                    sos.al,
                                )?;
                            }
                        }
                    }
                } else {
                    let sof_idx = sos_map[0];
                    let c = sof.components[sof_idx];
                    let blocks_x = mcus_x * c.h_factor as usize;
                    let bi = my * blocks_x + mx;
                    if differential && sos.ah == 0 {
                        preds[0].pred = 0;
                    }
                    prog_arith_decode_dc(
                        &mut decoder,
                        &mut dc_areas[dc_dest[0]],
                        &mut preds[0],
                        &mut coefs[sof_idx][bi],
                        sos.ah,
                        sos.al,
                    )?;
                }
            } else {
                let sof_idx = sos_map[0];
                let c = sof.components[sof_idx];
                let blocks_x = mcus_x * c.h_factor as usize;
                let bi = my * blocks_x + mx;
                let ss = sos.ss as usize;
                let se = sos.se as usize;
                if sos.ah == 0 {
                    // First scan of the band: sequential AC procedure with
                    // Kmin = Ss; decoded values land shifted by Al.
                    let mut tmp = [0i32; 64];
                    arith_decode_ac(&mut decoder, &mut ac_stats, &mut tmp, ss, se)?;
                    let block = &mut coefs[sof_idx][bi];
                    for k in ss..=se {
                        let pos = ZIGZAG[k];
                        if tmp[pos] != 0 {
                            block[pos] = tmp[pos] << sos.al;
                        }
                    }
                } else {
                    arith_decode_ac_refine(
                        &mut decoder,
                        &mut ac_refine_stats,
                        &mut coefs[sof_idx][bi],
                        ss,
                        se,
                        sos.al,
                    )?;
                }
            }
            mcus_since_restart += 1;
        }
    }
    Ok(())
}

/// Progressive arithmetic DC decode for one block (§G.1.3.1). `Ah == 0`
/// decodes a §F.1.4.1 difference in the point-transformed domain and
/// stores the accumulated prediction left-shifted by `Al`. `Ah > 0`
/// decodes one fixed-estimate decision and ORs it into the existing DC
/// value at bit position `Al`.
fn prog_arith_decode_dc(
    d: &mut ArithDecoder<'_>,
    dc: &mut DcStats,
    pr: &mut DcPredictor,
    block: &mut [i32; 64],
    ah: u8,
    al: u8,
) -> Result<()> {
    if ah == 0 {
        let diff = arith_decode_dc_diff(d, dc, pr)?;
        pr.pred = pr.pred.wrapping_add(diff);
        block[0] = pr.pred << al;
    } else {
        let bit = arith_decode_fixed_bit(d) as i32;
        block[0] |= bit << al;
    }
    Ok(())
}

// ---- Progressive JPEG (SOF2) --------------------------------------------
//
// A progressive JPEG ships its DCT coefficients in multiple scans. Each
// scan specifies a spectral range `[Ss, Se]` plus successive-approximation
// shift values `Ah`/`Al`:
//
//   * Scans with `Ss == 0 && Se == 0` are DC scans. A DC scan with `Ah == 0`
//     is the first DC pass (decodes `category + sign-magnitude bits`, shifted
//     left by `Al`). A subsequent DC scan with `Ah > 0` refines one more bit.
//   * Scans with `Ss > 0` are AC scans for a single component (non-interleaved
//     per T.81) across `[Ss..=Se]`. `Ah == 0` is the first pass; `Ah > 0` is
//     a refinement scan that adds a correction bit to every already-nonzero
//     AC coefficient and, optionally, creates new coefficients from runs.
//
// The output of each scan is accumulated into the per-component coefficient
// plane. Once EOI is reached, we dequantise + inverse-DCT each block.

/// Per component, per block: bit `k` set when the AC coefficient at
/// zig-zag position `k` is non-zero. A progressive frame's Huffman AC
/// scans keep it current (a first pass and a refinement only ever turn
/// zero coefficients into non-zero ones), so a refinement scan knows a
/// block's history without reading its 64 coefficients back — most
/// blocks of a late scan are inside an end-of-band run with little or
/// nothing to correct.
type NzMasks = Vec<Vec<u64>>;

fn decode_progressive_scan(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    coefs: &mut [Vec<[i32; 64]>],
    nz_masks: &mut NzMasks,
) -> Result<()> {
    decode_progressive_scan_diff(state, sos, scan, coefs, Some(nz_masks), false)
}

/// Progressive-scan coefficient accumulator with an optional differential
/// (§J.2.3.1) DC model. When `differential` is true the first DC scan
/// (`Ah = 0`) decodes the DC coefficient **directly** — without the
/// inter-block prediction the ordinary progressive DC scan uses — so the
/// stored coefficient is the two's-complement difference value of the
/// hierarchical-mode SOF6 differential progressive frame. AC scans and DC
/// successive-approximation refinement scans are unaffected (the §J.2.3.1
/// modification touches only the first DC pass). The non-differential case
/// (`differential = false`) is the ordinary progressive scan.
fn decode_progressive_scan_diff(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    coefs: &mut [Vec<[i32; 64]>],
    mut nz_masks: Option<&mut NzMasks>,
    differential: bool,
) -> Result<()> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("SOS before SOF"))?;

    // Validate spectral range + Ah/Al.
    if sos.ss > 63 || sos.se > 63 || sos.ss > sos.se {
        return Err(Error::invalid("progressive: invalid Ss/Se"));
    }
    let is_dc_scan = sos.ss == 0;
    if is_dc_scan && sos.se != 0 {
        return Err(Error::invalid("progressive: DC scan must have Se=0"));
    }
    if !is_dc_scan && sos.components.len() != 1 {
        return Err(Error::invalid(
            "progressive: AC scans must be non-interleaved",
        ));
    }
    if sos.ah > 13 || sos.al > 13 {
        return Err(Error::invalid("progressive: Ah/Al out of range"));
    }

    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1) as usize;
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1) as usize;
    let width = sof.width as usize;
    let height = sof.height as usize;
    let mcus_x = width.div_ceil(8 * h_max);
    let mcus_y = height.div_ceil(8 * v_max);

    // Map SOS component id → SOF index.
    let sos_map: Vec<usize> = sos
        .components
        .iter()
        .map(|sc| {
            sof.components
                .iter()
                .position(|fc| fc.id == sc.id)
                .ok_or_else(|| Error::invalid("progressive SOS: unknown component"))
        })
        .collect::<Result<Vec<_>>>()?;

    // Resolve Huffman tables per selected component.
    let dc_tables: Vec<Option<&HuffTable>> = sos
        .components
        .iter()
        .map(|sc| {
            if is_dc_scan {
                state.dc_huff[sc.dc_table as usize].as_ref()
            } else {
                None
            }
        })
        .collect();
    let ac_tables: Vec<Option<&HuffTable>> = sos
        .components
        .iter()
        .map(|sc| {
            if is_dc_scan {
                None
            } else {
                state.ac_huff[sc.ac_table as usize].as_ref()
            }
        })
        .collect();
    if is_dc_scan && dc_tables.iter().any(|t| t.is_none()) {
        return Err(Error::invalid("progressive DC: Huffman table missing"));
    }
    if !is_dc_scan && ac_tables[0].is_none() {
        return Err(Error::invalid("progressive AC: Huffman table missing"));
    }

    let mut br = BitReader::new(scan);
    let mut prev_dc = vec![0i32; sos.components.len()];
    let mut eob_run: u32 = 0;
    let mut mcus_since_restart: u32 = 0;
    let mut expected_rst: u8 = RST0;

    // How many MCUs does this scan step through?
    let (scan_mcus_x, scan_mcus_y) = if is_dc_scan && sos.components.len() > 1 {
        (mcus_x, mcus_y)
    } else {
        // Non-interleaved scan: a "MCU" is one data-unit for the component.
        let ci = sos_map[0];
        let c = sof.components[ci];
        if sos.components.len() == 1 && sof.components.len() == 1 {
            // Single-component image: MCU grid equals block grid exactly.
            non_interleaved_extent(sof, c.h_factor, c.v_factor)
        } else {
            // For a non-interleaved scan, iterate the component's full block grid.
            non_interleaved_extent(sof, c.h_factor, c.v_factor)
        }
    };

    for my in 0..scan_mcus_y {
        for mx in 0..scan_mcus_x {
            if state.restart_interval != 0
                && mcus_since_restart != 0
                && mcus_since_restart.is_multiple_of(state.restart_interval as u32)
            {
                br.bits = 0;
                br.nbits = 0;
                while br.saw_rst.is_none() {
                    let prev = br.pos;
                    match br.next_byte_with_stuff()? {
                        Some(_) => {}
                        None => {
                            if prev == br.pos {
                                break;
                            }
                            break;
                        }
                    }
                }
                if br.saw_rst.is_some() {
                    expected_rst = if expected_rst == RST7 {
                        RST0
                    } else {
                        expected_rst + 1
                    };
                    for p in prev_dc.iter_mut() {
                        *p = 0;
                    }
                    eob_run = 0;
                    br.reset_at_restart();
                }
            }

            if is_dc_scan {
                // DC scan may be interleaved across components.
                if sos.components.len() > 1 {
                    // Interleaved: iterate components with H*V blocks each.
                    for (sidx, &sof_idx) in sos_map.iter().enumerate() {
                        let c = sof.components[sof_idx];
                        for by in 0..c.v_factor as usize {
                            for bx in 0..c.h_factor as usize {
                                let blocks_x = mcus_x * c.h_factor as usize;
                                let bidx_x = mx * c.h_factor as usize + bx;
                                let bidx_y = my * c.v_factor as usize + by;
                                let bi = bidx_y * blocks_x + bidx_x;
                                prog_decode_dc(
                                    &mut br,
                                    dc_tables[sidx].unwrap(),
                                    &mut prev_dc[sidx],
                                    &mut coefs[sof_idx][bi],
                                    sos.ah,
                                    sos.al,
                                    differential,
                                )?;
                            }
                        }
                    }
                } else {
                    // Non-interleaved single-component DC scan: one block per MCU.
                    let sof_idx = sos_map[0];
                    let c = sof.components[sof_idx];
                    let blocks_x = mcus_x * c.h_factor as usize;
                    let bi = my * blocks_x + mx;
                    prog_decode_dc(
                        &mut br,
                        dc_tables[0].unwrap(),
                        &mut prev_dc[0],
                        &mut coefs[sof_idx][bi],
                        sos.ah,
                        sos.al,
                        differential,
                    )?;
                }
            } else {
                // AC scan is always non-interleaved.
                let sof_idx = sos_map[0];
                let c = sof.components[sof_idx];
                let blocks_x = mcus_x * c.h_factor as usize;
                let bi = my * blocks_x + mx;
                let ac = ac_tables[0].unwrap();
                let block = &mut coefs[sof_idx][bi];
                // The block's non-zero mask: the frame's running one, or
                // (a caller that keeps none) taken from the block for a
                // refinement, which is the only pass that reads it.
                let mut local = 0u64;
                let nz = match nz_masks.as_deref_mut() {
                    Some(m) => &mut m[sof_idx][bi],
                    None => {
                        if sos.ah != 0 {
                            local = zigzag_nonzero_mask(block);
                        }
                        &mut local
                    }
                };
                if sos.ah == 0 {
                    prog_decode_ac_first(
                        &mut br,
                        ac,
                        block,
                        nz,
                        sos.ss as usize,
                        sos.se as usize,
                        sos.al,
                        &mut eob_run,
                    )?;
                } else {
                    prog_decode_ac_refine(
                        &mut br,
                        ac,
                        block,
                        nz,
                        sos.ss as usize,
                        sos.se as usize,
                        sos.al,
                        &mut eob_run,
                    )?;
                }
            }
            mcus_since_restart += 1;
        }
    }
    Ok(())
}

/// Progressive DC decode for one block. `Ah == 0` decodes a category + sign
/// bits and stores `diff << Al` into coefficient 0. `Ah > 0` reads one extra
/// bit and ORs it into the existing DC value at bit `Al`.
fn prog_decode_dc(
    br: &mut BitReader<'_>,
    dc: &HuffTable,
    prev_dc: &mut i32,
    block: &mut [i32; 64],
    ah: u8,
    al: u8,
    differential: bool,
) -> Result<()> {
    if ah == 0 {
        let dc_diff = 'dc: {
            // As in `decode_block`: one load and one extraction while
            // enough real bits are buffered, the checked steps otherwise.
            if let Some((t, len, after)) = buffered_symbol(br, dc, |t| t.min(16)) {
                if t == 0 {
                    br.consume(len);
                    break 'dc 0;
                }
                if t <= 15 {
                    br.consume(len + t);
                    break 'dc magnitude_ahead(after, t);
                }
            }
            let (t, v) = huff_step(br, dc)?;
            let t = t as u32;
            match v {
                Some(v) => v,
                None if t == 0 => 0,
                None => extend(br.get_bits(t)? as i32, t),
            }
        };
        if differential {
            // §J.2.3.1: a differential progressive (SOF6) frame decodes the
            // DC coefficient directly — no inter-block prediction. The decoded
            // value IS the coefficient (point-transform-shifted by Al).
            block[0] = dc_diff << al;
        } else {
            *prev_dc = prev_dc.wrapping_add(dc_diff);
            block[0] = *prev_dc << al;
        }
    } else {
        // Successive-approximation DC refinement: read 1 bit, shift into the
        // existing DC at position `Al`.
        let bit = br.get_bit()? as i32;
        block[0] |= bit << al;
    }
    Ok(())
}

/// First-pass AC scan over `[ss..=se]`. Uses an EOBn symbol scheme where the
/// low-nibble `s` with high-nibble `r` can also indicate the run-length of
/// all-zero blocks (`r=15, s=0` → ZRL; `r<15, s=0` → EOBn where `n = r`).
///
/// `nz` gains the bit of every position that receives a coefficient
/// (the value placed is never zero: `EXTEND` of `s ≥ 1` bits is not).
#[allow(clippy::too_many_arguments)]
fn prog_decode_ac_first(
    br: &mut BitReader<'_>,
    ac: &HuffTable,
    block: &mut [i32; 64],
    nz: &mut u64,
    ss: usize,
    se: usize,
    al: u8,
    eob_run: &mut u32,
) -> Result<()> {
    if *eob_run > 0 {
        *eob_run -= 1;
        return Ok(());
    }
    let mut k = ss;
    // While a symbol and what follows it are buffered as real bits: a
    // symbol, its magnitude (or the `r` extra bits of an EOBn run length,
    // at most 14) and one shift, as in `decode_block`. Anything else — a
    // marker or the end of the data ahead, an undecodable code, a run
    // past the band — is left unconsumed for the checked steps below.
    //
    // What follows a code: the magnitude of a coefficient, or the extra
    // bits of an EOBn run length (none after a run of 16 zeros).
    let after_code = |rs: u32| match rs & 0x0F {
        0 if rs == 0xF0 => 0,
        0 => rs >> 4,
        s => s,
    };
    if let Some(mut ahead) = Ahead::open(br) {
        // Away from stuffed bytes and markers: as in `decode_block`.
        let ready = ahead.nbits >= Ahead::AFTER_SYMBOL || ahead.top_up();
        let mut ended = false;
        while ready && k <= se {
            let e = ac.lut[(ahead.bits >> (64 - crate::jpeg::huffman::LUT_BITS)) as usize];
            if !ahead.top_up() {
                break;
            }
            let (rs, len) = if e & 0xF00 != 0 {
                (e & 0xFF, (e >> 8) & 0x0F)
            } else {
                match long_code_ahead(ac, ahead.bits) {
                    Some(hit) => hit,
                    None => break,
                }
            };
            let after = ahead.bits << len;
            let r = rs >> 4;
            let s = rs & 0x0F;
            if s == 0 {
                if r != 15 {
                    // EOBn: this block ends here, 2^r − 1 + extra more
                    // follow.
                    let extra = (after >> 1 >> (63 - r)) as u32;
                    ahead.take(len + r);
                    *eob_run = (1u32 << r) + extra - 1;
                    ended = true;
                    break;
                }
                // ZRL → 16 zeros.
                ahead.take(len);
                k += 16;
            } else {
                let at = k + r as usize;
                if at > se {
                    break;
                }
                block[ZIGZAG[at]] = magnitude_ahead(after, s) << al;
                ahead.take(len + s);
                *nz |= 1 << at;
                k = at + 1;
            }
        }
        ahead.close(br);
        if ended {
            return Ok(());
        }
    }
    while k <= se {
        let Some((rs, len, after)) = buffered_symbol(br, ac, after_code) else {
            break;
        };
        let r = rs >> 4;
        let s = rs & 0x0F;
        if s == 0 {
            if r != 15 {
                // EOBn: this block ends here, 2^r − 1 + extra more follow.
                let extra = (after >> 1 >> (63 - r)) as u32;
                br.consume(len + r);
                *eob_run = (1u32 << r) + extra - 1;
                return Ok(());
            }
            // ZRL → 16 zeros.
            br.consume(len);
            k += 16;
        } else {
            let at = k + r as usize;
            if at > se {
                break;
            }
            block[ZIGZAG[at]] = magnitude_ahead(after, s) << al;
            br.consume(len + s);
            *nz |= 1 << at;
            k = at + 1;
        }
    }
    while k <= se {
        let (rs, v) = huff_step(br, ac)?;
        let r = (rs >> 4) as usize;
        let s = (rs & 0x0F) as u32;
        if s == 0 {
            if r != 15 {
                // EOBn: skip 2^r - 1 additional blocks.
                let extra = if r == 0 { 0 } else { br.get_bits(r as u32)? };
                *eob_run = (1u32 << r) + extra - 1;
                return Ok(());
            }
            // ZRL → 16 zeros.
            k += 16;
        } else {
            k += r;
            if k > se {
                return Err(Error::invalid("progressive AC: run out of band"));
            }
            let val = match v {
                Some(v) => v,
                None => extend(br.get_bits(s)? as i32, s),
            } << al;
            block[ZIGZAG[k]] = val;
            *nz |= 1 << k;
            k += 1;
        }
    }
    Ok(())
}

/// For each byte position `i` and byte value `v` of a natural-order
/// non-zero mask: the zig-zag-order bits of the positions `8 i + b`
/// with bit `b` of `v` set (the Figure A.6 permutation, bytewise).
const NATURAL_TO_ZIGZAG_BITS: [[u64; 256]; 8] = {
    let mut t = [[0u64; 256]; 8];
    let mut i = 0;
    while i < 8 {
        let mut v = 0;
        while v < 256 {
            let mut b = 0;
            while b < 8 {
                if v >> b & 1 != 0 {
                    t[i][v] |= 1u64 << crate::jpeg::zigzag::INV_ZIGZAG[8 * i + b];
                }
                b += 1;
            }
            v += 1;
        }
        i += 1;
    }
    t
};

/// Bit `k` set when the coefficient at zig-zag position `k` of `block`
/// (natural order) is non-zero.
#[inline]
fn zigzag_nonzero_mask(block: &[i32; 64]) -> u64 {
    // Eight 0 / 1 bytes `b0..b7` read as a little-endian word `x = Σ bi ·
    // 2^(8i)`, times `Σ 2^(56 − 7i)`, leave `bi` at bit `56 + i`: the
    // other partial products land on distinct bits below 56 or beyond
    // 63, so nothing carries into the top byte.
    const GATHER: u64 = (1 << 56)
        | (1 << 49)
        | (1 << 42)
        | (1 << 35)
        | (1 << 28)
        | (1 << 21)
        | (1 << 14)
        | (1 << 7);
    let mut zz = 0u64;
    for (r, row) in block.as_chunks::<8>().0.iter().enumerate() {
        let flags: [u8; 8] = std::array::from_fn(|i| u8::from(row[i] != 0));
        let byte = (u64::from_le_bytes(flags).wrapping_mul(GATHER) >> 56) as usize;
        zz |= NATURAL_TO_ZIGZAG_BITS[r][byte];
    }
    zz
}

/// Successive-approximation AC refinement scan (T.81 §G.1.2.3). Each
/// already-nonzero AC in `[ss..=se]` gains one correction bit; new
/// coefficients appear at positions where the earlier passes coded a
/// zero and this pass decodes a fresh sign.
///
/// The block's non-zero AC positions come in as the zig-zag bit mask
/// `nz` (what [`zigzag_nonzero_mask`] reads off the block), so a run of
/// `r` zeros is "the `(r + 1)`-th clear bit from here" and only the
/// non-zero coefficients in between are visited (each reads its
/// correction bit, in position order as Figure G.7 requires). A
/// coefficient placed by this call sits behind the position the walk
/// has reached, so the mask read at entry stays valid for the rest of
/// the call; `nz` gains its bit for the scans that follow. A correction
/// never makes a coefficient zero (it moves it away from zero).
#[allow(clippy::too_many_arguments)]
fn prog_decode_ac_refine(
    br: &mut BitReader<'_>,
    ac: &HuffTable,
    block: &mut [i32; 64],
    nz_mask: &mut u64,
    ss: usize,
    se: usize,
    al: u8,
    eob_run: &mut u32,
) -> Result<()> {
    let p1: i32 = 1 << al;
    let m1: i32 = -1 << al;
    debug_assert!(se < 64);
    // Zig-zag positions ss..=se.
    let band = if ss <= se {
        (u64::MAX >> (63 - se.min(63))) & (u64::MAX << ss)
    } else {
        0
    };
    let nz = *nz_mask & band;
    // One correction bit for each non-zero coefficient of `positions`,
    // in ascending zig-zag order.
    #[inline(always)]
    fn correct(
        br: &mut BitReader<'_>,
        block: &mut [i32; 64],
        mut positions: u64,
        p1: i32,
        m1: i32,
    ) -> Result<()> {
        while positions != 0 {
            // The correction bits are consecutive stream bits, one per
            // position: they are read off the buffered word, as many as
            // it holds, so the updates depend on one another only
            // through the position walk and not through the reader.
            // With nothing buffered the reader is topped up; next to a
            // marker or the end of the data the bit comes from the
            // checked single-bit read.
            if br.nbits == 0 && !br.ensure_plain(1) {
                let bit = br.get_bit()?;
                positions = apply(block, positions, (bit as u64) << 63, 1, p1, m1);
                continue;
            }
            let word = br.bits;
            let mut taken = 0;
            while positions != 0 && taken < br.nbits {
                positions = apply(block, positions, word << taken, 1, p1, m1);
                taken += 1;
            }
            br.consume(taken);
        }
        Ok(())
    }
    // The first `count` correction bits of `word` (MSB first) applied to
    // the lowest `count` positions of `positions`; returns the positions
    // left.
    #[inline(always)]
    fn apply(
        block: &mut [i32; 64],
        mut positions: u64,
        word: u64,
        count: u32,
        p1: i32,
        m1: i32,
    ) -> u64 {
        for i in 0..count {
            let pos = ZIGZAG[(positions.trailing_zeros() & 63) as usize];
            positions &= positions.wrapping_sub(1);
            let bit = (word >> (63 - i)) & 1;
            // Figure G.7: a set correction bit moves the coefficient one
            // step away from zero unless that bit is already set. The
            // bit is as good as random, so the update is selected, not
            // branched on.
            let c = block[pos];
            let step = if c >= 0 { p1 } else { m1 };
            let apply = (bit != 0) & (c & p1 == 0);
            block[pos] = c + (step & -(apply as i32));
        }
        positions
    }

    let mut k = ss;
    if *eob_run == 0 {
        while k <= se {
            // The symbol and what follows its code (the sign of a new
            // coefficient, or the extra bits of an EOBn run length):
            // read off the buffer while they are there as real bits, by
            // the checked steps otherwise (which also report a
            // code that is no symbol of this pass).
            let fast = 'sym: {
                let after_code = |rs: u32| match rs & 0x0F {
                    0 if rs == 0xF0 => 0,
                    0 => rs >> 4,
                    _ => 1,
                };
                let Some((rs, len, after)) = buffered_symbol(br, ac, after_code) else {
                    break 'sym None;
                };
                match rs & 0x0F {
                    0 if rs == 0xF0 => {
                        br.consume(len);
                        Some((15usize, 0i32, None))
                    }
                    0 => {
                        let r = rs >> 4;
                        let extra = (after >> 1 >> (63 - r)) as u32;
                        br.consume(len + r);
                        Some((r as usize, 0, Some((1u32 << r) + extra)))
                    }
                    1 => {
                        br.consume(len + 1);
                        let sign = if after >> 63 == 0 { m1 } else { p1 };
                        Some(((rs >> 4) as usize, sign, None))
                    }
                    _ => None,
                }
            };
            let (r, new_val) = match fast {
                Some((_, _, Some(run))) => {
                    // EOBn: refine remaining non-zeros then schedule n-1 EOB blocks.
                    *eob_run = run;
                    break;
                }
                Some((r, new_val, None)) => (r, new_val),
                None => {
                    let (rs, v) = huff_step(br, ac)?;
                    let r = (rs >> 4) as usize;
                    let s = (rs & 0x0F) as u32;
                    let new_val: i32 = if s == 0 {
                        if r != 15 {
                            // EOBn, as above.
                            let extra = if r == 0 { 0 } else { br.get_bits(r as u32)? };
                            *eob_run = (1u32 << r) + extra;
                            break;
                        }
                        // ZRL: skip 16 zero-history positions (refining any current nonzeros).
                        0
                    } else if s == 1 {
                        // A new nonzero: its sign bit follows the code. The
                        // lookahead's `EXTEND` of one bit is `−1` / `+1` — the
                        // same `m1` / `p1` once shifted by `Al`.
                        match v {
                            Some(v) => v << al,
                            None => {
                                if br.get_bit()? == 0 {
                                    m1
                                } else {
                                    p1
                                }
                            }
                        }
                    } else {
                        return Err(Error::invalid("progressive AC refine: bad s"));
                    };
                    (r, new_val)
                }
            };

            // The position this symbol ends on: the `(r + 1)`-th zero at
            // or after `k`. Every non-zero before it is corrected.
            //
            // Most often none of the next `r + 1` positions holds a
            // coefficient yet: the symbol then ends `r` positions on
            // with nothing to correct, and the reader's next step does
            // not wait for a walk over the mask.
            let at = k + r;
            let target = if at <= se && (nz >> k) & ((2u64 << r) - 1) == 0 {
                at
            } else {
                let ahead = u64::MAX << k;
                let mut zeros = !nz & band & ahead;
                for _ in 0..r {
                    zeros &= zeros.wrapping_sub(1);
                }
                if zeros == 0 {
                    correct(br, block, nz & ahead, p1, m1)?;
                    return Err(Error::invalid("progressive AC refine: k past se"));
                }
                let target = zeros.trailing_zeros() as usize;
                correct(br, block, nz & ahead & ((1u64 << target) - 1), p1, m1)?;
                target
            };
            k = target;
            if new_val != 0 {
                block[ZIGZAG[k]] = new_val;
                *nz_mask |= 1 << k;
            }
            k += 1;
        }
    }

    // Handle EOB-run tail: continue refining nonzero history for the rest of
    // the band (no new coefficients allowed).
    if *eob_run > 0 {
        if k <= se {
            correct(br, block, nz & (u64::MAX << k), p1, m1)?;
        }
        *eob_run -= 1;
    }

    Ok(())
}

/// The position-by-position form of [`prog_decode_ac_refine`], kept as
/// the oracle of its differential test.
#[cfg(test)]
fn prog_decode_ac_refine_reference(
    br: &mut BitReader<'_>,
    ac: &HuffTable,
    block: &mut [i32; 64],
    ss: usize,
    se: usize,
    al: u8,
    eob_run: &mut u32,
) -> Result<()> {
    let p1: i32 = 1 << al;
    let m1: i32 = -1 << al;

    let mut k = ss;
    if *eob_run == 0 {
        while k <= se {
            let (rs, v) = huff_step(br, ac)?;
            let mut r = (rs >> 4) as usize;
            let s = (rs & 0x0F) as u32;
            let new_val: i32 = if s == 0 {
                if r != 15 {
                    // EOBn: refine remaining non-zeros then schedule n-1 EOB blocks.
                    let extra = if r == 0 { 0 } else { br.get_bits(r as u32)? };
                    *eob_run = (1u32 << r) + extra;
                    break;
                }
                // ZRL: skip 16 zero-history positions (refining any current nonzeros).
                0
            } else if s == 1 {
                // A new nonzero: its sign bit follows the code. The
                // lookahead's `EXTEND` of one bit is `−1` / `+1` — the
                // same `m1` / `p1` once shifted by `Al`.
                match v {
                    Some(v) => v << al,
                    None => {
                        if br.get_bit()? == 0 {
                            m1
                        } else {
                            p1
                        }
                    }
                }
            } else {
                return Err(Error::invalid("progressive AC refine: bad s"));
            };

            // Walk through zeros until we've skipped `r` zero-history positions,
            // refining any existing non-zero we pass along the way.
            loop {
                if k > se {
                    return Err(Error::invalid("progressive AC refine: k past se"));
                }
                let pos = ZIGZAG[k];
                if block[pos] != 0 {
                    // Refine existing coefficient with one additional bit.
                    let bit = br.get_bit()? as i32;
                    if bit != 0 && (block[pos] & p1) == 0 {
                        if block[pos] >= 0 {
                            block[pos] += p1;
                        } else {
                            block[pos] += m1;
                        }
                    }
                } else if r == 0 {
                    break;
                } else {
                    r -= 1;
                }
                k += 1;
            }

            if new_val != 0 && k <= se {
                block[ZIGZAG[k]] = new_val;
            }
            k += 1;
        }
    }

    // Handle EOB-run tail: continue refining nonzero history for the rest of
    // the band (no new coefficients allowed).
    if *eob_run > 0 {
        while k <= se {
            let pos = ZIGZAG[k];
            if block[pos] != 0 {
                let bit = br.get_bit()? as i32;
                if bit != 0 && (block[pos] & p1) == 0 {
                    if block[pos] >= 0 {
                        block[pos] += p1;
                    } else {
                        block[pos] += m1;
                    }
                }
            }
            k += 1;
        }
        *eob_run -= 1;
    }

    Ok(())
}

/// One row of blocks of a component and the sample rows it fills:
/// `(component, coefficient blocks, samples)`.
type BlockRow<'a> = (usize, &'a [[i32; 64]], &'a mut [u8]);

/// After all scans land, dequantise + IDCT each component block and emit a
/// VideoFrame. Shared by progressive and non-interleaved baseline paths.
fn render_from_coefs(state: &JpegState, coefs: &[Vec<[i32; 64]>]) -> Result<JpegImage> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("render: EOI before SOF"))?;
    // 12-bit precision JPEGs take their own render path — different level
    // shift, different clamp range, 16-bit-LE output planes.
    if sof.precision == 12 {
        if state.scale != 1 {
            return Err(Error::unsupported(
                "reduced-size decode: 12-bit frames decode at full size only",
            ));
        }
        return render_from_coefs_12bit(state, coefs);
    }
    let n_comp = sof.components.len();
    let grayscale = n_comp == 1;
    let width = sof.width as usize;
    let height = sof.height as usize;
    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1) as usize;
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1) as usize;
    let mcus_x = width.div_ceil(8 * h_max);
    let mcus_y = height.div_ceil(8 * v_max);

    // Determine output pixel format (same rules as baseline).
    let is_rgb = detect_rgb_3comp(sof, state.adobe_transform);
    let out_format = if grayscale {
        PixelFormat::Gray8
    } else if is_rgb {
        // 3-component RGB baseline / progressive: every component is
        // sampled at H = V = 1, output is packed `Rgb24` (see
        // `decode_scan` for the matching constraint and rationale).
        for c in &sof.components {
            if c.h_factor != 1 || c.v_factor != 1 {
                return Err(Error::unsupported(
                    "RGB JPEG: every component must declare H = V = 1",
                ));
            }
        }
        PixelFormat::Rgb24
    } else if n_comp == 3 {
        // Every §A.1.1 sampling combination decodes; see `yuv_layout`.
        yuv_layout(sof, width, height, false).format()
    } else if n_comp == 4 {
        // 4-component scans: plain CMYK (no APP14, or APP14 transform=0) or
        // Adobe YCCK (APP14 transform=2). Either way the output is packed
        // `Cmyk` — YCCK / Adobe-inverted pixel transforms are applied
        // during the final pack. Any component sampling layout is allowed;
        // planes at less-than-full resolution are upsampled by nearest-
        // neighbour pixel replication, or by the triangular kernel when
        // the decode options select it.
        PixelFormat::Cmyk
    } else {
        return Err(Error::unsupported("2-component JPEG"));
    };

    // Resolve quant tables.
    let quant_tables: Vec<&QuantTable> = sof
        .components
        .iter()
        .map(|c| {
            state.quant[c.qt_id as usize]
                .as_ref()
                .ok_or_else(|| Error::invalid("quant table missing for component"))
        })
        .collect::<Result<Vec<_>>>()?;

    // Per-component decoded sample buffer (full MCU coverage).
    let mut comp_buf: Vec<Vec<u8>> = Vec::with_capacity(n_comp);
    let mut comp_stride: Vec<usize> = Vec::with_capacity(n_comp);
    // Samples per block side: 8, or fewer for a reduced-size decode.
    let bs = 8 / state.scale;
    for c in &sof.components {
        let w_full = mcus_x * bs * c.h_factor as usize;
        let h_full = mcus_y * bs * c.v_factor as usize;
        comp_buf.push(vec![0u8; w_full * h_full]);
        comp_stride.push(w_full);
    }

    // One row of blocks of a component into its `bs` sample rows.
    let quant_f32: Vec<QuantF32> = quant_tables.iter().map(|qt| quant_to_f32(qt)).collect();
    let render_row = |ci: usize, blocks: &[[i32; 64]], rows: &mut [u8]| {
        let stride = comp_stride[ci];
        for (bx, block) in blocks.iter().enumerate() {
            if bs != 8 {
                render_block_reduced(block, &quant_f32[ci], bs, rows, stride, bx * bs, 0);
                continue;
            }
            render_block_8bit(
                block,
                extent_of(block),
                &quant_f32[ci],
                quant_tables[ci],
                state.idct,
                rows,
                stride,
                bx * 8,
                0,
            );
        }
    };
    // Every block row of every component, with the sample rows it
    // fills: independent pieces of work, shared out among the workers
    // the caller granted (each block is reconstructed from its own
    // coefficients, so the samples do not depend on who renders them).
    let mut rows: Vec<BlockRow<'_>> = Vec::new();
    for (ci, (c, buf)) in sof.components.iter().zip(comp_buf.iter_mut()).enumerate() {
        let blocks_x = mcus_x * c.h_factor as usize;
        if blocks_x == 0 {
            continue;
        }
        rows.extend(
            coefs[ci]
                .chunks_exact(blocks_x)
                .zip(buf.chunks_exact_mut(blocks_x * bs * bs))
                .map(|(blocks, samples)| (ci, blocks, samples)),
        );
    }
    let workers = state.threads.min(rows.len() / 16).max(1);
    if workers == 1 {
        for (ci, blocks, samples) in rows {
            render_row(ci, blocks, samples);
        }
    } else {
        let per_worker = rows.len().div_ceil(workers);
        std::thread::scope(|sc| {
            let mut shares = rows.chunks_mut(per_worker);
            let first = shares.next();
            for share in shares {
                let render_row = &render_row;
                sc.spawn(move || {
                    for (ci, blocks, samples) in share {
                        render_row(*ci, blocks, samples);
                    }
                });
            }
            for (ci, blocks, samples) in first.into_iter().flatten() {
                render_row(*ci, blocks, samples);
            }
        });
    }
    deblock_components(state, sof, &quant_tables, &mut comp_buf, &comp_stride);

    // Build output, at the decoded size.
    let (width, height) = (width.div_ceil(state.scale), height.div_ceil(state.scale));
    let mut planes: Vec<VideoPlane> = Vec::new();
    match out_format {
        PixelFormat::Gray8 => {
            planes.push(into_plane_8bit(
                std::mem::take(&mut comp_buf[0]),
                comp_stride[0],
                width,
                height,
            ));
        }
        PixelFormat::Rgb24 => {
            // Pack the three full-resolution component buffers into a
            // single packed-RGB output plane. SOS scan order on the
            // encoder side is R/G/B, so plane[0]/[1]/[2] line up to the
            // byte triples here.
            let stride = width * 3;
            let mut data = vec![0u8; stride * height];
            let src_strides = [comp_stride[0], comp_stride[1], comp_stride[2]];
            for y in 0..height {
                let off = y * stride;
                for x in 0..width {
                    data[off + x * 3] = comp_buf[0][y * src_strides[0] + x];
                    data[off + x * 3 + 1] = comp_buf[1][y * src_strides[1] + x];
                    data[off + x * 3 + 2] = comp_buf[2][y * src_strides[2] + x];
                }
            }
            planes.push(VideoPlane { stride, data });
        }
        PixelFormat::Yuv444P
        | PixelFormat::Yuv422P
        | PixelFormat::Yuv420P
        | PixelFormat::Yuv411P => {
            let layout = yuv_layout(sof, width, height, false);
            if let YuvLayout::Native { c_w, c_h, .. } = layout {
                // The component grids become the planes.
                for (ci, (w, h)) in [(width, height), (c_w, c_h), (c_w, c_h)]
                    .into_iter()
                    .enumerate()
                {
                    planes.push(into_plane_8bit(
                        std::mem::take(&mut comp_buf[ci]),
                        comp_stride[ci],
                        w,
                        h,
                    ));
                }
            } else {
                planes.extend(shape_yuv_planes(
                    sof,
                    &comp_buf,
                    &comp_stride,
                    width,
                    height,
                    layout,
                    state.upsampling,
                    emit_plane_8bit,
                ));
            }
        }
        PixelFormat::Cmyk => {
            // Pack the 4 per-component planes into a single row-major
            // `C M Y K` output, upsampling each plane to (width, height) by
            // nearest-neighbour replication where sampling factors differ.
            // Then apply the JPEG 4-component colour transform implied by
            // the Adobe APP14 marker (if any) to produce "regular" CMYK
            // where 0 = no ink.
            let stride = width * 4;
            let mut data = vec![0u8; stride * height];
            let fh: [usize; 4] = [
                sof.components[0].h_factor as usize,
                sof.components[1].h_factor as usize,
                sof.components[2].h_factor as usize,
                sof.components[3].h_factor as usize,
            ];
            let fv: [usize; 4] = [
                sof.components[0].v_factor as usize,
                sof.components[1].v_factor as usize,
                sof.components[2].v_factor as usize,
                sof.components[3].v_factor as usize,
            ];
            let transform = state.adobe_transform;
            // A subsampled component goes through the selected kernel:
            // triangular at the 2:1 / 1:2 / 2 × 2 ratios, linear at every
            // ratio for `Linear` / `LumaGuided` (no luma guide among
            // C, M, Y, K); otherwise samples are replicated.
            let full: Vec<Option<Vec<u32>>> = (0..4)
                .map(|ci| {
                    if state.upsampling == ChromaUpsampling::Replicate
                        || (fh[ci] == h_max && fv[ci] == v_max)
                    {
                        return None;
                    }
                    let get = |x: usize, y: usize| -> u32 {
                        comp_buf[ci][y * comp_stride[ci] + x] as u32
                    };
                    let (cw, ch) = (
                        (width * fh[ci]).div_ceil(h_max),
                        (height * fv[ci]).div_ceil(v_max),
                    );
                    if state.upsampling != ChromaUpsampling::Triangular {
                        return Some(crate::jpeg::resample::reconstruct(
                            &get,
                            cw,
                            ch,
                            (fh[ci], h_max),
                            (fv[ci], v_max),
                            width,
                            height,
                            255,
                            None,
                        ));
                    }
                    if !h_max.is_multiple_of(fh[ci]) || !v_max.is_multiple_of(fv[ci]) {
                        return None;
                    }
                    let c = crate::jpeg::upsample::Component {
                        width: cw,
                        height: ch,
                        get: &get,
                    };
                    crate::jpeg::upsample::triangular(
                        &c,
                        h_max / fh[ci],
                        v_max / fv[ci],
                        width,
                        height,
                    )
                })
                .collect();
            for y in 0..height {
                for x in 0..width {
                    // Component sample index: scale output pixel by h/v_max
                    // ratio to land on the correct spot in the full-MCU
                    // sample buffer (nearest-neighbour), unless the
                    // component was interpolated above.
                    let mut s = [0u8; 4];
                    for ci in 0..4 {
                        s[ci] = match &full[ci] {
                            Some(v) => v[y * width + x] as u8,
                            None => {
                                let sx = x * fh[ci] / h_max;
                                let sy = y * fv[ci] / v_max;
                                comp_buf[ci][sy * comp_stride[ci] + sx]
                            }
                        };
                    }
                    let (c, m, yy, k) = match transform {
                        Some(2) => {
                            // YCCK (Adobe). T.872 §7: the YCC channels
                            // are the T.871 RGB → YCbCr transform of C /
                            // M / Y substituted for R / G / B, and K is
                            // complemented — so YCbCr → RGB gives the
                            // C / M / Y values directly and K is flipped
                            // back (#21; black-box, `djpeg -pnm` renders
                            // a YCCK stream and the `transform = 0`
                            // stream of the same ink identically).
                            // Coefficients are the
                            // BT.601 conversion constants in 16-bit
                            // fixed-point (1.40200 / 0.34414 / 0.71414 /
                            // 1.77200 multiplied by 65536 and rounded).
                            // The green expression keeps the negation
                            // inside the shift so rounding lands on the
                            // same 32768 boundary as R and B; moving the
                            // negation outside would emit g 1 LSB low.
                            let y_s = s[0] as i32;
                            let cb = s[1] as i32 - 128;
                            let cr = s[2] as i32 - 128;
                            let r = (y_s + ((cr * 91881 + 32768) >> 16)).clamp(0, 255);
                            let g =
                                (y_s + ((-22554 * cb - 46802 * cr + 32768) >> 16)).clamp(0, 255);
                            let b = (y_s + ((cb * 116130 + 32768) >> 16)).clamp(0, 255);
                            (r as u8, g as u8, b as u8, 255 - s[3])
                        }
                        Some(0) => {
                            // Adobe CMYK — samples stored inverted.
                            (255 - s[0], 255 - s[1], 255 - s[2], 255 - s[3])
                        }
                        _ => {
                            // No APP14 (or unexpected transform): assume
                            // plain/regular CMYK, pass components through.
                            (s[0], s[1], s[2], s[3])
                        }
                    };
                    let o = y * stride + x * 4;
                    data[o] = c;
                    data[o + 1] = m;
                    data[o + 2] = yy;
                    data[o + 3] = k;
                }
            }
            planes.push(VideoPlane { stride, data });
        }
        _ => unreachable!(),
    }

    Ok(JpegImage::new_unchecked(
        width as u32,
        height as u32,
        out_format,
        planes,
    ))
}

/// 12-bit precision render path. Mirrors `render_from_coefs` but keeps
/// sample buffers in `u16` and applies a level shift of 2048 (spec value
/// for P=12 per T.81 §A.3.1). Grayscale and three-component planar YUV at
/// 4:2:0 / 4:2:2 / 4:4:4 chroma sampling are supported on output (the
/// shared `PixelFormat` enum carries `Gray12Le` / `Yuv420P12Le` /
/// `Yuv422P12Le` / `Yuv444P12Le` 16-bit-LE variants).
fn render_from_coefs_12bit(state: &JpegState, coefs: &[Vec<[i32; 64]>]) -> Result<JpegImage> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("render: EOI before SOF"))?;
    let n_comp = sof.components.len();
    let grayscale = n_comp == 1;
    let width = sof.width as usize;
    let height = sof.height as usize;
    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1) as usize;
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1) as usize;
    let mcus_x = width.div_ceil(8 * h_max);
    let mcus_y = height.div_ceil(8 * v_max);

    let out_format = if grayscale {
        PixelFormat::Gray12Le
    } else if n_comp == 3 {
        // Every §A.1.1 sampling combination decodes; see `yuv_layout`.
        yuv_layout(sof, width, height, true).format()
    } else {
        return Err(Error::unsupported(format!(
            "12-bit: {n_comp}-component JPEGs not supported"
        )));
    };

    let quant_tables: Vec<&QuantTable> = sof
        .components
        .iter()
        .map(|c| {
            state.quant[c.qt_id as usize]
                .as_ref()
                .ok_or_else(|| Error::invalid("quant table missing for component"))
        })
        .collect::<Result<Vec<_>>>()?;

    // Per-component u16 sample buffer (full MCU coverage).
    let mut comp_buf: Vec<Vec<u16>> = Vec::with_capacity(n_comp);
    let mut comp_stride: Vec<usize> = Vec::with_capacity(n_comp);
    for c in &sof.components {
        let w_full = mcus_x * 8 * c.h_factor as usize;
        let h_full = mcus_y * 8 * c.v_factor as usize;
        comp_buf.push(vec![0u16; w_full * h_full]);
        comp_stride.push(w_full);
    }

    for (ci, c) in sof.components.iter().enumerate() {
        let blocks_x = mcus_x * c.h_factor as usize;
        let blocks_y = mcus_y * c.v_factor as usize;
        let qt = quant_tables[ci];
        let stride = comp_stride[ci];
        let buf = &mut comp_buf[ci];
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let block = &coefs[ci][by * blocks_x + bx];
                if state.idct == IdctMethod::AccurateInteger {
                    crate::jpeg::idct_int::idct8x8_store_u16(
                        block,
                        &qt.values,
                        buf,
                        stride,
                        bx * 8,
                        by * 8,
                    );
                    continue;
                }
                let mut fblock = [0.0f32; 64];
                for k in 0..64 {
                    // Multiply in f32 to avoid i32 overflow when Pq=1 (16-bit
                    // quantiser, values up to 65535) meets a coefficient at the
                    // top of its range — the IDCT input is f32 either way.
                    fblock[k] = block[k] as f32 * qt.values[k] as f32;
                }
                idct8x8(&mut fblock);
                let dst_x0 = bx * 8;
                let dst_y0 = by * 8;
                for j in 0..8 {
                    for i in 0..8 {
                        let v = fblock[j * 8 + i] + 2048.0;
                        // `v ≤ 0 → 0`, `v ≥ 4095 → 4095`, else `round(v)`.
                        let px = crate::jpeg::fround::round_clamped(v, 4095.0) as u16;
                        buf[(dst_y0 + j) * stride + dst_x0 + i] = px;
                    }
                }
            }
        }
    }

    // Build output — all 12-bit variants store samples as little-endian u16
    // (high 4 bits zero-padded). One plane per component.
    let mut planes: Vec<VideoPlane> = Vec::new();
    let emit_plane = |src: &[u16], src_stride: usize, w: usize, h: usize| -> VideoPlane {
        let stride = w * 2;
        let mut data = vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let v = src[y * src_stride + x];
                data[y * stride + x * 2] = (v & 0xFF) as u8;
                data[y * stride + x * 2 + 1] = ((v >> 8) & 0xFF) as u8;
            }
        }
        VideoPlane { stride, data }
    };

    match out_format {
        PixelFormat::Gray12Le => {
            planes.push(emit_plane(&comp_buf[0], comp_stride[0], width, height));
        }
        PixelFormat::Yuv420P12Le | PixelFormat::Yuv422P12Le | PixelFormat::Yuv444P12Le => {
            let layout = yuv_layout(sof, width, height, true);
            planes.extend(shape_yuv_planes(
                sof,
                &comp_buf,
                &comp_stride,
                width,
                height,
                layout,
                state.upsampling,
                emit_plane,
            ));
        }
        _ => unreachable!(),
    }

    Ok(JpegImage::new_unchecked(
        width as u32,
        height as u32,
        out_format,
        planes,
    ))
}

// ---- Lossless JPEG (SOF3) ------------------------------------------------
//
// Lossless JPEG replaces the DCT + quant pipeline with predictive coding
// (Annex H). Each sample `Px` is predicted from its already-decoded
// neighbours Ra (left), Rb (above), and Rc (above-left) via one of seven
// predictors (1..=7), and the residual `Di = Px - Pred(Ra,Rb,Rc)` is
// Huffman-coded with the same category / magnitude scheme as a DCT DC
// coefficient. Precision ranges 2..=16 bits; the point-transform `Al`
// shifts samples by `Pt` bits on the wire.
//
// This implementation handles single-component grayscale at any precision
// in `2..=16`, and three-component (RGB-class) interleaved scans across
// every precision in `2..=16`. Output format for three-component scans:
//   * P = 8                     → packed `Rgb24` (R, G, B bytes per pixel).
//   * P = 10                    → planar `Gbrp10Le` (3 planes G, B, R).
//   * P = 12                    → planar `Gbrp12Le`.
//   * P = 14                    → planar `Gbrp14Le`.
//   * P ∈ {2..=7, 9, 11, 13, 15, 16} → packed `Rgb48Le` (16-bit LE per
//     channel, low bits carry the sample; matches the grayscale path's
//     "no-exact-width-format → widest container" policy).
// T.81 §H.1.2 specifies that
// "each component in the scan is modeled independently, using predictions
// derived from neighbouring samples of that component"; with each
// component declared `H_i = V_i = 1` (E.1.1: lossless data unit is one
// sample) the MCU at position (y, x) is exactly one residual per component
// in scan-header order. Point transform (Pt) is honoured. Restart markers
// re-initialise every component's predictor to the image-origin value as
// required by T.81.
/// Per-component reconstructed sample planes from a (possibly subsampled)
/// Huffman lossless scan, plus the geometry needed to shape them into a
/// frame or feed them back as hierarchical reference components.
///
/// `samples[ci]` is the padded sample grid for component `ci`, `comp_w[ci]`
/// wide. The values are the post-prediction, pre-`<< pt` reconstructed
/// samples (range `0..2^(P-Pt)`). `subsampled` distinguishes the
/// MCU-padded YUV-class grid from the flat width × height grids.
struct LosslessPlanes {
    samples: Vec<Vec<u32>>,
    comp_w: Vec<usize>,
    subsampled: bool,
}

fn decode_lossless_scan(state: &JpegState, sos: &SosInfo, scan: &[u8]) -> Result<JpegImage> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("SOS before SOF"))?;
    let nc = sos.components.len();
    let pt = sos.al as u32;
    let precision = sof.precision as u32;
    let width = sof.width as usize;
    let height = sof.height as usize;
    let planes = decode_lossless_scan_planes(state, sos, scan, false)?;
    if planes.subsampled {
        return shape_lossless_yuv_frame(sof, &planes.samples, &planes.comp_w, width, height, pt);
    }
    shape_lossless_frame(&planes.samples, nc, width, height, pt, precision, state)
}

/// Core of the Huffman lossless (SOF3) scan decoder: reconstruct the
/// per-component sample planes without shaping them into a `VideoFrame`.
/// Shared by the standalone lossless decode path and the hierarchical
/// (Annex J) spatial progression. When `differential` is true the Annex J
/// §J.2.3.2 modification applies — the difference is decoded directly
/// without spatial prediction (the predictor selector Ss must be 0), so
/// every reconstructed sample is the modulo-2^(P-Pt) two's-complement
/// difference itself rather than `pred + diff`.
/// Decode one Annex H residual: Huffman SSSS category, then the extend()
/// payload bits (SSSS = 16 is the no-extra-bits +32768 special of Table
/// H.2). Exactly the per-sample sequence of the generic lossless loop.
#[inline]
fn lossless_residual(br: &mut BitReader<'_>, t: &HuffTable) -> Result<i32> {
    let s = decode_huff(br, t)? as u32;
    if s > 16 {
        // Annex H Table H.2: SSSS = magnitude in 0..16. A Huffman table
        // that produces a value > 16 here is either corrupt or maliciously
        // crafted; the existing extend / get_bits machinery has no defined
        // behaviour for it.
        return Err(Error::invalid("lossless: SSSS > 16"));
    }
    Ok(if s == 0 {
        0
    } else if s == 16 {
        32_768
    } else {
        let bits = br.get_bits(s)? as i32;
        extend(bits, s)
    })
}

/// Specialised raster decode for a flat (non-subsampled) single-component
/// lossless scan with no restart intervals and no differential coding.
///
/// Bit-for-bit the same stream walk and sample arithmetic as the generic
/// per-sample loop in `decode_lossless_scan_planes`, restructured so that:
/// the very first sample predicts from the scan origin (H.1.2.1), the rest
/// of row 0 predicts Ra, column 0 of later rows predicts Rb, and interior
/// samples use `pred_fn(ra, rb, rc)` — the Table H.1 predictor
/// monomorphised at the call site. Ra rides in a local, and rows are
/// addressed through split slices so the hot loop carries no per-sample
/// index arithmetic or predictor dispatch.
#[allow(clippy::too_many_arguments)]
fn decode_lossless_flat_rows(
    br: &mut BitReader<'_>,
    table: &HuffTable,
    plane: &mut [u32],
    width: usize,
    height: usize,
    origin: u32,
    sample_mask: u32,
    pred_fn: impl Fn(u32, u32, u32) -> u32,
) -> Result<()> {
    // Row 0: first sample from the origin, the rest chain on Ra.
    let row0 = &mut plane[..width];
    let mut ra = origin;
    for slot in row0.iter_mut() {
        let residual = lossless_residual(br, table)?;
        let sv = ((ra as i32).wrapping_add(residual) as u32) & sample_mask;
        *slot = sv;
        ra = sv;
    }
    // Rows 1..: column 0 predicts Rb; interior samples use the predictor.
    for y in 1..height {
        let (prev, cur) = plane.split_at_mut(y * width);
        let prev_row = &prev[(y - 1) * width..];
        let cur_row = &mut cur[..width];

        let residual = lossless_residual(br, table)?;
        let sv = ((prev_row[0] as i32).wrapping_add(residual) as u32) & sample_mask;
        cur_row[0] = sv;
        let mut ra = sv;

        for x in 1..width {
            let rb = prev_row[x];
            let rc = prev_row[x - 1];
            let pred = pred_fn(ra, rb, rc);
            let residual = lossless_residual(br, table)?;
            let sv = ((pred as i32).wrapping_add(residual) as u32) & sample_mask;
            cur_row[x] = sv;
            ra = sv;
        }
    }
    Ok(())
}

fn decode_lossless_scan_planes(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    differential: bool,
) -> Result<LosslessPlanes> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("SOS before SOF"))?;
    if !matches!(sos.components.len(), 1 | 3 | 4) {
        return Err(Error::unsupported(format!(
            "lossless: {} component(s) — only 1, 3 and 4 are supported",
            sos.components.len()
        )));
    }
    if sos.components.len() != sof.components.len() {
        return Err(Error::unsupported(
            "lossless: non-interleaved multi-component scans are not supported",
        ));
    }
    if sos.components.len() == 4 && sof.precision != 8 {
        return Err(Error::unsupported(
            "lossless: 4-component scans require precision 8",
        ));
    }
    let predictor = sos.ss;
    if differential {
        // T.81 §J.1.3.2 / §J.2.3.2: in a differential lossless frame the
        // difference is coded directly without prediction, and "the
        // prediction selection parameter in the scan header shall be set
        // to zero".
        if predictor != 0 {
            return Err(Error::invalid(
                "differential lossless: predictor Ss must be 0",
            ));
        }
    } else if !(1..=7).contains(&predictor) {
        return Err(Error::invalid("lossless: predictor Ss must be in 1..=7"));
    }
    let pt = sos.al as u32; // point transform
    let precision = sof.precision as u32;
    if pt >= precision {
        return Err(Error::invalid("lossless: Pt >= precision"));
    }
    let width = sof.width as usize;
    let height = sof.height as usize;
    let nc = sos.components.len();

    // Resolve one DC Huffman table per scan component (selectors are
    // independent per Annex H; the encoder may share the same table).
    let mut dc_tables: Vec<&HuffTable> = Vec::with_capacity(nc);
    for sc in &sos.components {
        let t = state.dc_huff[sc.dc_table as usize]
            .as_ref()
            .ok_or_else(|| Error::invalid("lossless: DC Huffman table missing"))?;
        dc_tables.push(t);
    }

    // Per-component sampling factors (T.81 A.2.3 / E.1.1: the lossless
    // data unit is one sample, so a component with H_i × V_i contributes
    // exactly that many samples per MCU). `validate_lossless_sof` has
    // already constrained the legal combinations (single component, all-
    // 1×1 multi-component, or 3-component YUV-class with luma oversampling
    // and 1×1 chroma).
    let h_factors: Vec<usize> = sof.components.iter().map(|c| c.h_factor as usize).collect();
    let v_factors: Vec<usize> = sof.components.iter().map(|c| c.v_factor as usize).collect();
    let h_max = *h_factors.iter().max().unwrap_or(&1);
    let v_max = *v_factors.iter().max().unwrap_or(&1);
    // The MCU-block (A.2.3) ordering only applies to interleaved scans
    // (Ns > 1). For a single-component scan T.81 A.2.2 fixes the order as
    // plain raster "regardless of the values of H1 and V1", so a
    // grayscale component with non-unit factors still decodes left-to-
    // right / top-to-bottom over the full image grid — never the block
    // path below.
    let subsampled = nc > 1 && (h_max != 1 || v_max != 1);

    // Per-component sample-grid dimensions. For the all-1×1 cases this is
    // exactly width × height; for a subsampled 3-component scan each
    // component is `ceil(width × H_i / H_max) × ceil(height × V_i / V_max)`
    // samples (the spec's "small rectangular arrays" partitioning). The
    // grid is padded out to a whole number of MCUs (A.2.4: the encoder
    // extends to a multiple of H_i / V_i, the decoder removes the added
    // samples on output by cropping to the component's true extent).
    let mcus_x = width.div_ceil(h_max);
    let mcus_y = height.div_ceil(v_max);
    // Padded per-component grid dimensions. In the non-subsampled (flat
    // raster) path every component is decoded directly on the width ×
    // height image grid (the all-1×1 multi-component cases have
    // comp_w == width anyway, and a single-component grayscale with
    // non-unit factors still rasters over the full image per A.2.2), so we
    // collapse the grid to width × height there. Only the interleaved
    // subsampled path uses the MCU-padded `ceil × factor` grids.
    let (comp_w, comp_h): (Vec<usize>, Vec<usize>) = if subsampled {
        (
            h_factors.iter().map(|&h| mcus_x * h).collect(),
            v_factors.iter().map(|&v| mcus_y * v).collect(),
        )
    } else {
        (vec![width; nc], vec![height; nc])
    };

    // All arithmetic is on the pre-Pt-shift sample range (0..2^(P-Pt)).
    let sample_bits = precision - pt;
    let sample_max: u32 = 1u32 << sample_bits;
    let sample_mask: u32 = sample_max - 1;
    let origin: u32 = 1u32 << (sample_bits - 1);

    // One padded sample grid per component; each component is modeled
    // independently per H.1.2 using its own neighbour grid.
    let mut samples: Vec<Vec<u32>> = (0..nc)
        .map(|ci| vec![0u32; comp_w[ci] * comp_h[ci]])
        .collect();
    let mut br = BitReader::new(scan);
    let mut mcus_since_restart: u32 = 0;
    let mut expected_rst: u8 = RST0;
    // T.81 §H.1.2.1 restart bookkeeping. `first_sample[ci]` is true until
    // component `ci` has coded its first sample of the scan / of the
    // current restart interval (that sample is predicted as the origin
    // 2^(P − Pt − 1)); `first_line[ci]` is the component-grid row on
    // which the current interval began — every other sample on that row
    // uses the one-dimensional predictor Ra regardless of the selector,
    // and only rows below it use Rb at the start of the line and the
    // selected predictor elsewhere.
    let mut first_sample: [bool; 4] = [true; 4];
    let mut first_line: [usize; 4] = [0; 4];

    // Specialised single-component raster path: no restart intervals, no
    // differential coding, one component. This is the dominant SOF3 shape
    // (plain lossless grayscale) and the per-sample generic loop below
    // spends a measurable share of its time on the predictor `match`, the
    // edge-case branches, and four bounds-checked plane indexings per
    // sample. `decode_lossless_flat_rows` runs the same arithmetic with
    // the predictor monomorphised and the neighbour window carried in
    // locals over split row slices — identical bit consumption, identical
    // sample values (verified by the pinned golden hashes and the
    // exact-roundtrip suite).
    if !subsampled && nc == 1 && !differential && state.restart_interval == 0 {
        let plane = &mut samples[0];
        let table = dc_tables[0];
        // comp_w[0] == width in the flat path.
        match predictor {
            1 => decode_lossless_flat_rows(
                &mut br,
                table,
                plane,
                width,
                height,
                origin,
                sample_mask,
                |ra, _rb, _rc| ra,
            ),
            2 => decode_lossless_flat_rows(
                &mut br,
                table,
                plane,
                width,
                height,
                origin,
                sample_mask,
                |_ra, rb, _rc| rb,
            ),
            3 => decode_lossless_flat_rows(
                &mut br,
                table,
                plane,
                width,
                height,
                origin,
                sample_mask,
                |_ra, _rb, rc| rc,
            ),
            4 => decode_lossless_flat_rows(
                &mut br,
                table,
                plane,
                width,
                height,
                origin,
                sample_mask,
                |ra, rb, rc| ra.wrapping_add(rb).wrapping_sub(rc),
            ),
            5 => decode_lossless_flat_rows(
                &mut br,
                table,
                plane,
                width,
                height,
                origin,
                sample_mask,
                |ra, rb, rc| ra.wrapping_add(rb.wrapping_sub(rc) >> 1),
            ),
            6 => decode_lossless_flat_rows(
                &mut br,
                table,
                plane,
                width,
                height,
                origin,
                sample_mask,
                |ra, rb, rc| rb.wrapping_add(ra.wrapping_sub(rc) >> 1),
            ),
            7 => decode_lossless_flat_rows(
                &mut br,
                table,
                plane,
                width,
                height,
                origin,
                sample_mask,
                |ra, rb, _rc| ra.wrapping_add(rb) >> 1,
            ),
            _ => unreachable!("predictor validated to 1..=7 above"),
        }?;
        return Ok(LosslessPlanes {
            samples,
            comp_w,
            subsampled,
        });
    }

    // Decode one sample at component-grid position (cy, cx) for component
    // `ci`. `decode_one` predicts from the component's own grid per Table
    // H.1, honouring the first-line / first-column / restart fall-backs of
    // H.1.2.1, then reads the modulo difference and stores the result.
    // The closure borrows `samples` mutably through an index so the same
    // body serves both the flat (all-1×1) and MCU-ordered paths.
    macro_rules! decode_one {
        ($ci:expr_2021, $cx:expr_2021, $cy:expr_2021) => {{
            let ci = $ci;
            let cx = $cx;
            let cy = $cy;
            let cw = comp_w[ci];
            let plane = &samples[ci];
            // T.81 §J.2.3.2: a differential lossless frame codes the
            // difference directly — no spatial prediction — so the
            // "prediction" contribution is fixed at zero and the
            // reconstructed plane carries the raw modulo-2^(P-Pt) two's
            // complement differences. The non-differential path predicts
            // per Annex H Table H.1 with the H.1.2.1 edge / restart
            // fall-backs.
            let pred: u32 = if differential {
                0
            } else if first_sample[ci] {
                first_sample[ci] = false;
                origin
            } else if cy == first_line[ci] {
                // First line of the scan / restart interval: Ra.
                plane[cy * cw + cx - 1]
            } else if cx == 0 {
                plane[(cy - 1) * cw + cx]
            } else {
                let ra = plane[cy * cw + cx - 1];
                let rb = plane[(cy - 1) * cw + cx];
                let rc = plane[(cy - 1) * cw + cx - 1];
                match predictor {
                    1 => ra,
                    2 => rb,
                    3 => rc,
                    4 => ra.wrapping_add(rb).wrapping_sub(rc),
                    5 => ra.wrapping_add(rb.wrapping_sub(rc) >> 1),
                    6 => rb.wrapping_add(ra.wrapping_sub(rc) >> 1),
                    7 => (ra.wrapping_add(rb)) >> 1,
                    _ => unreachable!(),
                }
            };
            let s = decode_huff(&mut br, dc_tables[ci])? as u32;
            if s > 16 {
                // Annex H Table H.2: SSSS = magnitude in 0..16. A Huffman
                // table that produces a value > 16 here is either corrupt
                // or maliciously crafted; the existing extend / get_bits
                // machinery has no defined behaviour for it.
                return Err(Error::invalid("lossless: SSSS > 16"));
            }
            let residual: i32 = if s == 0 {
                0
            } else if s == 16 {
                32_768
            } else {
                let bits = br.get_bits(s)? as i32;
                extend(bits, s)
            };
            let sv = ((pred as i32).wrapping_add(residual) as u32) & sample_mask;
            samples[ci][cy * cw + cx] = sv;
        }};
    }

    // Consume an `RSTn` marker at a restart boundary and re-arm the
    // predictor reset (H.1.2.1: the prediction value at the beginning of
    // each restart interval is the origin again). Shared by both scan
    // orderings.
    macro_rules! consume_restart {
        () => {{
            br.bits = 0;
            br.nbits = 0;
            while br.saw_rst.is_none() {
                let prev = br.pos;
                match br.next_byte_with_stuff()? {
                    Some(_) => {}
                    None => {
                        if prev == br.pos {
                            break;
                        }
                        break;
                    }
                }
            }
            if br.saw_rst.is_some() {
                expected_rst = if expected_rst == RST7 {
                    RST0
                } else {
                    expected_rst + 1
                };
                br.reset_at_restart();
                first_sample = [true; 4];
            }
        }};
    }

    if !subsampled {
        // All-1×1 fast path (single component, RGB-class, or CMYK-class):
        // one sample per component per pixel, scanned left-to-right /
        // top-to-bottom. The component grid equals the image grid, so cx
        // = x and cy = y. The restart interval counts MCUs (= pixels).
        for y in 0..height {
            for x in 0..width {
                if state.restart_interval != 0
                    && mcus_since_restart != 0
                    && mcus_since_restart.is_multiple_of(state.restart_interval as u32)
                {
                    consume_restart!();
                    if first_sample[0] {
                        first_line = [y; 4];
                    }
                }
                for ci in 0..nc {
                    decode_one!(ci, x, y);
                }
                mcus_since_restart += 1;
            }
        }
    } else {
        // Subsampled 3-component (YUV-class) path. T.81 A.2.3: each MCU
        // contributes H_i × V_i samples from component `i`, in left-to-
        // right / top-to-bottom order within the MCU's H_i × V_i block,
        // and the MCUs themselves walk left-to-right / top-to-bottom. The
        // restart interval counts whole MCUs (H.1.1).
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                if state.restart_interval != 0
                    && mcus_since_restart != 0
                    && mcus_since_restart.is_multiple_of(state.restart_interval as u32)
                {
                    consume_restart!();
                    if first_sample[0] {
                        for ci in 0..nc {
                            first_line[ci] = my * v_factors[ci];
                        }
                    }
                }
                for ci in 0..nc {
                    let h = h_factors[ci];
                    let v = v_factors[ci];
                    for sy in 0..v {
                        for sx in 0..h {
                            let cx = mx * h + sx;
                            let cy = my * v + sy;
                            decode_one!(ci, cx, cy);
                        }
                    }
                }
                mcus_since_restart += 1;
            }
        }
    }

    Ok(LosslessPlanes {
        samples,
        comp_w,
        subsampled,
    })
}

// ---- Hierarchical mode (T.81 Annex J) -------------------------------------
//
// A hierarchical-mode stream begins with a DHP marker segment declaring the
// completed-image geometry, followed by a sequence of frames: one
// non-differential frame per component group (the first, lowest-resolution
// stage) and zero or more differential frames that refine resolution /
// quality. Each differential frame codes the two's-complement difference
// between its input components and the reconstructed reference components
// from the preceding stage; an EXP segment ahead of the frame signals that
// the reference is to be ×2 upsampled (J.1.1.2 bi-linear) before the
// difference is added back modulo 2^16 (J.2.1).
//
// This implementation covers the **spatial (lossless) hierarchical
// progression** of §K.7.2.2: the non-differential frame is SOF3 (lossless
// Huffman) and every differential frame is SOF7 (differential lossless
// Huffman). That is the progression with a "truly lossless final stage"
// and — unlike the DCT hierarchical progression — does not depend on the
// encoder and decoder sharing a bit-exact IDCT, so a conformant
// round-trip is well defined. The current slice is restricted to
// single-component (grayscale) frames; multi-component spatial
// progressions and the DCT hierarchical path return `Unsupported`.

/// One reconstructed reference component: a full-resolution sample plane
/// plus its dimensions. Samples are stored at full precision (modulo
/// 2^16), matching the reference-component model of §J.2.1.
#[derive(Clone)]
struct RefComponent {
    width: usize,
    height: usize,
    samples: Vec<u32>,
}

/// ×2 bi-linear upsampling of a reference component per T.81 §J.1.1.2.
///
/// `Px = (Ra + Rb) / 2` with truncating division. The left column / top
/// line of the upsampled image match the source; the right column / bottom
/// line of the source are replicated to supply the missing right/bottom
/// interpolation neighbours. Horizontal and vertical expansion are applied
/// independently (the caller does horizontal first, then vertical, when
/// both are signalled), so this helper expands a single axis.
fn upsample_axis(rc: &RefComponent, horizontal: bool, modulus: u32) -> RefComponent {
    if horizontal {
        let out_w = rc.width * 2;
        let out_h = rc.height;
        let mut samples = vec![0u32; out_w * out_h];
        for y in 0..out_h {
            for x in 0..rc.width {
                let ra = rc.samples[y * rc.width + x];
                // Right edge replicates the boundary sample.
                let rb = if x + 1 < rc.width {
                    rc.samples[y * rc.width + x + 1]
                } else {
                    ra
                };
                // Even output column matches the source column; the odd
                // column is the interpolated midpoint.
                samples[y * out_w + 2 * x] = ra;
                samples[y * out_w + 2 * x + 1] = ra.wrapping_add(rb) / 2 % modulus.max(1);
            }
        }
        RefComponent {
            width: out_w,
            height: out_h,
            samples,
        }
    } else {
        let out_w = rc.width;
        let out_h = rc.height * 2;
        let mut samples = vec![0u32; out_w * out_h];
        for y in 0..rc.height {
            for x in 0..rc.width {
                let ra = rc.samples[y * rc.width + x];
                let rb = if y + 1 < rc.height {
                    rc.samples[(y + 1) * rc.width + x]
                } else {
                    ra
                };
                samples[(2 * y) * out_w + x] = ra;
                samples[(2 * y + 1) * out_w + x] = ra.wrapping_add(rb) / 2 % modulus.max(1);
            }
        }
        RefComponent {
            width: out_w,
            height: out_h,
            samples,
        }
    }
}

/// Hierarchical-mode (Annex J) decode control loop. Entered from
/// `decode_jpeg` when a DHP marker is seen before the first SOF; `walker`
/// is positioned immediately after the DHP segment payload, and `state`
/// carries any table-specification segments parsed before the DHP.
///
/// Covers the spatial lossless progression only (SOF3 non-differential
/// first frame + SOF7 differential frames). Frames may be single-component
/// (grayscale) or multi-component (RGB-class `Nf = 3` / CMYK-class
/// `Nf = 4`) with all components at `H = V = 1`. Anything else — a
/// DCT-based non-differential frame, an arithmetic differential frame, or a
/// subsampled multi-component frame — returns `Unsupported`.
fn decode_hierarchical(
    dhp_payload: &[u8],
    walker: &mut MarkerWalker<'_>,
    mut state: JpegState,
) -> Result<JpegImage> {
    // The DHP body is a frame header (§B.3.2): precision, Y, X, component
    // list. It fixes the completed-image precision and component identities.
    let dhp = parse_sof(dhp_payload)?;
    validate_sof(&dhp, &state.limits)?;
    let nc = dhp.components.len();
    if !matches!(nc, 1 | 3 | 4) {
        return Err(Error::unsupported(format!(
            "hierarchical JPEG: {nc} component(s) — only 1, 3 and 4 are supported"
        )));
    }
    let precision = dhp.precision as u32;
    if !(2..=16).contains(&precision) {
        return Err(Error::unsupported(format!(
            "hierarchical JPEG: precision {precision} out of range 2..=16"
        )));
    }
    // The four-component (CMYK-class) output shaping is P = 8 only, matching
    // the non-hierarchical lossless path (no high-bit-depth CMYK
    // `PixelFormat`).
    if nc == 4 && precision != 8 {
        return Err(Error::unsupported(
            "hierarchical JPEG: 4-component progressions require P = 8",
        ));
    }
    // Reference modulus: differential reconstruction is modulo 2^16 for the
    // 16-bit lossless case (§J.1) and, more generally, the difference + the
    // reference are kept within the sample range of the precision. We track
    // it as 2^precision so an n-bit progression wraps consistently.
    let ref_modulus: u32 = 1u32 << precision;

    // One reconstructed reference plane per component; populated by the
    // non-differential frame and refined by each differential frame.
    // table-specification segments (DQT/DHT/DRI) parsed before the DHP are
    // inherited by the first frame per §B.2.4 / §J.2.1.
    let mut reference: Option<Vec<RefComponent>> = None;
    // Pending EXP expansion flags for the *next* frame (cleared after use).
    let mut pending_exp: Option<(bool, bool)> = None;
    // Frame-coding mode, fixed by the non-differential first frame: `Some(true)`
    // for the DCT progression (§K.7.2.1 — non-differential SOF0/1/2 + differential
    // SOF5), `Some(false)` for the spatial-lossless progression (SOF3 + SOF7).
    // T.81 §K.7.2 forbids mixing the two within one image. The §J.2.1
    // reference-component reconstruction modulus is 2^16 for the DCT
    // progression and 2^precision for the lossless one.
    let mut dct_mode: Option<bool> = None;
    // Entropy coder of a lossless (spatial) progression, fixed by the
    // non-differential first frame: `true` = arithmetic (SOF11 + SOF15),
    // `false` = Huffman (SOF3 + SOF7). A differential lossless refinement
    // frame must match its non-differential frame's coder. `None` until the
    // first lossless frame; irrelevant for DCT progressions.
    let mut arith_lossless = false;
    // Colour class of a 3-component DCT progression, fixed by the
    // non-differential first frame: `true` = YUV-class (component IDs not
    // R/G/B and no Adobe `transform = 0`), `false` = RGB-class. Hierarchical
    // reconstruction is colour-blind — every component accumulates modulo
    // 2^16 in its native sample space (§J.2.1) regardless of colour class —
    // so this flag only steers the EOI output shaping: YUV-class lands as
    // planar `Yuv444P`, RGB-class as packed `Rgb24`. `None` for grayscale or
    // lossless progressions, where shaping is precision-driven.
    let mut dct_yuv_class: Option<bool> = None;
    // Entropy coder of a DCT progression, fixed by the non-differential first
    // DCT frame: `false` = Huffman (SOF0/1/2 + SOF5/6), `true` = arithmetic
    // (SOF9/10 + SOF13/14). A differential DCT refinement frame must match its
    // non-differential frame's coder; mixing the two is malformed (§K.7.2).
    // Irrelevant for lossless progressions.
    let mut dct_arith = false;

    loop {
        let Some(marker) = walker.next_marker()? else {
            return Err(Error::invalid(
                "hierarchical JPEG: unexpected EOF before EOI",
            ));
        };
        match marker {
            EOI => {
                let rc = reference
                    .ok_or_else(|| Error::invalid("hierarchical JPEG: EOI before any frame"))?;
                // B.3.2: the DHP parameters are those of the completed
                // image — the final reference geometry must match them.
                if rc[0].width != dhp.width as usize || rc[0].height != dhp.height as usize {
                    return Err(Error::invalid(format!(
                        "hierarchical JPEG: completed image is {}×{} but the DHP declares {}×{}",
                        rc[0].width, rc[0].height, dhp.width, dhp.height
                    )));
                }
                return shape_hierarchical_frame(
                    &rc,
                    precision,
                    dct_yuv_class.unwrap_or(false),
                    &state,
                );
            }
            SOI => continue,
            m if markers::is_rst(m) => continue,
            DQT => {
                let p = walker.read_segment_payload()?;
                parse_dqt(p, &mut state.quant)?;
            }
            DHT => {
                let p = walker.read_segment_payload()?;
                parse_dht(p, &mut state.dc_huff, &mut state.ac_huff)?;
            }
            DAC => {
                // Arithmetic conditioning (§B.2.4.3) — frame-global within the
                // hierarchical sequence. The SOF11 / SOF15 arith lossless
                // frames read the DC-conditioning `(L, U)` bounds from here;
                // absent a DAC the §H.1.2.3.3 defaults `(0, 1)` apply.
                let p = walker.read_segment_payload()?;
                let entries = parse_dac(p)?;
                for e in entries {
                    if e.tc == 0 {
                        let l = e.cs & 0x0F;
                        let u = e.cs >> 4;
                        if l > u || u > 15 {
                            return Err(Error::invalid("DAC: invalid L/U bounds"));
                        }
                        state.arith_dc[e.tb as usize] = Some(ArithDcConditioning { l, u });
                    } else {
                        state.arith_ac[e.tb as usize] = Some(ArithAcConditioning { kx: e.cs });
                    }
                }
            }
            DRI => {
                let p = walker.read_segment_payload()?;
                state.restart_interval = parse_dri(p)?;
            }
            markers::APP14 => {
                let p = walker.read_segment_payload()?;
                if p.len() >= 12 && &p[0..5] == b"Adobe" {
                    state.adobe_transform = Some(p[11]);
                }
            }
            // EXP (§B.3.3): applies to the next (differential) frame only.
            markers::EXP => {
                let p = walker.read_segment_payload()?;
                if p.len() != 1 {
                    return Err(Error::invalid("hierarchical JPEG: EXP length != 1"));
                }
                let eh = (p[0] >> 4) & 0x0F;
                let ev = p[0] & 0x0F;
                if eh > 1 || ev > 1 {
                    return Err(Error::invalid(
                        "hierarchical JPEG: EXP Eh/Ev must be 0 or 1",
                    ));
                }
                if pending_exp.is_some() {
                    return Err(Error::invalid(
                        "hierarchical JPEG: more than one EXP before a frame",
                    ));
                }
                pending_exp = Some((eh == 1, ev == 1));
            }
            // Non-differential lossless frame (the first stage).
            SOF3 => {
                if reference.is_some() {
                    return Err(Error::unsupported(
                        "hierarchical JPEG: a second non-differential frame is not supported",
                    ));
                }
                if pending_exp.take().is_some() {
                    return Err(Error::invalid(
                        "hierarchical JPEG: EXP precedes a non-differential frame",
                    ));
                }
                dct_mode = Some(false);
                arith_lossless = false;
                let p = walker.read_segment_payload()?;
                let sof = parse_sof(p)?;
                validate_sof(&sof, &state.limits)?;
                validate_lossless_sof(&sof)?;
                check_hier_frame(&sof, nc, precision)?;
                state.sof = Some(sof.clone());
                reference = Some(decode_hierarchical_frame(&state, walker, false)?);
            }
            // Non-differential lossless **arithmetic** frame (SOF11) — the
            // first stage of an arithmetic spatial-lossless progression. The
            // Q-coder counterpart of the SOF3 stage: same §H.1.2 predictor
            // reconstruction, Annex D entropy layer.
            markers::SOF11 => {
                if reference.is_some() {
                    return Err(Error::unsupported(
                        "hierarchical JPEG: a second non-differential frame is not supported",
                    ));
                }
                if pending_exp.take().is_some() {
                    return Err(Error::invalid(
                        "hierarchical JPEG: EXP precedes a non-differential frame",
                    ));
                }
                dct_mode = Some(false);
                arith_lossless = true;
                let p = walker.read_segment_payload()?;
                let sof = parse_sof(p)?;
                validate_sof(&sof, &state.limits)?;
                validate_lossless_sof(&sof)?;
                check_hier_frame(&sof, nc, precision)?;
                state.sof = Some(sof.clone());
                reference = Some(decode_hierarchical_arith_frame(&state, walker, false)?);
            }
            // Non-differential DCT frame (the first stage of a §K.7.2.1 DCT
            // progression). SOF0 = baseline, SOF1 = extended sequential,
            // SOF2 = progressive — all Huffman-coded. The reconstructed
            // image samples (level-shifted, clamped to 0..2^P) become the
            // reference component planes.
            SOF0 | SOF1 | SOF2 | markers::SOF9 | markers::SOF10 => {
                if reference.is_some() {
                    return Err(Error::unsupported(
                        "hierarchical JPEG: a second non-differential frame is not supported",
                    ));
                }
                if pending_exp.take().is_some() {
                    return Err(Error::invalid(
                        "hierarchical JPEG: EXP precedes a non-differential frame",
                    ));
                }
                dct_mode = Some(true);
                // SOF9 (extended sequential arith) / SOF10 (progressive arith)
                // open an arithmetic DCT progression (§K.7.2.1); SOF0/1/2 open
                // a Huffman one.
                dct_arith = matches!(marker, markers::SOF9 | markers::SOF10);
                let p = walker.read_segment_payload()?;
                let sof = parse_sof(p)?;
                validate_sof(&sof, &state.limits)?;
                check_hier_dct_frame(&sof, nc, precision)?;
                if nc == 3 {
                    // Pin the 3-component colour class from the first frame.
                    // RGB-class (component IDs R/G/B or Adobe `transform = 0`)
                    // packs to `Rgb24`; everything else is treated as YUV-class
                    // and lands as planar `Yuv444P`. The reconstruction loop is
                    // identical for both — only EOI shaping differs.
                    let is_yuv = !hier_dct_is_rgb_class(&sof, state.adobe_transform);
                    if is_yuv && !matches!(precision, 8 | 12) {
                        // The planar YCbCr output targets are 8-bit
                        // (`Yuv444P`) and 12-bit (`Yuv444P12Le`); the
                        // workspace `PixelFormat` enum has no other
                        // high-bit-depth planar YCbCr variant for the DCT
                        // path.
                        return Err(Error::unsupported(
                            "hierarchical DCT JPEG: 3-component YUV-class progressions require P = 8 or P = 12",
                        ));
                    }
                    dct_yuv_class = Some(is_yuv);
                }
                state.sof = Some(sof.clone());
                // SOF2 (Huffman) and SOF10 (arith) are progressive; SOF0/1/9
                // are sequential.
                let progressive = matches!(marker, SOF2 | markers::SOF10);
                reference = Some(if dct_arith {
                    decode_hierarchical_dct_arith_frame(&state, walker, false, progressive)?
                } else {
                    decode_hierarchical_dct_frame(&state, walker, false, progressive)?
                });
            }
            // Differential DCT frame (a refinement stage). SOF5 = differential
            // sequential, SOF6 = differential progressive (Huffman); SOF13 =
            // differential sequential, SOF14 = differential progressive
            // (arithmetic) — all §J.2.3.1. The decoded IDCT output is the
            // signed two's-complement difference (no level shift, DC decoded
            // directly); it is added modulo 2^16 to the upsampled reference
            // (§J.2.1). SOF6/SOF14 route their scans through the
            // spectral-selection / successive-approximation accumulator (same
            // decomposition as the non-hierarchical SOF2/SOF10 progressive
            // path) with the §J.2.3.1 direct-DC modification. The differential
            // frame's coder must match the non-differential frame's: a
            // Huffman differential refining an arithmetic progression (or vice
            // versa) is a malformed mix of coders (§K.7.2).
            SOF5 | SOF6 | markers::SOF13 | markers::SOF14 => {
                if dct_mode != Some(true) {
                    return Err(Error::invalid(
                        "hierarchical JPEG: differential DCT frame without a DCT first frame",
                    ));
                }
                let frame_arith = matches!(marker, markers::SOF13 | markers::SOF14);
                if frame_arith != dct_arith {
                    return Err(Error::invalid(
                        "hierarchical JPEG: differential DCT frame coder (Huffman/arithmetic) differs from the non-differential frame",
                    ));
                }
                let prog = matches!(marker, SOF6 | markers::SOF14);
                let prev = reference.take().ok_or_else(|| {
                    Error::invalid(
                        "hierarchical JPEG: differential frame before a non-differential frame",
                    )
                })?;
                let p = walker.read_segment_payload()?;
                let sof = parse_sof(p)?;
                validate_sof(&sof, &state.limits)?;
                check_hier_dct_frame(&sof, nc, precision)?;
                // ×2 upsample the reference per any preceding EXP. The DCT
                // progression reconstructs modulo 2^16 (§J.2.1), so the
                // interpolation arithmetic uses that modulus too.
                let mut upsampled = prev;
                if let Some((eh, ev)) = pending_exp.take() {
                    for rc in upsampled.iter_mut() {
                        if eh {
                            *rc = upsample_axis(rc, true, 1u32 << 16);
                        }
                        if ev {
                            *rc = upsample_axis(rc, false, 1u32 << 16);
                        }
                    }
                }
                state.sof = Some(sof.clone());
                let diff = if frame_arith {
                    decode_hierarchical_dct_arith_frame(&state, walker, true, prog)?
                } else {
                    decode_hierarchical_dct_frame(&state, walker, true, prog)?
                };
                if diff.len() != upsampled.len() {
                    return Err(Error::invalid(
                        "hierarchical JPEG: differential frame component count mismatch",
                    ));
                }
                let mask = (1u32 << precision) - 1;
                let mut next = Vec::with_capacity(diff.len());
                for (u, d) in upsampled.iter().zip(diff.iter()) {
                    if d.width != u.width || d.height != u.height {
                        return Err(Error::invalid(
                            "hierarchical JPEG: differential frame size != reference size",
                        ));
                    }
                    let mut samples = vec![0u32; d.width * d.height];
                    for i in 0..samples.len() {
                        // Add modulo 2^16 (§J.2.1), then fold into the
                        // displayable 0..2^P range — a conformant DCT
                        // progression keeps the running reference within it.
                        samples[i] = (u.samples[i].wrapping_add(d.samples[i]) & 0xFFFF) & mask;
                    }
                    next.push(RefComponent {
                        width: d.width,
                        height: d.height,
                        samples,
                    });
                }
                reference = Some(next);
            }
            // Differential lossless frame (a refinement stage). A SOF7 frame
            // refines a spatial-lossless progression (the common case) and
            // also legally *terminates* a DCT progression — T.81 §K.7.2: the
            // final differential frame of a hierarchical sequence may use a
            // differential lossless process even when the earlier frames were
            // DCT-based. Both routes decode the difference with the §J.2.3.2
            // lossless model (difference coded directly, predictor `Ss = 0`)
            // and add it to the upsampled reference per §J.2.1; they differ
            // only in the reconstruction modulus (`2^16` for the DCT
            // progression — every DCT-progression reference plane already
            // accumulates modulo `2^16` — vs `2^precision` for the lossless
            // one) and in the final fold-down: a lossless-terminated DCT
            // progression folds the running modulo-`2^16` value into the
            // displayable `0..2^P` range, mirroring the SOF5 differential
            // path's fold.
            SOF7 => {
                let dct_terminate = dct_mode == Some(true);
                // §J.2.1: differential components are added modulo 2^16. The
                // spatial-lossless slice keeps everything within `2^precision`
                // (P ≤ 16) for both the upsample interpolation and the
                // add-back, which is equivalent there; a DCT progression's
                // references live in the full `2^16` modulus.
                let recon_modulus: u32 = if dct_terminate {
                    1u32 << 16
                } else {
                    ref_modulus
                };
                let prev = reference.take().ok_or_else(|| {
                    Error::invalid(
                        "hierarchical JPEG: differential frame before a non-differential frame",
                    )
                })?;
                let p = walker.read_segment_payload()?;
                let sof = parse_sof(p)?;
                validate_sof(&sof, &state.limits)?;
                validate_lossless_sof(&sof)?;
                check_hier_frame(&sof, nc, precision)?;
                // Upsample every reference component if an EXP segment
                // preceded this frame. Horizontal expansion is applied
                // first, then vertical (§J.1.1.2).
                let mut upsampled = prev;
                if let Some((eh, ev)) = pending_exp.take() {
                    for rc in upsampled.iter_mut() {
                        if eh {
                            *rc = upsample_axis(rc, true, recon_modulus);
                        }
                        if ev {
                            *rc = upsample_axis(rc, false, recon_modulus);
                        }
                    }
                }
                state.sof = Some(sof.clone());
                let diff = decode_hierarchical_frame(&state, walker, true)?;
                if diff.len() != upsampled.len() {
                    return Err(Error::invalid(
                        "hierarchical JPEG: differential frame component count mismatch",
                    ));
                }
                // Reconstruct each component: add the difference modulo
                // `recon_modulus` (§J.2.1). When the SOF7 frame terminates a
                // DCT progression the running value is modulo `2^16`, so fold
                // it into the displayable `0..2^P` range — exactly the mask
                // the SOF5 differential path applies.
                let mask = (1u32 << precision) - 1;
                let mut next = Vec::with_capacity(diff.len());
                for (u, d) in upsampled.iter().zip(diff.iter()) {
                    if d.width != u.width || d.height != u.height {
                        return Err(Error::invalid(
                            "hierarchical JPEG: differential frame size != reference size",
                        ));
                    }
                    let mut samples = vec![0u32; d.width * d.height];
                    for i in 0..samples.len() {
                        let sum = u.samples[i].wrapping_add(d.samples[i]) % recon_modulus;
                        samples[i] = if dct_terminate { sum & mask } else { sum };
                    }
                    next.push(RefComponent {
                        width: d.width,
                        height: d.height,
                        samples,
                    });
                }
                reference = Some(next);
            }
            // Differential lossless **arithmetic** frame (SOF15) — the Q-coder
            // counterpart of SOF7. Refines an arithmetic spatial-lossless
            // progression (SOF11 first frame) and, like SOF7, may also
            // *terminate* a DCT progression (§K.7.2). The difference decodes
            // under the §J.2.3.2 lossless model (coded directly, predictor
            // `Ss = 0`) and is added modulo `recon_modulus` (§J.2.1), with the
            // DCT-terminate fold into `0..2^P` matching SOF7.
            markers::SOF15 => {
                let dct_terminate = dct_mode == Some(true);
                if !dct_terminate && !arith_lossless {
                    // A SOF15 refining a *Huffman* (SOF3) lossless progression
                    // is a malformed mix of coders within one progression.
                    return Err(Error::invalid(
                        "hierarchical JPEG: SOF15 (arith) refining a Huffman lossless progression",
                    ));
                }
                let recon_modulus: u32 = if dct_terminate {
                    1u32 << 16
                } else {
                    ref_modulus
                };
                let prev = reference.take().ok_or_else(|| {
                    Error::invalid(
                        "hierarchical JPEG: differential frame before a non-differential frame",
                    )
                })?;
                let p = walker.read_segment_payload()?;
                let sof = parse_sof(p)?;
                validate_sof(&sof, &state.limits)?;
                validate_lossless_sof(&sof)?;
                check_hier_frame(&sof, nc, precision)?;
                let mut upsampled = prev;
                if let Some((eh, ev)) = pending_exp.take() {
                    for rc in upsampled.iter_mut() {
                        if eh {
                            *rc = upsample_axis(rc, true, recon_modulus);
                        }
                        if ev {
                            *rc = upsample_axis(rc, false, recon_modulus);
                        }
                    }
                }
                state.sof = Some(sof.clone());
                let diff = decode_hierarchical_arith_frame(&state, walker, true)?;
                if diff.len() != upsampled.len() {
                    return Err(Error::invalid(
                        "hierarchical JPEG: differential frame component count mismatch",
                    ));
                }
                let mask = (1u32 << precision) - 1;
                let mut next = Vec::with_capacity(diff.len());
                for (u, d) in upsampled.iter().zip(diff.iter()) {
                    if d.width != u.width || d.height != u.height {
                        return Err(Error::invalid(
                            "hierarchical JPEG: differential frame size != reference size",
                        ));
                    }
                    let mut samples = vec![0u32; d.width * d.height];
                    for i in 0..samples.len() {
                        let sum = u.samples[i].wrapping_add(d.samples[i]) % recon_modulus;
                        samples[i] = if dct_terminate { sum & mask } else { sum };
                    }
                    next.push(RefComponent {
                        width: d.width,
                        height: d.height,
                        samples,
                    });
                }
                reference = Some(next);
            }
            // Any remaining SOF marker is outside the slice this decoder
            // covers (all defined hierarchical SOFs — SOF0/1/2/3/9/10/11
            // non-differential and SOF5/6/7/13/14/15 differential — are
            // handled above).
            m if markers::is_sof(m) => {
                let _ = walker.read_segment_payload();
                return Err(Error::unsupported(
                    "hierarchical JPEG: unsupported SOF marker in hierarchical sequence",
                ));
            }
            COM => {
                let _ = walker.read_segment_payload()?;
            }
            m if markers::is_app(m) => {
                let _ = walker.read_segment_payload()?;
            }
            _ => {
                let _ = walker.read_segment_payload();
            }
        }
    }
}

/// Per-frame constraint check for a hierarchical spatial-lossless frame:
/// the component count and precision must match the DHP, and every
/// component must be `H = V = 1` (the spatial progression refines
/// resolution via EXP upsampling, not via in-frame subsampling).
fn check_hier_frame(sof: &SofInfo, nc: usize, precision: u32) -> Result<()> {
    if sof.components.len() != nc {
        return Err(Error::invalid(
            "hierarchical JPEG: frame component count differs from DHP",
        ));
    }
    if sof.precision as u32 != precision {
        return Err(Error::invalid(
            "hierarchical JPEG: frame precision differs from DHP",
        ));
    }
    if sof
        .components
        .iter()
        .any(|c| c.h_factor != 1 || c.v_factor != 1)
    {
        return Err(Error::unsupported(
            "hierarchical JPEG: subsampled (H/V != 1) frames are not supported",
        ));
    }
    Ok(())
}

/// Per-frame constraint check for a hierarchical-mode **DCT** frame
/// (§K.7.2.1). The component count and precision must match the DHP, every
/// component must be `H = V = 1` (the spatial progression refines resolution
/// via EXP upsampling, not via in-frame subsampling), and the completed
/// image must be single-component (grayscale), three-component (RGB-class →
/// `Rgb24` / YUV-class → `Yuv444P`) or four-component (CMYK-class →
/// `Cmyk`, `P = 8` only). The colour interpretation is deferred to EOI
/// shaping — every component reconstructs modulo `2^16` regardless — so no
/// colour-space conversion happens inside the reconstruction loop.
fn check_hier_dct_frame(sof: &SofInfo, nc: usize, precision: u32) -> Result<()> {
    if sof.components.len() != nc {
        return Err(Error::invalid(
            "hierarchical DCT JPEG: frame component count differs from DHP",
        ));
    }
    if sof.precision as u32 != precision {
        return Err(Error::invalid(
            "hierarchical DCT JPEG: frame precision differs from DHP",
        ));
    }
    if sof
        .components
        .iter()
        .any(|c| c.h_factor != 1 || c.v_factor != 1)
    {
        return Err(Error::unsupported(
            "hierarchical DCT JPEG: subsampled (H/V != 1) frames are not supported",
        ));
    }
    if !matches!(nc, 1 | 3 | 4) {
        return Err(Error::unsupported(
            "hierarchical DCT JPEG: only 1-, 3- and 4-component progressions are supported",
        ));
    }
    if nc == 4 && precision != 8 {
        return Err(Error::unsupported(
            "hierarchical DCT JPEG: 4-component (CMYK-class) progressions require P = 8",
        ));
    }
    Ok(())
}

/// True when a hierarchical DCT 3-component frame is RGB-class — component
/// IDs `R`/`G`/`B` (`82`/`71`/`66`) or an Adobe APP14 `transform = 0`. The
/// EOI shaping packs an RGB-class reference straight to `Rgb24`; a
/// YUV-class reference (anything else) lands as planar `Yuv444P`. Both
/// reconstruct identically — only the output shaping differs.
fn hier_dct_is_rgb_class(sof: &SofInfo, adobe_transform: Option<u8>) -> bool {
    if sof.components.len() != 3 {
        return false;
    }
    if adobe_transform == Some(0) {
        return true;
    }
    let ids: Vec<u8> = sof.components.iter().map(|c| c.id).collect();
    ids == *b"RGB"
}

/// Decode one hierarchical-mode lossless frame and return its reconstructed
/// per-component sample planes. Reads the frame's single SOS + entropy-coded
/// scan from `walker`. `differential` selects the §J.2.3.2 modification
/// (difference coded directly, no spatial prediction).
fn decode_hierarchical_frame(
    state: &JpegState,
    walker: &mut MarkerWalker<'_>,
    differential: bool,
) -> Result<Vec<RefComponent>> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("hierarchical JPEG: missing SOF"))?;
    let width = sof.width as usize;
    let height = sof.height as usize;
    // Locate the frame's SOS, consuming any table/misc segments that appear
    // between the frame header and the scan header (§B.2 / §E.1: tables may
    // precede a scan as well as a frame).
    loop {
        let Some(marker) = walker.next_marker()? else {
            return Err(Error::invalid("hierarchical JPEG: EOF before SOS"));
        };
        match marker {
            SOS => {
                let p = walker.read_segment_payload()?;
                let sos = parse_sos(p)?;
                validate_sos(&sos)?;
                // A non-zero point transform (Al) would put the
                // reconstructed samples on the `2^(P-Pt)` range and require
                // a Pt-aware add-back in the §J.2.1 reconstruction; the
                // current slice handles Pt = 0 only (the common lossless
                // hierarchical case).
                if sos.al != 0 {
                    return Err(Error::unsupported(
                        "hierarchical JPEG: non-zero point transform is not supported",
                    ));
                }
                let scan = walker.read_scan_data()?;
                let planes = decode_lossless_scan_planes(state, &sos, scan, differential)?;
                if planes.subsampled {
                    return Err(Error::unsupported(
                        "hierarchical JPEG: subsampled frames are not supported",
                    ));
                }
                // Every component shares the frame's width × height (all
                // factors are 1×1, checked in `check_hier_frame`).
                return Ok(planes
                    .samples
                    .into_iter()
                    .map(|samples| RefComponent {
                        width,
                        height,
                        samples,
                    })
                    .collect());
            }
            DQT => {
                let _ = walker.read_segment_payload()?;
            }
            DHT => {
                // A scan-local DHT would need to mutate `state`, but the
                // hierarchical slice keeps tables frame-global; reject
                // rather than silently ignore a table the scan needs.
                return Err(Error::unsupported(
                    "hierarchical JPEG: DHT between frame header and scan is not supported",
                ));
            }
            DRI => {
                let _ = walker.read_segment_payload()?;
            }
            COM => {
                let _ = walker.read_segment_payload()?;
            }
            m if markers::is_app(m) => {
                let _ = walker.read_segment_payload()?;
            }
            _ => {
                return Err(Error::invalid(
                    "hierarchical JPEG: unexpected marker before SOS",
                ));
            }
        }
    }
}

/// Decode one hierarchical-mode lossless **arithmetic** (SOF11 / SOF15)
/// frame and return its reconstructed per-component sample planes — the
/// Q-coder counterpart of [`decode_hierarchical_frame`]. Reads the frame's
/// single SOS + arithmetic-coded scan from `walker`. `differential` selects
/// the §J.2.3.2 modification (difference coded directly, no spatial
/// prediction, `Ss = 0`). The DAC DC-conditioning bounds carried in `state`
/// (default `(L, U) = (0, 1)` when no DAC segment is present) are honoured by
/// `decode_lossless_arith_scan_planes`.
fn decode_hierarchical_arith_frame(
    state: &JpegState,
    walker: &mut MarkerWalker<'_>,
    differential: bool,
) -> Result<Vec<RefComponent>> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("hierarchical JPEG: missing SOF"))?;
    let width = sof.width as usize;
    let height = sof.height as usize;
    loop {
        let Some(marker) = walker.next_marker()? else {
            return Err(Error::invalid("hierarchical JPEG: EOF before SOS"));
        };
        match marker {
            SOS => {
                let p = walker.read_segment_payload()?;
                let sos = parse_sos(p)?;
                validate_sos(&sos)?;
                if sos.al != 0 {
                    return Err(Error::unsupported(
                        "hierarchical JPEG: non-zero point transform is not supported",
                    ));
                }
                let scan = walker.read_scan_data()?;
                let samples = decode_lossless_arith_scan_planes(state, &sos, scan, differential)?;
                // Every component shares the frame's width × height (all
                // factors are 1×1, checked in `check_hier_frame`).
                return Ok(samples
                    .into_iter()
                    .map(|samples| RefComponent {
                        width,
                        height,
                        samples,
                    })
                    .collect());
            }
            DQT => {
                let _ = walker.read_segment_payload()?;
            }
            DAC => {
                // Scan-local DAC would need to mutate `state`; the hierarchical
                // slice keeps conditioning frame-global (DAC parsed before the
                // frame in the main loop). Reject rather than silently ignore.
                return Err(Error::unsupported(
                    "hierarchical JPEG: DAC between frame header and scan is not supported",
                ));
            }
            DHT => {
                return Err(Error::unsupported(
                    "hierarchical JPEG: DHT between frame header and scan is not supported",
                ));
            }
            DRI => {
                let _ = walker.read_segment_payload()?;
            }
            COM => {
                let _ = walker.read_segment_payload()?;
            }
            m if markers::is_app(m) => {
                let _ = walker.read_segment_payload()?;
            }
            _ => {
                return Err(Error::invalid(
                    "hierarchical JPEG: unexpected marker before SOS",
                ));
            }
        }
    }
}

/// Decode one hierarchical-mode **DCT** frame and return its reconstructed
/// per-component sample planes (T.81 §K.7.2.1 — the DCT hierarchical
/// progression). Reads the frame's scan(s) + entropy-coded data from
/// `walker`, accumulating DCT coefficients into per-component blocks, then
/// dequantises + runs the IDCT to produce one `RefComponent` per component
/// cropped to the frame's true `width × height`.
///
/// `differential` selects the §J.2.3.1 modification used for SOF5 / SOF6
/// frames: the IDCT is computed **without** the level shift, and the DC
/// coefficient is decoded directly (no inter-block prediction). The
/// returned samples are then the signed two's-complement *difference*,
/// stored modulo `2^16` exactly as the §J.2.1 reference model requires; the
/// caller adds them to the upsampled reference. For a non-differential
/// frame (SOF0 / SOF1 / SOF2) the level shift is applied and samples are
/// clamped into `0..2^P`, producing a directly-displayable reference plane.
///
/// `progressive` routes the scan loop through the spectral-selection /
/// successive-approximation accumulator (`decode_progressive_scan`) for
/// SOF2 / SOF6; sequential frames (SOF0 / SOF1 / SOF5) use
/// `decode_sequential_scan_accum`. Table-specification segments (DQT / DHT
/// / DRI) that appear between the frame header and its scans mutate a local
/// copy of `state` so they apply to this frame only. The walker is left
/// positioned just *before* the next frame-boundary marker (another SOFn,
/// EXP, DHP or EOI), which this function never consumes.
fn decode_hierarchical_dct_frame(
    state: &JpegState,
    walker: &mut MarkerWalker<'_>,
    differential: bool,
    progressive: bool,
) -> Result<Vec<RefComponent>> {
    decode_hierarchical_dct_frame_inner(state, walker, differential, progressive, false)
}

/// Arithmetic-coded variant of `decode_hierarchical_dct_frame`. Routes the
/// frame's scans through the Q-coder sequential / progressive decoders
/// (§G.1.3 / §F.2.4) instead of the Huffman ones. Used for the SOF9 / SOF10
/// non-differential first DCT frames and the SOF13 / SOF14 differential
/// refinement frames of an arithmetic DCT hierarchical progression
/// (§K.7.2.1). The dequant + differential-IDCT reconstruction (§J.2.3.1, no
/// level shift for the difference) is identical to the Huffman path.
fn decode_hierarchical_dct_arith_frame(
    state: &JpegState,
    walker: &mut MarkerWalker<'_>,
    differential: bool,
    progressive: bool,
) -> Result<Vec<RefComponent>> {
    decode_hierarchical_dct_frame_inner(state, walker, differential, progressive, true)
}

fn decode_hierarchical_dct_frame_inner(
    state: &JpegState,
    walker: &mut MarkerWalker<'_>,
    differential: bool,
    progressive: bool,
    arith: bool,
) -> Result<Vec<RefComponent>> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("hierarchical DCT: missing SOF"))?;
    // The DCT hierarchical slice covers P = 8 / P = 12 (the precisions the
    // baseline / extended-sequential / progressive DCT scan decoders and the
    // IDCT render paths handle). The arithmetic Q-coder scan decoders are
    // 8-bit only (§F.2 / §G.2), so an arithmetic DCT progression is P = 8.
    let precision = sof.precision as u32;
    if precision != 8 && precision != 12 {
        return Err(Error::unsupported(
            "hierarchical DCT frame: only P = 8 and P = 12 are supported",
        ));
    }
    if arith && precision != 8 {
        return Err(Error::unsupported(
            "hierarchical arithmetic DCT frame: only P = 8 is supported",
        ));
    }
    let width = sof.width as usize;
    let height = sof.height as usize;
    let h_max = sof.components.iter().map(|c| c.h_factor).max().unwrap_or(1) as usize;
    let v_max = sof.components.iter().map(|c| c.v_factor).max().unwrap_or(1) as usize;
    if h_max == 0 || v_max == 0 {
        return Err(Error::invalid(
            "hierarchical DCT frame: sampling factor = 0",
        ));
    }
    let mcus_x = width.div_ceil(8 * h_max);
    let mcus_y = height.div_ceil(8 * v_max);

    // Per-frame table copy: DQT/DHT/DRI between the frame header and its
    // scans apply to this frame only (the shared `state` keeps the
    // frame-global tables from before the DHP).
    let mut fstate = state.clone();
    let mut coefs = init_coef_buffers(sof)?;

    // Consume the frame's scans until the next frame-boundary marker.
    loop {
        let save = walker.pos;
        let Some(marker) = walker.next_marker()? else {
            return Err(Error::invalid(
                "hierarchical DCT frame: EOF before frame end",
            ));
        };
        match marker {
            SOS => {
                let p = walker.read_segment_payload()?;
                let sos = parse_sos(p)?;
                validate_sos(&sos)?;
                let scan = walker.read_scan_data()?;
                match (arith, progressive) {
                    (false, true) => {
                        decode_progressive_scan_diff(
                            &fstate,
                            &sos,
                            scan,
                            &mut coefs,
                            None,
                            differential,
                        )?;
                    }
                    (false, false) => {
                        // A sequential differential frame decodes its DC
                        // directly (no inter-block prediction). The shared
                        // accumulator resets the predictor per SOS but carries
                        // it across blocks; the differential variant zeroes it
                        // per block instead.
                        decode_sequential_scan_accum_diff(
                            &fstate,
                            &sos,
                            scan,
                            &mut coefs,
                            differential,
                        )?;
                    }
                    (true, true) => {
                        decode_progressive_arith_scan_diff(
                            &fstate,
                            &sos,
                            scan,
                            &mut coefs,
                            differential,
                        )?;
                    }
                    (true, false) => {
                        decode_arith_scan_diff(&fstate, &sos, scan, &mut coefs, differential)?;
                    }
                }
            }
            DQT => {
                let p = walker.read_segment_payload()?;
                parse_dqt(p, &mut fstate.quant)?;
            }
            DHT => {
                let p = walker.read_segment_payload()?;
                parse_dht(p, &mut fstate.dc_huff, &mut fstate.ac_huff)?;
            }
            DAC => {
                // Arithmetic conditioning may be redefined per-frame
                // (§B.2.4.3). Relevant only for the arithmetic DCT
                // progressions (SOF9/10 + SOF13/14); harmless otherwise.
                let p = walker.read_segment_payload()?;
                let entries = parse_dac(p)?;
                for e in entries {
                    if e.tc == 0 {
                        let l = e.cs & 0x0F;
                        let u = e.cs >> 4;
                        if l > u || u > 15 {
                            return Err(Error::invalid("DAC: invalid L/U bounds"));
                        }
                        fstate.arith_dc[e.tb as usize] = Some(ArithDcConditioning { l, u });
                    } else {
                        fstate.arith_ac[e.tb as usize] = Some(ArithAcConditioning { kx: e.cs });
                    }
                }
            }
            DRI => {
                let p = walker.read_segment_payload()?;
                fstate.restart_interval = parse_dri(p)?;
            }
            COM => {
                let _ = walker.read_segment_payload()?;
            }
            m if markers::is_app(m) => {
                let _ = walker.read_segment_payload()?;
            }
            m if markers::is_rst(m) => {
                // A bare RST between scans (no length field) — skip it.
            }
            // A frame-boundary marker: rewind so the hierarchical loop sees
            // it and don't consume it here.
            EOI | DHP | markers::EXP => {
                walker.pos = save;
                break;
            }
            m if markers::is_sof(m) => {
                walker.pos = save;
                break;
            }
            _ => {
                // Unknown length-prefixed segment between scans: skip its
                // payload to stay aligned.
                let _ = walker.read_segment_payload();
            }
        }
    }

    // Dequantise + IDCT each component into its own reconstructed plane,
    // cropped to the frame's true extent. The plane modulus is 2^16 so the
    // differential difference wraps exactly as the §J.2.1 reference model
    // requires; non-differential samples are clamped into 0..2^P first.
    let quant_tables: Vec<&QuantTable> = sof
        .components
        .iter()
        .map(|c| {
            fstate.quant[c.qt_id as usize]
                .as_ref()
                .ok_or_else(|| Error::invalid("hierarchical DCT frame: quant table missing"))
        })
        .collect::<Result<Vec<_>>>()?;

    let level_shift = if differential {
        0.0f32
    } else {
        // T.81 §A.3.1: level shift = 2^(P-1).
        (1u32 << (precision - 1)) as f32
    };
    let max_val = ((1u32 << precision) - 1) as f32;

    let mut planes = Vec::with_capacity(sof.components.len());
    for (ci, c) in sof.components.iter().enumerate() {
        let blocks_x = mcus_x * c.h_factor as usize;
        let blocks_y = mcus_y * c.v_factor as usize;
        let comp_w = blocks_x * 8;
        let comp_h = blocks_y * 8;
        let qt = quant_tables[ci];
        // Per-component true extent (T.81 §A.2.4): ceil(dim * factor / max).
        let true_w = (width * c.h_factor as usize).div_ceil(h_max);
        let true_h = (height * c.v_factor as usize).div_ceil(v_max);
        let mut full = vec![0u32; comp_w * comp_h];
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let block = &coefs[ci][by * blocks_x + bx];
                let mut fblock = [0.0f32; 64];
                for k in 0..64 {
                    fblock[k] = block[k] as f32 * qt.values[k] as f32;
                }
                idct8x8(&mut fblock);
                let dst_x0 = bx * 8;
                let dst_y0 = by * 8;
                for j in 0..8 {
                    for i in 0..8 {
                        let v = fblock[j * 8 + i] + level_shift;
                        let s: u32 = if differential {
                            // Signed difference, modulo 2^16 (two's complement).
                            (v.round() as i32 as u32) & 0xFFFF
                        } else {
                            // Clamp to the displayable range 0..2^P.
                            crate::jpeg::fround::round_clamped(v, max_val) as u32
                        };
                        full[(dst_y0 + j) * comp_w + dst_x0 + i] = s;
                    }
                }
            }
        }
        // Crop to the component's true extent.
        let mut samples = vec![0u32; true_w * true_h];
        for y in 0..true_h {
            samples[y * true_w..y * true_w + true_w]
                .copy_from_slice(&full[y * comp_w..y * comp_w + true_w]);
        }
        planes.push(RefComponent {
            width: true_w,
            height: true_h,
            samples,
        });
    }
    Ok(planes)
}

/// Shape the reconstructed hierarchical-mode reference components into the
/// output `VideoFrame`. All components share the same full-resolution
/// `width × height` grid (the spatial progression refines resolution via
/// EXP upsampling, not in-frame subsampling), so the precision-driven
/// output policy of `shape_lossless_frame` applies directly: grayscale
/// (`Gray*`), 3-component (packed `Rgb24` / planar `Gbrp*Le` / packed
/// `Rgb48Le`), or 4-component (packed `Cmyk`, Adobe APP14 transform
/// honoured). The point transform was constrained to zero when each scan
/// was decoded, so the reconstructed samples already span the full
/// `2^P` range and no `<< pt` is needed.
///
/// `yuv_class` only matters for a 3-component **DCT** progression: when set,
/// the three reconstructed reference planes are interpreted as `P = 8`
/// `Yuv444P` (planar Y/Cb/Cr) rather than packed `Rgb24`. Hierarchical
/// reconstruction itself is colour-blind — every component accumulates in
/// its own sample space modulo 2^16 (§J.2.1) — so the colour class is purely
/// an output-shaping decision deferred to display, exactly as in the
/// non-hierarchical sequential path.
fn shape_hierarchical_frame(
    refs: &[RefComponent],
    precision: u32,
    yuv_class: bool,
    state: &JpegState,
) -> Result<JpegImage> {
    let nc = refs.len();
    let width = refs[0].width;
    let height = refs[0].height;
    let samples: Vec<Vec<u32>> = refs.iter().map(|rc| rc.samples.clone()).collect();
    // 3-component YUV-class DCT progression → planar `Yuv444P` (`P = 8`)
    // or `Yuv444P12Le` (`P = 12`). Every component is `H = V = 1`, so all
    // three planes are full-resolution and line up one-sample-per-pixel.
    // The Y/Cb/Cr planes pass through verbatim — colour interpretation is a
    // display concern, matching the non-hierarchical 3-component non-RGB
    // default.
    if nc == 3 && yuv_class {
        let mut out_planes: Vec<VideoPlane> = Vec::with_capacity(3);
        if precision == 12 {
            // 16-bit little-endian per sample (high 4 bits zero), mirroring
            // the non-hierarchical 12-bit YUV path's `Yuv444P12Le` shaping.
            for plane in samples.iter() {
                let stride = width * 2;
                let mut data = vec![0u8; stride * height];
                for i in 0..width * height {
                    let v = (plane[i] & 0x0FFF) as u16;
                    data[i * 2] = (v & 0xFF) as u8;
                    data[i * 2 + 1] = (v >> 8) as u8;
                }
                out_planes.push(VideoPlane { stride, data });
            }
        } else {
            for plane in samples.iter() {
                let stride = width;
                let mut data = vec![0u8; stride * height];
                for i in 0..width * height {
                    data[i] = plane[i] as u8;
                }
                out_planes.push(VideoPlane { stride, data });
            }
        }
        let format = if precision == 12 {
            PixelFormat::Yuv444P12Le
        } else {
            PixelFormat::Yuv444P
        };
        return Ok(JpegImage::new_unchecked(
            width as u32,
            height as u32,
            format,
            out_planes,
        ));
    }
    shape_lossless_frame(&samples, nc, width, height, 0, precision, state)
}

/// Shape the reconstructed per-component lossless sample planes into the
/// output `VideoFrame`. Shared by the Huffman (SOF3) and arithmetic
/// (SOF11) lossless scan decoders — the Annex H coding model is identical
/// past the entropy layer, so the precision-driven output policy is too.
#[allow(clippy::too_many_arguments)]
fn shape_lossless_frame(
    samples: &[Vec<u32>],
    nc: usize,
    width: usize,
    height: usize,
    pt: u32,
    precision: u32,
    state: &JpegState,
) -> Result<JpegImage> {
    // Four-component decode: pack the per-component planes into a single
    // row-major `C M Y K` output (packed `PixelFormat::Cmyk`, 4
    // bytes/pixel). All components are `H_i = V_i = 1` in the lossless
    // four-component path, so no upsampling is needed; samples line up
    // one-per-pixel. The Adobe APP14 colour-transform flag is honoured
    // identically to the lossy CMYK paths: `transform = 0` un-inverts the
    // Adobe-CMYK convention, `transform = 2` (YCCK) decodes YCbCr → RGB
    // via BT.601 (the C/M/Y ink) and un-inverts K, and the no-APP14 case passes the four
    // sample bytes through as plain "regular" CMYK. `precision = 8` was
    // enforced at SOF time so each post-`<< pt` byte fits in `u8` without
    // overflow; with `pt = 0` (the default) the shift is a no-op.
    if nc == 4 {
        let stride = width * 4;
        let mut data = vec![0u8; stride * height];
        let transform = state.adobe_transform;
        for i in 0..width * height {
            let s0 = (samples[0][i] << pt) as u8;
            let s1 = (samples[1][i] << pt) as u8;
            let s2 = (samples[2][i] << pt) as u8;
            let s3 = (samples[3][i] << pt) as u8;
            let (c, m, yy, k) = match transform {
                Some(2) => {
                    // YCCK (T.872 §7): BT.601 full-range YCbCr → RGB
                    // gives C / M / Y, K complemented — as the lossy
                    // paths.
                    let y_s = s0 as i32;
                    let cb = s1 as i32 - 128;
                    let cr = s2 as i32 - 128;
                    let r = (y_s + ((cr * 91881 + 32768) >> 16)).clamp(0, 255);
                    let g = (y_s + ((-22554 * cb - 46802 * cr + 32768) >> 16)).clamp(0, 255);
                    let b = (y_s + ((cb * 116130 + 32768) >> 16)).clamp(0, 255);
                    (r as u8, g as u8, b as u8, 255 - s3)
                }
                Some(0) => {
                    // Adobe CMYK: samples stored inverted.
                    (255 - s0, 255 - s1, 255 - s2, 255 - s3)
                }
                _ => {
                    // No APP14: plain "regular" CMYK pass-through.
                    (s0, s1, s2, s3)
                }
            };
            let o = i * 4;
            data[o] = c;
            data[o + 1] = m;
            data[o + 2] = yy;
            data[o + 3] = k;
        }
        return Ok(JpegImage::new_unchecked(
            width as u32,
            height as u32,
            PixelFormat::Cmyk,
            vec![VideoPlane { stride, data }],
        ));
    }

    // Three-component decode: shape the output planes by precision.
    if nc == 3 {
        // P = 8: packed `Rgb24`, one plane, three bytes per pixel
        // ordered R, G, B (matching `oxideav_core::PixelFormat::Rgb24`'s
        // R-G-B byte layout and the encoder's component ID = 1/2/3 →
        // R/G/B scan-order convention).
        if precision == 8 {
            let stride = width * 3;
            let mut data = vec![0u8; stride * height];
            for i in 0..width * height {
                data[i * 3] = (samples[0][i] << pt) as u8;
                data[i * 3 + 1] = (samples[1][i] << pt) as u8;
                data[i * 3 + 2] = (samples[2][i] << pt) as u8;
            }
            return Ok(JpegImage::new_unchecked(
                width as u32,
                height as u32,
                PixelFormat::Rgb24,
                vec![VideoPlane { stride, data }],
            ));
        }

        // P ∈ {10, 12, 14}: planar `Gbrp{10,12,14}Le`. The encoder is
        // colour-agnostic — it preserves the caller's plane order onto
        // SOS component IDs 1, 2, 3 — and the decoder mirrors that:
        // output plane `i` carries the samples for SOS component
        // `i + 1`. Callers that want canonical G-B-R ordering (matching
        // the `oxideav_core::PixelFormat::Gbrp*Le` semantic) pass G, B,
        // R planes to the encoder; the decoder hands them back in the
        // same order. Each sample is stored as a 16-bit little-endian
        // word; the low `precision` bits carry the post-Pt-shift
        // sample, top bits zero (mirroring the grayscale Gray16Le
        // policy for P = 14).
        if matches!(precision, 10 | 12 | 14) {
            let stride = width * 2;
            let mut out_planes: Vec<VideoPlane> = Vec::with_capacity(3);
            for si in 0..3 {
                let mut data = vec![0u8; stride * height];
                for i in 0..width * height {
                    let v = (samples[si][i] << pt) as u16;
                    data[i * 2] = (v & 0xFF) as u8;
                    data[i * 2 + 1] = (v >> 8) as u8;
                }
                out_planes.push(VideoPlane { stride, data });
            }
            let format = match precision {
                10 => PixelFormat::Gbrp10Le,
                12 => PixelFormat::Gbrp12Le,
                _ => PixelFormat::Gbrp14Le,
            };
            return Ok(
                JpegImage::new_unchecked(width as u32, height as u32, format, out_planes)
                    .with_precision(precision as u8),
            );
        }

        // Every remaining precision in 2..=16 (i.e. 2..=7, 9, 11, 13,
        // 15, 16): packed `Rgb48Le`, one plane, six bytes per pixel
        // ordered c0-low, c0-high, c1-low, c1-high, c2-low, c2-high
        // where `cN` is the Nth scan-order SOS component. Samples
        // narrower than 16 bits sit in the low bits of each 16-bit
        // word — the same policy the grayscale path uses to widen
        // P = 14 into `Gray16Le`.
        let stride = width * 6;
        let mut data = vec![0u8; stride * height];
        for i in 0..width * height {
            let c0 = (samples[0][i] << pt) as u16;
            let c1 = (samples[1][i] << pt) as u16;
            let c2 = (samples[2][i] << pt) as u16;
            data[i * 6] = (c0 & 0xFF) as u8;
            data[i * 6 + 1] = (c0 >> 8) as u8;
            data[i * 6 + 2] = (c1 & 0xFF) as u8;
            data[i * 6 + 3] = (c1 >> 8) as u8;
            data[i * 6 + 4] = (c2 & 0xFF) as u8;
            data[i * 6 + 5] = (c2 >> 8) as u8;
        }
        return Ok(JpegImage::new_unchecked(
            width as u32,
            height as u32,
            PixelFormat::Rgb48Le,
            vec![VideoPlane { stride, data }],
        )
        .with_precision(precision as u8));
    }

    // Single-component grayscale: select an output PixelFormat by
    // effective output precision (precision − Pt shifted samples fill
    // `precision` bits). Gray16Le covers every bit depth that is not
    // exactly 8 / 10 / 12.
    let out_format = match precision {
        8 => PixelFormat::Gray8,
        10 => PixelFormat::Gray10Le,
        12 => PixelFormat::Gray12Le,
        _ => PixelFormat::Gray16Le,
    };

    let plane = if out_format == PixelFormat::Gray8 {
        let stride = width;
        let mut data = vec![0u8; stride * height];
        for i in 0..width * height {
            data[i] = (samples[0][i] << pt) as u8;
        }
        VideoPlane { stride, data }
    } else {
        let stride = width * 2;
        let mut data = vec![0u8; stride * height];
        for i in 0..width * height {
            let v = (samples[0][i] << pt) as u16;
            data[i * 2] = (v & 0xFF) as u8;
            data[i * 2 + 1] = (v >> 8) as u8;
        }
        VideoPlane { stride, data }
    };

    Ok(
        JpegImage::new_unchecked(width as u32, height as u32, out_format, vec![plane])
            .with_precision(precision as u8),
    )
}

/// Shape a subsampled three-component (YUV-class) lossless decode into a
/// planar `Yuv444P` / `Yuv422P` / `Yuv420P` / `Yuv411P` frame.
///
/// The scan decoder reconstructed each component onto its own MCU-padded
/// sample grid (`comp_w[ci]` wide). Per T.81 A.2.4 the decoding process
/// removes any samples the encoder added to round each component up to a
/// whole number of MCUs, so here we crop each plane to its true extent
/// when copying into the output plane. Precision is fixed at `P = 8` for
/// the subsampled YUV-class path, so each post-`<< pt` sample fits in a
/// `u8`. Plane order is Y, Cb, Cr — the SOS scan order, matching
/// the lossy decoder's planar layout.
#[allow(clippy::too_many_arguments)]
fn shape_lossless_yuv_frame(
    sof: &SofInfo,
    samples: &[Vec<u32>],
    comp_w: &[usize],
    width: usize,
    height: usize,
    pt: u32,
) -> Result<JpegImage> {
    // Each component grid is MCU-padded (`comp_w[ci]` wide); the output
    // layout follows the same §A.1.1 policy as the DCT paths — native
    // planar chroma when luma carries the maximum factors over 1×1
    // chroma, nearest-neighbour 4:4:4 otherwise. Samples are widened by
    // the point transform on the way out.
    let layout = yuv_layout(sof, width, height, false);
    let emit = |src: &[u32], src_stride: usize, w: usize, h: usize| -> VideoPlane {
        let mut data = vec![0u8; w * h];
        for y in 0..h {
            let src_row = &src[y * src_stride..y * src_stride + w];
            for (d, &s) in data[y * w..(y + 1) * w].iter_mut().zip(src_row) {
                *d = (s << pt) as u8;
            }
        }
        VideoPlane { stride: w, data }
    };
    // Lossless frames keep replication for the resampled layouts (the
    // point-transform widening happens in `emit`, after resampling).
    let planes = shape_yuv_planes(
        sof,
        samples,
        comp_w,
        width,
        height,
        layout,
        ChromaUpsampling::Replicate,
        emit,
    );
    Ok(JpegImage::new_unchecked(
        width as u32,
        height as u32,
        layout.format(),
        planes,
    ))
}

// ---- Lossless arithmetic JPEG (SOF11) -------------------------------------
//
// Same Annex H predictor-based coding model as SOF3, but the modulo-2^16
// prediction differences are coded with the Annex D Q-coder under the
// two-dimensional statistical model of T.81 §H.1.2.3: each binary decision
// is conditioned on the classifications of Da (the difference coded for
// the sample to the left) and Db (the difference coded for the sample in
// the line above) via the 5 × 5 array of Figure H.2, with the magnitude
// bins selected by X1_Context(Db). Per §H.2.2 the decoder mirrors the
// encoder's coding model; per §H.1.2.3.4 / §H.2.1 all statistics are
// re-initialised at the start of the scan and at each restart, and per
// §H.1.2.3.1 the line-above conditioning is zero for the first line of
// the scan and of each restart interval, with the left conditioning zero
// at the start of each line.
//
// Prediction (§H.1.2.1): the first sample of the scan and of each restart
// interval is predicted as 2^(P − Pt − 1); the rest of the first line of
// the scan / interval uses the one-dimensional horizontal predictor (Ra);
// the first sample of every other line uses Rb; everywhere else the
// scan-header-selected predictor applies. Restart intervals are an
// integer multiple of the samples per MCU-row (§H.1.1), so interval
// boundaries are line-aligned in conformant streams.
fn decode_lossless_arith_scan(state: &JpegState, sos: &SosInfo, scan: &[u8]) -> Result<JpegImage> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("SOS before SOF"))?;
    let predictor = sos.ss;
    let pt = sos.al as u32; // point transform
    let precision = sof.precision as u32;
    let width = sof.width as usize;
    let height = sof.height as usize;
    let nc = sos.components.len();

    // Detect a subsampled YUV-class scan (luma oversampled, chroma 1×1). The
    // A.2.3 interleaved-MCU ordering applies here; the flat per-pixel path
    // only handles all-1×1 components. `validate_lossless_sof` has already
    // constrained the legal combinations. (The subsampled path is never used
    // by the hierarchical differential routes, which require H = V = 1.)
    let h_factors: Vec<usize> = sof.components.iter().map(|c| c.h_factor as usize).collect();
    let v_factors: Vec<usize> = sof.components.iter().map(|c| c.v_factor as usize).collect();
    let h_max = *h_factors.iter().max().unwrap_or(&1);
    let v_max = *v_factors.iter().max().unwrap_or(&1);
    if nc > 1 && (h_max != 1 || v_max != 1) {
        if sos.components.len() != sof.components.len() {
            return Err(Error::unsupported(
                "lossless arith: non-interleaved multi-component scans are not supported",
            ));
        }
        if !(1..=7).contains(&predictor) {
            return Err(Error::invalid(
                "lossless arith: predictor Ss must be in 1..=7",
            ));
        }
        if pt >= precision {
            return Err(Error::invalid("lossless arith: Pt >= precision"));
        }
        if precision != 8 {
            return Err(Error::unsupported(
                "lossless arith: subsampled three-component scans require precision 8",
            ));
        }
        return decode_lossless_arith_scan_subsampled(
            state, sos, scan, predictor, pt, width, height, &h_factors, &v_factors, h_max, v_max,
        );
    }

    let samples = decode_lossless_arith_scan_planes(state, sos, scan, false)?;
    shape_lossless_frame(&samples, nc, width, height, pt, precision, state)
}

/// Decode a flat (all-`H = V = 1`) lossless arithmetic scan into per-component
/// sample planes. Shared by the standalone SOF11 decode path and the
/// hierarchical (Annex J) arithmetic spatial progression. When `differential`
/// is true the §J.2.3.2 modification applies: the decoded difference is the
/// reconstructed sample value directly (no spatial prediction), so the
/// scan-header predictor `Ss` only steers the entropy conditioning history,
/// not the sample reconstruction. The two-dimensional `L_Context(Da, Db)`
/// conditioning (§H.1.2.3) is identical in both cases — it always reads the
/// differences coded for the left / above neighbours.
fn decode_lossless_arith_scan_planes(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    differential: bool,
) -> Result<Vec<Vec<u32>>> {
    #[cfg(test)]
    let skip = !tail_skip_test::DISABLED.with(|d| d.get());
    #[cfg(not(test))]
    let skip = true;
    lossless_arith_planes(state, sos, scan, differential, skip)
}

/// Per table destination: the difference a sample codes for each
/// (class of `Da`, class of `Db`) pair once the code string is over
/// ([`settled_tail`]).
type SettledTail = [[[i32; 5]; 5]; 4];

/// The class of each [`SettledTail`] difference.
type TailClasses = [[[u8; 5]; 5]; 4];

/// The class rows of a scan that reads its differences from a
/// [`SettledTail`]: per component, the classes of the line above and
/// of the line being written.
struct TailRows {
    class_of: TailClasses,
    above: Vec<Vec<u8>>,
    line: Vec<Vec<u8>>,
}

/// The differences every remaining sample of a lossless arithmetic scan
/// will code, when they no longer depend on data.
///
/// With the code string over ([`ArithDecoder::code_string_over`]) a
/// decision in a settled context is that context's more probable symbol
/// ([`crate::jpeg::arith::SETTLED`]), and taking it keeps the context
/// settled with the same sense. A sample's decisions are selected by
/// the classes of its two neighbouring differences (Figure H.2: five
/// classes each), so if every decision on the way is settled, the pair
/// of classes fixes the difference
/// ([`crate::jpeg::arith::settled_lossless_diff`]).
///
/// Starting from the classes present in the line above (`above`, per
/// component) and the zero class (the line start has no left
/// neighbour), the reachable classes are closed under "the difference
/// a reachable pair codes": if every reachable pair is settled, every
/// sample still to come finds its difference in the table. `None` when
/// a reachable pair meets an unsettled decision — the scan then goes on
/// decision by decision and asks again at the next line.
fn settled_tail(
    stats: &[LosslessStats; 4],
    dest: &[usize],
    above: &[Vec<i32>],
) -> Option<SettledTail> {
    let mut table = [[[0i32; 5]; 5]; 4];
    for d in 0..4 {
        if !dest.contains(&d) {
            continue;
        }
        let st = &stats[d];
        // A difference of each class (`LosslessStats::classify`: zero up
        // to the lower bound, small up to `2^U`, large beyond both). A
        // class the bounds leave empty is never reached.
        let lower = if st.l == 0 { 0 } else { 1i32 << (st.l - 1) };
        let upper = 1i32 << st.u;
        let large = lower.max(upper) + 1;
        let reps = [0, upper, -upper, large, -large];
        let mut reach = [false; 5];
        reach[0] = true;
        for (ci, row) in above.iter().enumerate() {
            if dest[ci] == d {
                for &v in row {
                    reach[st.classify(v)] = true;
                }
            }
        }
        let mut done = [[false; 5]; 5];
        loop {
            let mut grew = false;
            for ca in 0..5 {
                for cb in 0..5 {
                    if !(reach[ca] && reach[cb]) || done[ca][cb] {
                        continue;
                    }
                    debug_assert!(st.classify(reps[ca]) == ca && st.classify(reps[cb]) == cb);
                    let v = arith_settled_lossless_diff(st, reps[ca], reps[cb])?;
                    table[d][ca][cb] = v;
                    done[ca][cb] = true;
                    let k = st.classify(v);
                    grew |= !reach[k];
                    reach[k] = true;
                }
            }
            if !grew {
                break;
            }
        }
    }
    Some(table)
}

/// [`decode_lossless_arith_scan_planes`]. With `skip_settled_tail` a
/// frame whose code string ends before its samples do stops running the
/// arithmetic decoder once every remaining difference is known
/// ([`settled_tail`]) and reads the differences from a table (same
/// samples; the flag exists for the differential test).
///
/// An encoder's flush discards trailing zero bytes (§D.1.8), so the
/// last lines of a frame may have no code bytes of their own — and a
/// segment a few bytes long can stand for a frame of any size (a flat
/// picture codes zero differences throughout, a ramp a constant one).
fn lossless_arith_planes(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    differential: bool,
    skip_settled_tail: bool,
) -> Result<Vec<Vec<u32>>> {
    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("SOS before SOF"))?;
    if sos.components.len() != sof.components.len() {
        return Err(Error::unsupported(
            "lossless arith: non-interleaved multi-component scans are not supported",
        ));
    }
    let predictor = sos.ss;
    // A differential lossless frame codes the difference directly (§J.2.3.2),
    // so the §H.1.2.1 predictors do not apply; `Ss` must be 0 (T.81 §J.1.3.2).
    if differential {
        if predictor != 0 {
            return Err(Error::invalid(
                "differential lossless arith: predictor Ss must be 0",
            ));
        }
    } else if !(1..=7).contains(&predictor) {
        return Err(Error::invalid(
            "lossless arith: predictor Ss must be in 1..=7",
        ));
    }
    let pt = sos.al as u32; // point transform
    let precision = sof.precision as u32;
    if pt >= precision {
        return Err(Error::invalid("lossless arith: Pt >= precision"));
    }
    let width = sof.width as usize;
    let height = sof.height as usize;
    let nc = sos.components.len();

    // Statistics areas are bound to the DC table destinations (§B.2.3):
    // scan components naming the same Td share one area (`dest[ci]`), and
    // the L / U conditioning bounds come from the DAC entry of that
    // destination (§H.1.2.3.3; defaults L=0, U=1).
    let mut stats = arith_lossless_areas(state);
    let dest: Vec<usize> = sos
        .components
        .iter()
        .map(|sc| sc.dc_table as usize)
        .collect();

    // All arithmetic is on the pre-Pt-shift sample range (0..2^(P-Pt)).
    let sample_bits = precision - pt;
    let sample_max: u32 = 1u32 << sample_bits;
    let sample_mask: u32 = sample_max - 1;
    let origin: u32 = 1u32 << (sample_bits - 1);

    let mut samples: Vec<Vec<u32>> = (0..nc).map(|_| vec![0u32; width * height]).collect();

    // Per-component conditioning history: the differences coded for the
    // line above (Db source) and for the current line so far (Da via
    // column x-1). Zeroed at scan start and at each restart (§H.1.2.3.1).
    let mut prev_diff: Vec<Vec<i32>> = (0..nc).map(|_| vec![0i32; width]).collect();
    let mut cur_diff: Vec<Vec<i32>> = (0..nc).map(|_| vec![0i32; width]).collect();

    // Restart bookkeeping mirrors decode_arith_scan: track the byte offset
    // of the current entropy segment within `scan` and re-Initdec past
    // each RSTn marker.
    let mut scan_pos = 0usize;
    let mut decoder = ArithDecoder::new(scan);
    let mut samples_since_restart: u32 = 0;
    let mut reset_pred = true; // true at scan start and after each RSTn
    let mut first_line_y = 0usize; // first line of the current restart interval
    // Once the code string is over and every reachable decision is
    // settled: per table destination, the difference each (Da class,
    // Db class) pair codes.
    let mut tail: Option<SettledTail> = None;
    // The class rows, from the line after the one the table took over on.
    let mut tail_rows: Option<TailRows> = None;

    for y in 0..height {
        if skip_settled_tail
            && tail.is_none()
            && state.restart_interval == 0
            && decoder.code_string_over()
        {
            // `prev_diff` holds the line above (zeros before the first).
            tail = settled_tail(&stats, &dest, &prev_diff);
            #[cfg(test)]
            if tail.is_some() && y + 1 < height {
                tail_skip_test::TAKEN.with(|n| n.set(n.get() + 1));
            }
        } else if let Some(table) = &tail {
            // The line the table took over on went through the general
            // loop below (it knows the first-line and first-sample
            // rules); every later one is a walk over the class pairs.
            let rows = tail_rows.get_or_insert_with(|| TailRows {
                class_of: std::array::from_fn(|d| {
                    table[d].map(|row| row.map(|v| stats[d].classify(v) as u8))
                }),
                above: (0..nc)
                    .map(|ci| {
                        let st = &stats[dest[ci]];
                        prev_diff[ci]
                            .iter()
                            .map(|&v| st.classify(v) as u8)
                            .collect()
                    })
                    .collect(),
                line: vec![vec![0u8; width]; nc],
            });
            for ci in 0..nc {
                let (t, k) = (&table[dest[ci]], &rows.class_of[dest[ci]]);
                let (done, rest) = samples[ci].split_at_mut(y * width);
                let above = &done[(y - 1) * width..];
                let line = &mut rest[..width];
                let (cb_row, ca_row) = (&rows.above[ci][..width], &mut rows.line[ci][..width]);
                // No left neighbour: Da = 0. Prediction from above (Rb),
                // or none in a differential frame.
                let mut ca = 0usize;
                for x in 0..width {
                    let cb = cb_row[x] as usize;
                    let diff = t[ca][cb] as u32;
                    ca = k[ca][cb] as usize;
                    ca_row[x] = ca as u8;
                    let pred = if differential {
                        0
                    } else if x == 0 {
                        above[0]
                    } else {
                        let (ra, rb, rc) = (line[x - 1], above[x], above[x - 1]);
                        match predictor {
                            1 => ra,
                            2 => rb,
                            3 => rc,
                            4 => ra.wrapping_add(rb).wrapping_sub(rc),
                            5 => ra.wrapping_add(rb.wrapping_sub(rc) >> 1),
                            6 => rb.wrapping_add(ra.wrapping_sub(rc) >> 1),
                            _ => (ra.wrapping_add(rb)) >> 1,
                        }
                    };
                    line[x] = pred.wrapping_add(diff) & sample_mask;
                }
                std::mem::swap(&mut rows.above[ci], &mut rows.line[ci]);
            }
            continue;
        }
        for x in 0..width {
            if state.restart_interval != 0
                && samples_since_restart != 0
                && samples_since_restart.is_multiple_of(state.restart_interval as u32)
            {
                scan_pos = locate_next_marker_after(scan, scan_pos).ok_or_else(|| {
                    Error::invalid("lossless arith: missing restart marker mid-scan")
                })?;
                for s in stats.iter_mut() {
                    s.reset();
                }
                for row in prev_diff.iter_mut() {
                    row.fill(0);
                }
                for row in cur_diff.iter_mut() {
                    row.fill(0);
                }
                decoder = ArithDecoder::new(&scan[scan_pos..]);
                reset_pred = true;
                first_line_y = y;
            }

            for ci in 0..nc {
                let plane = &samples[ci];
                // The spatial predictor only applies to a non-differential
                // frame (§H.1.2.1). A differential frame (§J.2.3.2) codes the
                // difference directly, so the reconstructed value IS the
                // decoded difference (modulo the sample range) — no prediction.
                let pred: u32 = if differential {
                    0
                } else if reset_pred {
                    origin
                } else if y == first_line_y {
                    // First line of the scan / restart interval: 1-D
                    // horizontal predictor (Ra) per §H.1.2.1.
                    plane[y * width + x - 1]
                } else if x == 0 {
                    plane[(y - 1) * width + x]
                } else {
                    let ra = plane[y * width + x - 1];
                    let rb = plane[(y - 1) * width + x];
                    let rc = plane[(y - 1) * width + x - 1];
                    match predictor {
                        1 => ra,
                        2 => rb,
                        3 => rc,
                        4 => ra.wrapping_add(rb).wrapping_sub(rc),
                        5 => ra.wrapping_add(rb.wrapping_sub(rc) >> 1),
                        6 => rb.wrapping_add(ra.wrapping_sub(rc) >> 1),
                        7 => (ra.wrapping_add(rb)) >> 1,
                        _ => unreachable!(),
                    }
                };

                let da = if x == 0 { 0 } else { cur_diff[ci][x - 1] };
                let db = prev_diff[ci][x];
                let st = &mut stats[dest[ci]];
                let diff = match &tail {
                    Some(t) => t[dest[ci]][st.classify(da)][st.classify(db)],
                    None => arith_decode_lossless_diff(&mut decoder, st, da, db)?,
                };
                cur_diff[ci][x] = diff;

                let sv = ((pred as i32).wrapping_add(diff) as u32) & sample_mask;
                samples[ci][y * width + x] = sv;
            }
            reset_pred = false;
            samples_since_restart += 1;
        }
        std::mem::swap(&mut prev_diff, &mut cur_diff);
    }

    Ok(samples)
}

/// Decode a subsampled three-component (YUV-class) SOF11 lossless scan — the
/// arithmetic-coded counterpart of the Huffman subsampled path in
/// [`decode_lossless_scan`].
///
/// The luma component is oversampled (`1×1` / `2×1` / `2×2` / `4×1`) with both
/// chroma components at `1×1`; the entropy data is walked in T.81 §A.2.3
/// interleaved-MCU order (luma's `H_1 × V_1` block, then one Cb sample, then
/// one Cr). Each component is modelled independently per §H.1.2 over its own
/// MCU-padded sample grid (its own `Ra` / `Rb` / `Rc` predictor neighbours and
/// its own statistics area), and the §H.1.2.3 `L_Context(Da, Db)` conditioning
/// reads the differences from a full per-component **difference grid** indexed
/// by absolute grid coordinate — because the §A.2.3 walk does not visit a
/// component's samples in plain raster order, a sliding two-row window would
/// mis-address the `Db` (above) neighbour. The grids are padded to a whole
/// number of MCUs and cropped to each component's true extent on output
/// (§A.2.4). Precision is fixed at `P = 8`.
#[allow(clippy::too_many_arguments)]
fn decode_lossless_arith_scan_subsampled(
    state: &JpegState,
    sos: &SosInfo,
    scan: &[u8],
    predictor: u8,
    pt: u32,
    width: usize,
    height: usize,
    h_factors: &[usize],
    v_factors: &[usize],
    h_max: usize,
    v_max: usize,
) -> Result<JpegImage> {
    let nc = sos.components.len();

    // Statistics areas are bound to the DC table destinations (§B.2.3):
    // scan components naming the same Td share one area (`dest[ci]`), and
    // the L / U conditioning bounds come from the DAC entry of that
    // destination (§H.1.2.3.3; defaults L=0, U=1).
    let mut stats = arith_lossless_areas(state);
    let dest: Vec<usize> = sos
        .components
        .iter()
        .map(|sc| sc.dc_table as usize)
        .collect();

    let sample_bits = 8u32 - pt;
    let sample_mask: u32 = (1u32 << sample_bits) - 1;
    let origin: u32 = 1u32 << (sample_bits - 1);

    // Per-component MCU-padded sample grids and their true (un-padded) extent.
    let mcus_x = width.div_ceil(h_max);
    let mcus_y = height.div_ceil(v_max);
    let comp_w: Vec<usize> = h_factors.iter().map(|&hf| mcus_x * hf).collect();
    let comp_h: Vec<usize> = v_factors.iter().map(|&vf| mcus_y * vf).collect();

    let mut samples: Vec<Vec<u32>> = (0..nc)
        .map(|ci| vec![0u32; comp_w[ci] * comp_h[ci]])
        .collect();
    // Full per-component difference grid for the §H.1.2.3 conditioning.
    let mut diff_grid: Vec<Vec<i32>> = (0..nc)
        .map(|ci| vec![0i32; comp_w[ci] * comp_h[ci]])
        .collect();

    let mut scan_pos = 0usize;
    let mut decoder = ArithDecoder::new(scan);
    let mut mcus_since_restart: u32 = 0;
    let mut reset_pred = true; // true at scan start and after each RSTn
    let mut first_row: Vec<usize> = vec![0usize; nc]; // first grid row of the current interval

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            if state.restart_interval != 0
                && mcus_since_restart != 0
                && mcus_since_restart.is_multiple_of(state.restart_interval as u32)
            {
                scan_pos = locate_next_marker_after(scan, scan_pos).ok_or_else(|| {
                    Error::invalid("lossless arith: missing restart marker mid-scan")
                })?;
                for s in stats.iter_mut() {
                    s.reset();
                }
                for g in diff_grid.iter_mut() {
                    g.fill(0);
                }
                decoder = ArithDecoder::new(&scan[scan_pos..]);
                reset_pred = true;
                for ci in 0..nc {
                    first_row[ci] = my * v_factors[ci];
                }
            }

            for ci in 0..nc {
                let gw = comp_w[ci];
                let hf = h_factors[ci];
                let vf = v_factors[ci];
                for sy in 0..vf {
                    for sx in 0..hf {
                        let gx = mx * hf + sx;
                        let gy = my * vf + sy;
                        let plane = &samples[ci];
                        let pred: u32 = if reset_pred && gx == 0 && gy == first_row[ci] {
                            origin
                        } else if gy == first_row[ci] {
                            // First grid line of the scan / interval uses Ra.
                            plane[gy * gw + gx - 1]
                        } else if gx == 0 {
                            plane[(gy - 1) * gw + gx]
                        } else {
                            let ra = plane[gy * gw + gx - 1];
                            let rb = plane[(gy - 1) * gw + gx];
                            let rc = plane[(gy - 1) * gw + gx - 1];
                            match predictor {
                                1 => ra,
                                2 => rb,
                                3 => rc,
                                4 => ra.wrapping_add(rb).wrapping_sub(rc),
                                5 => ra.wrapping_add(rb.wrapping_sub(rc) >> 1),
                                6 => rb.wrapping_add(ra.wrapping_sub(rc) >> 1),
                                7 => (ra.wrapping_add(rb)) >> 1,
                                _ => unreachable!(),
                            }
                        };

                        let dg = &diff_grid[ci];
                        let da = if gx == 0 { 0 } else { dg[gy * gw + gx - 1] };
                        let db = if gy == 0 { 0 } else { dg[(gy - 1) * gw + gx] };
                        let diff =
                            arith_decode_lossless_diff(&mut decoder, &mut stats[dest[ci]], da, db)?;
                        diff_grid[ci][gy * gw + gx] = diff;

                        let sv = ((pred as i32).wrapping_add(diff) as u32) & sample_mask;
                        samples[ci][gy * gw + gx] = sv;
                    }
                }
            }
            reset_pred = false;
            mcus_since_restart += 1;
        }
    }

    let sof = state
        .sof
        .as_ref()
        .ok_or_else(|| Error::invalid("SOS before SOF"))?;
    shape_lossless_yuv_frame(sof, &samples, &comp_w, width, height, pt)
}

#[cfg(all(test, feature = "registry"))]
mod prog_tests {
    use super::*;
    use crate::jpeg::huffman::{HuffTable, STD_DC_LUMA_BITS, STD_DC_LUMA_VALS};
    use crate::jpeg::parser::SofComponent;

    fn make_state(progressive: bool, width: u16, height: u16) -> JpegState {
        let mut s = JpegState::new();
        s.sof = Some(SofInfo {
            precision: 8,
            height,
            width,
            components: vec![SofComponent {
                id: 1,
                h_factor: 1,
                v_factor: 1,
                qt_id: 0,
            }],
        });
        s.progressive = progressive;
        s.quant[0] = Some(QuantTable { values: [1u16; 64] });
        s.dc_huff[0] = Some(HuffTable::build(&STD_DC_LUMA_BITS, &STD_DC_LUMA_VALS).unwrap());
        s
    }

    /// `init_coef_buffers` should size the accumulator to the MCU grid.
    #[test]
    fn accumulator_sizes() {
        let sof = SofInfo {
            precision: 8,
            height: 16,
            width: 16,
            components: vec![
                SofComponent {
                    id: 1,
                    h_factor: 2,
                    v_factor: 2,
                    qt_id: 0,
                },
                SofComponent {
                    id: 2,
                    h_factor: 1,
                    v_factor: 1,
                    qt_id: 1,
                },
                SofComponent {
                    id: 3,
                    h_factor: 1,
                    v_factor: 1,
                    qt_id: 1,
                },
            ],
        };
        let coefs = init_coef_buffers(&sof).unwrap();
        // 16x16 image, h_max=v_max=2 → 1 MCU. Y is 2x2 blocks, chroma is 1.
        assert_eq!(coefs[0].len(), 4);
        assert_eq!(coefs[1].len(), 1);
        assert_eq!(coefs[2].len(), 1);
        for blk in &coefs[0] {
            assert!(blk.iter().all(|&v| v == 0));
        }
    }

    /// Synthesize a DC-first scan buffer for a single-component 8×8 image
    /// with DC diff = 5 and feed it through `prog_decode_dc`. `Al = 2`, so
    /// the stored coefficient should be `5 << 2 = 20`.
    #[test]
    fn dc_first_pass_shifts_by_al() {
        let t = HuffTable::build(&STD_DC_LUMA_BITS, &STD_DC_LUMA_VALS).unwrap();
        // Emit category=3 (encoded with Huffman) followed by 3-bit value 0b101 (=5).
        // Category=3 in the standard luma DC table: (per Annex K) the code for
        // symbol 3 is "100" (3 bits).
        let code = t.encode[3];
        let mut bw = ProgTestBitWriter::new();
        bw.put(code.code as u32, code.len as u32);
        bw.put(0b101, 3);
        let buf = bw.finish();

        let mut br = BitReader::new(&buf);
        let mut prev_dc = 0i32;
        let mut block = [0i32; 64];
        prog_decode_dc(&mut br, &t, &mut prev_dc, &mut block, 0, 2, false).unwrap();
        assert_eq!(prev_dc, 5);
        assert_eq!(block[0], 20);
    }

    /// Differential progressive (SOF6, §J.2.3.1): the DC-first pass decodes
    /// the DC coefficient directly, without inter-block prediction. With a
    /// pre-seeded `prev_dc`, the differential path must IGNORE it (store
    /// `diff << Al`) where the non-differential path would add it.
    #[test]
    fn dc_first_pass_differential_ignores_prediction() {
        let t = HuffTable::build(&STD_DC_LUMA_BITS, &STD_DC_LUMA_VALS).unwrap();
        // category=3 then value 5 (same buffer as the prediction test).
        let code = t.encode[3];
        let mut bw = ProgTestBitWriter::new();
        bw.put(code.code as u32, code.len as u32);
        bw.put(0b101, 3);
        let buf = bw.finish();

        let mut br = BitReader::new(&buf);
        // Seed prev_dc with a non-zero value the differential path must not use.
        let mut prev_dc = 99i32;
        let mut block = [0i32; 64];
        prog_decode_dc(&mut br, &t, &mut prev_dc, &mut block, 0, 0, true).unwrap();
        // Direct decode: block[0] = 5 << 0 = 5, prev_dc untouched (no
        // prediction accumulation).
        assert_eq!(block[0], 5);
        assert_eq!(prev_dc, 99);
    }

    /// DC refinement (Ah>0) just appends a single bit at position `Al`.
    #[test]
    fn dc_refine_appends_bit() {
        // Build a buffer with a single `1` bit MSB-aligned.
        let mut bw = ProgTestBitWriter::new();
        bw.put(1, 1);
        let buf = bw.finish();

        let t = HuffTable::build(&STD_DC_LUMA_BITS, &STD_DC_LUMA_VALS).unwrap();
        let mut br = BitReader::new(&buf);
        let mut prev_dc = 0i32;
        let mut block = [0i32; 64];
        block[0] = 0b1000;
        prog_decode_dc(&mut br, &t, &mut prev_dc, &mut block, 1, 0, false).unwrap();
        assert_eq!(block[0], 0b1001);
    }

    /// `make_state` is currently used only by the test below.
    #[test]
    fn state_helper_is_coherent() {
        let s = make_state(true, 8, 8);
        assert!(s.progressive);
        assert!(s.sof.is_some());
    }

    // ---- tiny bit-stream writer (MSB first, byte-stuffing for 0xFF) --------

    struct ProgTestBitWriter {
        out: Vec<u8>,
        bits: u32,
        nbits: u32,
    }

    impl ProgTestBitWriter {
        fn new() -> Self {
            Self {
                out: Vec::new(),
                bits: 0,
                nbits: 0,
            }
        }
        fn put(&mut self, val: u32, n: u32) {
            self.bits = (self.bits << n) | (val & ((1u32 << n) - 1));
            self.nbits += n;
            while self.nbits >= 8 {
                self.nbits -= 8;
                let b = ((self.bits >> self.nbits) & 0xFF) as u8;
                self.out.push(b);
                if b == 0xFF {
                    self.out.push(0x00);
                }
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.nbits > 0 {
                let pad = 8 - self.nbits;
                let b = (((self.bits << pad) | ((1u32 << pad) - 1)) & 0xFF) as u8;
                self.out.push(b);
                if b == 0xFF {
                    self.out.push(0x00);
                }
            }
            self.out
        }
    }

    /// The extent a sequential block reports is that of its last non-zero
    /// coefficient, whatever runs of zeros follow it.
    #[test]
    fn sequential_block_reports_its_last_coefficient() {
        use crate::jpeg::huffman::{
            STD_AC_LUMA_BITS, STD_AC_LUMA_VALS, STD_DC_LUMA_BITS, STD_DC_LUMA_VALS,
        };
        let dc = HuffTable::build(&STD_DC_LUMA_BITS, &STD_DC_LUMA_VALS).unwrap();
        let ac = HuffTable::build(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS).unwrap();
        // (run, size) symbols after a zero DC difference; every placed
        // coefficient is +1. `None`: the block fills up to position 63
        // and takes no end-of-block.
        let cases: &[(&[u8], bool, usize)] = &[
            (&[], true, 0),
            (&[0xF0], true, 0),
            (&[0xF0, 0xF0, 0xF0], true, 0),
            (&[0x01], true, 1),
            (&[0x01, 0xF0, 0xF0], true, 1),
            (&[0x31, 0x01, 0xF0], true, 5),
            (&[0xF0, 0xF0, 0xF0, 0xE1], false, 63),
            (&[0xF0, 0xF0, 0xF0, 0xD1], true, 62),
            (&[0xF0, 0xF0, 0xF0, 0xD1, 0x01], false, 63),
        ];
        for &(symbols, eob, last) in cases {
            let mut bw = ProgTestBitWriter::new();
            let z = dc.encode[0x00];
            bw.put(z.code as u32, z.len as u32);
            for &sym in symbols {
                let c = ac.encode[sym as usize];
                bw.put(c.code as u32, c.len as u32);
                if sym & 0x0F != 0 {
                    bw.put(1, 1);
                }
            }
            if eob {
                let c = ac.encode[0x00];
                bw.put(c.code as u32, c.len as u32);
            }
            let buf = bw.finish();
            let mut br = BitReader::new(&buf);
            let (mut block, mut pred) = ([0i32; 64], 0);
            let extent = decode_block(&mut br, &dc, &ac, &mut pred, &mut block).unwrap();
            let seen = (0..64).rev().find(|&k| block[ZIGZAG[k]] != 0).unwrap_or(0);
            assert_eq!(seen, last, "{symbols:02X?}");
            assert_eq!(extent, ZIGZAG_EXTENT_UP_TO[last], "{symbols:02X?}");
            assert_eq!(extent_of(&block) & !extent, 0, "{symbols:02X?}");
        }
    }

    /// Where a reader stands in its stream, however the bits are split
    /// between the buffer and the bytes not yet loaded: its flags and
    /// the bits it goes on to deliver (up to the first padded read, a
    /// read error or 300 bits).
    fn reader_position(br: &BitReader<'_>) -> (Option<u8>, bool, Vec<u8>) {
        let mut rest = BitReader {
            buf: br.buf,
            pos: br.pos,
            bits: br.bits,
            nbits: br.nbits,
            saw_rst: br.saw_rst,
            padded: br.padded,
        };
        let mut bits = Vec::new();
        while bits.len() < 300 && !rest.padded {
            match rest.get_bit() {
                Ok(b) => bits.push(b as u8),
                Err(_) => {
                    bits.push(2);
                    break;
                }
            }
        }
        bits.push(3 + u8::from(rest.saw_rst.is_some()));
        (br.saw_rst, br.padded, bits)
    }

    /// Bytes for the differential tests: random data of mixed density
    /// with stuffed `0xFF 0x00` pairs, fill bytes, restart markers and
    /// other markers sprinkled in.
    fn hostile_stream(rnd: &mut impl FnMut() -> u32, trial: u32) -> Vec<u8> {
        let len = 1 + (rnd() % 96) as usize;
        let mut buf = Vec::with_capacity(len + 8);
        while buf.len() < len {
            let b = match trial % 4 {
                0 => rnd() as u8,
                1 => rnd() as u8 & 0x3F,
                2 => (rnd() & rnd()) as u8,
                _ => (rnd() | rnd()) as u8,
            };
            match rnd() % 64 {
                0 => buf.extend_from_slice(&[0xFF, 0x00]),
                1 if trial.is_multiple_of(3) => {
                    buf.extend_from_slice(&[0xFF, 0xD0 + (rnd() % 8) as u8])
                }
                2 if trial.is_multiple_of(5) => buf.extend_from_slice(&[0xFF, 0xFF, 0x00]),
                3 if trial.is_multiple_of(7) => buf.extend_from_slice(&[0xFF, 0xD9]),
                4 if trial.is_multiple_of(11) => buf.push(0xFF),
                _ => buf.push(b),
            }
        }
        buf
    }

    #[test]
    fn sequential_block_matches_the_checked_steps() {
        use crate::jpeg::huffman::{
            STD_AC_CHROMA_BITS, STD_AC_CHROMA_VALS, STD_AC_LUMA_BITS, STD_AC_LUMA_VALS,
            STD_DC_LUMA_BITS, STD_DC_LUMA_VALS,
        };
        let dc = HuffTable::build(&STD_DC_LUMA_BITS, &STD_DC_LUMA_VALS).unwrap();
        // A DC table with categories up to 15 and symbols no frame uses.
        let mut wide_bits = [0u8; 16];
        wide_bits[3] = 12;
        wide_bits[7] = 6;
        let wide_vals: Vec<u8> = (0u8..16).chain([0x10, 0x1F]).collect();
        let dc_wide = HuffTable::build(&wide_bits, &wide_vals).unwrap();
        let acs = [
            HuffTable::build(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS).unwrap(),
            HuffTable::build(&STD_AC_CHROMA_BITS, &STD_AC_CHROMA_VALS).unwrap(),
            // An incomplete code: some bit patterns match nothing.
            HuffTable::build(
                &[0, 1, 2, 0, 3, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 4],
                &[
                    0x01, 0x00, 0x02, 0x11, 0xF0, 0x03, 0x21, 0x0F, 0x1A, 0x33, 0xE1, 0x7C, 0x04,
                    0x51, 0xFF,
                ],
            )
            .unwrap(),
        ];
        let mut seed = 0x51ED_270Bu32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let (mut oks, mut errs) = (0u32, 0u32);
        for trial in 0..60_000u32 {
            let buf = hostile_stream(&mut rnd, trial);
            let dc = if trial % 6 == 5 { &dc_wide } else { &dc };
            let ac = &acs[(trial % 3) as usize];
            let mut ra = BitReader::new(&buf);
            let mut rb = BitReader::new(&buf);
            let (mut pa, mut pb) = (0i32, 0i32);
            // Several blocks per stream, into blocks that already hold
            // coefficients every other trial (a repeated scan).
            let (mut a, mut b) = ([0i32; 64], [0i32; 64]);
            for blk in 0..6 {
                if trial.is_multiple_of(2) {
                    a = [0; 64];
                    b = [0; 64];
                }
                let x = decode_block(&mut ra, dc, ac, &mut pa, &mut a);
                let y = decode_block_reference(&mut rb, dc, ac, &mut pb, &mut b);
                let tag = format!("trial {trial} block {blk}: {buf:02X?}");
                assert_eq!(x.is_ok(), y.is_ok(), "{tag}");
                assert_eq!(a, b, "{tag}");
                assert_eq!(pa, pb, "{tag}");
                if let (Ok(x), Ok(y)) = (&x, &y) {
                    if trial.is_multiple_of(2) {
                        assert_eq!(x, y, "{tag}");
                    }
                    assert_eq!(reader_position(&ra), reader_position(&rb), "{tag}");
                    oks += 1;
                } else {
                    errs += 1;
                    break;
                }
            }
        }
        assert!(oks > 20_000 && errs > 2_000, "{oks} ok / {errs} err");
    }

    /// First-pass AC decode with an explicit stream: symbol (r=0,s=1) + sign
    /// bit 1, then EOB (r=0,s=0) → one nonzero coefficient at `k=1`.
    #[test]
    fn ac_first_single_coef_then_eob() {
        use crate::jpeg::huffman::{STD_AC_LUMA_BITS, STD_AC_LUMA_VALS};
        let ac = HuffTable::build(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS).unwrap();
        let mut bw = ProgTestBitWriter::new();
        // Symbol 0x01 (r=0, s=1) encoded.
        let c = ac.encode[0x01];
        bw.put(c.code as u32, c.len as u32);
        bw.put(1, 1); // coefficient value = +1
        // EOB (r=0, s=0) → symbol 0x00.
        let c0 = ac.encode[0x00];
        bw.put(c0.code as u32, c0.len as u32);
        let buf = bw.finish();

        let mut br = BitReader::new(&buf);
        let mut block = [0i32; 64];
        let mut eob = 0u32;
        let mut nz = 0u64;
        prog_decode_ac_first(&mut br, &ac, &mut block, &mut nz, 1, 63, 0, &mut eob).unwrap();
        // Coefficient at zigzag k=1 → natural position ZIGZAG[1] = 1.
        assert_eq!(block[ZIGZAG[1]], 1);
        assert_eq!(nz, 1 << 1);
        for i in 0..64 {
            if i != ZIGZAG[1] {
                assert_eq!(block[i], 0, "unexpected nonzero at {i}");
            }
        }
    }

    /// `prog_decode_ac_first` with Al=2 must left-shift the decoded value.
    #[test]
    fn ac_first_pass_shifts_by_al() {
        use crate::jpeg::huffman::{STD_AC_LUMA_BITS, STD_AC_LUMA_VALS};
        let ac = HuffTable::build(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS).unwrap();
        let mut bw = ProgTestBitWriter::new();
        let c = ac.encode[0x01];
        bw.put(c.code as u32, c.len as u32);
        bw.put(1, 1); // +1
        let c0 = ac.encode[0x00];
        bw.put(c0.code as u32, c0.len as u32);
        let buf = bw.finish();

        let mut br = BitReader::new(&buf);
        let mut block = [0i32; 64];
        let mut eob = 0u32;
        prog_decode_ac_first(&mut br, &ac, &mut block, &mut 0, 1, 63, 2, &mut eob).unwrap();
        assert_eq!(block[ZIGZAG[1]], 4); // 1 << 2
    }

    /// Refinement of an already-nonzero coefficient must add one correction
    /// bit at position `Al`.
    /// The mask-driven refinement against the position-by-position
    /// oracle on random blocks and random bit streams (valid or not):
    /// same result, same block, same EOB run, same reader state.
    #[test]
    fn ac_refine_matches_the_positionwise_oracle() {
        use crate::jpeg::huffman::{STD_AC_LUMA_BITS, STD_AC_LUMA_VALS};
        let ac = HuffTable::build(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS).unwrap();
        let mut seed = 0x2545_F491u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let (mut oks, mut errs) = (0, 0);
        for trial in 0..60_000u32 {
            let al = (rnd() % 4) as u8;
            let ss = 1 + (rnd() % 63) as usize;
            let se = if rnd() % 3 == 0 {
                63
            } else {
                ss + (rnd() as usize % (64 - ss))
            };
            let density = rnd() % 5;
            let mut block = [0i32; 64];
            for c in block.iter_mut() {
                if rnd() % 5 < density {
                    *c = ((rnd() % 31) as i32 - 15) << (al + (rnd() % 2) as u8);
                }
            }
            // Mostly short codes (EOB / small runs) so many trials decode
            // cleanly; some all-random streams for the error paths.
            // Short streams end inside the block; long ones leave whole
            // words ahead of the reader; every seventh has stuffed
            // bytes and markers in it.
            let len = 1 + (rnd() % if trial.is_multiple_of(2) { 24 } else { 120 }) as usize;
            let mut buf: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
            if trial % 4 != 0 {
                for b in buf.iter_mut() {
                    *b &= 0x7F;
                }
            }
            if trial % 7 == 3 {
                buf = hostile_stream(&mut rnd, trial);
            }
            let eob0 = [0u32, 0, 0, 1, 5][(rnd() % 5) as usize];
            let (mut a, mut b) = (block, block);
            let (mut ea, mut eb) = (eob0, eob0);
            let mut ra = BitReader::new(&buf);
            let mut rb = BitReader::new(&buf);
            // The running mask covers the AC positions (a DC scan does
            // not maintain bit 0).
            let ac_mask = |blk: &[i32; 64]| zigzag_nonzero_mask(blk) & !1;
            let mut nz = ac_mask(&a);
            // The same block three times over (as three blocks of a
            // scan would follow one another in the stream).
            for visit in 0..3 {
                let x = prog_decode_ac_refine(&mut ra, &ac, &mut a, &mut nz, ss, se, al, &mut ea);
                let y = prog_decode_ac_refine_reference(&mut rb, &ac, &mut b, ss, se, al, &mut eb);
                let tag = format!("trial {trial}.{visit}: ss {ss} se {se} al {al} eob {eob0}");
                assert_eq!(x.is_ok(), y.is_ok(), "{tag}");
                assert_eq!(a, b, "{tag}");
                assert_eq!(ea, eb, "{tag}");
                if x.is_err() {
                    errs += 1;
                    break;
                }
                assert_eq!(nz, ac_mask(&a), "{tag}: running mask");
                assert_eq!(reader_position(&ra), reader_position(&rb), "{tag}");
                oks += 1;
            }
        }
        assert!(oks > 5_000 && errs > 500, "{oks} ok / {errs} err");
    }

    #[test]
    fn zigzag_mask_marks_exactly_the_nonzero_positions() {
        let mut block = [0i32; 64];
        assert_eq!(zigzag_nonzero_mask(&block), 0);
        for k in 0..64 {
            block[ZIGZAG[k]] = if k % 2 == 0 { -3 } else { 1 << 20 };
            assert_eq!(zigzag_nonzero_mask(&block), u64::MAX >> (63 - k), "{k}");
        }
        for k in 0..64 {
            let mut one = [0i32; 64];
            one[ZIGZAG[k]] = i32::MIN;
            assert_eq!(zigzag_nonzero_mask(&one), 1 << k);
        }
    }

    #[test]
    fn ac_refine_extends_existing_coef() {
        use crate::jpeg::huffman::{STD_AC_LUMA_BITS, STD_AC_LUMA_VALS};
        let ac = HuffTable::build(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS).unwrap();
        // Refinement stream: EOBn with r=0, s=0 → EOB for just this block,
        // but we also need to feed refinement bits for existing nonzeros
        // beforehand. Simplest is: EOBn r=0 (eob_run = 1), which sets up the
        // "refine remaining non-zeros" tail in the same call.
        let mut bw = ProgTestBitWriter::new();
        // Symbol 0x00: r=0, s=0 → EOB0: eob_run = 1. Then refinement tail
        // will consume one bit per existing nonzero in [ss..=se]. Block has
        // one existing nonzero at k=1; give it a `1` refinement bit.
        let c0 = ac.encode[0x00];
        bw.put(c0.code as u32, c0.len as u32);
        bw.put(1, 1); // refine bit for the existing coefficient
        let buf = bw.finish();

        let mut br = BitReader::new(&buf);
        let mut block = [0i32; 64];
        block[ZIGZAG[1]] = 4; // existing coef = +4 (from Al=2 first pass)
        let mut eob = 0u32;
        let mut nz = zigzag_nonzero_mask(&block);
        prog_decode_ac_refine(&mut br, &ac, &mut block, &mut nz, 1, 63, 1, &mut eob).unwrap();
        // 4 (binary 0b100) + 0b10 (1 << Al=1) = 0b110 = 6.
        assert_eq!(block[ZIGZAG[1]], 6);
    }
}

#[cfg(test)]
mod tail_skip_test {
    use crate::encoder::{
        encode_lossless_arith_jpeg_grayscale_with_opts, encode_lossless_arith_jpeg_rgb,
    };
    use std::cell::Cell;

    thread_local! {
        /// Decode the tail of an ended code string decision by decision.
        pub(super) static DISABLED: Cell<bool> = const { Cell::new(false) };
        /// Scans that switched to the table with lines still to come.
        pub(super) static TAKEN: Cell<u32> = const { Cell::new(0) };
    }

    /// The decoded planes, or `None` for a refused stream.
    type Planes = Option<Vec<Vec<u8>>>;

    fn both(stream: &[u8]) -> (Planes, Planes) {
        let run = |off: bool| {
            DISABLED.with(|d| d.set(off));
            let r = super::decode_planes(stream);
            DISABLED.with(|d| d.set(false));
            r.ok()
                .map(|i| i.planes.into_iter().map(|p| p.data).collect())
        };
        (run(false), run(true))
    }

    /// Overwrite the frame header's `Y` and `X`.
    fn resize(stream: &mut [u8], w: u16, h: u16) {
        let i = stream.windows(2).position(|m| m == [0xFF, 0xCB]).unwrap();
        stream[i + 5..i + 7].copy_from_slice(&h.to_be_bytes());
        stream[i + 7..i + 9].copy_from_slice(&w.to_be_bytes());
    }

    /// Hierarchical arithmetic lossless sequences: the differential
    /// frames (no prediction, §J.2.3.2) go through the same scan decoder.
    /// Flat and ramp pictures leave every frame after the first with an
    /// all-zero or constant tail.
    #[test]
    fn settled_tail_in_differential_frames() {
        use crate::encoder::encode_hierarchical_lossless_arith_jpeg_grayscale;
        let mut seed = 0x1B87_3593u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        TAKEN.with(|n| n.set(0));
        let mut decoded = 0;
        for trial in 0..300 {
            let (w, h) = (8 * (1 + rnd() % 6), 8 * (1 + rnd() % 6));
            let style = trial % 4;
            let base = rnd() as u8;
            let px: Vec<u8> = (0..w * h)
                .map(|i| match style {
                    0 => base,
                    1 => (i % w) as u8,
                    2 if i / w < h / 3 => rnd() as u8,
                    2 => base,
                    _ => rnd() as u8,
                })
                .collect();
            let levels = 2 + (rnd() % 2) as u8;
            let predictor = 1 + (rnd() % 7) as u8;
            let Ok(mut stream) = encode_hierarchical_lossless_arith_jpeg_grayscale(
                w, h, &px, w as usize, 8, predictor, levels,
            ) else {
                continue;
            };
            // As written, and with noise in the last bytes of the
            // sequence (the final differential frame's code string).
            if trial % 3 == 2 {
                let n = stream.len();
                for b in stream[n - 6..n - 2].iter_mut() {
                    *b = (rnd() % 251) as u8;
                }
            }
            let (fast, plain) = both(&stream);
            assert_eq!(fast, plain, "trial {trial}: {w}x{h} levels {levels}");
            decoded += usize::from(fast.is_some());
        }
        let taken = TAKEN.with(|n| n.get());
        assert!(
            decoded > 150 && taken > 100,
            "{decoded} decoded, table used {taken} times"
        );
    }

    #[test]
    fn settled_tail_is_the_decision_by_decision_decode() {
        let mut seed = 0x7F4A_7C15u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let (mut skipped_same, mut cases) = (0, 0);
        TAKEN.with(|n| n.set(0));
        for trial in 0..3000 {
            let (w, h) = (1 + rnd() % 24, 1 + rnd() % 24);
            let w = if trial % 17 == 0 { 1 + rnd() % 2 } else { w };
            let predictor = 1 + (rnd() % 7) as u8;
            let precision = [8u8, 8, 12, 16][(rnd() % 4) as usize];
            // Flat, banded and noisy content (flat tails end the code
            // string early; noise keeps it alive).
            let style = rnd() % 6;
            let n = (w * h) as usize;
            let bytes = if precision > 8 { 2 } else { 1 };
            let mut px = vec![0u8; n * bytes];
            let base = rnd() as u8;
            for (i, s) in px.chunks_exact_mut(bytes).enumerate() {
                let row = i / w as usize;
                let col = i % w as usize;
                let v = match style {
                    0 => base,
                    1 if row < h as usize / 2 => rnd() as u8,
                    1 => base,
                    // Ramps along either axis and both: constant
                    // non-zero differences.
                    2 => (col * 3) as u8,
                    3 => (row * 5) as u8,
                    4 => (col * 2 + row * 7) as u8,
                    _ => rnd() as u8,
                };
                s[0] = v;
            }
            let mut stream = if trial % 3 == 0 && precision == 8 {
                let planes = [&px[..], &px[..], &px[..]];
                let strides = [w as usize; 3];
                encode_lossless_arith_jpeg_rgb(w, h, planes, strides, 8, predictor).unwrap()
            } else {
                let pt = if trial % 5 == 0 { 1 } else { 0 };
                encode_lossless_arith_jpeg_grayscale_with_opts(
                    w,
                    h,
                    &px,
                    w as usize * bytes,
                    precision,
                    predictor,
                    0,
                    pt,
                )
                .unwrap()
            };
            // As written; with a taller / wider frame declared over the
            // same code string; cut short; with the entropy bytes
            // replaced by noise or zeros.
            let sos = stream.windows(2).rposition(|m| m == [0xFF, 0xDA]).unwrap();
            let data = sos + 2 + u16::from_be_bytes([stream[sos + 2], stream[sos + 3]]) as usize;
            match trial % 6 {
                1 => resize(&mut stream, w as u16 + (rnd() % 40) as u16, h as u16 + 60),
                2 => {
                    let keep = data + rnd() as usize % (stream.len() - data).max(1);
                    stream.truncate(keep);
                    resize(&mut stream, w as u16, h as u16 + (rnd() % 90) as u16);
                }
                3 => {
                    for b in stream[data..].iter_mut() {
                        *b = (rnd() % 251) as u8;
                    }
                    resize(&mut stream, 40, 200);
                }
                4 => {
                    for b in stream[data..].iter_mut() {
                        *b = 0;
                    }
                    resize(&mut stream, 33, 77);
                }
                _ => {}
            }
            // Any conditioning bounds (the decode is then of a different
            // picture, by both routes).
            if trial % 7 == 3 {
                let u = (rnd() % 16) as u8;
                let l = (rnd() % (u as u32 + 1)) as u8;
                let sos = stream.windows(2).rposition(|m| m == [0xFF, 0xDA]).unwrap();
                let dac = [0xFF, 0xCC, 0x00, 0x04, 0x00, l | (u << 4)];
                stream.splice(sos..sos, dac);
            }
            let (fast, plain) = both(&stream);
            assert_eq!(
                fast, plain,
                "trial {trial}: {w}x{h} P{precision} Ss{predictor}"
            );
            cases += 1;
            skipped_same += usize::from(fast.is_some());
        }
        assert!(
            skipped_same > cases / 2,
            "{skipped_same} of {cases} decoded"
        );
        // (The fast route runs first in `both`, so each stream counts
        // at most once per scan.)
        let taken = TAKEN.with(|n| n.get());
        assert!(
            taken > cases as u32 / 8,
            "table used in {taken} of {cases} streams"
        );
    }
}

#[cfg(test)]
mod render_tests {
    use super::*;

    /// The block render as one unconditional sequence: dequantise, full
    /// IDCT, level shift, clamp, round.
    fn plain(block: &[i32; 64], q: &[u16; 64]) -> [u8; 64] {
        let mut f: [f32; 64] = std::array::from_fn(|k| block[k] as f32 * q[k] as f32);
        idct8x8(&mut f);
        std::array::from_fn(|k| (f[k] + 128.0).clamp(0.0, 255.0).round() as u8)
    }

    #[test]
    fn extent_driven_render_is_the_plain_render() {
        let mut seed = 0x6C8E_9CF5u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for trial in 0..30_000 {
            let mut q = [0u16; 64];
            for v in q.iter_mut() {
                *v = 1 + (rnd() % if trial % 7 == 0 { 255 } else { 24 }) as u16;
            }
            // A table with zero entries (outside §B.2.4.1) must take the
            // unconditional path.
            if trial % 11 == 0 {
                q[(rnd() % 64) as usize] = 0;
                q[0] = if trial % 22 == 0 { 0 } else { q[0] };
            }
            let qt = QuantTable { values: q };
            let qtf = quant_to_f32(&qt);
            // Blocks ending at a random zig-zag position, DC-only ones
            // (with levels that land on rounding ties) included.
            let last = match trial % 5 {
                0 => 0,
                1 => (rnd() % 6) as usize,
                _ => (rnd() % 64) as usize,
            };
            let mut block = [0i32; 64];
            block[0] = (rnd() % 2049) as i32 - 1024;
            for k in 1..=last {
                if rnd() % 3 != 0 || k == last {
                    let amp = if trial % 13 == 0 { 2047 } else { 40 };
                    block[ZIGZAG[k]] = (rnd() % (2 * amp + 1)) as i32 - amp as i32;
                }
            }
            let want = plain(&block, &q);
            for extent in [ZIGZAG_EXTENT_UP_TO[last], extent_of(&block)] {
                let mut got = [0u8; 64];
                render_block_8bit(
                    &block,
                    extent,
                    &qtf,
                    &qt,
                    IdctMethod::Float,
                    &mut got,
                    8,
                    0,
                    0,
                );
                assert_eq!(got, want, "trial {trial}, last {last}");
            }
        }
    }
}

#[cfg(all(test, feature = "registry"))]
mod non_interleaved_tests {
    use crate::encoder::{encode_jpeg, encode_jpeg_non_interleaved};
    use crate::registry::make_decoder;
    use oxideav_core::{
        CodecId, CodecParameters, Frame, Packet, PixelFormat, TimeBase, VideoFrame, VideoPlane,
    };

    fn make_frame(w: u32, h: u32, pix: PixelFormat) -> VideoFrame {
        let (cw, ch) = match pix {
            PixelFormat::Yuv444P => (w, h),
            PixelFormat::Yuv422P => (w.div_ceil(2), h),
            PixelFormat::Yuv420P => (w.div_ceil(2), h.div_ceil(2)),
            _ => panic!("unsupported"),
        };
        let mut y = vec![0u8; (w * h) as usize];
        for j in 0..h as usize {
            for i in 0..w as usize {
                y[j * w as usize + i] = (((i + j * 3) * 7) % 255) as u8;
            }
        }
        let mut cb = vec![0u8; (cw * ch) as usize];
        let mut cr = vec![0u8; (cw * ch) as usize];
        for j in 0..ch as usize {
            for i in 0..cw as usize {
                cb[j * cw as usize + i] = ((128 + i as i32 / 2) as u8).clamp(0, 255);
                cr[j * cw as usize + i] = ((128 + j as i32 / 2) as u8).clamp(0, 255);
            }
        }
        VideoFrame {
            pts: Some(0),
            planes: vec![
                VideoPlane {
                    stride: w as usize,
                    data: y,
                },
                VideoPlane {
                    stride: cw as usize,
                    data: cb,
                },
                VideoPlane {
                    stride: cw as usize,
                    data: cr,
                },
            ],
        }
    }

    /// A non-interleaved-scan encoding of the same frame must yield the
    /// same decoded pixels as the interleaved encoding, since the scan
    /// ordering only affects how blocks are transported — not the coded
    /// coefficient values.
    fn assert_matches_interleaved(w: u32, h: u32, pix: PixelFormat) {
        let frame = make_frame(w, h, pix);
        let base = encode_jpeg(&frame, w, h, pix, 75).expect("interleaved encode");
        let non =
            encode_jpeg_non_interleaved(&frame, w, h, pix, 75).expect("non-interleaved encode");

        // The non-interleaved stream must contain 3 SOS segments.
        let sos_count = non.windows(2).filter(|w| w == &[0xFF, 0xDA]).count();
        assert_eq!(sos_count, 3, "expected 3 SOS segments");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec_a = make_decoder(&dec_params).unwrap();
        let mut dec_b = make_decoder(&dec_params).unwrap();
        dec_a
            .send_packet(&Packet::new(0, TimeBase::new(1, 30), base))
            .unwrap();
        dec_b
            .send_packet(&Packet::new(0, TimeBase::new(1, 30), non))
            .unwrap();
        let Frame::Video(va) = dec_a.receive_frame().unwrap() else {
            panic!()
        };
        let Frame::Video(vb) = dec_b.receive_frame().unwrap() else {
            panic!()
        };
        assert_eq!(va.planes.len(), vb.planes.len());
        for (pi, (pa, pb)) in va.planes.iter().zip(vb.planes.iter()).enumerate() {
            assert_eq!(
                pa.data, pb.data,
                "plane {pi} mismatch between interleaved and non-interleaved decodes"
            );
        }
    }

    #[test]
    fn non_interleaved_yuv420p_matches_interleaved() {
        assert_matches_interleaved(32, 16, PixelFormat::Yuv420P);
    }

    #[test]
    fn non_interleaved_yuv422p_matches_interleaved() {
        assert_matches_interleaved(24, 24, PixelFormat::Yuv422P);
    }

    #[test]
    fn non_interleaved_yuv444p_matches_interleaved() {
        assert_matches_interleaved(16, 16, PixelFormat::Yuv444P);
    }
}

#[cfg(all(test, feature = "registry"))]
mod cmyk_tests {
    use crate::encoder::{encode_jpeg_cmyk_1111, encode_jpeg_progressive_cmyk_1111};
    use crate::registry::make_decoder;
    use oxideav_core::{CodecId, CodecParameters, Frame, Packet, TimeBase};

    /// PSNR across all bytes of two buffers, treating them as 8-bit samples.
    fn psnr(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut sse: f64 = 0.0;
        for i in 0..a.len() {
            let d = a[i] as f64 - b[i] as f64;
            sse += d * d;
        }
        if sse == 0.0 {
            return 99.0;
        }
        20.0 * (255.0 / (sse / a.len() as f64).sqrt()).log10()
    }

    fn make_cmyk_planes(w: usize, h: usize) -> [Vec<u8>; 4] {
        // Deterministic gradients — one per component — so the roundtrip
        // has enough variation across the plane to catch alignment /
        // upsampling errors, while staying smooth enough to survive
        // Q=85 DCT losses.
        let mut c = vec![0u8; w * h];
        let mut m = vec![0u8; w * h];
        let mut y = vec![0u8; w * h];
        let mut k = vec![0u8; w * h];
        for j in 0..h {
            for i in 0..w {
                c[j * w + i] = ((i * 255 / w.max(1)) as u32).min(255) as u8;
                m[j * w + i] = ((j * 255 / h.max(1)) as u32).min(255) as u8;
                y[j * w + i] = (((i + j) * 255 / (w + h).max(1)) as u32).min(255) as u8;
                k[j * w + i] = ((((i ^ j) * 7) & 0xFF) as u8) / 2;
            }
        }
        [c, m, y, k]
    }

    /// Decoder should output a `Cmyk` frame for a 4-component JPEG and,
    /// with no APP14 marker, pass samples through unchanged (up to DCT
    /// quantisation noise).
    #[test]
    fn cmyk_plain_roundtrip() {
        let w = 32u32;
        let h = 16u32;
        let planes = make_cmyk_planes(w as usize, h as usize);
        let refs: [&[u8]; 4] = [&planes[0], &planes[1], &planes[2], &planes[3]];
        let strides = [w as usize; 4];
        let data =
            encode_jpeg_cmyk_1111(w, h, &refs, &strides, 90, None).expect("encode plain CMYK");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!()
        };
        assert_eq!(v.planes.len(), 1);
        assert_eq!(v.planes[0].stride, (w * 4) as usize);

        // Unpack each component out of the packed plane and compare to
        // the source. PSNR threshold is set to a realistic roundtrip
        // target for Q=90.
        for (ci, src) in planes.iter().enumerate() {
            let mut got = Vec::with_capacity(src.len());
            for j in 0..h as usize {
                for i in 0..w as usize {
                    got.push(v.planes[0].data[j * v.planes[0].stride + i * 4 + ci]);
                }
            }
            let p = psnr(src, &got);
            assert!(p >= 30.0, "component {ci} PSNR too low: {p:.2}");
        }
    }

    /// Adobe CMYK (APP14 transform=0) — the encoder inverts samples on the
    /// way out; the decoder must invert them back so downstream bytes
    /// match the original "regular"-convention inputs.
    #[test]
    fn cmyk_adobe_inverted_roundtrip() {
        let w = 16u32;
        let h = 16u32;
        let planes = make_cmyk_planes(w as usize, h as usize);
        let refs: [&[u8]; 4] = [&planes[0], &planes[1], &planes[2], &planes[3]];
        let strides = [w as usize; 4];
        let data =
            encode_jpeg_cmyk_1111(w, h, &refs, &strides, 90, Some(0)).expect("encode Adobe CMYK");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!()
        };

        for (ci, src) in planes.iter().enumerate() {
            let mut got = Vec::with_capacity(src.len());
            for j in 0..h as usize {
                for i in 0..w as usize {
                    got.push(v.planes[0].data[j * v.planes[0].stride + i * 4 + ci]);
                }
            }
            let p = psnr(src, &got);
            assert!(p >= 30.0, "Adobe CMYK component {ci} PSNR too low: {p:.2}");
        }
    }

    /// Adobe YCCK (APP14 transform=2): the encoder stores YCbCr normally
    /// and K inverted. The decoder should undo both the YCbCr→RGB→CMY
    /// transform and the K inversion to recover the original C/M/Y/K
    /// samples (modulo colour-space roundtrip loss for C/M/Y and DCT
    /// loss for K).
    #[test]
    fn ycck_roundtrip_k_plane_matches() {
        let w = 16u32;
        let h = 16u32;
        // For YCCK we interpret the four input planes as (Y, Cb, Cr, K)
        // — the encoder will inject APP14 transform=2 and invert K.
        // We only verify K recovery here: CMY values go through a
        // YCbCr→RGB lossy transform, while K is straightforward.
        let mut yp = vec![0u8; (w * h) as usize];
        let mut cb = vec![128u8; (w * h) as usize];
        let mut cr = vec![128u8; (w * h) as usize];
        let mut k = vec![0u8; (w * h) as usize];
        for j in 0..h as usize {
            for i in 0..w as usize {
                let idx = j * w as usize + i;
                yp[idx] = 128;
                cb[idx] = 128;
                cr[idx] = 128;
                k[idx] = ((i * 255 / (w as usize - 1).max(1)) as u32).min(255) as u8;
            }
        }
        let refs: [&[u8]; 4] = [&yp, &cb, &cr, &k];
        let strides = [w as usize; 4];
        let data = encode_jpeg_cmyk_1111(w, h, &refs, &strides, 90, Some(2)).expect("encode YCCK");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!()
        };

        // YCbCr=(128,128,128) → RGB≈(128,128,128) → CMY≈(127,127,127).
        // That plus the K gradient should produce a recoverable K plane.
        let mut got_k = Vec::with_capacity((w * h) as usize);
        for j in 0..h as usize {
            for i in 0..w as usize {
                got_k.push(v.planes[0].data[j * v.planes[0].stride + i * 4 + 3]);
            }
        }
        let p = psnr(&k, &got_k);
        assert!(p >= 30.0, "YCCK K plane PSNR too low: {p:.2}");
    }

    // ---- Progressive (SOF2) 4-component CMYK / YCCK roundtrip --------
    //
    // T.81 §G.1.1 permits the progressive coding process at every
    // component-count the spec admits (Nf ∈ 1..=4). The decoder was
    // previously rejecting SOF2 with `Nf = 4` even though
    // `decode_progressive_scan` is component-count agnostic
    // (interleaved DC walks every SOS component, AC scans are always
    // non-interleaved per spec), the coefficient accumulator already
    // sizes for 4 components, and `render_from_coefs` already produces
    // a packed `Cmyk` plane for `Nf = 4` honouring the Adobe APP14
    // colour-transform flag. The three tests below mirror the
    // baseline (`encode_jpeg_cmyk_1111`-based) CMYK tests above but
    // route the bitstream through `encode_jpeg_progressive_cmyk_1111`
    // (SOF2 + 9-scan spectral-selection decomposition: 1 interleaved
    // DC + 4×2 per-component AC bands).

    /// Plain CMYK (no APP14): every component should round-trip through
    /// the progressive path at PSNR ≥ 30 dB at Q=90.
    #[test]
    fn cmyk_progressive_plain_roundtrip() {
        let w = 32u32;
        let h = 16u32;
        let planes = make_cmyk_planes(w as usize, h as usize);
        let refs: [&[u8]; 4] = [&planes[0], &planes[1], &planes[2], &planes[3]];
        let strides = [w as usize; 4];
        let data = encode_jpeg_progressive_cmyk_1111(w, h, &refs, &strides, 90, None)
            .expect("encode progressive plain CMYK");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!()
        };
        assert_eq!(v.planes.len(), 1, "expected one packed Cmyk plane");
        assert_eq!(
            v.planes[0].stride,
            (w * 4) as usize,
            "packed Cmyk row stride = 4 × width"
        );

        for (ci, src) in planes.iter().enumerate() {
            let mut got = Vec::with_capacity(src.len());
            for j in 0..h as usize {
                for i in 0..w as usize {
                    got.push(v.planes[0].data[j * v.planes[0].stride + i * 4 + ci]);
                }
            }
            let p = psnr(src, &got);
            assert!(
                p >= 30.0,
                "progressive plain CMYK component {ci} PSNR too low: {p:.2}"
            );
        }
    }

    /// Adobe CMYK (APP14 transform=0) — encoder inverts every component
    /// on the wire, decoder un-inverts on output. Progressive path must
    /// match the baseline path's behaviour byte-for-byte modulo DCT
    /// quantisation noise.
    #[test]
    fn cmyk_progressive_adobe_inverted_roundtrip() {
        let w = 16u32;
        let h = 16u32;
        let planes = make_cmyk_planes(w as usize, h as usize);
        let refs: [&[u8]; 4] = [&planes[0], &planes[1], &planes[2], &planes[3]];
        let strides = [w as usize; 4];
        let data = encode_jpeg_progressive_cmyk_1111(w, h, &refs, &strides, 90, Some(0))
            .expect("encode progressive Adobe CMYK");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!()
        };

        for (ci, src) in planes.iter().enumerate() {
            let mut got = Vec::with_capacity(src.len());
            for j in 0..h as usize {
                for i in 0..w as usize {
                    got.push(v.planes[0].data[j * v.planes[0].stride + i * 4 + ci]);
                }
            }
            let p = psnr(src, &got);
            assert!(
                p >= 30.0,
                "progressive Adobe CMYK component {ci} PSNR too low: {p:.2}"
            );
        }
    }

    /// Adobe YCCK (APP14 transform=2): K plane recovery should mirror
    /// the baseline path. As in the baseline test we only verify K
    /// (C/M/Y go through a lossy YCbCr→RGB round-trip irrelevant to
    /// the scan-decomposition change being tested).
    #[test]
    fn ycck_progressive_k_plane_matches() {
        let w = 16u32;
        let h = 16u32;
        let mut yp = vec![0u8; (w * h) as usize];
        let mut cb = vec![128u8; (w * h) as usize];
        let mut cr = vec![128u8; (w * h) as usize];
        let mut k = vec![0u8; (w * h) as usize];
        for j in 0..h as usize {
            for i in 0..w as usize {
                let idx = j * w as usize + i;
                yp[idx] = 128;
                cb[idx] = 128;
                cr[idx] = 128;
                k[idx] = ((i * 255 / (w as usize - 1).max(1)) as u32).min(255) as u8;
            }
        }
        let refs: [&[u8]; 4] = [&yp, &cb, &cr, &k];
        let strides = [w as usize; 4];
        let data = encode_jpeg_progressive_cmyk_1111(w, h, &refs, &strides, 90, Some(2))
            .expect("encode progressive YCCK");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!()
        };

        let mut got_k = Vec::with_capacity((w * h) as usize);
        for j in 0..h as usize {
            for i in 0..w as usize {
                got_k.push(v.planes[0].data[j * v.planes[0].stride + i * 4 + 3]);
            }
        }
        let p = psnr(&k, &got_k);
        assert!(p >= 30.0, "progressive YCCK K plane PSNR too low: {p:.2}");
    }

    /// SOF2 frames with `Nf = 4` and `P = 12` must still be rejected with
    /// `Unsupported` — the workspace `PixelFormat` enum has no 12-bit
    /// CMYK variant. Encoder helper isn't available for that combo, so
    /// we hand-craft a minimal SOF2 segment with `P = 12, Nf = 4`
    /// preceded by SOI and verify the parser path returns Unsupported
    /// before any scan is read.
    #[test]
    fn cmyk_progressive_p12_rejected() {
        // SOI + SOF2 with P=12, 4 components, each H=V=1, all qt=0.
        // We don't need DQT/DHT/SOS — the SOF2 rejection happens at
        // segment-parse time, before any scan walks.
        let mut data: Vec<u8> = vec![
            0xFF,
            crate::jpeg::markers::SOI,
            // SOF2 segment: marker + length + payload.
            0xFF,
            crate::jpeg::markers::SOF2,
        ];
        // Length = 2 (length itself) + 1 (P) + 2 (Y) + 2 (X) + 1 (Nf) +
        //          4 × 3 (per-component triplet) = 20.
        let length: u16 = 2 + 1 + 2 + 2 + 1 + 4 * 3;
        data.extend_from_slice(&length.to_be_bytes());
        data.push(12); // precision
        data.extend_from_slice(&16u16.to_be_bytes()); // height
        data.extend_from_slice(&16u16.to_be_bytes()); // width
        data.push(4); // Nf
        for id in 1u8..=4 {
            data.push(id);
            data.push(0x11); // H=V=1
            data.push(0); // qt id
        }
        // EOI — give the marker walker something legal to terminate on,
        // although the SOF2 reject should fire before EOI is reached.
        data.push(0xFF);
        data.push(crate::jpeg::markers::EOI);

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(16);
        dec_params.height = Some(16);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let err = dec.receive_frame().expect_err("expected Unsupported");
        assert!(
            matches!(err, oxideav_core::Error::Unsupported(_)),
            "expected Unsupported, got {err:?}"
        );
    }
}

#[cfg(all(test, feature = "registry"))]
mod precision_12_tests {
    use crate::encoder::{
        encode_grayscale_jpeg_12bit, encode_yuv_jpeg_12bit, encode_yuv_jpeg_progressive_12bit,
    };
    use crate::registry::make_decoder;
    use oxideav_core::{CodecId, CodecParameters, Frame, Packet, PixelFormat, TimeBase};

    /// Decoder should accept a 12-bit precision grayscale JPEG and output
    /// `Gray12Le` with 16-bit LE samples. We feed a smooth gradient
    /// centred near 2048 so Huffman categories stay small (we reuse the
    /// 8-bit Annex K Huffman tables).
    #[test]
    fn gray_12bit_roundtrip() {
        let w = 16u32;
        let h = 16u32;
        // Values in [2000, 2100] keep DC/AC categories well under 12.
        let mut samples = vec![0u16; (w * h) as usize];
        for j in 0..h as usize {
            for i in 0..w as usize {
                samples[j * w as usize + i] = 2000 + ((i + j) as u16);
            }
        }
        let stride = w as usize;
        let data =
            encode_grayscale_jpeg_12bit(w, h, &samples, stride, 90).expect("encode 12-bit gray");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!()
        };
        assert_eq!(v.planes.len(), 1);
        assert_eq!(v.planes[0].stride, (w * 2) as usize);

        // Unpack LE u16 samples and check they're within a small tolerance
        // of the originals (DCT + quant at Q=90 introduces a few LSBs of
        // noise).
        let mut got = Vec::with_capacity((w * h) as usize);
        for j in 0..h as usize {
            for i in 0..w as usize {
                let o = j * v.planes[0].stride + i * 2;
                got.push(v.planes[0].data[o] as u16 | ((v.planes[0].data[o + 1] as u16) << 8));
            }
        }
        for (orig, dec) in samples.iter().zip(got.iter()) {
            let diff = (*orig as i32 - *dec as i32).abs();
            assert!(diff < 16, "12-bit roundtrip diff too large: {diff}");
        }
    }

    /// Build a smooth 12-bit YUV test image whose DCT/AC categories stay
    /// well under 11 (so the encoder helper can reuse the 8-bit Annex K
    /// Huffman tables without overflowing). Y / Cb / Cr are gentle
    /// gradients centred near 2048.
    fn build_yuv_12bit(
        w: usize,
        h: usize,
        h_factor: u8,
        v_factor: u8,
    ) -> (Vec<u16>, Vec<u16>, Vec<u16>, usize, usize) {
        let c_w = w.div_ceil(h_factor as usize);
        let c_h = h.div_ceil(v_factor as usize);
        let mut y = vec![0u16; w * h];
        let mut cb = vec![0u16; c_w * c_h];
        let mut cr = vec![0u16; c_w * c_h];
        for j in 0..h {
            for i in 0..w {
                // Luma in [2000..2100].
                y[j * w + i] = 2000 + ((i + j) as u16);
            }
        }
        for j in 0..c_h {
            for i in 0..c_w {
                // Chroma near the 2048 mid-point with a different slope so
                // a wrong plane lookup would be obvious.
                cb[j * c_w + i] = 2040 + ((i ^ j) as u16 & 0x07);
                cr[j * c_w + i] = 2056 + (((i + 2 * j) as u16) & 0x07);
            }
        }
        (y, cb, cr, c_w, c_h)
    }

    fn unpack_le_u16_plane(data: &[u8], stride: usize, w: usize, h: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(w * h);
        for j in 0..h {
            for i in 0..w {
                let o = j * stride + i * 2;
                out.push(data[o] as u16 | ((data[o + 1] as u16) << 8));
            }
        }
        out
    }

    fn assert_plane_close(label: &str, orig: &[u16], dec: &[u16]) {
        assert_eq!(orig.len(), dec.len(), "{label}: length mismatch");
        for (k, (o, d)) in orig.iter().zip(dec.iter()).enumerate() {
            let diff = (*o as i32 - *d as i32).abs();
            assert!(
                diff < 24,
                "{label}: idx {k} diff too large (orig={o} dec={d})"
            );
        }
    }

    fn run_yuv_12bit_roundtrip(
        w: u32,
        h: u32,
        h_factor: u8,
        v_factor: u8,
        expect_pix: PixelFormat,
    ) {
        let (y, cb, cr, c_w, c_h) = build_yuv_12bit(w as usize, h as usize, h_factor, v_factor);
        let data = encode_yuv_jpeg_12bit(w, h, &y, &cb, &cr, h_factor, v_factor, 90)
            .expect("encode 12-bit yuv");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!("decoder did not emit a video frame")
        };
        assert_eq!(v.planes.len(), 3, "expected three planes");
        // Each plane is 16-bit LE, so stride is the plane width × 2.
        assert_eq!(v.planes[0].stride, (w * 2) as usize, "Y stride");
        assert_eq!(v.planes[1].stride, c_w * 2, "Cb stride");
        assert_eq!(v.planes[2].stride, c_w * 2, "Cr stride");

        // The crate-public Frame doesn't carry a pixel-format tag (the
        // shape-only slim VideoFrame), but the per-plane geometry uniquely
        // identifies the format. Use `expect_pix` to size the chroma plane
        // for cross-checks.
        let _ = expect_pix;

        let got_y = unpack_le_u16_plane(
            &v.planes[0].data,
            v.planes[0].stride,
            w as usize,
            h as usize,
        );
        let got_cb = unpack_le_u16_plane(&v.planes[1].data, v.planes[1].stride, c_w, c_h);
        let got_cr = unpack_le_u16_plane(&v.planes[2].data, v.planes[2].stride, c_w, c_h);

        assert_plane_close("Y", &y, &got_y);
        assert_plane_close("Cb", &cb, &got_cb);
        assert_plane_close("Cr", &cr, &got_cr);
    }

    /// 12-bit 4:4:4 YUV (`Yuv444P12Le`) end-to-end roundtrip via the
    /// crate's own encoder helper and the registry-side decoder.
    #[test]
    fn yuv444_12bit_roundtrip() {
        run_yuv_12bit_roundtrip(16, 16, 1, 1, PixelFormat::Yuv444P12Le);
    }

    /// 12-bit 4:2:2 YUV (`Yuv422P12Le`) end-to-end roundtrip.
    #[test]
    fn yuv422_12bit_roundtrip() {
        run_yuv_12bit_roundtrip(16, 16, 2, 1, PixelFormat::Yuv422P12Le);
    }

    /// 12-bit 4:2:0 YUV (`Yuv420P12Le`) is the previously-supported case;
    /// keep it in the new roundtrip-test surface as a regression guard
    /// against the render-path refactor.
    #[test]
    fn yuv420_12bit_roundtrip_via_yuv_helper() {
        run_yuv_12bit_roundtrip(16, 16, 2, 2, PixelFormat::Yuv420P12Le);
    }

    /// Luma sampling without a 12-bit planar `PixelFormat` (e.g. 4:1:1)
    /// decodes through the general §A.1.1 geometry: every component is
    /// replicated onto the frame grid and the frame comes out as
    /// `Yuv444P12Le` (three full-resolution 16-bit-LE planes).
    #[test]
    fn yuv_12bit_4x1_luma_upsampled_to_444() {
        let w = 16u32;
        let h = 16u32;
        let (y, cb, cr, c_w, c_h) = build_yuv_12bit(w as usize, h as usize, 4, 1);
        let data =
            encode_yuv_jpeg_12bit(w, h, &y, &cb, &cr, 4, 1, 90).expect("encode 12-bit yuv 4:1:1");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!("decoder did not emit a video frame")
        };
        assert_eq!(v.planes.len(), 3, "expected three planes");
        for (pi, p) in v.planes.iter().enumerate() {
            assert_eq!(p.stride, (w * 2) as usize, "plane {pi} stride (4:4:4)");
            assert_eq!(p.data.len(), (w * 2 * h) as usize, "plane {pi} size");
        }
        let got_y = unpack_le_u16_plane(&v.planes[0].data, v.planes[0].stride, 16, 16);
        assert_plane_close("Y", &y, &got_y);
        // Chroma was coded at c_w × c_h and replicated 4× horizontally.
        let upsample = |src: &[u16]| -> Vec<u16> {
            let mut out = Vec::with_capacity(256);
            for yy in 0..16usize {
                for xx in 0..16usize {
                    out.push(src[(yy * c_h / 16) * c_w + xx * c_w / 16]);
                }
            }
            out
        };
        let got_cb = unpack_le_u16_plane(&v.planes[1].data, v.planes[1].stride, 16, 16);
        let got_cr = unpack_le_u16_plane(&v.planes[2].data, v.planes[2].stride, 16, 16);
        assert_plane_close("Cb", &upsample(&cb), &got_cb);
        assert_plane_close("Cr", &upsample(&cr), &got_cr);
    }

    // ---- Progressive (SOF2) 12-bit precision roundtrip ------------------
    //
    // T.81 §G.1.1 permits the progressive coding process at precision 8 or
    // 12. The decoder originally rejected SOF2 at P=12 with `Unsupported`
    // even though `init_coef_buffers` already allocated 12-bit-shaped
    // accumulator planes and `render_from_coefs` already routed P=12 to
    // `render_from_coefs_12bit`. The three tests below cover the three
    // YUV subsamplings the workspace `PixelFormat` enum carries at 12
    // bits (4:4:4 / 4:2:2 / 4:2:0). Each one builds a smooth YUV image
    // centred near the 2048 midpoint, encodes through
    // `encode_yuv_jpeg_progressive_12bit` (SOF2 with `P = 12`,
    // spectral-selection-only scan layout: interleaved DC + Y/Cb/Cr AC
    // bands [1..=5] then [6..=63]), then decodes back to a planar
    // 12-bit-LE u16 frame and asserts per-sample closeness against the
    // originals.

    fn run_progressive_yuv_12bit_roundtrip(
        w: u32,
        h: u32,
        h_factor: u8,
        v_factor: u8,
        expect_pix: PixelFormat,
    ) {
        let (y, cb, cr, c_w, c_h) = build_yuv_12bit(w as usize, h as usize, h_factor, v_factor);
        let data = encode_yuv_jpeg_progressive_12bit(w, h, &y, &cb, &cr, h_factor, v_factor, 90)
            .expect("encode 12-bit progressive yuv");

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!("decoder did not emit a video frame")
        };
        assert_eq!(v.planes.len(), 3, "expected three planes");
        assert_eq!(v.planes[0].stride, (w * 2) as usize, "Y stride");
        assert_eq!(v.planes[1].stride, c_w * 2, "Cb stride");
        assert_eq!(v.planes[2].stride, c_w * 2, "Cr stride");
        let _ = expect_pix;

        let got_y = unpack_le_u16_plane(
            &v.planes[0].data,
            v.planes[0].stride,
            w as usize,
            h as usize,
        );
        let got_cb = unpack_le_u16_plane(&v.planes[1].data, v.planes[1].stride, c_w, c_h);
        let got_cr = unpack_le_u16_plane(&v.planes[2].data, v.planes[2].stride, c_w, c_h);

        assert_plane_close("Y", &y, &got_y);
        assert_plane_close("Cb", &cb, &got_cb);
        assert_plane_close("Cr", &cr, &got_cr);
    }

    #[test]
    fn yuv444_12bit_progressive_roundtrip() {
        run_progressive_yuv_12bit_roundtrip(16, 16, 1, 1, PixelFormat::Yuv444P12Le);
    }

    #[test]
    fn yuv422_12bit_progressive_roundtrip() {
        run_progressive_yuv_12bit_roundtrip(16, 16, 2, 1, PixelFormat::Yuv422P12Le);
    }

    #[test]
    fn yuv420_12bit_progressive_roundtrip() {
        run_progressive_yuv_12bit_roundtrip(16, 16, 2, 2, PixelFormat::Yuv420P12Le);
    }

    // ---- Hierarchical DCT progression, 12-bit YUV-class -----------------
    //
    // T.81 §K.7.2.1 permits a hierarchical DCT progression whose first
    // (non-differential) frame is SOF0/SOF1/SOF2. A single-stage
    // progression (DHP + one non-differential frame, no EXP, no
    // differential refinement) reconstructs to exactly the same samples as
    // decoding that frame standalone. For a 3-component YUV-class frame at
    // `P = 12` the hierarchical control loop now shapes the reference
    // planes into `Yuv444P12Le` (16-bit LE per sample) instead of
    // rejecting the precision. All hierarchical DCT frames are `H = V = 1`
    // (resolution refinement is via EXP upsampling, not in-frame
    // subsampling), so the YUV-class output is always full-resolution
    // 4:4:4.

    /// Locate the first SOF marker and return `(offset, segment_len)`.
    fn find_sof_off(jpeg: &[u8]) -> usize {
        let mut i = 2; // skip SOI
        while i + 1 < jpeg.len() {
            if jpeg[i] != 0xFF {
                i += 1;
                continue;
            }
            let m = jpeg[i + 1];
            if m == 0xFF {
                i += 1;
                continue;
            }
            if m == 0xD8 || m == 0xD9 || (0xD0..=0xD7).contains(&m) {
                i += 2;
                continue;
            }
            let len = u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]) as usize;
            let is_sof = matches!(m, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF);
            if is_sof {
                return i;
            }
            if m == 0xDA {
                break;
            }
            i += 2 + len;
        }
        panic!("no SOF found");
    }

    /// Splice a DHP (§B.3.2) segment in front of the first SOF, turning a
    /// plain DCT JPEG into a single-stage hierarchical DCT progression. The
    /// DHP body shares the frame-header shape (P, Y, X, Nf, components), so
    /// the SOF body is copied verbatim.
    fn wrap_single_stage_dhp(jpeg: &[u8]) -> Vec<u8> {
        let sof_off = find_sof_off(jpeg);
        let seg_len = u16::from_be_bytes([jpeg[sof_off + 2], jpeg[sof_off + 3]]) as usize;
        let body = &jpeg[sof_off + 4..sof_off + 2 + seg_len];
        let mut dhp = Vec::new();
        dhp.push(0xFF);
        dhp.push(0xDE); // DHP
        let dhp_len = (body.len() + 2) as u16;
        dhp.extend_from_slice(&dhp_len.to_be_bytes());
        dhp.extend_from_slice(body);

        let mut out = Vec::with_capacity(jpeg.len() + dhp.len());
        out.extend_from_slice(&jpeg[..sof_off]);
        out.extend_from_slice(&dhp);
        out.extend_from_slice(&jpeg[sof_off..]);
        out
    }

    /// Decode `jpeg` and assert the resulting three 16-bit-LE planes match
    /// the supplied `(y, cb, cr)` originals within the IDCT-roundtrip
    /// tolerance (`assert_plane_close`).
    fn assert_yuv444_12bit_decode(
        jpeg: Vec<u8>,
        w: u32,
        h: u32,
        y: &[u16],
        cb: &[u16],
        cr: &[u16],
    ) {
        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), jpeg))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!("decoder did not emit a video frame")
        };
        assert_eq!(v.planes.len(), 3, "expected three planes");
        // 4:4:4 → every plane full-resolution, 16-bit LE storage.
        assert_eq!(v.planes[0].stride, (w * 2) as usize, "Y stride");
        assert_eq!(v.planes[1].stride, (w * 2) as usize, "Cb stride");
        assert_eq!(v.planes[2].stride, (w * 2) as usize, "Cr stride");

        let got_y = unpack_le_u16_plane(
            &v.planes[0].data,
            v.planes[0].stride,
            w as usize,
            h as usize,
        );
        let got_cb = unpack_le_u16_plane(
            &v.planes[1].data,
            v.planes[1].stride,
            w as usize,
            h as usize,
        );
        let got_cr = unpack_le_u16_plane(
            &v.planes[2].data,
            v.planes[2].stride,
            w as usize,
            h as usize,
        );
        assert_plane_close("Y", y, &got_y);
        assert_plane_close("Cb", cb, &got_cb);
        assert_plane_close("Cr", cr, &got_cr);
    }

    /// Single-stage hierarchical DCT progression whose first frame is a
    /// SOF1 (extended-sequential) 12-bit YUV-class 4:4:4 frame. The DHP
    /// control loop must decode it to `Yuv444P12Le` matching the standalone
    /// decode.
    #[test]
    fn hierarchical_dct_yuv444_12bit_sof1() {
        let (w, h) = (16u32, 16u32);
        let (y, cb, cr, _c_w, _c_h) = build_yuv_12bit(w as usize, h as usize, 1, 1);
        let plain =
            encode_yuv_jpeg_12bit(w, h, &y, &cb, &cr, 1, 1, 90).expect("encode 12-bit yuv 4:4:4");
        let hier = wrap_single_stage_dhp(&plain);
        // The DHP marker must precede the SOF in the spliced stream.
        assert!(
            hier.windows(2).position(|x| x == [0xFF, 0xDE]).unwrap()
                < hier.windows(2).position(|x| x == [0xFF, 0xC1]).unwrap(),
            "DHP must precede SOF1"
        );
        assert_yuv444_12bit_decode(hier, w, h, &y, &cb, &cr);
    }

    /// Same single-stage progression but with a progressive (SOF2) first
    /// frame at `P = 12`, exercising the progressive-scan accumulator on
    /// the hierarchical YUV-class 12-bit path.
    #[test]
    fn hierarchical_dct_yuv444_12bit_sof2() {
        let (w, h) = (16u32, 16u32);
        let (y, cb, cr, _c_w, _c_h) = build_yuv_12bit(w as usize, h as usize, 1, 1);
        let plain = encode_yuv_jpeg_progressive_12bit(w, h, &y, &cb, &cr, 1, 1, 90)
            .expect("encode 12-bit progressive yuv 4:4:4");
        let hier = wrap_single_stage_dhp(&plain);
        assert!(
            hier.windows(2).position(|x| x == [0xFF, 0xDE]).unwrap()
                < hier.windows(2).position(|x| x == [0xFF, 0xC2]).unwrap(),
            "DHP must precede SOF2"
        );
        assert_yuv444_12bit_decode(hier, w, h, &y, &cb, &cr);
    }
}

#[cfg(all(test, feature = "registry"))]
mod lossless_tests {
    use super::{Error, decode_planes};
    use crate::encoder::encode_lossless_grayscale_jpeg_8bit;
    use crate::registry::make_decoder;
    use oxideav_core::{CodecId, CodecParameters, Frame, Packet, TimeBase};

    /// Lossless JPEG is, by definition, bit-exact. The decoder should
    /// recover every sample of the input.
    #[test]
    fn lossless_8bit_gray_exact_roundtrip() {
        let w = 24u32;
        let h = 16u32;
        let mut samples = vec![0u8; (w * h) as usize];
        for j in 0..h as usize {
            for i in 0..w as usize {
                // Mix of smooth gradient + a bit of texture to exercise
                // non-zero residuals through multiple Huffman categories.
                samples[j * w as usize + i] =
                    ((i as i32 * 3 + j as i32 * 5 + ((i ^ j) as i32 & 7)) & 0xFF) as u8;
            }
        }
        let data = encode_lossless_grayscale_jpeg_8bit(w, h, &samples, w as usize)
            .expect("encode lossless");
        // SOF3 marker must appear in the output bitstream.
        assert!(
            data.windows(2).any(|x| x == [0xFF, 0xC3]),
            "SOF3 marker missing from lossless output"
        );

        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(w);
        dec_params.height = Some(h);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), data))
            .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!()
        };
        assert_eq!(v.planes.len(), 1);
        assert_eq!(v.planes[0].stride, w as usize);

        for j in 0..h as usize {
            for i in 0..w as usize {
                let got = v.planes[0].data[j * v.planes[0].stride + i];
                let want = samples[j * w as usize + i];
                assert_eq!(got, want, "mismatch at ({i},{j})");
            }
        }
    }

    /// Append one length-prefixed marker segment (T.81 §B.1.1.4).
    fn put_seg(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
        out.extend_from_slice(&[0xFF, marker]);
        out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(payload);
    }

    /// Build a complete SOF11 (lossless, arithmetic-coded) JPEG from
    /// pre-Pt-shift component planes — the encoder-side mirror of
    /// `decode_lossless_arith_scan` per T.81 §H.1.2 (prediction) +
    /// §H.1.2.3 (two-dimensional statistical model), used as test
    /// scaffolding for round-trip verification.
    #[allow(clippy::too_many_arguments)]
    fn encode_sof11_jpeg(
        width: usize,
        height: usize,
        planes: &[Vec<u32>],
        precision: u8,
        predictor: u8,
        pt: u8,
        restart_interval: u16,
        dac_lu: Option<(u8, u8)>,
    ) -> Vec<u8> {
        use crate::jpeg::arith::{ArithEncoder, LosslessStats, encode_lossless_diff};
        let nc = planes.len();
        let mut out = vec![0xFF, 0xD8]; // SOI
        if let Some((l, u)) = dac_lu {
            // DAC entry: Tc = 0 (DC / lossless conditioning), Tb = 0,
            // Cs = (U << 4) | L (T.81 §B.2.4.3).
            put_seg(&mut out, 0xCC, &[0x00, (u << 4) | l]);
        }
        if restart_interval != 0 {
            put_seg(&mut out, 0xDD, &restart_interval.to_be_bytes());
        }
        let mut sof = vec![precision];
        sof.extend_from_slice(&(height as u16).to_be_bytes());
        sof.extend_from_slice(&(width as u16).to_be_bytes());
        sof.push(nc as u8);
        for ci in 0..nc {
            sof.extend_from_slice(&[ci as u8 + 1, 0x11, 0]);
        }
        put_seg(&mut out, 0xCB, &sof); // SOF11
        let mut sos = vec![nc as u8];
        for ci in 0..nc {
            sos.extend_from_slice(&[ci as u8 + 1, 0x00]);
        }
        // Ss = predictor, Se = 0, Ah = 0, Al = Pt (§B.2.3 for lossless).
        sos.extend_from_slice(&[predictor, 0, pt]);
        put_seg(&mut out, 0xDA, &sos);

        let sample_bits = (precision - pt) as u32;
        let origin: u32 = 1 << (sample_bits - 1);
        let (l, u) = dac_lu.unwrap_or((0, 1));
        // Every scan component selects Td = 0 (above): one shared
        // statistics area (T.81 §B.2.3), per-component Da / Db history.
        let mut stats = LosslessStats::new();
        stats.l = l;
        stats.u = u;
        let mut prev_diff = vec![vec![0i32; width]; nc];
        let mut cur_diff = vec![vec![0i32; width]; nc];
        let mut enc = ArithEncoder::new();
        let mut since_restart = 0u32;
        let mut rst = 0u8;
        let mut reset_pred = true;
        let mut first_line_y = 0usize;
        for y in 0..height {
            for x in 0..width {
                if restart_interval != 0
                    && since_restart != 0
                    && since_restart.is_multiple_of(restart_interval as u32)
                {
                    // Flush the entropy segment, append RSTn, restart the
                    // coder + statistics + conditioning + prediction
                    // (§H.1.1 / §H.1.2.3.4).
                    out.extend_from_slice(&std::mem::take(&mut enc).finish());
                    out.extend_from_slice(&[0xFF, 0xD0 + rst]);
                    rst = (rst + 1) % 8;
                    stats.reset();
                    for r in prev_diff.iter_mut() {
                        r.fill(0);
                    }
                    for r in cur_diff.iter_mut() {
                        r.fill(0);
                    }
                    reset_pred = true;
                    first_line_y = y;
                }
                for ci in 0..nc {
                    let plane = &planes[ci];
                    let pred: u32 = if reset_pred {
                        origin
                    } else if y == first_line_y {
                        plane[y * width + x - 1]
                    } else if x == 0 {
                        plane[(y - 1) * width + x]
                    } else {
                        let ra = plane[y * width + x - 1];
                        let rb = plane[(y - 1) * width + x];
                        let rc = plane[(y - 1) * width + x - 1];
                        match predictor {
                            1 => ra,
                            2 => rb,
                            3 => rc,
                            4 => ra.wrapping_add(rb).wrapping_sub(rc),
                            5 => ra.wrapping_add(rb.wrapping_sub(rc) >> 1),
                            6 => rb.wrapping_add(ra.wrapping_sub(rc) >> 1),
                            7 => (ra.wrapping_add(rb)) >> 1,
                            _ => unreachable!(),
                        }
                    };
                    let px = plane[y * width + x];
                    // Modulo-2^16 difference (§H.1.2.1) reduced to the
                    // -32768..=32767 representative.
                    let dm = (px.wrapping_sub(pred) & 0xFFFF) as i32;
                    let dm = if dm >= 0x8000 { dm - 0x10000 } else { dm };
                    let da = if x == 0 { 0 } else { cur_diff[ci][x - 1] };
                    let db = prev_diff[ci][x];
                    encode_lossless_diff(&mut enc, &mut stats, da, db, dm).unwrap();
                    cur_diff[ci][x] = dm;
                }
                reset_pred = false;
                since_restart += 1;
            }
            std::mem::swap(&mut prev_diff, &mut cur_diff);
        }
        out.extend_from_slice(&enc.finish());
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        out
    }

    /// SOF11 grayscale 8-bit: every Annex H Table H.1 predictor must
    /// round-trip bit-exact through the arithmetic lossless decoder.
    #[test]
    fn sof11_gray8_exact_roundtrip_all_predictors() {
        let w = 24usize;
        let h = 16usize;
        let mut plane = vec![0u32; w * h];
        for j in 0..h {
            for i in 0..w {
                plane[j * w + i] =
                    ((i as i32 * 3 + j as i32 * 5 + ((i ^ j) as i32 & 7)) & 0xFF) as u32;
            }
        }
        for predictor in 1..=7u8 {
            let data = encode_sof11_jpeg(w, h, &[plane.clone()], 8, predictor, 0, 0, None);
            assert!(
                data.windows(2).any(|x| x == [0xFF, 0xCB]),
                "SOF11 marker missing"
            );
            let v = decode_planes(&data).unwrap();
            assert_eq!(v.planes.len(), 1);
            assert_eq!(v.planes[0].stride, w);
            for j in 0..h {
                for i in 0..w {
                    assert_eq!(
                        v.planes[0].data[j * w + i] as u32,
                        plane[j * w + i],
                        "pred {predictor} mismatch at ({i},{j})"
                    );
                }
            }
        }
    }

    /// SOF11 grayscale at the full 16-bit precision: pseudorandom samples
    /// drive large modulo-2^16 differences through the deep end of the
    /// Table H.3 magnitude tree.
    #[test]
    fn sof11_gray16_exact_roundtrip() {
        let w = 16usize;
        let h = 12usize;
        let mut s = 0x9E37_79B9u32;
        let mut plane = vec![0u32; w * h];
        for v in plane.iter_mut() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *v = s & 0xFFFF;
        }
        let data = encode_sof11_jpeg(w, h, &[plane.clone()], 16, 4, 0, 0, None);
        let v = decode_planes(&data).unwrap();
        assert_eq!(v.planes.len(), 1);
        assert_eq!(v.planes[0].stride, w * 2);
        for i in 0..w * h {
            let got =
                u16::from_le_bytes([v.planes[0].data[i * 2], v.planes[0].data[i * 2 + 1]]) as u32;
            assert_eq!(got, plane[i], "mismatch at sample {i}");
        }
    }

    /// SOF11 three-component 8-bit (RGB-class): decodes to one packed
    /// `Rgb24` plane carrying the SOS scan-order components, bit-exact.
    #[test]
    fn sof11_rgb8_exact_roundtrip() {
        let w = 20usize;
        let h = 14usize;
        let mut planes = vec![vec![0u32; w * h]; 3];
        for j in 0..h {
            for i in 0..w {
                planes[0][j * w + i] = ((i * 11 + j * 3) & 0xFF) as u32;
                planes[1][j * w + i] = ((i * 2 + j * 17) & 0xFF) as u32;
                planes[2][j * w + i] = (((i ^ j) * 29) & 0xFF) as u32;
            }
        }
        let data = encode_sof11_jpeg(w, h, &planes, 8, 1, 0, 0, None);
        let v = decode_planes(&data).unwrap();
        assert_eq!(v.planes.len(), 1);
        assert_eq!(v.planes[0].stride, w * 3);
        for i in 0..w * h {
            for (ci, plane) in planes.iter().enumerate() {
                assert_eq!(
                    v.planes[0].data[i * 3 + ci] as u32,
                    plane[i],
                    "component {ci} mismatch at sample {i}"
                );
            }
        }
    }

    /// SOF11 with a DRI restart interval (one MCU-row per interval —
    /// §H.1.1 requires the interval be a multiple of the MCUs per row):
    /// each RSTn re-seeds the coder, statistics, conditioning and
    /// prediction, and the stream still round-trips bit-exact.
    #[test]
    fn sof11_restart_interval_roundtrip() {
        let w = 16usize;
        let h = 24usize;
        let mut plane = vec![0u32; w * h];
        for j in 0..h {
            for i in 0..w {
                plane[j * w + i] = ((i * 7 + j * 13 + (i & j)) & 0xFF) as u32;
            }
        }
        // Interval = 2 MCU-rows; 24 lines → 11 restart markers.
        let data = encode_sof11_jpeg(w, h, &[plane.clone()], 8, 5, 0, (w * 2) as u16, None);
        assert!(
            data.windows(2)
                .any(|x| x[0] == 0xFF && (0xD0..=0xD7).contains(&x[1])),
            "no RSTn marker found in the scan"
        );
        let v = decode_planes(&data).unwrap();
        for i in 0..w * h {
            assert_eq!(v.planes[0].data[i] as u32, plane[i], "mismatch at {i}");
        }
    }

    /// SOF11 with DAC-overridden conditioning bounds (L = 2, U = 5):
    /// both sides must classify Da / Db with the same non-default
    /// small/large boundaries or the bin streams desynchronise.
    #[test]
    fn sof11_dac_conditioning_roundtrip() {
        let w = 24usize;
        let h = 16usize;
        let mut plane = vec![0u32; w * h];
        for j in 0..h {
            for i in 0..w {
                plane[j * w + i] = ((i * 19 + j * 31 + ((i * j) & 15)) & 0xFF) as u32;
            }
        }
        let data = encode_sof11_jpeg(w, h, &[plane.clone()], 8, 2, 0, 0, Some((2, 5)));
        let v = decode_planes(&data).unwrap();
        for i in 0..w * h {
            assert_eq!(v.planes[0].data[i] as u32, plane[i], "mismatch at {i}");
        }
    }

    /// SOF11 with a non-zero point transform: samples are coded in
    /// `P − Pt` bits and the decoder output is left-shifted by Pt
    /// (§H.2.2).
    #[test]
    fn sof11_point_transform_roundtrip() {
        let w = 12usize;
        let h = 10usize;
        let pt = 2u8;
        // Pre-shift samples: 6 significant bits at P = 8, Pt = 2.
        let mut plane = vec![0u32; w * h];
        for j in 0..h {
            for i in 0..w {
                plane[j * w + i] = ((i * 5 + j * 9) & 0x3F) as u32;
            }
        }
        let data = encode_sof11_jpeg(w, h, &[plane.clone()], 8, 1, pt, 0, None);
        let v = decode_planes(&data).unwrap();
        for i in 0..w * h {
            assert_eq!(
                v.planes[0].data[i] as u32,
                plane[i] << pt,
                "mismatch at {i}"
            );
        }
    }

    /// SOF13 (differential sequential, arithmetic) is still rejected —
    /// adding SOF10 must not have widened the accept matcher into the
    /// hierarchical-arithmetic neighbours.
    #[test]
    fn sof13_differential_arithmetic_still_rejected() {
        let bytes = vec![
            0xFF, 0xD8, // SOI
            0xFF, 0xCD, 0x00, 0x08, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, // SOF13 stub
            0xFF, 0xD9, // EOI
        ];
        let err = decode_planes(&bytes).expect_err("expected decode error");
        assert!(
            matches!(err, Error::Unsupported(_)),
            "expected Unsupported, got {err:?}"
        );
    }

    /// Hierarchical (SOF5/6/7) and SOF13..15 arithmetic variants must
    /// still be rejected with Unsupported — make sure we didn't widen
    /// the SOF accept matcher too far while adding SOF3 or SOF9.
    /// SOF9 / SOF10 / SOF11 (arithmetic) are now handled separately.
    #[test]
    fn hierarchical_arithmetic_still_rejected() {
        // Hand-construct a minimal stream with SOF5 (hierarchical). The
        // walker stops at that marker with an Unsupported error; nothing
        // further in the stream matters.
        let bytes = vec![
            0xFF, 0xD8, // SOI
            0xFF, 0xC5, 0x00, 0x08, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, // SOF5 stub
            0xFF, 0xD9, // EOI
        ];
        let mut dec_params = CodecParameters::video(CodecId::new("mjpeg"));
        dec_params.width = Some(8);
        dec_params.height = Some(8);
        let mut dec = make_decoder(&dec_params).unwrap();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 30), bytes))
            .unwrap();
        let err = dec.receive_frame().expect_err("expected decode error");
        assert!(
            matches!(err, oxideav_core::Error::Unsupported(_)),
            "expected Unsupported, got {err:?}"
        );
    }
}

#[cfg(test)]
mod sof10_tests {
    use super::decode_planes;
    use crate::jpeg::arith::{
        AcStats, ArithEncoder, Context, DcPredictor, DcStats, encode_magnitude,
    };
    use crate::jpeg::dct::idct8x8;
    use crate::jpeg::zigzag::ZIGZAG;

    /// Append one length-prefixed marker segment (T.81 §B.1.1.4).
    fn put_seg(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
        out.extend_from_slice(&[0xFF, marker]);
        out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(payload);
    }

    /// Code one decision with the fixed 0.5 estimate (Qe = 0x5A1D,
    /// MPS = 0, never adapts) — encoder mirror of
    /// `arith::decode_fixed_bit`.
    fn code_fixed_bit(e: &mut ArithEncoder, bit: u8) {
        let mut ctx = Context { idx: 0, mps: 0 };
        e.code_bit(&mut ctx, bit);
    }

    /// Encoder-side §F.1.4.1 DC difference (mirror of
    /// `arith::decode_dc_diff`).
    fn encode_dc_diff(e: &mut ArithEncoder, dc: &mut DcStats, pr: &mut DcPredictor, diff: i32) {
        let s0 = dc.dc_context(pr.prev_diff);
        if diff == 0 {
            e.code_bit(&mut dc.bins[s0], 0);
            pr.prev_diff = 0;
            return;
        }
        e.code_bit(&mut dc.bins[s0], 1);
        let sign = u8::from(diff < 0);
        e.code_bit(&mut dc.bins[s0 + 1], sign);
        let sx = s0 + 2 + sign as usize;
        // X1 base for DC is bin 20 (Table F.4); M-bins shadow X-bins at +14.
        encode_magnitude(e, &mut dc.bins, sx, 20, diff.unsigned_abs() - 1);
        pr.prev_diff = diff;
    }

    /// DC progressive coding for one block (§G.1.3.1). `full` is the
    /// full-precision DC value; first scans code the point-transformed
    /// difference, refinement scans code one fixed-estimate LSB. `dc` is
    /// the statistics area of the component's table destination, `pr` the
    /// component's own prediction state.
    fn encode_dc_unit(
        e: &mut ArithEncoder,
        dc: &mut DcStats,
        pr: &mut DcPredictor,
        full: i32,
        ah: u8,
        al: u8,
    ) {
        if ah == 0 {
            let vt = full >> al; // DC point transform: arithmetic shift
            let diff = vt - pr.pred;
            encode_dc_diff(e, dc, pr, diff);
            pr.pred = vt;
        } else {
            code_fixed_bit(e, ((full >> al) & 1) as u8);
        }
    }

    /// Encoder-side AC magnitude with the Table F.5 bin layout
    /// (SP = SN = X1 = S0 + 1; X2.. at 189 / 217 by `K <= Kx`; M-bins
    /// shadow X-bins at +14) — mirror of the AC arm of
    /// `arith::decode_magnitude`.
    fn encode_ac_mag(e: &mut ArithEncoder, bins: &mut [Context], k: usize, kx: u8, sz: u32) {
        let s_first = 3 * (k - 1) + 2;
        if sz == 0 {
            e.code_bit(&mut bins[s_first], 0);
            return;
        }
        e.code_bit(&mut bins[s_first], 1);
        if sz < 2 {
            // X1 coincides with the first-magnitude bin for AC.
            e.code_bit(&mut bins[s_first], 0);
            return;
        }
        e.code_bit(&mut bins[s_first], 1);
        let mut m = 4u32;
        let mut s = if (k as u8) <= kx { 189 } else { 217 };
        while sz >= m {
            e.code_bit(&mut bins[s], 1);
            m <<= 1;
            s += 1;
        }
        e.code_bit(&mut bins[s], 0);
        let m_bin = s + 14;
        let mut bit = m >> 2;
        while bit != 0 {
            e.code_bit(&mut bins[m_bin], u8::from(sz & bit != 0));
            bit >>= 1;
        }
    }

    /// First scan of a band for one block (§G.1.3.2 — the §F.1.4 AC
    /// procedure with Kmin = Ss and EOB = end-of-band). `vals` holds the
    /// point-transformed coefficients in zigzag-index order.
    fn encode_ac_band(
        e: &mut ArithEncoder,
        ac: &mut AcStats,
        vals: &[i32; 64],
        ss: usize,
        se: usize,
    ) {
        let mut eob = ss;
        for k in ss..=se {
            if vals[k] != 0 {
                eob = k + 1;
            }
        }
        let mut k = ss;
        loop {
            let se_bin = 3 * (k - 1);
            if k >= eob {
                e.code_bit(&mut ac.bins[se_bin], 1);
                return;
            }
            e.code_bit(&mut ac.bins[se_bin], 0);
            while vals[k] == 0 {
                e.code_bit(&mut ac.bins[3 * (k - 1) + 1], 0);
                k += 1;
            }
            e.code_bit(&mut ac.bins[3 * (k - 1) + 1], 1);
            let v = vals[k];
            code_fixed_bit(e, u8::from(v < 0));
            encode_ac_mag(e, &mut ac.bins, k, ac.kx, v.unsigned_abs() - 1);
            if k == se {
                return;
            }
            k += 1;
        }
    }

    /// Refinement scan of a band for one block (Figures G.10 / G.11,
    /// Table G.2) — encoder mirror of `arith::decode_ac_refine`. `full`
    /// holds the full-precision coefficients in zigzag-index order.
    fn encode_ac_refine_band(
        e: &mut ArithEncoder,
        bins: &mut [Context; 189],
        full: &[i32; 64],
        ss: usize,
        se: usize,
        al: u8,
    ) {
        let shifted = |k: usize| (full[k].unsigned_abs() >> al) as i32;
        let hist = |k: usize| (full[k].unsigned_abs() >> (al + 1)) as i32;
        let mut eob = ss;
        let mut eobx = ss;
        for k in ss..=se {
            if shifted(k) != 0 {
                eob = k + 1;
            }
            if hist(k) != 0 {
                eobx = k + 1;
            }
        }
        let mut k = ss;
        loop {
            if k >= eobx {
                let se_bin = 3 * (k - 1);
                if k >= eob {
                    e.code_bit(&mut bins[se_bin], 1);
                    return;
                }
                e.code_bit(&mut bins[se_bin], 0);
            }
            loop {
                if hist(k) != 0 {
                    // Nonzero history → one correction bit (SC).
                    let t = ((full[k].unsigned_abs() >> al) & 1) as u8;
                    e.code_bit(&mut bins[3 * (k - 1) + 2], t);
                    break;
                }
                if shifted(k) != 0 {
                    // Newly nonzero at this precision: V = 0 decision then
                    // the fixed-estimate sign.
                    e.code_bit(&mut bins[3 * (k - 1) + 1], 1);
                    code_fixed_bit(e, u8::from(full[k] < 0));
                    break;
                }
                e.code_bit(&mut bins[3 * (k - 1) + 1], 0);
                k += 1;
            }
            if k == se {
                return;
            }
            k += 1;
        }
    }

    /// One scan-header description: which SOF component indices it
    /// covers, plus (Ss, Se, Ah, Al).
    type ScanDesc = (Vec<usize>, u8, u8, u8, u8);

    /// Build a complete SOF10 (progressive, arithmetic-coded) JPEG from
    /// full-precision zigzag-order coefficient blocks — the encoder-side
    /// mirror of `decode_progressive_arith_scan` per T.81 §G.1.3, used as
    /// test scaffolding for round-trip verification. All quantiser values
    /// are 1 so the decoded pixels are a pure IDCT of the coefficients.
    #[allow(clippy::too_many_arguments)]
    fn encode_sof10_jpeg(
        width: usize,
        height: usize,
        precision: u8,
        comps: &[(u8, u8)],
        blocks: &[Vec<[i32; 64]>],
        scans: &[ScanDesc],
        restart_interval: u16,
        kx_dac: Option<u8>,
    ) -> Vec<u8> {
        let nc = comps.len();
        let mut out = vec![0xFF, 0xD8]; // SOI
        // DQT: table 0, Pq = 0, all values 1 (identity dequantise).
        let mut dqt = vec![0u8];
        dqt.extend(std::iter::repeat_n(1u8, 64));
        put_seg(&mut out, 0xDB, &dqt);
        if let Some(kx) = kx_dac {
            // DAC entry: Tc = 1 (AC), Tb = 0, Cs = Kx (T.81 §B.2.4.3).
            put_seg(&mut out, 0xCC, &[0x10, kx]);
        }
        if restart_interval != 0 {
            put_seg(&mut out, 0xDD, &restart_interval.to_be_bytes());
        }
        let mut sof = vec![precision];
        sof.extend_from_slice(&(height as u16).to_be_bytes());
        sof.extend_from_slice(&(width as u16).to_be_bytes());
        sof.push(nc as u8);
        for (ci, (h, v)) in comps.iter().enumerate() {
            sof.extend_from_slice(&[ci as u8 + 1, (h << 4) | v, 0]);
        }
        put_seg(&mut out, 0xCA, &sof); // SOF10

        let h_max = comps.iter().map(|c| c.0).max().unwrap() as usize;
        let v_max = comps.iter().map(|c| c.1).max().unwrap() as usize;
        let mcus_x = width.div_ceil(8 * h_max);
        let mcus_y = height.div_ceil(8 * v_max);
        let kx = kx_dac.unwrap_or(5);

        for (scomps, ss, se, ah, al) in scans {
            let mut sos = vec![scomps.len() as u8];
            for &ci in scomps {
                sos.extend_from_slice(&[ci as u8 + 1, 0x00]);
            }
            sos.extend_from_slice(&[*ss, *se, (ah << 4) | al]);
            put_seg(&mut out, 0xDA, &sos);

            let is_dc = *ss == 0;
            let interleaved = is_dc && scomps.len() > 1;
            let (sm_x, sm_y) = if interleaved {
                (mcus_x, mcus_y)
            } else {
                let (h, v) = comps[scomps[0]];
                (mcus_x * h as usize, mcus_y * v as usize)
            };

            // Every scan component selects Td = 0 (below), so one DC
            // statistics area is shared; the prediction is per component.
            let mut dc_area = DcStats::new();
            let mut preds = vec![DcPredictor::new(); scomps.len()];
            let mut ac = AcStats::new();
            ac.kx = kx;
            let mut refine_bins = [Context::default(); 189];
            let mut enc = ArithEncoder::new();
            let mut since_restart = 0u32;
            let mut rst = 0u8;

            for my in 0..sm_y {
                for mx in 0..sm_x {
                    if restart_interval != 0
                        && since_restart != 0
                        && since_restart.is_multiple_of(restart_interval as u32)
                    {
                        out.extend_from_slice(&std::mem::take(&mut enc).finish());
                        out.extend_from_slice(&[0xFF, 0xD0 + rst]);
                        rst = (rst + 1) % 8;
                        dc_area.reset();
                        for p in preds.iter_mut() {
                            p.reset();
                        }
                        ac.reset();
                        refine_bins = [Context::default(); 189];
                    }
                    if is_dc {
                        for (sidx, &ci) in scomps.iter().enumerate() {
                            let (h, v) = comps[ci];
                            let blocks_x = mcus_x * h as usize;
                            if interleaved {
                                for by in 0..v as usize {
                                    for bx in 0..h as usize {
                                        let bi = (my * v as usize + by) * blocks_x
                                            + mx * h as usize
                                            + bx;
                                        encode_dc_unit(
                                            &mut enc,
                                            &mut dc_area,
                                            &mut preds[sidx],
                                            blocks[ci][bi][0],
                                            *ah,
                                            *al,
                                        );
                                    }
                                }
                            } else {
                                let bi = my * blocks_x + mx;
                                encode_dc_unit(
                                    &mut enc,
                                    &mut dc_area,
                                    &mut preds[sidx],
                                    blocks[ci][bi][0],
                                    *ah,
                                    *al,
                                );
                            }
                        }
                    } else {
                        let ci = scomps[0];
                        let (h, _) = comps[ci];
                        let blocks_x = mcus_x * h as usize;
                        let bi = my * blocks_x + mx;
                        let vals = &blocks[ci][bi];
                        if *ah == 0 {
                            // Point transform: the AC transform divides the
                            // magnitude (§G.1.2.1 / §G.1.3.2).
                            let mut tv = [0i32; 64];
                            for k in *ss as usize..=*se as usize {
                                let m = (vals[k].unsigned_abs() >> al) as i32;
                                tv[k] = if vals[k] < 0 { -m } else { m };
                            }
                            encode_ac_band(&mut enc, &mut ac, &tv, *ss as usize, *se as usize);
                        } else {
                            encode_ac_refine_band(
                                &mut enc,
                                &mut refine_bins,
                                vals,
                                *ss as usize,
                                *se as usize,
                                *al,
                            );
                        }
                    }
                    since_restart += 1;
                }
            }
            out.extend_from_slice(&enc.finish());
        }
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        out
    }

    /// xorshift32 — deterministic coefficient fixtures, no payload files.
    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
    }

    /// Generate `n` coefficient blocks (zigzag-index order): bounded DC
    /// plus `ac_count` sparse AC values within ±`ac_amp`.
    fn gen_blocks(
        n: usize,
        seed: u32,
        dc_amp: i32,
        ac_amp: i32,
        ac_count: usize,
    ) -> Vec<[i32; 64]> {
        let mut rng = Rng(seed);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let mut b = [0i32; 64];
            b[0] = (rng.next() % (2 * dc_amp as u32 + 1)) as i32 - dc_amp;
            for _ in 0..ac_count {
                let k = 1 + (rng.next() as usize) % 63;
                let v = (rng.next() % (2 * ac_amp as u32 + 1)) as i32 - ac_amp;
                b[k] = v;
            }
            out.push(b);
        }
        out
    }

    /// Reference render: identity dequantise + IDCT + level shift, exactly
    /// as `render_from_coefs` does for an 8-bit component, cropped to
    /// (w, h).
    fn expected_plane_8(blocks: &[[i32; 64]], blocks_x: usize, w: usize, h: usize) -> Vec<u8> {
        let bw = blocks_x * 8;
        let blocks_y = blocks.len() / blocks_x;
        let mut full = vec![0u8; bw * blocks_y * 8];
        for (bi, vals) in blocks.iter().enumerate() {
            let mut nat = [0.0f32; 64];
            for k in 0..64 {
                nat[ZIGZAG[k]] = vals[k] as f32;
            }
            idct8x8(&mut nat);
            let bx = bi % blocks_x;
            let by = bi / blocks_x;
            for j in 0..8 {
                for i in 0..8 {
                    let v = nat[j * 8 + i] + 128.0;
                    let px = if v <= 0.0 {
                        0
                    } else if v >= 255.0 {
                        255
                    } else {
                        v.round() as u8
                    };
                    full[(by * 8 + j) * bw + bx * 8 + i] = px;
                }
            }
        }
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            out[y * w..y * w + w].copy_from_slice(&full[y * bw..y * bw + w]);
        }
        out
    }

    /// 12-bit variant: level shift 2048, clamp 0..=4095.
    fn expected_plane_12(blocks: &[[i32; 64]], blocks_x: usize, w: usize, h: usize) -> Vec<u16> {
        let bw = blocks_x * 8;
        let blocks_y = blocks.len() / blocks_x;
        let mut full = vec![0u16; bw * blocks_y * 8];
        for (bi, vals) in blocks.iter().enumerate() {
            let mut nat = [0.0f32; 64];
            for k in 0..64 {
                nat[ZIGZAG[k]] = vals[k] as f32;
            }
            idct8x8(&mut nat);
            let bx = bi % blocks_x;
            let by = bi / blocks_x;
            for j in 0..8 {
                for i in 0..8 {
                    let v = nat[j * 8 + i] + 2048.0;
                    let px = if v <= 0.0 {
                        0
                    } else if v >= 4095.0 {
                        4095
                    } else {
                        v.round() as u16
                    };
                    full[(by * 8 + j) * bw + bx * 8 + i] = px;
                }
            }
        }
        let mut out = vec![0u16; w * h];
        for y in 0..h {
            out[y * w..y * w + w].copy_from_slice(&full[y * bw..y * bw + w]);
        }
        out
    }

    fn assert_gray8_exact(jpeg: &[u8], blocks: &[[i32; 64]], blocks_x: usize, w: usize, h: usize) {
        let v = decode_planes(jpeg).expect("decode SOF10");
        assert_eq!(v.planes.len(), 1);
        assert_eq!(v.planes[0].stride, w);
        let want = expected_plane_8(blocks, blocks_x, w, h);
        for y in 0..h {
            for x in 0..w {
                assert_eq!(
                    v.planes[0].data[y * w + x],
                    want[y * w + x],
                    "pixel mismatch at ({x},{y})"
                );
            }
        }
    }

    /// Spectral selection only (Annex G process 2): DC scan + two AC band
    /// scans, no successive approximation. Bit-exact coefficient recovery
    /// means the decoded pixels equal a direct IDCT of the source blocks.
    #[test]
    fn sof10_gray8_spectral_selection_roundtrip() {
        let (w, h) = (24usize, 16usize);
        let blocks = gen_blocks(3 * 2, 0xC0FFEE11, 200, 60, 10);
        let scans: Vec<ScanDesc> = vec![
            (vec![0], 0, 0, 0, 0),
            (vec![0], 1, 5, 0, 0),
            (vec![0], 6, 63, 0, 0),
        ];
        let jpeg = encode_sof10_jpeg(
            w,
            h,
            8,
            &[(1, 1)],
            std::slice::from_ref(&blocks),
            &scans,
            0,
            None,
        );
        assert!(
            jpeg.windows(2).any(|x| x == [0xFF, 0xCA]),
            "SOF10 marker missing"
        );
        assert_gray8_exact(&jpeg, &blocks, 3, w, h);
    }

    /// Full progression (Annex G process 4): 1-bit point transform on
    /// every first scan, then DC + AC refinement scans restore the LSBs.
    #[test]
    fn sof10_gray8_full_progression_roundtrip() {
        let (w, h) = (24usize, 16usize);
        let blocks = gen_blocks(3 * 2, 0xDEC0DE22, 180, 50, 12);
        let scans: Vec<ScanDesc> = vec![
            (vec![0], 0, 0, 0, 1),
            (vec![0], 1, 5, 0, 1),
            (vec![0], 6, 63, 0, 1),
            (vec![0], 0, 0, 1, 0),
            (vec![0], 1, 5, 1, 0),
            (vec![0], 6, 63, 1, 0),
        ];
        let jpeg = encode_sof10_jpeg(
            w,
            h,
            8,
            &[(1, 1)],
            std::slice::from_ref(&blocks),
            &scans,
            0,
            None,
        );
        assert_gray8_exact(&jpeg, &blocks, 3, w, h);
    }

    /// Two successive-approximation levels (Al = 2 first scans, then two
    /// refinement passes) — exercises EOBx growth across refinement scans.
    #[test]
    fn sof10_gray8_two_level_sa_roundtrip() {
        let (w, h) = (16usize, 16usize);
        let blocks = gen_blocks(2 * 2, 0x5EED3333, 120, 40, 14);
        let scans: Vec<ScanDesc> = vec![
            (vec![0], 0, 0, 0, 2),
            (vec![0], 1, 63, 0, 2),
            (vec![0], 0, 0, 2, 1),
            (vec![0], 1, 63, 2, 1),
            (vec![0], 0, 0, 1, 0),
            (vec![0], 1, 63, 1, 0),
        ];
        let jpeg = encode_sof10_jpeg(
            w,
            h,
            8,
            &[(1, 1)],
            std::slice::from_ref(&blocks),
            &scans,
            0,
            None,
        );
        assert_gray8_exact(&jpeg, &blocks, 2, w, h);
    }

    /// 4:2:0 three-component: interleaved DC scan (4 luma + 1 Cb + 1 Cr
    /// blocks per MCU) followed by per-component full-band AC scans.
    /// Every output plane is compared sample-exact against the IDCT
    /// reference at its own resolution.
    #[test]
    fn sof10_yuv420_interleaved_dc_roundtrip() {
        let (w, h) = (32usize, 16usize);
        // mcus 2x1: luma 4x2 blocks, chroma 2x1 blocks each.
        let comps = [(2u8, 2u8), (1, 1), (1, 1)];
        let blocks = vec![
            gen_blocks(4 * 2, 0xAAAA0001, 150, 40, 8),
            gen_blocks(2, 0xBBBB0002, 100, 30, 6),
            gen_blocks(2, 0xCCCC0003, 100, 30, 6),
        ];
        let scans: Vec<ScanDesc> = vec![
            (vec![0, 1, 2], 0, 0, 0, 0),
            (vec![0], 1, 63, 0, 0),
            (vec![1], 1, 63, 0, 0),
            (vec![2], 1, 63, 0, 0),
        ];
        let jpeg = encode_sof10_jpeg(w, h, 8, &comps, &blocks, &scans, 0, None);
        let v = decode_planes(&jpeg).expect("decode SOF10 4:2:0");
        assert_eq!(v.planes.len(), 3);
        let dims = [(w, h, 4usize), (w / 2, h / 2, 2), (w / 2, h / 2, 2)];
        for ci in 0..3 {
            let (cw, ch, bx) = dims[ci];
            assert_eq!(v.planes[ci].stride, cw, "plane {ci} stride");
            let want = expected_plane_8(&blocks[ci], bx, cw, ch);
            assert_eq!(v.planes[ci].data, want, "plane {ci} samples");
        }
    }

    /// Restart markers: stats + DC prediction + Q-coder re-initialise at
    /// every RSTn within every scan, in lockstep with the encoder.
    #[test]
    fn sof10_restart_interval_roundtrip() {
        let (w, h) = (32usize, 16usize);
        let blocks = gen_blocks(4 * 2, 0x12345678, 160, 45, 9);
        let scans: Vec<ScanDesc> = vec![
            (vec![0], 0, 0, 0, 1),
            (vec![0], 1, 63, 0, 1),
            (vec![0], 0, 0, 1, 0),
            (vec![0], 1, 63, 1, 0),
        ];
        let jpeg = encode_sof10_jpeg(
            w,
            h,
            8,
            &[(1, 1)],
            std::slice::from_ref(&blocks),
            &scans,
            3,
            None,
        );
        assert!(
            jpeg.windows(2)
                .any(|x| x[0] == 0xFF && (0xD0..=0xD7).contains(&x[1])),
            "no RSTn marker found in the scan"
        );
        assert_gray8_exact(&jpeg, &blocks, 4, w, h);
    }

    /// DAC-overridden AC conditioning (Kx = 20): both sides must place the
    /// X2.. magnitude bins on the same low/high side of the threshold or
    /// the bin streams desynchronise.
    #[test]
    fn sof10_dac_kx_conditioning_roundtrip() {
        let (w, h) = (16usize, 16usize);
        let blocks = gen_blocks(2 * 2, 0x0BAD5EED, 140, 50, 16);
        let scans: Vec<ScanDesc> = vec![(vec![0], 0, 0, 0, 0), (vec![0], 1, 63, 0, 0)];
        let jpeg = encode_sof10_jpeg(
            w,
            h,
            8,
            &[(1, 1)],
            std::slice::from_ref(&blocks),
            &scans,
            0,
            Some(20),
        );
        assert_gray8_exact(&jpeg, &blocks, 2, w, h);
    }

    /// 12-bit grayscale full progression (Annex G process 8): wider
    /// coefficients through the deeper end of the magnitude tree, output
    /// as little-endian `u16` samples with the 2048 level shift.
    #[test]
    fn sof10_gray12_full_progression_roundtrip() {
        let (w, h) = (16usize, 16usize);
        let blocks = gen_blocks(2 * 2, 0x600DCAFE, 4000, 900, 10);
        let scans: Vec<ScanDesc> = vec![
            (vec![0], 0, 0, 0, 1),
            (vec![0], 1, 63, 0, 1),
            (vec![0], 0, 0, 1, 0),
            (vec![0], 1, 63, 1, 0),
        ];
        let jpeg = encode_sof10_jpeg(
            w,
            h,
            12,
            &[(1, 1)],
            std::slice::from_ref(&blocks),
            &scans,
            0,
            None,
        );
        let v = decode_planes(&jpeg).expect("decode SOF10 12-bit");
        assert_eq!(v.planes.len(), 1);
        assert_eq!(v.planes[0].stride, w * 2);
        let want = expected_plane_12(&blocks, 2, w, h);
        for i in 0..w * h {
            let got = u16::from_le_bytes([v.planes[0].data[i * 2], v.planes[0].data[i * 2 + 1]]);
            assert_eq!(got, want[i], "sample mismatch at {i}");
        }
    }

    /// 4-component (CMYK-class, no APP14 → plain pass-through) progressive
    /// arithmetic: interleaved DC + per-component AC scans, packed `Cmyk`
    /// output compared sample-exact.
    #[test]
    fn sof10_cmyk_spectral_selection_roundtrip() {
        let (w, h) = (16usize, 8usize);
        let comps = [(1u8, 1u8); 4];
        let blocks: Vec<Vec<[i32; 64]>> = (0..4)
            .map(|ci| gen_blocks(2, 0x4444_0000 + ci as u32, 120, 35, 7))
            .collect();
        let mut scans: Vec<ScanDesc> = vec![(vec![0, 1, 2, 3], 0, 0, 0, 0)];
        for ci in 0..4 {
            scans.push((vec![ci], 1, 63, 0, 0));
        }
        let jpeg = encode_sof10_jpeg(w, h, 8, &comps, &blocks, &scans, 0, None);
        let v = decode_planes(&jpeg).expect("decode SOF10 CMYK");
        assert_eq!(v.planes.len(), 1);
        assert_eq!(v.planes[0].stride, w * 4);
        let want: Vec<Vec<u8>> = blocks
            .iter()
            .map(|b| expected_plane_8(b, 2, w, h))
            .collect();
        for i in 0..w * h {
            for ci in 0..4 {
                assert_eq!(
                    v.planes[0].data[i * 4 + ci],
                    want[ci][i],
                    "component {ci} mismatch at sample {i}"
                );
            }
        }
    }

    /// SOF10 only accepts P = 8 / P = 12 — a 10-bit frame is rejected
    /// with `Unsupported`, not a desynchronised decode.
    #[test]
    fn sof10_unsupported_precision_rejected() {
        let (w, h) = (8usize, 8usize);
        let blocks = gen_blocks(1, 1, 50, 10, 3);
        let scans: Vec<ScanDesc> = vec![(vec![0], 0, 0, 0, 0)];
        let jpeg = encode_sof10_jpeg(w, h, 10, &[(1, 1)], &[blocks], &scans, 0, None);
        let err = decode_planes(&jpeg).expect_err("expected decode error");
        assert!(
            matches!(err, crate::error::MjpegError::Unsupported(_)),
            "expected Unsupported, got {err:?}"
        );
    }

    // ---- Hierarchical arithmetic DCT (SOF9/10 + SOF13/14) ----------------
    //
    // T.81 §K.7.2.1 pairs the DCT non-differential first frame (here SOF9
    // sequential / SOF10 progressive, arithmetic-coded) with differential
    // refinement frames (SOF13 sequential / SOF14 progressive). The §J.2.3.1
    // differential decoder model decodes each block's DC directly (no
    // inter-block prediction) and IDCTs without the level shift; the result
    // is added modulo 2^16 to the upsampled reference (§J.2.1). These tests
    // build the streams with the same Q-coder encoder scaffolding used for
    // the standalone SOF10 round-trips and confirm the assembled image is the
    // sample-exact §J.2.1 reconstruction.

    /// Encode a single grayscale block's worth of coefficients as one
    /// **sequential** arithmetic block (DC diff + full AC band) — encoder
    /// mirror of `decode_arith_block`. `differential` zeroes the DC predictor
    /// before this block (§J.2.3.1).
    fn encode_seq_arith_block(
        e: &mut ArithEncoder,
        dc: &mut DcStats,
        ac: &mut AcStats,
        pr: &mut DcPredictor,
        block: &[i32; 64],
        differential: bool,
    ) {
        if differential {
            pr.pred = 0;
        }
        let diff = block[0] - pr.pred;
        encode_dc_diff(e, dc, pr, diff);
        pr.pred = block[0];
        encode_ac_band(e, ac, block, 1, 63);
    }

    /// Append a frame to a hierarchical stream: the SOF marker + frame header
    /// (P, Y, X, single grayscale component H=V=1) followed by one
    /// sequential or progressive scan covering `blocks`. `sof_marker` is
    /// 0xC9 (SOF9, sequential) or 0xCA (SOF10, progressive→single full DC+AC
    /// is modelled as a sequential block here for simplicity) — for the
    /// differential variants 0xCD (SOF13) / 0xCE (SOF14). `progressive`
    /// selects the scan structure; we use a single sequential block for the
    /// sequential markers and a DC+AC two-scan split for the progressive
    /// ones. All quantiser values are 1.
    #[allow(clippy::too_many_arguments)]
    fn append_hier_gray_dct_frame(
        out: &mut Vec<u8>,
        sof_marker: u8,
        w: usize,
        h: usize,
        blocks: &[[i32; 64]],
        blocks_x: usize,
        differential: bool,
        progressive: bool,
    ) {
        // Frame header body.
        let mut sof = vec![8u8];
        sof.extend_from_slice(&(h as u16).to_be_bytes());
        sof.extend_from_slice(&(w as u16).to_be_bytes());
        sof.push(1);
        sof.extend_from_slice(&[1, 0x11, 0]); // comp 1, H=V=1, qt 0
        put_seg(out, sof_marker, &sof);

        let blocks_y = blocks.len() / blocks_x;
        if progressive {
            // DC scan (Ss=Se=0) then AC band scan (Ss=1,Se=63).
            for (ss, se) in [(0u8, 0u8), (1u8, 63u8)] {
                let sos = vec![1u8, 1, 0x00, ss, se, 0x00];
                put_seg(out, 0xDA, &sos);
                let mut dc = DcStats::new();
                let mut pr = DcPredictor::new();
                let mut ac = AcStats::new();
                let mut enc = ArithEncoder::new();
                for by in 0..blocks_y {
                    for bx in 0..blocks_x {
                        let b = &blocks[by * blocks_x + bx];
                        if ss == 0 {
                            if differential {
                                pr.pred = 0;
                            }
                            encode_dc_unit(&mut enc, &mut dc, &mut pr, b[0], 0, 0);
                        } else {
                            encode_ac_band(&mut enc, &mut ac, b, 1, 63);
                        }
                    }
                }
                out.extend_from_slice(&enc.finish());
            }
        } else {
            let sos = vec![1u8, 1, 0x00, 0, 63, 0x00];
            put_seg(out, 0xDA, &sos);
            let mut dc = DcStats::new();
            let mut pr = DcPredictor::new();
            let mut ac = AcStats::new();
            let mut enc = ArithEncoder::new();
            for by in 0..blocks_y {
                for bx in 0..blocks_x {
                    let b = &blocks[by * blocks_x + bx];
                    encode_seq_arith_block(&mut enc, &mut dc, &mut ac, &mut pr, b, differential);
                }
            }
            out.extend_from_slice(&enc.finish());
        }
    }

    /// Build a DHP frame header body (§B.3.2): same shape as a frame header,
    /// single grayscale component H=V=1, at the completed-image resolution.
    fn dhp_gray_body(w: usize, h: usize) -> Vec<u8> {
        let mut b = vec![8u8];
        b.extend_from_slice(&(h as u16).to_be_bytes());
        b.extend_from_slice(&(w as u16).to_be_bytes());
        b.push(1);
        b.extend_from_slice(&[1, 0x11, 0]);
        b
    }

    /// Reconstruct the §J.2.1 grayscale reference for a differential DCT
    /// block stream: the difference is `idct(block)` with no level shift,
    /// added modulo 2^16 to the upsampled reference, then folded into
    /// 0..=255.
    fn diff_idct_block(block: &[i32; 64]) -> [i32; 64] {
        let mut nat = [0.0f32; 64];
        for k in 0..64 {
            nat[ZIGZAG[k]] = block[k] as f32;
        }
        idct8x8(&mut nat);
        let mut out = [0i32; 64];
        for i in 0..64 {
            out[i] = (nat[i].round() as i32) & 0xFFFF;
        }
        out
    }

    /// Single-stage grayscale SOF9 hierarchical DCT progression decodes to
    /// the same pixels as a direct IDCT render of the source coefficients —
    /// confirming the DHP-prefixed arithmetic DCT path reconstructs the
    /// non-differential first frame correctly.
    #[test]
    fn hier_sof9_gray_single_stage_matches_idct() {
        let (w, h) = (16usize, 16usize);
        let blocks_x = 2;
        let blocks = gen_blocks(blocks_x * 2, 0x9A9A0001, 180, 50, 10);
        let mut out = vec![0xFF, 0xD8]; // SOI
        let mut dqt = vec![0u8];
        dqt.extend(std::iter::repeat_n(1u8, 64));
        put_seg(&mut out, 0xDB, &dqt);
        put_seg(&mut out, 0xDE, &dhp_gray_body(w, h)); // DHP
        append_hier_gray_dct_frame(&mut out, 0xC9, w, h, &blocks, blocks_x, false, false);
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let v = decode_planes(&out).expect("decode hierarchical SOF9");
        assert_eq!(v.planes.len(), 1);
        assert_eq!(v.planes[0].stride, w);
        let want = expected_plane_8(&blocks, blocks_x, w, h);
        assert_eq!(v.planes[0].data, want);
    }

    /// Two-stage grayscale SOF9 + SOF13 differential progression (same
    /// resolution, no EXP): the SOF13 frame's IDCT (no level shift) is added
    /// modulo 2^16 to the first-frame reference and folded into 0..=255.
    #[test]
    fn hier_sof9_sof13_gray_differential_roundtrip() {
        let (w, h) = (16usize, 16usize);
        let blocks_x = 2;
        let base = gen_blocks(blocks_x * 2, 0x1313AA01, 150, 40, 8);
        // Small differential corrections.
        let diff = gen_blocks(blocks_x * 2, 0x1313BB02, 6, 4, 5);
        let mut out = vec![0xFF, 0xD8];
        let mut dqt = vec![0u8];
        dqt.extend(std::iter::repeat_n(1u8, 64));
        put_seg(&mut out, 0xDB, &dqt);
        put_seg(&mut out, 0xDE, &dhp_gray_body(w, h));
        append_hier_gray_dct_frame(&mut out, 0xC9, w, h, &base, blocks_x, false, false);
        append_hier_gray_dct_frame(&mut out, 0xCD, w, h, &diff, blocks_x, true, false);
        out.extend_from_slice(&[0xFF, 0xD9]);

        let v = decode_planes(&out).expect("decode hierarchical SOF9+SOF13");
        assert_eq!(v.planes.len(), 1);

        // Reference: base render (level-shifted, clamped) then + diff IDCT
        // mod 2^16, folded to 0..=255.
        let base_plane = expected_plane_8(&base, blocks_x, w, h);
        let blocks_y = base.len() / blocks_x;
        let bw = blocks_x * 8;
        let mut full = vec![0u32; bw * blocks_y * 8];
        for (bi, b) in base.iter().enumerate() {
            // Re-expand base into the full grid as u32 references.
            let bx = bi % blocks_x;
            let by = bi / blocks_x;
            let mut nat = [0.0f32; 64];
            for k in 0..64 {
                nat[ZIGZAG[k]] = b[k] as f32;
            }
            idct8x8(&mut nat);
            for j in 0..8 {
                for i in 0..8 {
                    let v = nat[j * 8 + i] + 128.0;
                    let px = if v <= 0.0 {
                        0
                    } else if v >= 255.0 {
                        255
                    } else {
                        v.round() as u32
                    };
                    full[(by * 8 + j) * bw + bx * 8 + i] = px;
                }
            }
        }
        let mut want = vec![0u8; w * h];
        for (bi, d) in diff.iter().enumerate() {
            let bx = bi % blocks_x;
            let by = bi / blocks_x;
            let dblk = diff_idct_block(d);
            for j in 0..8 {
                for i in 0..8 {
                    let gx = bx * 8 + i;
                    let gy = by * 8 + j;
                    if gx >= w || gy >= h {
                        continue;
                    }
                    let r = full[gy * bw + gx];
                    let sum = (r.wrapping_add(dblk[j * 8 + i] as u32) & 0xFFFF) & 0xFF;
                    want[gy * w + gx] = sum as u8;
                }
            }
        }
        let _ = base_plane;
        assert_eq!(v.planes[0].data, want, "SOF13 differential reconstruction");
    }

    /// Two-stage grayscale SOF10 + SOF14 progressive differential
    /// progression (same resolution, no EXP). The non-differential SOF10
    /// frame and the differential SOF14 frame both split into a DC scan and
    /// an AC band scan; the SOF14 DC scan decodes directly (§J.2.3.1).
    #[test]
    fn hier_sof10_sof14_gray_differential_roundtrip() {
        let (w, h) = (16usize, 16usize);
        let blocks_x = 2;
        let base = gen_blocks(blocks_x * 2, 0x1414AA01, 150, 40, 8);
        let diff = gen_blocks(blocks_x * 2, 0x1414BB02, 6, 4, 5);
        let mut out = vec![0xFF, 0xD8];
        let mut dqt = vec![0u8];
        dqt.extend(std::iter::repeat_n(1u8, 64));
        put_seg(&mut out, 0xDB, &dqt);
        put_seg(&mut out, 0xDE, &dhp_gray_body(w, h));
        append_hier_gray_dct_frame(&mut out, 0xCA, w, h, &base, blocks_x, false, true);
        append_hier_gray_dct_frame(&mut out, 0xCE, w, h, &diff, blocks_x, true, true);
        out.extend_from_slice(&[0xFF, 0xD9]);

        let v = decode_planes(&out).expect("decode hierarchical SOF10+SOF14");
        assert_eq!(v.planes.len(), 1);

        // Same §J.2.1 reference reconstruction as the SOF13 case.
        let blocks_y = base.len() / blocks_x;
        let bw = blocks_x * 8;
        let mut full = vec![0u32; bw * blocks_y * 8];
        for (bi, b) in base.iter().enumerate() {
            let bx = bi % blocks_x;
            let by = bi / blocks_x;
            let mut nat = [0.0f32; 64];
            for k in 0..64 {
                nat[ZIGZAG[k]] = b[k] as f32;
            }
            idct8x8(&mut nat);
            for j in 0..8 {
                for i in 0..8 {
                    let val = nat[j * 8 + i] + 128.0;
                    let px = if val <= 0.0 {
                        0
                    } else if val >= 255.0 {
                        255
                    } else {
                        val.round() as u32
                    };
                    full[(by * 8 + j) * bw + bx * 8 + i] = px;
                }
            }
        }
        let mut want = vec![0u8; w * h];
        for (bi, d) in diff.iter().enumerate() {
            let bx = bi % blocks_x;
            let by = bi / blocks_x;
            let dblk = diff_idct_block(d);
            for j in 0..8 {
                for i in 0..8 {
                    let gx = bx * 8 + i;
                    let gy = by * 8 + j;
                    if gx >= w || gy >= h {
                        continue;
                    }
                    let r = full[gy * bw + gx];
                    let sum = (r.wrapping_add(dblk[j * 8 + i] as u32) & 0xFFFF) & 0xFF;
                    want[gy * w + gx] = sum as u8;
                }
            }
        }
        assert_eq!(v.planes[0].data, want, "SOF14 differential reconstruction");
    }

    /// A SOF13 (arithmetic) differential frame refining a SOF0 (Huffman)
    /// non-differential frame is a malformed mix of coders (§K.7.2) and must
    /// be rejected, not silently desynchronised.
    #[test]
    fn hier_coder_mismatch_rejected() {
        // Build: SOI, DHP, SOF0 (Huffman baseline, trivial), then a SOF13.
        // We only need the decoder to reach the coder-mismatch check, so the
        // first frame is the smallest valid Huffman baseline.
        let (w, h) = (8usize, 8usize);
        let mut out = vec![0xFF, 0xD8];
        let mut dqt = vec![0u8];
        dqt.extend(std::iter::repeat_n(1u8, 64));
        put_seg(&mut out, 0xDB, &dqt);
        put_seg(&mut out, 0xDE, &dhp_gray_body(w, h));
        // Minimal Huffman SOF0 + DHT + a single all-zero block scan.
        let mut sof = vec![8u8];
        sof.extend_from_slice(&(h as u16).to_be_bytes());
        sof.extend_from_slice(&(w as u16).to_be_bytes());
        sof.push(1);
        sof.extend_from_slice(&[1, 0x11, 0]);
        put_seg(&mut out, 0xC0, &sof); // SOF0
        // DHT: DC table 0 + AC table 0, single code 0-length-1 for value 0.
        let dht_dc = [
            0x00, // Tc=0, Th=0
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,    // one 1-bit code
            0x00, // value 0
        ];
        put_seg(&mut out, 0xC4, &dht_dc);
        let dht_ac = [
            0x10, // Tc=1, Th=0
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, // EOB
        ];
        put_seg(&mut out, 0xC4, &dht_ac);
        let sos = vec![1u8, 1, 0x00, 0, 63, 0x00];
        put_seg(&mut out, 0xDA, &sos);
        // Entropy: DC code "0" (1 bit) then AC EOB "0" (1 bit) → byte 0x00.
        out.push(0x00);
        // SOF13 differential frame (arith) refining the Huffman base.
        let diff = gen_blocks(1, 0x1313CC03, 4, 3, 3);
        append_hier_gray_dct_frame(&mut out, 0xCD, w, h, &diff, 1, true, false);
        out.extend_from_slice(&[0xFF, 0xD9]);

        let err = decode_planes(&out).expect_err("coder mismatch must error");
        assert!(
            matches!(err, crate::error::MjpegError::InvalidData(_)),
            "expected InvalidData for coder mismatch, got {err:?}"
        );
    }
}

#[cfg(test)]
mod dnl_unit_tests {
    use super::resolve_dnl_height;
    use crate::jpeg::markers;

    /// Append one length-prefixed marker segment (T.81 §B.1.1.4).
    fn put_seg(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
        out.extend_from_slice(&[0xFF, marker]);
        out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(payload);
    }

    /// Build a minimal single-component frame whose SOF codes the given
    /// `y` value, optionally followed by a `DNL nl` segment after the
    /// (empty placeholder) first scan. Returns the post-SOI byte slice
    /// that `resolve_dnl_height` consumes.
    fn build(y: u16, dnl: Option<u16>) -> Vec<u8> {
        let mut out = Vec::new();
        // SOF0: P=8, Y, X=16, Nf=1, one component 1x1 / Tq=0.
        let mut sof = vec![8u8];
        sof.extend_from_slice(&y.to_be_bytes());
        sof.extend_from_slice(&16u16.to_be_bytes());
        sof.push(1); // Nf
        sof.extend_from_slice(&[1, 0x11, 0]);
        put_seg(&mut out, markers::SOF0, &sof);
        // SOS: Ns=1, Cs=1 Td/Ta=0, Ss=0 Se=63 Ah/Al=0.
        put_seg(&mut out, markers::SOS, &[1, 1, 0, 0, 63, 0]);
        // A token entropy byte so the scan is non-empty.
        out.push(0x00);
        if let Some(nl) = dnl {
            put_seg(&mut out, markers::DNL, &nl.to_be_bytes());
        }
        out.extend_from_slice(&[0xFF, markers::EOI]);
        out
    }

    #[test]
    fn non_zero_y_needs_no_resolution() {
        let data = build(16, None);
        assert_eq!(resolve_dnl_height(&data).unwrap(), None);
    }

    #[test]
    fn zero_y_with_dnl_resolves() {
        let data = build(0, Some(123));
        assert_eq!(resolve_dnl_height(&data).unwrap(), Some(123));
    }

    #[test]
    fn zero_y_without_dnl_errors() {
        let data = build(0, None);
        assert!(resolve_dnl_height(&data).is_err());
    }

    #[test]
    fn zero_y_zero_nl_errors() {
        let data = build(0, Some(0));
        assert!(resolve_dnl_height(&data).is_err());
    }
}
