//! Quantised DCT coefficients — the level below samples (#21).
//!
//! A DCT-based JPEG stream (T.81 Annex F sequential, Annex G
//! progressive, Huffman or arithmetic) codes, per component, a grid of
//! 8 × 8 blocks of quantised DCT coefficients `Sq_vu` (§A.3.4) together
//! with the quantisation tables `Q_vu` (§B.2.4.1) the decoder multiplies
//! them by before the inverse DCT (§A.3.5: `R_vu = Sq_vu × Q_vu`).
//! [`read_coefficients`] stops there: it runs the entropy decoder over
//! every scan and returns the coefficients and tables without
//! dequantising or transforming, so a caller can run its own inverse
//! DCT, inspect the quantisation, or transform the image losslessly in
//! the coefficient domain. [`encode_coefficients`] goes the other way —
//! it entropy-codes a [`JpegCoefficients`] record (Huffman, sequential
//! or progressive, typical or optimal tables) without touching a single
//! coefficient, so `encode_coefficients(&read_coefficients(b)?, …)` is a
//! lossless transcode of `b`. [`decode_coefficients`] renders a record
//! to samples with the crate's own inverse DCT.
//!
//! # Layout
//!
//! Each [`CoefficientComponent`] holds its blocks in raster order on
//! the **MCU-padded** grid of §A.2.4: `blocks_wide = mcus_x × Hi` by
//! `blocks_high = mcus_y × Vi` (`mcus_x = ⌈X / (8 × Hmax)⌉`, `mcus_y =
//! ⌈Y / (8 × Vmax)⌉`) — for the usual `1 × 1` single-component frame
//! that is `⌈X / 8⌉ × ⌈Y / 8⌉`. [`JpegCoefficients::block_grid`] computes it;
//! [`JpegCoefficients::block_extent`] gives the `⌈xi / 8⌉ × ⌈yi / 8⌉`
//! blocks that cover real samples (§A.1.1) — the rest are padding,
//! coded only by interleaved scans. Within a block the 64 coefficients
//! are in natural order, row-major by vertical frequency: index
//! `v × 8 + u` holds `Sq_vu` (`[0]` is the DC coefficient), not the
//! zig-zag order of Figure A.6. Quantisation tables use the same natural
//! order.
//!
//! Hierarchical sequences (DHP) and the lossless processes (SOF3 /
//! SOF11) are refused with [`Error::Unsupported`](crate::Error): the
//! former code differential frames, the latter carry no DCT
//! coefficients.
//!
//! Builds without `oxideav-core`.

use crate::error::{MjpegError as Error, Result};
use crate::image::{DecodeOptions, JpegImage, Metadata};
use crate::jpeg::inspect::SofKind;
use crate::t81::{EncodeOptions, HuffmanTables, ScanScript, ScanSpec};

/// One component of a [`JpegCoefficients`] record.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct CoefficientComponent {
    /// Component identifier `Ci` (§B.2.2).
    pub id: u8,
    /// Horizontal sampling factor `Hi` (1..=4).
    pub h: u8,
    /// Vertical sampling factor `Vi` (1..=4).
    pub v: u8,
    /// Quantisation table destination `Tqi` (0..=3).
    pub quant_id: u8,
    /// The blocks on the MCU-padded grid, raster order
    /// ([`JpegCoefficients::block_grid`]); each block in natural order
    /// (`v × 8 + u`).
    pub blocks: Vec<[i32; 64]>,
}

impl CoefficientComponent {
    /// A component with the given identifier, sampling factors and
    /// quantisation destination, and no blocks yet.
    pub fn new(id: u8, h: u8, v: u8, quant_id: u8) -> Self {
        Self {
            id,
            h,
            v,
            quant_id,
            blocks: Vec::new(),
        }
    }

    /// Set the blocks (MCU-padded grid, raster order, natural order
    /// within each block).
    #[must_use]
    pub fn with_blocks(mut self, blocks: Vec<[i32; 64]>) -> Self {
        self.blocks = blocks;
        self
    }
}

/// The quantised DCT coefficients and quantisation tables of one
/// DCT-based frame (see the [module docs](self) for the layout).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct JpegCoefficients {
    /// Frame width `X`.
    pub width: u16,
    /// Frame height `Y` (the DNL-supplied line count when the frame
    /// header codes `Y = 0`).
    pub height: u16,
    /// Sample precision `P`: 8 or 12.
    pub precision: u8,
    /// The frame's coding process as read (`None` for a record built by
    /// hand); informational — [`encode_coefficients`] codes with the
    /// process its options select.
    pub kind: Option<SofKind>,
    /// Quantisation tables by destination, natural order (`v × 8 + u`).
    pub quant_tables: [Option<[u16; 64]>; 4],
    /// The frame components, in frame-header order.
    pub components: Vec<CoefficientComponent>,
    /// The Adobe APP14 colour-transform flag the stream carried (T.872
    /// §6.5.3), if any: `0` RGB / complemented CMYK, `1` YCbCr, `2`
    /// YCCK. [`encode_coefficients`] writes it back (the coefficients
    /// are not colour-converted).
    pub adobe_transform: Option<u8>,
    /// The `JFIF` `APP0` segment was present.
    pub jfif: bool,
    /// The ICC / Exif / XMP / `COM` metadata of the stream
    /// ([`crate::read_metadata`]).
    pub metadata: Metadata,
    /// The scan headers of a progressive source, as a script over the
    /// record's components (`None` for a sequential source or a record
    /// built by hand). Informational, like `kind`: pass it to
    /// [`EncodeOptions::with_scans`] to write the same progression (a
    /// source whose scans stop short of full precision is refused
    /// there).
    pub scans: Option<ScanScript>,
    /// Per component, the entropy-table destinations its scans selected
    /// in the source: (`Td` of its first DC scan, `Ta` of its first AC
    /// scan). Empty for a record built by hand. Informational:
    /// [`encode_coefficients`] uses the `Td` values as the components'
    /// destinations under [`StreamLayout::LibjpegCompatible`](crate::t81::StreamLayout::LibjpegCompatible)
    /// and its own assignment (0 for the first component, 1 for the
    /// others) otherwise.
    pub entropy_tables: Vec<(u8, u8)>,
}

impl JpegCoefficients {
    /// An empty record for a `width × height` frame at precision `P`.
    pub fn new(width: u16, height: u16, precision: u8) -> Self {
        Self {
            width,
            height,
            precision,
            ..Self::default()
        }
    }

    /// Set quantisation table `tq` (natural order).
    #[must_use]
    pub fn with_quant_table(mut self, tq: usize, table: [u16; 64]) -> Self {
        self.quant_tables[tq & 3] = Some(table);
        self
    }

    /// Append a component.
    #[must_use]
    pub fn with_component(mut self, c: CoefficientComponent) -> Self {
        self.components.push(c);
        self
    }

    /// Set the Adobe APP14 colour-transform flag.
    #[must_use]
    pub fn with_adobe_transform(mut self, t: Option<u8>) -> Self {
        self.adobe_transform = t;
        self
    }

    /// Set the per-component entropy-table destinations (`Td`, `Ta`).
    #[must_use]
    pub fn with_entropy_tables(mut self, tables: Vec<(u8, u8)>) -> Self {
        self.entropy_tables = tables;
        self
    }

    /// Set the metadata.
    #[must_use]
    pub fn with_metadata(mut self, m: Metadata) -> Self {
        self.metadata = m;
        self
    }

    fn max_factors(&self) -> (usize, usize) {
        let h = self
            .components
            .iter()
            .map(|c| c.h)
            .max()
            .unwrap_or(1)
            .max(1);
        let v = self
            .components
            .iter()
            .map(|c| c.v)
            .max()
            .unwrap_or(1)
            .max(1);
        (h as usize, v as usize)
    }

    /// `(blocks_wide, blocks_high)` of component `ci`'s MCU-padded block
    /// grid — the shape of [`CoefficientComponent::blocks`].
    pub fn block_grid(&self, ci: usize) -> (usize, usize) {
        let c = &self.components[ci];
        let (hm, vm) = self.max_factors();
        let mcus_x = (self.width as usize).div_ceil(8 * hm);
        let mcus_y = (self.height as usize).div_ceil(8 * vm);
        (mcus_x * c.h as usize, mcus_y * c.v as usize)
    }

    /// `(⌈xi / 8⌉, ⌈yi / 8⌉)`: the blocks of component `ci` that cover
    /// real samples (§A.1.1 `xi = ⌈X × Hi / Hmax⌉`).
    pub fn block_extent(&self, ci: usize) -> (usize, usize) {
        let c = &self.components[ci];
        let (hm, vm) = self.max_factors();
        let xi = (self.width as usize * c.h as usize).div_ceil(hm);
        let yi = (self.height as usize * c.v as usize).div_ceil(vm);
        (xi.div_ceil(8), yi.div_ceil(8))
    }

    /// The MCU size in samples, `(8 · Hmax, 8 · Vmax)`.
    pub fn mcu_size(&self) -> (usize, usize) {
        let (hm, vm) = self.max_factors();
        (8 * hm, 8 * vm)
    }

    /// A record with the same frame-level fields (precision, process,
    /// Adobe flag, JFIF presence, metadata) for a `width × height`
    /// frame, without tables or components.
    fn like(&self, width: u16, height: u16) -> Self {
        Self {
            width,
            height,
            precision: self.precision,
            kind: self.kind,
            quant_tables: [None; 4],
            components: Vec::new(),
            adobe_transform: self.adobe_transform,
            jfif: self.jfif,
            metadata: self.metadata.clone(),
            scans: self.scans.clone(),
            entropy_tables: self.entropy_tables.clone(),
        }
    }

    /// The picture transposed (mirrored about its main diagonal),
    /// exactly: block rows and columns swap, each block's `u` and `v`
    /// swap, the sampling factors `H` and `V` swap and the quantisation
    /// tables are transposed. The §A.3.3 transform is separable and
    /// symmetric in its two axes, so the decoded samples are the
    /// transposed samples. Valid for every frame size: the padding
    /// stays on the right and bottom edges.
    pub fn transposed(&self) -> Self {
        let mut out = self.like(self.height, self.width);
        for (tq, t) in self.quant_tables.iter().enumerate() {
            out.quant_tables[tq] = t.map(|t| std::array::from_fn(|i| t[(i % 8) * 8 + i / 8]));
        }
        for (ci, comp) in self.components.iter().enumerate() {
            let (bw, bh) = self.block_grid(ci);
            let mut blocks = vec![[0i32; 64]; bw * bh];
            for by in 0..bh {
                for bx in 0..bw {
                    let b = &comp.blocks[by * bw + bx];
                    blocks[bx * bh + by] = std::array::from_fn(|i| b[(i % 8) * 8 + i / 8]);
                }
            }
            out.components.push(
                CoefficientComponent::new(comp.id, comp.v, comp.h, comp.quant_id)
                    .with_blocks(blocks),
            );
        }
        out
    }

    /// Mirror the block grid along one axis, negating the odd
    /// frequencies of that axis (a basis function of odd index is
    /// antisymmetric about the block centre, §A.3.3).
    fn mirrored(&self, horizontal: bool) -> Result<Self> {
        let (mw, mh) = self.mcu_size();
        let (extent, mcu, axis) = if horizontal {
            (self.width as usize, mw, "width")
        } else {
            (self.height as usize, mh, "height")
        };
        if !extent.is_multiple_of(mcu) {
            return Err(Error::unsupported(format!(
                "JPEG coefficients: a mirror needs the frame {axis} ({extent}) to be a multiple of the MCU size ({mcu}); the partial MCU would move to the leading edge (crop to whole MCUs first)"
            )));
        }
        let mut out = self.clone();
        for (ci, comp) in out.components.iter_mut().enumerate() {
            let (bw, bh) = self.block_grid(ci);
            let src = &self.components[ci].blocks;
            for by in 0..bh {
                for bx in 0..bw {
                    let (sx, sy) = if horizontal {
                        (bw - 1 - bx, by)
                    } else {
                        (bx, bh - 1 - by)
                    };
                    let b = &src[sy * bw + sx];
                    comp.blocks[by * bw + bx] = std::array::from_fn(|i| {
                        let odd = if horizontal { i % 8 } else { i / 8 } & 1 != 0;
                        if odd { -b[i] } else { b[i] }
                    });
                }
            }
        }
        Ok(out)
    }

    /// The picture mirrored left ↔ right, exactly. The frame width must
    /// be a multiple of the MCU width ([`Self::mcu_size`]);
    /// `Error::Unsupported` otherwise (see [`Self::cropped`]).
    pub fn flipped_horizontal(&self) -> Result<Self> {
        self.mirrored(true)
    }

    /// The picture mirrored top ↔ bottom, exactly. The frame height
    /// must be a multiple of the MCU height.
    pub fn flipped_vertical(&self) -> Result<Self> {
        self.mirrored(false)
    }

    /// The picture rotated clockwise by `quarter_turns × 90°` (taken
    /// modulo 4), exactly: a transpose and / or mirrors. The dimension
    /// that ends up mirrored must be a multiple of the MCU size: the
    /// height for one quarter turn, both for two, the width for three.
    pub fn rotated(&self, quarter_turns: u8) -> Result<Self> {
        match quarter_turns % 4 {
            0 => Ok(self.clone()),
            1 => self.transposed().flipped_horizontal(),
            2 => self.flipped_horizontal()?.flipped_vertical(),
            _ => self.transposed().flipped_vertical(),
        }
    }

    /// The `width × height` region whose top-left sample is `(left,
    /// top)`, exactly: whole blocks are copied, so `left` and `top`
    /// must be multiples of the MCU size ([`Self::mcu_size`]) and the
    /// region must lie inside the frame. The size is free; a region
    /// that ends inside an MCU keeps that MCU's blocks as its padding.
    /// `cropped(0, 0, w − w % mcu_w, h − h % mcu_h)` trims a frame to
    /// whole MCUs.
    pub fn cropped(&self, left: u32, top: u32, width: u32, height: u32) -> Result<Self> {
        let (mw, mh) = self.mcu_size();
        let (l, t, w, h) = (left as usize, top as usize, width as usize, height as usize);
        if w == 0 || h == 0 || l + w > self.width as usize || t + h > self.height as usize {
            return Err(Error::invalid(format!(
                "JPEG coefficients: crop {w}x{h}+{l}+{t} outside the {}x{} frame",
                self.width, self.height
            )));
        }
        if !l.is_multiple_of(mw) || !t.is_multiple_of(mh) {
            return Err(Error::unsupported(format!(
                "JPEG coefficients: crop origin ({l}, {t}) must be a multiple of the MCU size {mw}x{mh}"
            )));
        }
        let mut out = self.like(width as u16, height as u16);
        out.quant_tables = self.quant_tables;
        // The component list first: the new grid depends on its factors.
        for comp in &self.components {
            out.components.push(CoefficientComponent::new(
                comp.id,
                comp.h,
                comp.v,
                comp.quant_id,
            ));
        }
        for (ci, comp) in self.components.iter().enumerate() {
            let (bw, _) = self.block_grid(ci);
            let (nw, nh) = out.block_grid(ci);
            let (x0, y0) = (l / mw * comp.h as usize, t / mh * comp.v as usize);
            let mut blocks = Vec::with_capacity(nw * nh);
            for by in 0..nh {
                let row = (y0 + by) * bw + x0;
                blocks.extend_from_slice(&comp.blocks[row..row + nw]);
            }
            out.components[ci].blocks = blocks;
        }
        Ok(out)
    }

    /// Check the record: geometry, sampling factors, table references
    /// (every entry `Qk ≥ 1`; 16-bit entries are kept even at `P = 8`,
    /// where Table B.4 asks for 8-bit ones, so such streams transcode
    /// as read),
    /// block counts, and the coefficient magnitudes the Huffman coding
    /// of Tables F.1 / F.2 can carry: AC `|Sq| < 2^(P + 2)` (category ≤
    /// 10 at `P = 8`, ≤ 14 at `P = 12`), DC `|Sq| < 2^(P + 3)` (the DC
    /// difference between neighbouring blocks must still fit category
    /// 11 / 15; a record that breaks that is refused when it is coded).
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(Error::invalid("JPEG coefficients: zero frame dimension"));
        }
        if self.precision != 8 && self.precision != 12 {
            return Err(Error::invalid(format!(
                "JPEG coefficients: precision {} (DCT processes use 8 or 12)",
                self.precision
            )));
        }
        if self.entropy_tables.iter().any(|t| t.0 > 3 || t.1 > 3) {
            return Err(Error::invalid(
                "JPEG coefficients: entropy-table destination out of range (0..=3)",
            ));
        }
        if self.components.is_empty() || self.components.len() > 4 {
            return Err(Error::invalid(format!(
                "JPEG coefficients: {} components (1..=4)",
                self.components.len()
            )));
        }
        let ac_limit = 1i32 << (self.precision + 2);
        let dc_limit = ac_limit << 1;
        for (ci, c) in self.components.iter().enumerate() {
            if !(1..=4).contains(&c.h) || !(1..=4).contains(&c.v) {
                return Err(Error::invalid(format!(
                    "JPEG coefficients: component {ci} sampling {}x{} (1..=4)",
                    c.h, c.v
                )));
            }
            if c.quant_id > 3 || self.quant_tables[c.quant_id as usize].is_none() {
                return Err(Error::invalid(format!(
                    "JPEG coefficients: component {ci} references undefined quantisation table {}",
                    c.quant_id
                )));
            }
            let (bw, bh) = self.block_grid(ci);
            if c.blocks.len() != bw * bh {
                return Err(Error::invalid(format!(
                    "JPEG coefficients: component {ci} carries {} blocks, its {bw}x{bh} grid needs {}",
                    c.blocks.len(),
                    bw * bh
                )));
            }
            let bad = c.blocks.iter().any(|b| {
                b[0] <= -dc_limit
                    || b[0] >= dc_limit
                    || b[1..].iter().any(|&q| q <= -ac_limit || q >= ac_limit)
            });
            if bad {
                return Err(Error::invalid(format!(
                    "JPEG coefficients: component {ci} has a coefficient outside DC ±{} / AC ±{} (P = {})",
                    dc_limit - 1,
                    ac_limit - 1,
                    self.precision
                )));
            }
        }
        for t in self.quant_tables.iter().flatten() {
            if t.contains(&0) {
                return Err(Error::invalid(
                    "JPEG coefficients: a quantisation table entry is zero (B.2.4.1: Qk ≥ 1)",
                ));
            }
        }
        Ok(())
    }
}

/// Read the quantised DCT coefficients of a DCT-based JPEG stream
/// (sequential or progressive, Huffman or arithmetic, `P` = 8 or 12;
/// see the [module docs](self)). Hierarchical and lossless frames are
/// [`Error::Unsupported`](crate::Error).
pub fn read_coefficients(bytes: &[u8]) -> Result<JpegCoefficients> {
    read_coefficients_with(bytes, &DecodeOptions::default())
}

/// [`read_coefficients`] honouring the geometry limits, `max_bytes` and
/// the §B.5 tables stream of `opts` (the reconstruction knobs do not
/// apply).
pub fn read_coefficients_with(bytes: &[u8], opts: &DecodeOptions) -> Result<JpegCoefficients> {
    if let Some(max) = opts.max_bytes
        && bytes.len() as u64 > max
    {
        return Err(Error::limit(format!(
            "JPEG: input of {} bytes exceeds max_bytes = {max}",
            bytes.len()
        )));
    }
    let limits = crate::decoder::DecodeLimits {
        max_width: opts.max_width.unwrap_or(u32::MAX),
        max_height: opts.max_height.unwrap_or(u32::MAX),
        max_pixels: opts.max_pixels.unwrap_or(u64::MAX),
    };
    let mut out = crate::decoder::read_coefficients_raw(opts.tables.as_deref(), bytes, limits)?;
    let hdr = crate::api::header_flags(bytes)?;
    out.jfif = hdr.0;
    out.metadata = hdr.1;
    note_scan_headers(bytes, &mut out);
    Ok(out)
}

/// Walk the marker segments of a stream that has already decoded and
/// note what its scan headers chose: the entropy-table destinations of
/// every component (`Td` of its first DC scan, `Ta` of its first AC
/// scan) and, for a progressive frame, the scan script.
fn note_scan_headers(bytes: &[u8], out: &mut JpegCoefficients) {
    let progressive = matches!(
        out.kind,
        Some(SofKind::Progressive | SofKind::ProgressiveArith)
    );
    let nf = out.components.len();
    let mut have = [[false; 2]; 4];
    let mut tables = [(0u8, 0u8); 4];
    let mut scans: Vec<ScanSpec> = Vec::new();
    let mut i = 2usize;
    while i + 1 < bytes.len() {
        if bytes[i] != 0xFF {
            i += 1;
            continue;
        }
        let m = bytes[i + 1];
        match m {
            // Fill byte, stuffed zero, TEM, RSTm, SOI: no segment.
            0xFF => {
                i += 1;
                continue;
            }
            0x00 | 0x01 | 0xD0..=0xD8 => {
                i += 2;
                continue;
            }
            0xD9 => break,
            _ => {}
        }
        let Some(len) = bytes
            .get(i + 2..i + 4)
            .map(|l| u16::from_be_bytes([l[0], l[1]]) as usize)
        else {
            break;
        };
        let Some(seg) = bytes.get(i + 4..i + 2 + len.max(2)) else {
            break;
        };
        if m == 0xDA && !seg.is_empty() {
            let ns = seg[0] as usize;
            if let (Some(sel), Some(tail)) =
                (seg.get(1..1 + 2 * ns), seg.get(1 + 2 * ns..4 + 2 * ns))
            {
                let (ss, se, ah, al) = (tail[0], tail[1], tail[2] >> 4, tail[2] & 0x0F);
                let mut comps = Vec::with_capacity(ns);
                for pair in sel.as_chunks::<2>().0 {
                    let Some(ci) = out.components.iter().position(|c| c.id == pair[0]) else {
                        continue;
                    };
                    comps.push(ci as u8);
                    if ci >= 4 {
                        continue;
                    }
                    if ss == 0 && ah == 0 && !have[ci][0] {
                        have[ci][0] = true;
                        tables[ci].0 = (pair[1] >> 4) & 3;
                    }
                    if se > 0 && !have[ci][1] {
                        have[ci][1] = true;
                        tables[ci].1 = pair[1] & 3;
                    }
                }
                scans.push(ScanSpec::new(&comps, ss, se, ah, al));
            }
        }
        i += 2 + len.max(2);
    }
    if nf <= 4 {
        out.entropy_tables = tables[..nf].to_vec();
        if progressive {
            out.scans = Some(ScanScript::new(scans));
        }
    }
}

/// Render a coefficient record to samples with this crate's
/// dequantisation and inverse DCT — the image [`crate::decode_with`]
/// would produce for a stream carrying these coefficients (the
/// `idct` / `upsampling` knobs of `opts` apply; colour is labelled as
/// `decode` labels it, metadata is copied from the record).
pub fn decode_coefficients(coefs: &JpegCoefficients, opts: &DecodeOptions) -> Result<JpegImage> {
    coefs.validate()?;
    let mut img = crate::decoder::render_coefficients(coefs, opts.idct, opts.upsampling)?;
    img.format = img.format.full_range_label();
    img.color = crate::api::color_for(img.format);
    img.metadata = coefs.metadata.clone();
    Ok(img)
}

/// Entropy-code a coefficient record as one JPEG interchange stream,
/// coefficients and quantisation tables untouched.
///
/// From `opts` only these apply: `process` ([`JpegProcess::Sequential`](crate::t81::JpegProcess::Sequential)
/// → `SOF0` / `SOF1`, [`JpegProcess::Progressive`](crate::t81::JpegProcess::Progressive) → `SOF2`; lossless
/// is refused), `tables` (Annex K typical or K.2 optimal Huffman tables;
/// `P = 12` always uses optimal ones), `restart_interval`, `metadata`
/// (merged over the record's own, the option winning per kind) and
/// `jfif`. Component identifiers, sampling factors, quantisation
/// destinations and the Adobe flag come from the record; a record
/// without an Adobe flag gets a JFIF `APP0` for one or three components
/// when its source had one (or was built by hand). Each component uses
/// entropy table destination 0 if it is the first, 1 otherwise. A
/// single-component frame is written with sampling factors `1 × 1`
/// (§A.2.2 codes it non-interleaved whatever it declares).
pub fn encode_coefficients(coefs: &JpegCoefficients, opts: &EncodeOptions) -> Result<Vec<u8>> {
    coefs.validate()?;
    if !opts.process.is_dct() {
        return Err(Error::unsupported(
            "JPEG coefficients: a lossless process codes samples, not DCT coefficients",
        ));
    }
    let nf = coefs.components.len();
    let jfif = coefs.adobe_transform.is_none()
        && (nf == 1 || nf == 3)
        && (coefs.jfif || coefs.kind.is_none());
    let optimal = opts.tables != HuffmanTables::Typical || coefs.precision > 8;
    let meta = coefs.metadata.with_overrides(&opts.metadata);
    crate::t81::encode_coefficient_frame(coefs, opts, optimal, jfif, &meta)
}
