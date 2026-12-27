//! Scan scripts and successive approximation for the progressive
//! process (T.81 Annex G), and the segment layout of the stream.
//!
//! * [`ScanScript`] / [`ScanSpec`]: the list of scans of a progressive
//!   frame — which components, which zig-zag band `Ss..=Se`, which bit
//!   positions `Ah` / `Al` — checked against §G.1.1.1 before anything is
//!   written.
//! * The Huffman procedures of §G.1.2 for scripted scans: DC first scans
//!   under the §A.4 point transform, DC refinement bits, AC first scans
//!   with end-of-band runs (Table G.1, Figures G.3 – G.6) and AC
//!   refinement scans with buffered correction bits (§G.1.2.3, Figures
//!   G.7 – G.9).
//! * [`StreamLayout`]: where the entropy-table segments sit and what the
//!   scan headers select.
//!
//! The arithmetic counterparts (§G.1.3) live with the other arithmetic
//! scan code in the parent module.

use super::{
    DctComponent, Error, Geometry, JpegComponent, JpegFrame, Restarts, Result, ScanPlan,
    SymbolSink, category, extra_bits,
};

/// One scan of a progressive frame (the scan header parameters of T.81
/// §B.2.3 that a script chooses).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub struct ScanSpec {
    /// Indices into the frame's component list (not the identifiers
    /// `Ci`), in ascending order. A DC scan may interleave several; an
    /// AC scan names exactly one (§G.1.1.1.1).
    pub components: Vec<u8>,
    /// Start of the spectral band `Ss` (zig-zag index, `0` = DC).
    pub ss: u8,
    /// End of the spectral band `Se` (zig-zag index; `0` for a DC scan).
    pub se: u8,
    /// Successive approximation bit position high `Ah`: `0` for the
    /// first scan of a band, otherwise the `Al` of the previous scan of
    /// that band.
    pub ah: u8,
    /// Successive approximation bit position low `Al`: the point
    /// transform of this scan (`0` = full precision).
    pub al: u8,
}

impl ScanSpec {
    /// A scan from every parameter.
    pub fn new(components: &[u8], ss: u8, se: u8, ah: u8, al: u8) -> Self {
        ScanSpec {
            components: components.to_vec(),
            ss,
            se,
            ah,
            al,
        }
    }

    /// A DC scan (`Ss = Se = 0`) of `components`.
    pub fn dc(components: &[u8], ah: u8, al: u8) -> Self {
        Self::new(components, 0, 0, ah, al)
    }

    /// An AC scan of one component over the band `ss..=se`.
    pub fn ac(component: u8, ss: u8, se: u8, ah: u8, al: u8) -> Self {
        Self::new(&[component], ss, se, ah, al)
    }
}

/// The scans of a progressive frame, in the order they are written.
///
/// A script is accepted when it satisfies §G.1.1.1 and leaves nothing
/// out: DC is coded apart from AC, only DC scans interleave components,
/// the first DC scan of a component precedes its AC scans, a band's
/// first scan has `Ah = 0`, every later scan of a coefficient has `Ah`
/// equal to the `Al` it was last coded at and `Al = Ah − 1`, and every
/// coefficient of every component ends at `Al = 0` (so the stream
/// carries the quantised levels exactly). See [`ScanScript::validate`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub struct ScanScript {
    /// The scans, first to last.
    pub scans: Vec<ScanSpec>,
}

impl ScanScript {
    /// A script from its scans (checked when it is used, or by
    /// [`ScanScript::validate`]).
    pub fn new(scans: Vec<ScanSpec>) -> Self {
        ScanScript { scans }
    }

    /// Spectral selection only, for `components` frame components: one
    /// interleaved DC scan, then per component the bands `1..=5` and
    /// `6..=63`, all at full precision.
    pub fn spectral(components: usize) -> Self {
        let all: Vec<u8> = (0..components as u8).collect();
        let mut scans = vec![ScanSpec::dc(&all, 0, 0)];
        for c in 0..components as u8 {
            scans.push(ScanSpec::ac(c, 1, 5, 0, 0));
            scans.push(ScanSpec::ac(c, 6, 63, 0, 0));
        }
        ScanScript { scans }
    }

    /// Spectral selection with successive approximation, for any number
    /// of components: DC without its lowest bit; per component the bands
    /// `1..=5` and `6..=63` without their two lowest bits; per component
    /// the next bit of `1..=63`; the lowest DC bit; per component the
    /// lowest bit of `1..=63`.
    pub fn successive(components: usize) -> Self {
        let n = components as u8;
        let all: Vec<u8> = (0..n).collect();
        let mut scans = vec![ScanSpec::dc(&all, 0, 1)];
        for c in 0..n {
            scans.push(ScanSpec::ac(c, 1, 5, 0, 2));
        }
        for c in 0..n {
            scans.push(ScanSpec::ac(c, 6, 63, 0, 2));
        }
        for c in 0..n {
            scans.push(ScanSpec::ac(c, 1, 63, 2, 1));
        }
        scans.push(ScanSpec::dc(&all, 1, 0));
        for c in 0..n {
            scans.push(ScanSpec::ac(c, 1, 63, 1, 0));
        }
        ScanScript { scans }
    }

    /// Successive approximation for a luma + two chroma frame, luma
    /// first: DC without its lowest bit; luma `1..=5` without two bits;
    /// each chroma component (the last first) whole without one bit;
    /// luma `6..=63` without two bits; the next luma bit; the lowest DC
    /// bit; the lowest chroma bits; the lowest luma bit. Ten scans.
    pub fn successive_ycbcr() -> Self {
        ScanScript {
            scans: vec![
                ScanSpec::dc(&[0, 1, 2], 0, 1),
                ScanSpec::ac(0, 1, 5, 0, 2),
                ScanSpec::ac(2, 1, 63, 0, 1),
                ScanSpec::ac(1, 1, 63, 0, 1),
                ScanSpec::ac(0, 6, 63, 0, 2),
                ScanSpec::ac(0, 1, 63, 2, 1),
                ScanSpec::dc(&[0, 1, 2], 1, 0),
                ScanSpec::ac(2, 1, 63, 1, 0),
                ScanSpec::ac(1, 1, 63, 1, 0),
                ScanSpec::ac(0, 1, 63, 1, 0),
            ],
        }
    }

    /// Parse the registry option spelling of a preset for a frame of
    /// `components` components: `spectral`, `successive`,
    /// `successive_ycbcr` (three components only).
    pub fn parse(s: &str, components: usize) -> Result<Self> {
        match s {
            "spectral" => Ok(Self::spectral(components)),
            "successive" => Ok(Self::successive(components)),
            "successive_ycbcr" if components == 3 => Ok(Self::successive_ycbcr()),
            "successive_ycbcr" => Err(Error::invalid(format!(
                "JPEG encode: scan script 'successive_ycbcr' needs three components, the frame has {components}"
            ))),
            other => Err(Error::invalid(format!(
                "JPEG encode: scan script '{other}' (spectral / successive / successive_ycbcr)"
            ))),
        }
    }

    /// Check the script against §G.1.1.1 for a frame of `components`
    /// components (see the type docs for the rules). A script that
    /// passes codes every quantised level exactly once to full
    /// precision.
    pub fn validate(&self, components: usize) -> Result<()> {
        let bad = |i: usize, why: String| -> Error {
            Error::invalid(format!("JPEG encode: scan script, scan {i}: {why}"))
        };
        if components == 0 || components > 4 {
            return Err(Error::invalid(format!(
                "JPEG encode: scan script for {components} components (1..=4)"
            )));
        }
        // Per component and zig-zag index: the `Al` the coefficient was
        // last coded at (`NONE` = not coded yet).
        const NONE: u8 = u8::MAX;
        let mut state = [[NONE; 64]; 4];
        for (i, s) in self.scans.iter().enumerate() {
            if s.components.is_empty() || s.components.len() > 4 {
                return Err(bad(i, format!("{} components (1..=4)", s.components.len())));
            }
            if s.components.windows(2).any(|w| w[0] >= w[1]) {
                return Err(bad(
                    i,
                    "components must be distinct and in frame order (B.2.3)".into(),
                ));
            }
            if s.components.iter().any(|&c| c as usize >= components) {
                return Err(bad(
                    i,
                    format!("component index outside the frame's {components}"),
                ));
            }
            if s.se > 63 || s.ss > s.se {
                return Err(bad(
                    i,
                    format!("band {}..={} (0 ≤ Ss ≤ Se ≤ 63)", s.ss, s.se),
                ));
            }
            if s.ss == 0 && s.se != 0 {
                return Err(bad(
                    i,
                    "DC is coded apart from AC: Ss = 0 needs Se = 0 (G.1.1.1.1)".into(),
                ));
            }
            if s.ss > 0 && s.components.len() != 1 {
                return Err(bad(
                    i,
                    "an AC scan carries one component (G.1.1.1.1)".into(),
                ));
            }
            if s.al > 13 || s.ah > 13 {
                return Err(bad(i, "Ah / Al above 13 (Table B.3)".into()));
            }
            if s.ah != 0 && s.al + 1 != s.ah {
                return Err(bad(
                    i,
                    format!(
                        "Ah = {} with Al = {}: a later scan adds one bit (Al = Ah − 1)",
                        s.ah, s.al
                    ),
                ));
            }
            for &c in &s.components {
                let st = &mut state[c as usize];
                if s.ss > 0 && st[0] == NONE {
                    return Err(bad(
                        i,
                        format!("AC scan of component {c} ahead of its first DC scan"),
                    ));
                }
                for (k, slot) in st
                    .iter_mut()
                    .enumerate()
                    .take(s.se as usize + 1)
                    .skip(s.ss as usize)
                {
                    let fits = if s.ah == 0 {
                        *slot == NONE
                    } else {
                        *slot == s.ah
                    };
                    if !fits {
                        return Err(bad(
                            i,
                            format!(
                                "coefficient {k} of component {c}: Ah = {} does not continue its previous scan",
                                s.ah
                            ),
                        ));
                    }
                    *slot = s.al;
                }
            }
        }
        for (c, st) in state.iter().enumerate().take(components) {
            if let Some(k) = st.iter().position(|&a| a != 0) {
                return Err(Error::invalid(format!(
                    "JPEG encode: scan script leaves coefficient {k} of component {c} short of full precision"
                )));
            }
        }
        Ok(())
    }
}

/// Where the entropy-table segments of a stream sit and what its scan
/// headers select. The coefficients a stream carries are the same under
/// every layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum StreamLayout {
    /// This crate's layout (the default): the `DHT` segments of a scan
    /// grouped by class (DC destinations, then AC destinations); one
    /// table per destination for the whole frame unless
    /// [`HuffmanTables::PerScan`](super::HuffmanTables::PerScan) is
    /// chosen; a `DAC` segment only for non-default conditioning, once,
    /// after the frame header; both selector nibbles of a scan header
    /// set to the component's destination.
    #[default]
    Native,
    /// The layout the libjpeg family of writers produces, so that a
    /// stream with the same coefficients is the same file:
    ///
    /// * `DHT` segments grouped by destination (DC then AC of each
    ///   component's destination, in component order);
    /// * a progressive Huffman frame carries tables fitted to each scan,
    ///   defined ahead of that scan (whatever
    ///   [`EncodeOptions::tables`](super::EncodeOptions::tables) says),
    ///   and uses the successive-approximation script
    ///   ([`ScanScript::successive_ycbcr`] for a YCbCr frame,
    ///   [`ScanScript::successive`] otherwise) unless
    ///   [`EncodeOptions::scans`](super::EncodeOptions::scans) names one;
    /// * under arithmetic coding a `DAC` segment ahead of every scan
    ///   that codes statistics, with the conditioning of the
    ///   destinations that scan uses, default values included;
    /// * a scan header's unused selector nibble is zero (`Ta` in a DC
    ///   scan, `Td` in an AC scan);
    /// * [`crate::encode_coefficients`] keeps the entropy-table
    ///   destinations the record carries;
    /// * a pixel encode without explicit
    ///   [`table_ids`](super::EncodeOptions::table_ids) puts the
    ///   components that are not chroma on entropy-table destination 0:
    ///   all three of an RGB-signalled frame, and the `K` of YCCK (the
    ///   quantisation destinations are not layout and stay as they
    ///   are).
    ///
    /// With it a lossless encode is the file `cjpeg -lossless` writes
    /// from the same samples, and a sequential DCT encode with typical
    /// tables carries the header `cjpeg` writes (the levels of a DCT
    /// encode come from this crate's own colour conversion and forward
    /// transform, and are not the validator's).
    LibjpegCompatible,
}

impl StreamLayout {
    /// Parse the registry option spelling: `native` (or empty),
    /// `libjpeg`.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "" | "native" => Ok(StreamLayout::Native),
            "libjpeg" => Ok(StreamLayout::LibjpegCompatible),
            other => Err(Error::invalid(format!(
                "JPEG encode: stream layout '{other}' (native / libjpeg)"
            ))),
        }
    }

    /// The registry option spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            StreamLayout::Native => "native",
            StreamLayout::LibjpegCompatible => "libjpeg",
        }
    }
}

// ---------------------------------------------------------------------------
// Huffman coding of scripted scans (G.1.2).
// ---------------------------------------------------------------------------

/// §A.4: the point transform of an AC level is an integer divide by
/// `2^Al` (towards zero).
#[inline(always)]
pub(super) fn ac_point(v: i16, al: u8) -> i32 {
    let m = ((v as i32).unsigned_abs() >> al) as i32;
    if v < 0 { -m } else { m }
}

/// [`StreamLayout::LibjpegCompatible`]: an end-of-band run of a
/// refinement scan is written out once more than this many correction
/// bits wait behind it. T.81 leaves the moment to the encoder (Figure
/// G.7 only bounds the run at `X'7FFF'`); the value is what the
/// black-box transcoder `jpegtran` does, measured on its output for
/// blocks carrying 1 to 63 correction bits each (the run closes at the
/// first block that brings the buffer past 937 bits in all 63 cases).
pub(super) const COMPAT_CORRECTION_LIMIT: usize = 937;

/// The correction bits of one block (at most 63), first bit highest.
#[derive(Clone, Copy, Default)]
struct Corrections {
    bits: u64,
    len: u32,
}

impl Corrections {
    #[inline(always)]
    fn push(&mut self, bit: u32) {
        self.bits = (self.bits << 1) | u64::from(bit);
        self.len += 1;
    }

    #[inline(always)]
    fn emit<S: SymbolSink>(self, sink: &mut S) {
        if self.len > 32 {
            sink.bits((self.bits >> 32) as u32, self.len - 32);
            sink.bits(self.bits as u32, 32);
        } else if self.len > 0 {
            sink.bits(self.bits as u32, self.len);
        }
    }
}

/// End-of-band run and buffered correction bits of one AC scan
/// (Figures G.3 and G.7: `EOBRUN` and `BE`; `BR` lives in the block
/// coder).
struct BandState {
    eobrun: u32,
    /// Longest run before it is written: `X'7FFF'` (Table G.1), or 1
    /// when the tables carry no `EOBn` code beyond `EOB0`.
    max_run: u32,
    /// Close the run once more correction bits than this are buffered.
    correction_limit: usize,
    /// `BE`: the correction bits of the blocks of the run, block by
    /// block, and their number.
    be: Vec<Corrections>,
    be_bits: usize,
}

impl BandState {
    fn new(eob_runs: bool, correction_limit: usize) -> Self {
        BandState {
            eobrun: 0,
            max_run: if eob_runs { 0x7FFF } else { 1 },
            correction_limit,
            be: Vec::new(),
            be_bits: 0,
        }
    }

    /// `Encode_EOBRUN` + `Append_BE_bits` (Figures G.4 / G.8): the
    /// `EOBn` code of the pending run with its `n` additional bits, then
    /// the correction bits buffered for the blocks of the run.
    #[inline]
    fn flush<S: SymbolSink>(&mut self, table: u8, sink: &mut S) {
        if self.eobrun == 0 {
            return;
        }
        let n = 31 - self.eobrun.leading_zeros();
        sink.ac(table, (n << 4) as u8, self.eobrun - (1 << n), n);
        self.eobrun = 0;
        for c in self.be.drain(..) {
            c.emit(sink);
        }
        self.be_bits = 0;
    }
}

/// The band of an AC scan and the table destination it codes with.
#[derive(Clone, Copy)]
struct Band {
    ss: usize,
    se: usize,
    al: u8,
    table: u8,
}

/// G.1.2.2 (Figures G.3 – G.6): the first scan of the band `ss..=se` of
/// one block at point transform `al`.
#[inline]
fn ac_first<S: SymbolSink>(q: &[i16; 64], nz: u64, band: Band, st: &mut BandState, sink: &mut S) {
    let Band { ss, se, al, table } = band;
    let band = (u64::MAX >> (63 - se)) & (u64::MAX << ss);
    let mut m = nz & band;
    let mut next = ss;
    while m != 0 {
        let k = m.trailing_zeros() as usize;
        m &= m - 1;
        let v = ac_point(q[k], al);
        if v == 0 {
            continue;
        }
        st.flush(table, sink);
        let mut run = (k - next) as u32;
        while run > 15 {
            sink.ac(table, 0xF0, 0, 0);
            run -= 16;
        }
        let ssss = category(v);
        sink.ac(table, ((run << 4) | ssss) as u8, extra_bits(v, ssss), ssss);
        next = k + 1;
    }
    if next <= se {
        st.eobrun += 1;
        if st.eobrun >= st.max_run {
            st.flush(table, sink);
        }
    }
}

/// G.1.2.3 (Figure G.7): a later scan of the band `ss..=se` of one
/// block, adding bit `al`. A coefficient that becomes non-zero at this
/// bit is coded as run / size 1 with its sign; a coefficient already
/// non-zero contributes one correction bit, buffered (`BR`) until the
/// code that passes over it has been written.
#[inline]
fn ac_refine<S: SymbolSink>(q: &[i16; 64], nz: u64, band: Band, st: &mut BandState, sink: &mut S) {
    let Band { ss, se, al, table } = band;
    let mask = (u64::MAX >> (63 - se)) & (u64::MAX << ss);
    // The coefficients of the band that are non-zero at this precision
    // (`cur`), and those among them of magnitude 1: the ones this scan
    // makes non-zero.
    let (mut cur, mut fresh) = (0u64, 0u64);
    let mut m = nz & mask;
    while m != 0 {
        let k = m.trailing_zeros();
        m &= m - 1;
        let t = (q[k as usize] as i32).unsigned_abs() >> al;
        cur |= u64::from(t != 0) << k;
        fresh |= u64::from(t == 1) << k;
    }
    // EOB: the last coefficient of magnitude 1 (0 when there is none).
    let eob = if fresh == 0 {
        0
    } else {
        63 - fresh.leading_zeros() as usize
    };
    let mut br = Corrections::default();
    let mut run = 0u32;
    let mut next = ss;
    let mut m = cur;
    while m != 0 {
        let k = m.trailing_zeros() as usize;
        m &= m - 1;
        // Everything between two members of `cur` is zero here.
        run += (k - next) as u32;
        next = k + 1;
        while run > 15 && k <= eob {
            st.flush(table, sink);
            sink.ac(table, 0xF0, 0, 0);
            run -= 16;
            std::mem::take(&mut br).emit(sink);
        }
        if fresh >> k & 1 == 0 {
            br.push(((q[k] as i32).unsigned_abs() >> al) & 1);
            continue;
        }
        st.flush(table, sink);
        sink.ac(table, ((run << 4) | 1) as u8, u32::from(q[k] > 0), 1);
        std::mem::take(&mut br).emit(sink);
        run = 0;
    }
    run += (se + 1 - next) as u32;
    if run > 0 || br.len > 0 {
        st.eobrun += 1;
        if br.len > 0 {
            st.be_bits += br.len as usize;
            st.be.push(br);
        }
        if st.eobrun >= st.max_run || st.be_bits > st.correction_limit {
            st.flush(table, sink);
        }
    }
}

/// One scripted progressive scan into a concrete sink: the block walks
/// of the unscripted coders (A.2.3 MCUs for several components, A.2.2
/// true extent for one), with the point transform, refinement bits and
/// end-of-band runs of §G.1.2.
pub(super) fn code_scripted_scan<S: SymbolSink>(
    frame: &JpegFrame,
    comps: &[JpegComponent<'_>],
    geo: &Geometry,
    dct: &[DctComponent],
    plan: &ScanPlan,
    sink: &mut S,
) {
    let (ss, se) = (plan.ss as usize, plan.se as usize);
    let (ah, al) = (plan.ah, plan.al);
    let mut restarts = Restarts::new(frame.restart_interval);
    if ss == 0 {
        let mut pred = [0i32; 4];
        let dc_block = |q: &[i16; 64], ci: usize, table: u8, pred: &mut [i32; 4], sink: &mut S| {
            let v = (q[0] as i32) >> al;
            if ah != 0 {
                // G.1.2.1: the next bit, as it is.
                sink.bits((v & 1) as u32, 1);
            } else {
                let diff = v - pred[ci];
                pred[ci] = v;
                let ssss = category(diff);
                sink.dc(table, ssss as u8, extra_bits(diff, ssss), ssss);
            }
        };
        if plan.comps.len() > 1 {
            let mcus_x = (frame.width as usize).div_ceil(8 * geo.h_max);
            let mcus_y = (frame.height as usize).div_ceil(8 * geo.v_max);
            for my in 0..mcus_y {
                for mx in 0..mcus_x {
                    if let Some(m) = restarts.boundary() {
                        sink.restart(m);
                        pred = [0; 4];
                    }
                    for &ci in &plan.comps {
                        let (c, d) = (&comps[ci], &dct[ci]);
                        for v in 0..c.v as usize {
                            let row = (my * c.v as usize + v) * d.bx_pad + mx * c.h as usize;
                            for q in &d.blocks[row..row + c.h as usize] {
                                dc_block(q, ci, c.huff_id, &mut pred, sink);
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
                    if let Some(m) = restarts.boundary() {
                        sink.restart(m);
                        pred = [0; 4];
                    }
                    dc_block(
                        &d.blocks[by * d.bx_pad + bx],
                        ci,
                        c.huff_id,
                        &mut pred,
                        sink,
                    );
                }
            }
        }
        return;
    }
    let ci = plan.comps[0];
    let (c, d) = (&comps[ci], &dct[ci]);
    let mut st = BandState::new(plan.eob_runs, plan.correction_limit);
    let band = Band {
        ss,
        se,
        al,
        table: c.huff_id,
    };
    for by in 0..d.by_true {
        for bx in 0..d.bx_true {
            if let Some(m) = restarts.boundary() {
                // The run and its correction bits end with the interval.
                st.flush(c.huff_id, sink);
                sink.restart(m);
            }
            let bi = by * d.bx_pad + bx;
            if ah == 0 {
                ac_first(&d.blocks[bi], d.nz[bi], band, &mut st, sink);
            } else {
                ac_refine(&d.blocks[bi], d.nz[bi], band, &mut st, sink);
            }
        }
    }
    st.flush(c.huff_id, sink);
}
