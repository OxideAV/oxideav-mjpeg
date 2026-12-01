//! Streaming, bounded-memory, integer-only JPEG decoder core.
//!
//! Written against `core` alone — no `std`, no allocation, no floating
//! point, no `unsafe` — for machines where the picture is far larger
//! than the memory: the file is pulled once, front to back, through a
//! [`ByteSource`]; the picture is reduced by 1, 2, 4 or 8 while it is
//! decoded ([`Scale`]); the result leaves in bands of 8-bit Y, Cb and
//! Cr planes in 4:2:0 through a callback ([`Band`]); and everything
//! whose size depends on the picture lives in one caller-provided work
//! buffer whose exact size [`memory_needed`] states beforehand.
//!
//! ```
//! use oxideav_mjpeg::stream::{Decoder, Flow, Options, Scale, memory_needed};
//!
//! # fn show(jpeg: &[u8], work: &mut [u8]) -> Result<(), oxideav_mjpeg::stream::Error<core::convert::Infallible>> {
//! let mut decoder = Decoder::new(jpeg);           // any `ByteSource`
//! let header = decoder.read_header()?;            // up to the first scan
//! let scale = Scale::for_target(header.width(), header.height(), 1280, 720);
//! let options = Options::new(scale);
//! let need = memory_needed(&header, &options);    // exact, in bytes
//! decoder.decode(&options, &mut work[..need], |band| {
//!     for row in 0..band.rows as usize {
//!         let _luma = &band.y[row * band.y_stride..][..band.width as usize];
//!         // row `band.y0 + row` of the reduced picture
//!     }
//!     Flow::Continue
//! })?;
//! # Ok(()) }
//! ```
//!
//! # What is decoded
//!
//! 8-bit Huffman-coded DCT frames — baseline (`SOF0`), extended
//! sequential (`SOF1`) and progressive (`SOF2`) — with one component
//! (grey) or three (Y, Cb, Cr), restart intervals, and any §A.1.1
//! sampling in which luma has the largest factors and both chroma
//! components are 1, 2 or 4 times coarser along each axis (4:4:4,
//! 4:2:2, 4:4:0, 4:2:0, 4:1:1, 4:1:0 and their multi-block forms).
//! Twelve-bit, arithmetic-coded, lossless and hierarchical frames,
//! four-component frames, RGB-coded frames and a line count deferred
//! to `DNL` end in [`Error::Unsupported`].
//!
//! # Output
//!
//! A `W × H` picture at scale `1/d` is `⌈W/d⌉ × ⌈H/d⌉` luma samples;
//! Cb and Cr are always half that, rounded up, in each direction.
//! Chroma is sited as in JFIF (T.871 §9): a chroma sample is the mean
//! of the area of the four luma samples it covers. Where the file's
//! chroma is finer than 4:2:0 the reduction is taken in the transform
//! domain (the chroma block is reconstructed at half the points) and,
//! at 1/8 where a block is already a single sample, by averaging
//! neighbouring samples with rounding; where it is coarser (the 4:1
//! axis of 4:1:1 at full size) samples are repeated. A grey picture
//! delivers luma only (`cb` and `cr` are empty).
//!
//! Bands arrive top to bottom, one MCU row of the scan at a time (two
//! when one MCU row is a single luma row), each an even number of luma
//! rows except the last. The Exif orientation is reported
//! ([`Header::orientation`]) and not applied.
//!
//! # Memory
//!
//! A frame coded as one interleaved sequential scan needs the three
//! band buffers only. A progressive frame, or a sequential one whose
//! components come in separate scans, also needs its quantised
//! coefficients until the last scan: 16 bits for each coefficient the
//! chosen scale uses — per block 1 at 1/8, 4 at 1/4, 16 at 1/2, 64 at
//! full size (chroma finer than 4:2:0 keeps fewer) — plus, in a
//! progressive frame above 1/8, eight bytes per block of flags that
//! say which of the block's 63 AC coefficients are non-zero: a
//! refinement scan cannot be parsed without knowing that of every
//! coefficient, kept or not (§G.1.2.3), and the flags let it and the
//! reconstruction skip the zeros. [`Options::with_ac_refinement`]
//! trades those eight bytes and the refinement scans for accuracy.
//! The decoder itself ([`Decoder`]) is a fixed 8.4 kB (tables and the
//! read buffer).
//!
//! # Arithmetic
//!
//! Integers only. The inverse transforms cost 11 multiplications per
//! 8-point pass and 3 per 4-point pass; the 2-point and 1-point forms
//! have none, so 1/4 and 1/8 decode with no multiplication beyond one
//! per non-zero coefficient kept (dequantisation). On a RISC-V target
//! without the `M` extension every one of those products is formed
//! from shifts and additions instead of a call to the multiplication
//! routine of the compiler's support library.
//!
//! # Errors and damaged files
//!
//! Hostile input ends in an [`Error`], never in a panic, an unbounded
//! loop or an out-of-bounds access. Bands delivered before an error
//! are good to show: a file that ends early yields the rows (or, for a
//! progressive file, the scans) it holds and then [`Error::Truncated`];
//! damage inside the entropy-coded data is decoded through and
//! reported as [`Error::Malformed`] at the end.

mod huff;
mod idct;
mod input;

use huff::HuffTable;
use idct::{dequantise, flat_sample, idct_into, mask_bit};
use input::Input;

#[cfg(not(target_os = "none"))]
pub use input::ReadSource;
pub use input::{ByteSource, READ_BUFFER_LEN};

/// Why a decode did not complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error<E> {
    /// The [`ByteSource`] failed.
    Source(E),
    /// The stream ended before the picture did.
    Truncated,
    /// The stream is not a well-formed JPEG.
    Malformed,
    /// A well-formed JPEG this core does not decode.
    Unsupported(Unsupported),
    /// The work buffer is smaller than [`memory_needed`].
    WorkBufferTooSmall,
    /// [`Decoder::decode`] was already called.
    Finished,
}

impl<E> core::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Source(_) => "byte source failed",
            Self::Truncated => "JPEG stream ends early",
            Self::Malformed => "malformed JPEG stream",
            Self::Unsupported(_) => "unsupported JPEG stream",
            Self::WorkBufferTooSmall => "work buffer too small",
            Self::Finished => "decoder already used",
        })
    }
}

impl<E: core::fmt::Debug> core::error::Error for Error<E> {}

/// What [`Error::Unsupported`] met.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Unsupported {
    /// Sample precision other than 8 bits.
    Precision,
    /// Arithmetic entropy coding (`SOF9`–`SOF11`, `SOF13`–`SOF15`).
    Arithmetic,
    /// The lossless process (`SOF3`).
    Lossless,
    /// A hierarchical sequence (`DHP`, differential frames).
    Hierarchical,
    /// A component count other than 1 or 3.
    Components,
    /// Sampling factors that do not reduce to 4:2:0 chroma.
    Sampling,
    /// Three components that are not Y, Cb, Cr (Adobe transform 0).
    ColorTransform,
    /// A line count of 0 in the frame header (defined later by `DNL`).
    Dnl,
}

/// Size of the decoded picture relative to the coded one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Scale {
    /// The coded size.
    #[default]
    Full,
    /// 1/2 in each direction.
    Half,
    /// 1/4 in each direction.
    Quarter,
    /// 1/8 in each direction: one sample per block, its mean.
    Eighth,
}

impl Scale {
    /// The divisor of the picture size: 1, 2, 4 or 8.
    pub const fn denominator(self) -> u32 {
        match self {
            Self::Full => 1,
            Self::Half => 2,
            Self::Quarter => 4,
            Self::Eighth => 8,
        }
    }

    /// The strongest reduction whose output is still at least
    /// `width × height` for a `coded_width × coded_height` picture;
    /// [`Self::Full`] when none is.
    pub const fn for_target(coded_width: u32, coded_height: u32, width: u32, height: u32) -> Self {
        let mut i = 0;
        let order = [Self::Eighth, Self::Quarter, Self::Half];
        while i < order.len() {
            let d = order[i].denominator();
            if coded_width.div_ceil(d) >= width && coded_height.div_ceil(d) >= height {
                return order[i];
            }
            i += 1;
        }
        Self::Full
    }
}

/// The coding process of the frame (T.81 Table B.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Process {
    /// Baseline sequential DCT (`SOF0`).
    Baseline,
    /// Extended sequential DCT, Huffman coding (`SOF1`).
    ExtendedSequential,
    /// Progressive DCT, Huffman coding (`SOF2`).
    Progressive,
}

/// Sampling factors of a component (§A.1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sampling {
    /// Horizontal factor `H`, 1..=4.
    pub h: u8,
    /// Vertical factor `V`, 1..=4.
    pub v: u8,
}

/// What the stream says about itself before its first scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Header {
    width: u16,
    height: u16,
    process: Process,
    components: u8,
    sampling: [Sampling; 3],
    restart_interval: u16,
    orientation: u8,
    buffered: bool,
}

impl Header {
    /// Samples per line of the coded picture.
    pub const fn width(&self) -> u32 {
        self.width as u32
    }

    /// Lines of the coded picture.
    pub const fn height(&self) -> u32 {
        self.height as u32
    }

    /// The coding process.
    pub const fn process(&self) -> Process {
        self.process
    }

    /// Components in the frame: 1 (grey) or 3 (Y, Cb, Cr).
    pub const fn components(&self) -> u8 {
        self.components
    }

    /// Sampling factors of component `index` as the frame header gives
    /// them; `None` past [`Self::components`].
    pub const fn sampling(&self, index: usize) -> Option<Sampling> {
        if index < self.components as usize {
            Some(self.sampling[index])
        } else {
            None
        }
    }

    /// The restart interval in force at the first scan, in MCUs; 0 when
    /// restarts are off.
    pub const fn restart_interval(&self) -> u16 {
        self.restart_interval
    }

    /// The Exif Orientation tag (`APP1`, 0th IFD, tag 274): 1..=8, 1
    /// when the file has none. Reported, not applied.
    pub const fn orientation(&self) -> u8 {
        self.orientation
    }

    /// The frame needs its coefficients kept until the last scan: it is
    /// progressive, or its components are coded in separate scans.
    pub const fn needs_coefficient_store(&self) -> bool {
        self.buffered
    }

    /// Luma `(width, height)` of the picture decoded at `scale`.
    pub const fn scaled_size(&self, scale: Scale) -> (u32, u32) {
        let d = scale.denominator();
        (
            (self.width as u32).div_ceil(d),
            (self.height as u32).div_ceil(d),
        )
    }

    /// Cb / Cr `(width, height)` of the picture decoded at `scale`:
    /// half the luma size, rounded up; `(0, 0)` for a grey picture.
    pub const fn chroma_size(&self, scale: Scale) -> (u32, u32) {
        if self.components == 1 {
            return (0, 0);
        }
        let (w, h) = self.scaled_size(scale);
        (w.div_ceil(2), h.div_ceil(2))
    }
}

/// How to decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Options {
    scale: Scale,
    dc_only: bool,
    preview_pass: bool,
    ac_refinement: bool,
}

impl Options {
    /// Decode at `scale`, every scan, exactly.
    pub const fn new(scale: Scale) -> Self {
        Self {
            scale,
            dc_only: false,
            preview_pass: false,
            ac_refinement: true,
        }
    }

    /// The fastest picture: 1/8 size from DC coefficients alone. Of a
    /// progressive file only the first DC scan of each component is
    /// read (its successive-approximation precision is what the picture
    /// gets) and the rest of the file is left unread; of a sequential
    /// file the AC coefficients are passed over without being
    /// reconstructed.
    pub const fn dc_only() -> Self {
        Self {
            scale: Scale::Eighth,
            dc_only: true,
            preview_pass: false,
            ac_refinement: true,
        }
    }

    /// For a progressive file, deliver the whole picture twice: once as
    /// soon as every component's first DC scan is in (bands with
    /// [`Band::preview`] set, blocks flat), then again when all scans
    /// are. No effect on sequential files, whose bands arrive as the
    /// file is read.
    pub const fn with_preview_pass(mut self, on: bool) -> Self {
        self.preview_pass = on;
        self
    }

    /// `false` skips the AC refinement scans of a progressive file
    /// (and the AC scans that carry no coefficient the scale uses):
    /// the eight bytes per block of flags they need are not allocated
    /// and their data is passed over unparsed. AC coefficients then
    /// keep the precision of their first scan, each put in the middle
    /// of the interval its missing low bits leave open — a coarser
    /// picture, several times faster at 1/4 and 1/2. Default `true`.
    pub const fn with_ac_refinement(mut self, on: bool) -> Self {
        self.ac_refinement = on;
        self
    }

    /// The size the picture is decoded at.
    pub const fn scale(&self) -> Scale {
        self.scale
    }
}

impl Default for Options {
    fn default() -> Self {
        Self::new(Scale::Full)
    }
}

/// What the band callback wants next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Flow {
    /// The next band.
    Continue,
    /// Nothing more: [`Decoder::decode`] returns [`Outcome::Stopped`].
    Stop,
}

/// How a decode ended without error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Outcome {
    /// Every band was delivered.
    Complete,
    /// The callback returned [`Flow::Stop`].
    Stopped,
}

/// Some consecutive rows of the reduced picture.
///
/// Row `r` of luma is `y[r * y_stride..][..width]`, for `r < rows`; it
/// is row `y0 + r` of the picture. Cb and Cr rows are
/// `cb[r * c_stride..][..c_width]`, `r < c_rows`, row `c_y0 + r` of
/// their planes. The slices may be longer than `stride * rows` leaves
/// used and hold padding past each row's `width`.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Band<'a> {
    /// Luma samples.
    pub y: &'a [u8],
    /// Cb samples; empty for a grey picture.
    pub cb: &'a [u8],
    /// Cr samples; empty for a grey picture.
    pub cr: &'a [u8],
    /// Distance between luma rows in `y`.
    pub y_stride: usize,
    /// Distance between rows in `cb` and in `cr`.
    pub c_stride: usize,
    /// Picture row of the band's first luma row.
    pub y0: u32,
    /// Luma rows in the band.
    pub rows: u32,
    /// Luma samples per row: the reduced picture's width.
    pub width: u32,
    /// Chroma plane row of the band's first chroma row (`y0 / 2`).
    pub c_y0: u32,
    /// Chroma rows in the band; 0 for a grey picture.
    pub c_rows: u32,
    /// Chroma samples per row; 0 for a grey picture.
    pub c_width: u32,
    /// The band belongs to the early pass of
    /// [`Options::with_preview_pass`].
    pub preview: bool,
}

/// Zig-zag sequence (Figure A.6): natural index `v·8 + u` of the
/// `k`-th coefficient.
const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// "This coefficient is not kept."
const DROPPED: u8 = 0xFF;

/// What follows a block reconstruction along one axis to reach 4:2:0.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Post {
    None,
    /// Average neighbouring pairs.
    Halve,
    /// Repeat every sample.
    Double,
}

/// Points per block for a chroma axis and what must follow, for `n`
/// luma points and luma `ratio` times finer than chroma in the file.
/// The target is `n · ratio / 2` chroma samples per chroma block.
const fn chroma_axis(n: u32, ratio: u32) -> (u32, Post) {
    match ratio {
        1 => {
            if n >= 2 {
                (n / 2, Post::None)
            } else {
                (1, Post::Halve)
            }
        }
        2 => (n, Post::None),
        _ => {
            if n <= 4 {
                (n * 2, Post::None)
            } else {
                (8, Post::Double)
            }
        }
    }
}

/// Geometry of one component under a [`Plan`].
#[derive(Clone, Copy)]
struct CompPlan {
    /// Blocks per MCU along each axis.
    h: u32,
    v: u32,
    /// Samples reconstructed per block along each axis.
    nh: u32,
    nv: u32,
    post_h: Post,
    post_v: Post,
    /// Blocks per row / rows of blocks in an interleaved scan.
    bw: u32,
    bh: u32,
    /// Blocks per row / rows of blocks in a scan of this component alone
    /// (§A.2.3).
    solo_w: u32,
    solo_h: u32,
    /// Bytes of one block's record in the coefficient store.
    record: usize,
    /// The record ends with eight bytes of flags: bit `k` set when AC
    /// coefficient `k` of the block is non-zero, kept or not.
    flags: bool,
    /// Offset of the component's records in the work buffer.
    store: usize,
    /// Row distance of the component's band buffer.
    stride: usize,
    /// Bytes of the band buffer.
    band_len: usize,
    /// Record slot of zig-zag coefficient `k`, or [`DROPPED`].
    slot: [u8; 64],
    /// Last zig-zag index that is kept.
    kmax: u8,
    /// Bit `k` set: AC coefficient `k` is kept.
    keep: u64,
}

/// Where everything is, for a header and options.
#[derive(Clone, Copy)]
struct Plan {
    ncomp: usize,
    mcux: u32,
    mcuy: u32,
    /// MCU rows per band.
    group: u32,
    comps: [CompPlan; 3],
    /// Luma rows of a full band.
    y_rows: u32,
    out_w: u32,
    out_h: u32,
    c_w: u32,
    store_len: usize,
    total: usize,
}

impl Plan {
    fn new(hd: &Header, o: &Options) -> Option<Plan> {
        let n = 8 / o.scale.denominator();
        let ncomp = hd.components as usize;
        let (hmax, vmax) = if ncomp == 1 {
            (1, 1)
        } else {
            (hd.sampling[0].h as u32, hd.sampling[0].v as u32)
        };
        if hmax == 0 || vmax == 0 || hd.width == 0 || hd.height == 0 {
            return None;
        }
        let (width, height) = (hd.width as u32, hd.height as u32);
        let mcux = width.div_ceil(8 * hmax);
        let mcuy = height.div_ceil(8 * vmax);
        let progressive = hd.process == Process::Progressive;
        let blank = CompPlan {
            h: 1,
            v: 1,
            nh: 1,
            nv: 1,
            post_h: Post::None,
            post_v: Post::None,
            bw: 0,
            bh: 0,
            solo_w: 0,
            solo_h: 0,
            record: 0,
            flags: false,
            store: 0,
            stride: 0,
            band_len: 0,
            slot: [DROPPED; 64],
            kmax: 0,
            keep: 0,
        };
        let mut comps = [blank; 3];
        let mut group = 1;
        for (i, c) in comps.iter_mut().enumerate().take(ncomp) {
            let (h, v) = if ncomp == 1 {
                (1, 1)
            } else {
                (hd.sampling[i].h as u32, hd.sampling[i].v as u32)
            };
            if h == 0 || v == 0 || !hmax.is_multiple_of(h) || !vmax.is_multiple_of(v) {
                return None;
            }
            c.h = h;
            c.v = v;
            if i == 0 {
                c.nh = n;
                c.nv = n;
            } else {
                (c.nh, c.post_h) = chroma_axis(n, hmax / h);
                (c.nv, c.post_v) = chroma_axis(n, vmax / v);
                if c.post_v == Post::Halve {
                    group = 2;
                }
            }
            c.bw = mcux * h;
            c.bh = mcuy * v;
            c.solo_w = (width * h).div_ceil(hmax).div_ceil(8);
            c.solo_h = (height * v).div_ceil(vmax).div_ceil(8);
            for (k, slot) in c.slot.iter_mut().enumerate() {
                let (u, w) = ((ZIGZAG[k] & 7) as u32, (ZIGZAG[k] >> 3) as u32);
                if u < c.nh && w < c.nv {
                    *slot = (w * c.nh + u) as u8;
                    c.kmax = k as u8;
                    if k > 0 {
                        c.keep |= 1 << k;
                    }
                }
            }
        }
        let y_stride = mcux as u64 * hmax as u64 * n as u64;
        let y_rows = group * vmax * n;
        let mut total = 0u64;
        if hd.buffered {
            for c in comps.iter_mut().take(ncomp) {
                let kept = (c.nh * c.nv) as usize;
                c.flags = progressive && o.ac_refinement && !o.dc_only && kept > 1;
                c.record = 2 * kept + if c.flags { 8 } else { 0 };
                c.store = usize::try_from(total).ok()?;
                total += c.bw as u64 * c.bh as u64 * c.record as u64;
            }
        }
        let store_len = usize::try_from(total).ok()?;
        for (i, c) in comps.iter_mut().enumerate().take(ncomp) {
            let (stride, rows) = if i == 0 {
                (y_stride, y_rows as u64)
            } else {
                let made_w = mcux as u64 * c.h as u64 * c.nh as u64;
                let made_rows = (group * c.v * c.nv) as u64;
                (
                    made_w.max(y_stride.div_ceil(2)),
                    made_rows.max((y_rows as u64).div_ceil(2)),
                )
            };
            c.stride = usize::try_from(stride).ok()?;
            c.band_len = usize::try_from(stride * rows).ok()?;
            total += stride * rows;
        }
        let d = o.scale.denominator();
        let (out_w, out_h) = (width.div_ceil(d), height.div_ceil(d));
        Some(Plan {
            ncomp,
            mcux,
            mcuy,
            group,
            comps,
            y_rows,
            out_w,
            out_h,
            c_w: out_w.div_ceil(2),
            store_len,
            total: usize::try_from(total).ok()?,
        })
    }
}

/// Bytes of work buffer [`Decoder::decode`] needs for this header and
/// these options — exactly: it works with that many and refuses one
/// fewer. `usize::MAX` when the amount does not fit the address space.
pub fn memory_needed(header: &Header, options: &Options) -> usize {
    match Plan::new(header, &effective(options)) {
        Some(plan) => plan.total,
        None => usize::MAX,
    }
}

/// The options with what [`Options::dc_only`] implies made explicit.
const fn effective(o: &Options) -> Options {
    let mut o = *o;
    if o.dc_only {
        o.scale = Scale::Eighth;
    }
    o
}

/// One component of the frame header.
#[derive(Clone, Copy)]
struct FrameComp {
    id: u8,
    tq: u8,
}

/// A scan header (§B.2.3).
#[derive(Clone, Copy)]
struct Scan {
    ns: usize,
    /// Frame index of each scan component.
    comp: [u8; 3],
    td: [u8; 3],
    ta: [u8; 3],
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
}

/// What a scan of a buffered frame does to a block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// A whole sequential block.
    Sequential,
    DcFirst,
    DcRefine,
    AcFirst,
    AcRefine,
}

enum Segment {
    Scan(Scan),
    EndOfImage,
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Start,
    Ready,
    Done,
}

/// A streaming decoder over a [`ByteSource`].
///
/// Holds the read buffer ([`READ_BUFFER_LEN`] bytes), the quantisation
/// tables and the Huffman tables — 8.4 kB, fixed. On a small stack
/// keep it in a `static` or another long-lived place.
pub struct Decoder<S: ByteSource> {
    inp: Input<S>,
    /// Quantisation tables in zig-zag order.
    quant: [[u16; 64]; 4],
    /// Tables 0..4 are DC, 4..8 AC.
    huff: [HuffTable; 8],
    header: Option<Header>,
    frame: [FrameComp; 3],
    restart_interval: u16,
    /// The Adobe `APP14` colour transform flag, when there is one.
    adobe_transform: Option<u8>,
    orientation: u8,
    first_scan: Option<Scan>,
    state: State,
}

type Res<T, S> = Result<T, Error<<S as ByteSource>::Error>>;

impl<S: ByteSource> Decoder<S> {
    /// A decoder that will read `source` from its current position,
    /// which must be the start of a JPEG stream (`SOI`).
    pub fn new(source: S) -> Self {
        Self {
            inp: Input::new(source),
            quant: [[0; 64]; 4],
            huff: [HuffTable::EMPTY; 8],
            header: None,
            frame: [FrameComp { id: 0, tq: 0 }; 3],
            restart_interval: 0,
            adobe_transform: None,
            orientation: 1,
            first_scan: None,
            state: State::Start,
        }
    }

    /// Gives the source back. Bytes the decoder had already pulled into
    /// its read buffer are gone from it.
    pub fn into_source(self) -> S {
        self.inp.into_source()
    }

    /// Reads the stream up to and including its first scan header and
    /// reports what it describes. Calling it again returns the same
    /// header without reading.
    pub fn read_header(&mut self) -> Res<Header, S> {
        if let Some(h) = self.header {
            return Ok(h);
        }
        if self.state != State::Start {
            return Err(Error::Finished);
        }
        // A failed header read leaves nothing to resume from.
        self.state = State::Done;
        if self.inp.byte()? != 0xFF || self.inp.byte()? != 0xD8 {
            return Err(Error::Malformed);
        }
        let scan = loop {
            match self.segment()? {
                Segment::Scan(scan) => break scan,
                Segment::EndOfImage => return Err(Error::Malformed),
                Segment::Other => {}
            }
        };
        let mut header = self.header.ok_or(Error::Malformed)?;
        if header.components == 3 && self.adobe_transform == Some(0) {
            return Err(Error::Unsupported(Unsupported::ColorTransform));
        }
        header.restart_interval = self.restart_interval;
        header.orientation = self.orientation;
        header.buffered =
            header.process == Process::Progressive || scan.ns != header.components as usize;
        self.header = Some(header);
        self.first_scan = Some(scan);
        self.state = State::Ready;
        Ok(header)
    }

    /// Decodes the picture into bands handed to `sink`, top to bottom.
    ///
    /// `work` must hold at least [`memory_needed`] bytes for the header
    /// and `options`; nothing else is allocated. Reads the header first
    /// if [`Self::read_header`] was not called. A decoder decodes once.
    pub fn decode<F>(&mut self, options: &Options, work: &mut [u8], mut sink: F) -> Res<Outcome, S>
    where
        F: FnMut(&Band<'_>) -> Flow,
    {
        let header = self.read_header()?;
        if self.state != State::Ready {
            return Err(Error::Finished);
        }
        self.state = State::Done;
        let options = effective(options);
        let plan = Plan::new(&header, &options).ok_or(Error::WorkBufferTooSmall)?;
        if work.len() < plan.total {
            return Err(Error::WorkBufferTooSmall);
        }
        let work = &mut work[..plan.total];
        let scan = self.first_scan.ok_or(Error::Malformed)?;
        if header.buffered {
            self.decode_buffered(&header, &options, &plan, scan, work, &mut sink)
        } else {
            self.decode_streaming(&plan, scan, work, &mut sink)
        }
    }

    // ---- marker segments -------------------------------------------

    /// Reads one marker segment (§B.2) and applies it.
    fn segment(&mut self) -> Res<Segment, S> {
        let marker = self.inp.next_marker()?;
        match marker {
            0xD9 => return Ok(Segment::EndOfImage),
            // Markers that stand alone (§B.1.1.3): TEM, RSTm, SOI.
            0x01 | 0xD0..=0xD8 => return Ok(Segment::Other),
            0xC3 => return Err(Error::Unsupported(Unsupported::Lossless)),
            0xC5..=0xC7 | 0xCD..=0xCF | 0xDE | 0xDF => {
                return Err(Error::Unsupported(Unsupported::Hierarchical));
            }
            0xC9..=0xCB => return Err(Error::Unsupported(Unsupported::Arithmetic)),
            _ => {}
        }
        let length = self.inp.u16()? as usize;
        if length < 2 {
            return Err(Error::Malformed);
        }
        let mut left = length - 2;
        match marker {
            0xC0..=0xC2 => self.frame_header(marker, &mut left)?,
            0xC4 => self.huffman_tables(&mut left)?,
            0xDB => self.quant_tables(&mut left)?,
            0xDD => {
                if left < 2 {
                    return Err(Error::Malformed);
                }
                self.restart_interval = self.inp.u16()?;
                left -= 2;
            }
            0xDA => {
                let scan = self.scan_header(&mut left)?;
                self.inp.skip(left)?;
                return Ok(Segment::Scan(scan));
            }
            0xE1 => self.exif(&mut left)?,
            0xEE => self.adobe(&mut left)?,
            _ => {}
        }
        self.inp.skip(left)?;
        Ok(Segment::Other)
    }

    /// Takes `count` bytes of the segment's budget.
    fn take(left: &mut usize, count: usize) -> Res<(), S> {
        if *left < count {
            return Err(Error::Malformed);
        }
        *left -= count;
        Ok(())
    }

    /// Frame header (§B.2.2).
    fn frame_header(&mut self, marker: u8, left: &mut usize) -> Res<(), S> {
        if self.header.is_some() || self.first_scan.is_some() {
            return Err(Error::Malformed);
        }
        Self::take(left, 6)?;
        let precision = self.inp.byte()?;
        let height = self.inp.u16()?;
        let width = self.inp.u16()?;
        let count = self.inp.byte()?;
        if precision != 8 {
            return Err(Error::Unsupported(Unsupported::Precision));
        }
        if width == 0 {
            return Err(Error::Malformed);
        }
        if height == 0 {
            return Err(Error::Unsupported(Unsupported::Dnl));
        }
        if count != 1 && count != 3 {
            return Err(if count == 0 {
                Error::Malformed
            } else {
                Error::Unsupported(Unsupported::Components)
            });
        }
        Self::take(left, 3 * count as usize)?;
        let mut sampling = [Sampling { h: 1, v: 1 }; 3];
        for i in 0..count as usize {
            let id = self.inp.byte()?;
            let hv = self.inp.byte()?;
            let tq = self.inp.byte()?;
            let (h, v) = (hv >> 4, hv & 15);
            if !(1..=4).contains(&h) || !(1..=4).contains(&v) || tq > 3 {
                return Err(Error::Malformed);
            }
            if self.frame[..i].iter().any(|c| c.id == id) {
                return Err(Error::Malformed);
            }
            self.frame[i] = FrameComp { id, tq };
            sampling[i] = Sampling { h, v };
        }
        if count == 3 {
            let [y, cb, cr] = sampling;
            let ratio_ok = |a: u8, b: u8| a.is_multiple_of(b) && matches!(a / b, 1 | 2 | 4);
            if cb != cr || !ratio_ok(y.h, cb.h) || !ratio_ok(y.v, cb.v) {
                return Err(Error::Unsupported(Unsupported::Sampling));
            }
        }
        self.header = Some(Header {
            width,
            height,
            process: match marker {
                0xC0 => Process::Baseline,
                0xC1 => Process::ExtendedSequential,
                _ => Process::Progressive,
            },
            components: count,
            sampling,
            restart_interval: 0,
            orientation: 1,
            buffered: false,
        });
        Ok(())
    }

    /// Scan header (§B.2.3).
    fn scan_header(&mut self, left: &mut usize) -> Res<Scan, S> {
        let header = self.header.ok_or(Error::Malformed)?;
        Self::take(left, 1)?;
        let ns = self.inp.byte()? as usize;
        if ns == 0 || ns > header.components as usize {
            return Err(Error::Malformed);
        }
        Self::take(left, 2 * ns + 3)?;
        let mut scan = Scan {
            ns,
            comp: [0; 3],
            td: [0; 3],
            ta: [0; 3],
            ss: 0,
            se: 0,
            ah: 0,
            al: 0,
        };
        for i in 0..ns {
            let id = self.inp.byte()?;
            let tables = self.inp.byte()?;
            let index = self.frame[..header.components as usize]
                .iter()
                .position(|c| c.id == id)
                .ok_or(Error::Malformed)?;
            // Scan components follow the frame's order (§B.2.3).
            if i > 0 && index <= scan.comp[i - 1] as usize {
                return Err(Error::Malformed);
            }
            let (td, ta) = (tables >> 4, tables & 15);
            if td > 3 || ta > 3 {
                return Err(Error::Malformed);
            }
            scan.comp[i] = index as u8;
            scan.td[i] = td;
            scan.ta[i] = ta;
        }
        scan.ss = self.inp.byte()?;
        scan.se = self.inp.byte()?;
        let approx = self.inp.byte()?;
        scan.ah = approx >> 4;
        scan.al = approx & 15;
        if header.process == Process::Progressive {
            // §G.1.1.1: a DC scan codes coefficient 0 alone; an AC scan
            // codes a band of one component.
            let band_ok = if scan.ss == 0 {
                scan.se == 0
            } else {
                scan.se >= scan.ss && scan.se <= 63 && ns == 1
            };
            if !band_ok || scan.ah > 13 || scan.al > 13 {
                return Err(Error::Malformed);
            }
        } else {
            scan.ss = 0;
            scan.se = 63;
            scan.ah = 0;
            scan.al = 0;
        }
        Ok(scan)
    }

    /// Quantisation tables (§B.2.4.1).
    fn quant_tables(&mut self, left: &mut usize) -> Res<(), S> {
        while *left > 0 {
            Self::take(left, 1)?;
            let pt = self.inp.byte()?;
            let (wide, index) = (pt >> 4, (pt & 15) as usize);
            if wide > 1 || index > 3 {
                return Err(Error::Malformed);
            }
            Self::take(left, if wide == 1 { 128 } else { 64 })?;
            for k in 0..64 {
                self.quant[index][k] = if wide == 1 {
                    self.inp.u16()?
                } else {
                    self.inp.byte()? as u16
                };
            }
        }
        Ok(())
    }

    /// Huffman tables (§B.2.4.2).
    fn huffman_tables(&mut self, left: &mut usize) -> Res<(), S> {
        while *left > 0 {
            Self::take(left, 17)?;
            let tc = self.inp.byte()?;
            let (class, index) = (tc >> 4, (tc & 15) as usize);
            if class > 1 || index > 3 {
                return Err(Error::Malformed);
            }
            let mut counts = [0u8; 16];
            let mut total = 0usize;
            for c in counts.iter_mut() {
                *c = self.inp.byte()?;
                total += *c as usize;
            }
            if total > 256 {
                return Err(Error::Malformed);
            }
            Self::take(left, total)?;
            let table = &mut self.huff[class as usize * 4 + index];
            table.defined = false;
            for i in 0..total {
                table.vals[i] = self.inp.byte()?;
            }
            if !table.build(&counts, class == 0) {
                return Err(Error::Malformed);
            }
        }
        Ok(())
    }

    /// Adobe `APP14`: `"Adobe"`, version, two flag words, the colour
    /// transform (T.872 §6.5.3).
    fn adobe(&mut self, left: &mut usize) -> Res<(), S> {
        if *left < 12 {
            return Ok(());
        }
        *left -= 12;
        let mut seg = [0u8; 12];
        for b in seg.iter_mut() {
            *b = self.inp.byte()?;
        }
        if &seg[..5] == b"Adobe" {
            self.adobe_transform = Some(seg[11]);
        }
        Ok(())
    }

    /// Exif `APP1` (Exif §4.7.2): `"Exif\0\0"`, a TIFF header, then the
    /// 0th IFD, read front to back for the Orientation field (tag 274,
    /// SHORT, count 1, value in the entry itself).
    fn exif(&mut self, left: &mut usize) -> Res<(), S> {
        if *left < 14 {
            return Ok(());
        }
        *left -= 14;
        let mut head = [0u8; 14];
        for b in head.iter_mut() {
            *b = self.inp.byte()?;
        }
        if &head[..6] != b"Exif\0\0" {
            return Ok(());
        }
        let little = match &head[6..10] {
            b"II\x2A\x00" => true,
            b"MM\x00\x2A" => false,
            _ => return Ok(()),
        };
        let word = |b: &[u8]| -> u32 {
            let b = [b[0], b[1], b[2], b[3]];
            if little {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            }
        };
        let short = |b: &[u8]| -> u16 {
            let b = [b[0], b[1]];
            if little {
                u16::from_le_bytes(b)
            } else {
                u16::from_be_bytes(b)
            }
        };
        // Offsets count from the byte-order mark; eight bytes of the
        // TIFF structure are behind us.
        let ifd = word(&head[10..14]) as usize;
        if ifd < 8 || ifd - 8 + 2 > *left {
            return Ok(());
        }
        self.inp.skip(ifd - 8)?;
        *left -= ifd - 8;
        let count = short(&[self.inp.byte()?, self.inp.byte()?]);
        *left -= 2;
        for _ in 0..count {
            if *left < 12 {
                break;
            }
            *left -= 12;
            let mut entry = [0u8; 12];
            for b in entry.iter_mut() {
                *b = self.inp.byte()?;
            }
            if short(&entry[0..2]) == 274 && short(&entry[2..4]) == 3 && word(&entry[4..8]) == 1 {
                let value = short(&entry[8..10]);
                if (1..=8).contains(&value) && self.header.is_none() {
                    self.orientation = value as u8;
                }
                break;
            }
        }
        Ok(())
    }

    // ---- one interleaved sequential scan ---------------------------

    /// The scan's table selections, checked: `(quant, dc, ac)` per
    /// scan component.
    fn check_tables(&self, scan: &Scan, need_dc: bool, need_ac: bool) -> Res<(), S> {
        for i in 0..scan.ns {
            if (need_dc && !self.huff[scan.td[i] as usize].defined)
                || (need_ac && !self.huff[4 + scan.ta[i] as usize].defined)
            {
                return Err(Error::Malformed);
            }
        }
        Ok(())
    }

    fn decode_streaming<F>(
        &mut self,
        plan: &Plan,
        scan: Scan,
        work: &mut [u8],
        sink: &mut F,
    ) -> Res<Outcome, S>
    where
        F: FnMut(&Band<'_>) -> Flow,
    {
        self.check_tables(&scan, true, true)?;
        let (yb, rest) = work.split_at_mut(plan.comps[0].band_len);
        let (cbb, crb) = rest.split_at_mut(plan.comps[1].band_len);
        let mut bufs: [&mut [u8]; 3] = [yb, cbb, crb];
        let mut pred = [0i32; 3];
        let mut blk = [0i32; 64];
        let interval = self.restart_interval as u32;
        let mut until_restart = interval;
        self.inp.begin_entropy();
        // Per component: bytes from one block to the next along a row,
        // from one MCU to the next, and from one row of blocks to the
        // next — so the block loop adds instead of multiplying.
        let mut block_step = [0usize; 3];
        let mut mcu_step = [0usize; 3];
        let mut row_step = [0usize; 3];
        for ci in 0..plan.ncomp {
            let c = &plan.comps[ci];
            block_step[ci] = c.nh as usize;
            mcu_step[ci] = (c.h * c.nh) as usize;
            row_step[ci] = c.nv as usize * c.stride;
        }
        let (mut slice, mut band) = (0, 0);
        for my in 0..plan.mcuy {
            // Where this MCU row starts in each band buffer.
            let mut at = [0usize; 3];
            for ci in 0..plan.ncomp {
                at[ci] = (slice * plan.comps[ci].v) as usize * row_step[ci];
            }
            for _ in 0..plan.mcux {
                if interval != 0 {
                    if until_restart == 0 {
                        self.inp.restart();
                        pred = [0; 3];
                        until_restart = interval;
                    }
                    until_restart -= 1;
                }
                for ci in 0..plan.ncomp {
                    let c = &plan.comps[ci];
                    let dc = &self.huff[scan.td[ci] as usize];
                    let ac = &self.huff[4 + scan.ta[ci] as usize];
                    let q = &self.quant[self.frame[ci].tq as usize];
                    let (nh, nv) = (c.nh as usize, c.nv as usize);
                    let flat_only = nh == 1 && nv == 1;
                    let out = &mut *bufs[ci];
                    let mut row = at[ci];
                    for _ in 0..c.v {
                        let mut to = row;
                        for _ in 0..c.h {
                            let mask = sequential_block(
                                &mut self.inp,
                                dc,
                                ac,
                                q,
                                c,
                                &mut pred[ci],
                                &mut blk,
                            );
                            if flat_only {
                                out[to] = flat_sample(blk[0]);
                            } else {
                                idct_into(&blk, nh, nv, mask, &mut out[to..], c.stride);
                                if mask != 0 {
                                    for v in 0..nv {
                                        blk[v * 8..v * 8 + nh].fill(0);
                                    }
                                }
                            }
                            to += block_step[ci];
                        }
                        row += row_step[ci];
                    }
                    at[ci] += mcu_step[ci];
                }
            }
            if let Some(e) = self.inp.take_source_error() {
                return Err(Error::Source(e));
            }
            let cut = self.inp.overrun();
            slice += 1;
            if slice == plan.group || my + 1 == plan.mcuy || cut {
                let flow = emit(plan, &mut bufs, band, slice, false, sink);
                if flow == Flow::Stop {
                    return Ok(Outcome::Stopped);
                }
                band += 1;
                slice = 0;
            }
            if cut {
                return Err(Error::Truncated);
            }
        }
        if self.inp.bad {
            return Err(Error::Malformed);
        }
        Ok(Outcome::Complete)
    }

    // ---- frames that keep their coefficients -----------------------

    fn decode_buffered<F>(
        &mut self,
        header: &Header,
        options: &Options,
        plan: &Plan,
        first: Scan,
        work: &mut [u8],
        sink: &mut F,
    ) -> Res<Outcome, S>
    where
        F: FnMut(&Band<'_>) -> Flow,
    {
        let (store, bands) = work.split_at_mut(plan.store_len);
        store.fill(0);
        let progressive = header.process == Process::Progressive;
        let all = (1u8 << plan.ncomp) - 1;
        // Components whose first DC scan (or sequential scan) is in.
        let mut have_dc = 0u8;
        let mut previewed = false;
        let mut failure: Option<Error<S::Error>> = None;
        let mut scan = first;
        loop {
            let pass = if !progressive {
                Pass::Sequential
            } else if scan.ss == 0 {
                if scan.ah == 0 {
                    Pass::DcFirst
                } else {
                    Pass::DcRefine
                }
            } else if scan.ah == 0 {
                Pass::AcFirst
            } else {
                Pass::AcRefine
            };
            let c = &plan.comps[scan.comp[0] as usize];
            let has_ac = c.nh * c.nv > 1 && !options.dc_only;
            let wanted = match pass {
                Pass::Sequential | Pass::DcFirst => true,
                Pass::DcRefine => !options.dc_only,
                // Without refinement nothing later depends on this
                // scan, so it matters only for coefficients it keeps.
                Pass::AcFirst => {
                    has_ac
                        && (options.ac_refinement
                            || c.slot[scan.ss as usize..=scan.se as usize]
                                .iter()
                                .any(|&s| s != DROPPED))
                }
                Pass::AcRefine => has_ac && options.ac_refinement,
            };
            if wanted {
                let need_dc = matches!(pass, Pass::Sequential | Pass::DcFirst);
                let need_ac = matches!(pass, Pass::Sequential | Pass::AcFirst | Pass::AcRefine);
                if let Err(e) = self.check_tables(&scan, need_dc, need_ac) {
                    failure = Some(e);
                    break;
                }
                let whole = self.buffered_scan(plan, &scan, pass, store);
                if let Some(e) = self.inp.take_source_error() {
                    return Err(Error::Source(e));
                }
                if !whole {
                    failure = Some(Error::Truncated);
                    break;
                }
            } else {
                self.inp.skip_entropy();
            }
            if matches!(pass, Pass::Sequential | Pass::DcFirst) {
                for i in 0..scan.ns {
                    have_dc |= 1 << scan.comp[i];
                }
            }
            if have_dc == all {
                if options.dc_only || !progressive {
                    break;
                }
                if options.preview_pass && !previewed {
                    previewed = true;
                    if self.render(plan, store, bands, true, sink) == Flow::Stop {
                        return Ok(Outcome::Stopped);
                    }
                }
            }
            let next = loop {
                match self.segment() {
                    Ok(Segment::Scan(s)) => break Some(s),
                    Ok(Segment::EndOfImage) => break None,
                    Ok(Segment::Other) => {}
                    Err(Error::Source(e)) => return Err(Error::Source(e)),
                    Err(e) => {
                        failure = Some(e);
                        break None;
                    }
                }
            };
            match next {
                Some(s) => scan = s,
                None => break,
            }
        }
        if self.render(plan, store, bands, false, sink) == Flow::Stop {
            return Ok(Outcome::Stopped);
        }
        match failure {
            Some(e) => Err(e),
            None if self.inp.bad => Err(Error::Malformed),
            None => Ok(Outcome::Complete),
        }
    }

    /// Decodes one scan of a buffered frame into the coefficient store.
    /// `false` when the stream ended inside it.
    fn buffered_scan(&mut self, plan: &Plan, scan: &Scan, pass: Pass, store: &mut [u8]) -> bool {
        let interval = self.restart_interval as u32;
        let mut until_restart = interval;
        let mut pred = [0i32; 3];
        let mut eob_run = 0u32;
        let solo = scan.ns == 1;
        let (cols, rows) = if solo {
            let c = &plan.comps[scan.comp[0] as usize];
            (c.solo_w, c.solo_h)
        } else {
            (plan.mcux, plan.mcuy)
        };
        self.inp.begin_entropy();
        // Per scan component: blocks per MCU, the store offset of the
        // current row of MCUs, and the byte steps between records.
        let mut shape = [(1u32, 1u32); 3];
        let mut row_at = [0usize; 3];
        let mut row_step = [0usize; 3];
        for i in 0..scan.ns {
            let c = &plan.comps[scan.comp[i] as usize];
            shape[i] = if solo { (1, 1) } else { (c.h, c.v) };
            row_at[i] = c.store;
            row_step[i] = c.bw as usize * c.record;
        }
        for _ in 0..rows {
            let mut at = row_at;
            for _ in 0..cols {
                if interval != 0 {
                    if until_restart == 0 {
                        self.inp.restart();
                        pred = [0; 3];
                        eob_run = 0;
                        until_restart = interval;
                    }
                    until_restart -= 1;
                }
                for i in 0..scan.ns {
                    let ci = scan.comp[i] as usize;
                    let c = &plan.comps[ci];
                    let dc = &self.huff[scan.td[i] as usize];
                    let ac = &self.huff[4 + scan.ta[i] as usize];
                    let (bh, bv) = shape[i];
                    let mut row = at[i];
                    for _ in 0..bv {
                        let mut off = row;
                        for _ in 0..bh {
                            let rec = &mut store[off..off + c.record];
                            let inp = &mut self.inp;
                            match pass {
                                Pass::Sequential => {
                                    dc_first(inp, dc, &mut pred[ci], 0, rec);
                                    ac_first(inp, ac, c, 1, 63, 0, &mut 0, rec);
                                }
                                Pass::DcFirst => dc_first(inp, dc, &mut pred[ci], scan.al, rec),
                                Pass::DcRefine => {
                                    if inp.bit() != 0 {
                                        save(rec, 0, load(rec, 0) | 1 << scan.al);
                                    }
                                }
                                Pass::AcFirst => ac_first(
                                    inp,
                                    ac,
                                    c,
                                    scan.ss,
                                    scan.se,
                                    scan.al,
                                    &mut eob_run,
                                    rec,
                                ),
                                Pass::AcRefine => ac_refine(
                                    inp,
                                    ac,
                                    c,
                                    scan.ss,
                                    scan.se,
                                    scan.al,
                                    &mut eob_run,
                                    rec,
                                ),
                            }
                            off += c.record;
                        }
                        row += row_step[i];
                    }
                    at[i] += bh as usize * c.record;
                }
            }
            for i in 0..scan.ns {
                row_at[i] += shape[i].1 as usize * row_step[i];
            }
            if self.inp.overrun() {
                if self.inp.ended() {
                    return false;
                }
                // A marker inside the scan: the scan is short.
                self.inp.bad = true;
                return true;
            }
        }
        true
    }

    /// Reconstructs the picture from the coefficient store.
    fn render<F>(
        &self,
        plan: &Plan,
        store: &[u8],
        bands: &mut [u8],
        preview: bool,
        sink: &mut F,
    ) -> Flow
    where
        F: FnMut(&Band<'_>) -> Flow,
    {
        let (yb, rest) = bands.split_at_mut(plan.comps[0].band_len);
        let (cbb, crb) = rest.split_at_mut(plan.comps[1].band_len);
        let mut bufs: [&mut [u8]; 3] = [yb, cbb, crb];
        let mut blk = [0i32; 64];
        // Store offset of each component's next row of blocks.
        let mut store_at = [0usize; 3];
        for ci in 0..plan.ncomp {
            store_at[ci] = plan.comps[ci].store;
        }
        let (mut slice, mut band) = (0, 0);
        for my in 0..plan.mcuy {
            for ci in 0..plan.ncomp {
                let c = &plan.comps[ci];
                let q = &self.quant[self.frame[ci].tq as usize];
                let (nh, nv) = (c.nh as usize, c.nv as usize);
                let flat_only = nh * nv == 1;
                let row_bytes = c.bw as usize * c.record;
                let out = &mut *bufs[ci];
                let mut row = (slice * c.v) as usize * nv * c.stride;
                for _ in 0..c.v {
                    let recs = &store[store_at[ci]..store_at[ci] + row_bytes];
                    store_at[ci] += row_bytes;
                    let mut to = row;
                    for rec in recs.chunks_exact(c.record) {
                        let dc = dequantise(load(rec, 0) as i32, q[0]);
                        if flat_only {
                            out[to] = flat_sample(dc);
                            to += 1;
                            continue;
                        }
                        blk[0] = dc;
                        let mut mask = 0;
                        if c.flags {
                            // The flags say which coefficients to fetch.
                            let mut left = load_flags(c, rec) & c.keep;
                            let mut k = 0usize;
                            while left != 0 {
                                if left & 0xFF == 0 {
                                    left >>= 8;
                                    k += 8;
                                    continue;
                                }
                                if left & 1 != 0 {
                                    let v = load(rec, c.slot[k] as usize);
                                    let pos = ZIGZAG[k] as usize;
                                    blk[pos] = dequantise(v as i32, q[k]);
                                    mask |= mask_bit(pos);
                                }
                                left >>= 1;
                                k += 1;
                            }
                        } else {
                            for k in 1..=c.kmax as usize {
                                let slot = c.slot[k];
                                if slot == DROPPED {
                                    continue;
                                }
                                let v = load(rec, slot as usize);
                                if v != 0 {
                                    let pos = ZIGZAG[k] as usize;
                                    blk[pos] = dequantise(v as i32, q[k]);
                                    mask |= mask_bit(pos);
                                }
                            }
                        }
                        idct_into(&blk, nh, nv, mask, &mut out[to..], c.stride);
                        if mask != 0 {
                            for v in 0..nv {
                                blk[v * 8..v * 8 + nh].fill(0);
                            }
                        }
                        to += nh;
                    }
                    row += nv * c.stride;
                }
            }
            slice += 1;
            if slice == plan.group || my + 1 == plan.mcuy {
                let flow = emit(plan, &mut bufs, band, slice, preview, sink);
                if flow == Flow::Stop {
                    return Flow::Stop;
                }
                band += 1;
                slice = 0;
            }
        }
        Flow::Continue
    }
}

/// Coefficient `slot` of a block record.
#[inline(always)]
fn load(rec: &[u8], slot: usize) -> i16 {
    i16::from_le_bytes([rec[2 * slot], rec[2 * slot + 1]])
}

#[inline(always)]
fn save(rec: &mut [u8], slot: usize, v: i16) {
    rec[2 * slot..2 * slot + 2].copy_from_slice(&v.to_le_bytes());
}

/// One block of a sequential scan (§F.2.2): the DC difference, then the
/// AC coefficients — dequantised into `blk` at their natural positions
/// when the scale keeps them, passed over otherwise. Returns the
/// [`mask_bit`]s of what it stored.
#[inline]
fn sequential_block<S: ByteSource>(
    inp: &mut Input<S>,
    dc: &HuffTable,
    ac: &HuffTable,
    q: &[u16; 64],
    c: &CompPlan,
    pred: &mut i32,
    blk: &mut [i32; 64],
) -> u32 {
    let size = inp.symbol(dc) as u32;
    if size != 0 {
        *pred = pred.wrapping_add(inp.receive_extend(size));
    }
    blk[0] = dequantise(*pred, q[0]);
    let mut mask = 0;
    let mut k = 1usize;
    let kmax = c.kmax as usize;
    while k <= kmax {
        let rs = inp.symbol(ac) as usize;
        let (run, size) = (rs >> 4, (rs & 15) as u32);
        if size == 0 {
            if run != 15 {
                return mask;
            }
            k += 16;
            continue;
        }
        k += run;
        if k > 63 {
            inp.bad = true;
            return mask;
        }
        if c.slot[k] != DROPPED {
            let pos = ZIGZAG[k] as usize;
            blk[pos] = dequantise(inp.receive_extend(size), q[k]);
            mask |= mask_bit(pos);
        } else {
            inp.skip_bits(size);
        }
        k += 1;
    }
    // Nothing further is kept: find the end of the block.
    while k < 64 {
        let rs = inp.skip_coefficient(ac) as usize;
        if rs & 15 == 0 && rs >> 4 != 15 {
            break;
        }
        k += (rs >> 4) + 1;
    }
    mask
}

/// DC coefficient of a block, first scan (§F.2.2.1, §G.1.2.1).
#[inline]
fn dc_first<S: ByteSource>(
    inp: &mut Input<S>,
    table: &HuffTable,
    pred: &mut i32,
    al: u8,
    rec: &mut [u8],
) {
    let size = inp.symbol(table) as u32;
    if size != 0 {
        *pred = pred.wrapping_add(inp.receive_extend(size));
    }
    save(rec, 0, pred.wrapping_shl(al as u32) as i16);
}

/// The block's flags: bit `k` set when AC coefficient `k` is non-zero,
/// whether the scale keeps its value or not; 0 for a record without
/// flags.
#[inline(always)]
fn load_flags(c: &CompPlan, rec: &[u8]) -> u64 {
    if !c.flags {
        return 0;
    }
    let at = rec.len() - 8;
    let mut b = [0u8; 8];
    b.copy_from_slice(&rec[at..]);
    u64::from_le_bytes(b)
}

#[inline(always)]
fn save_flags(rec: &mut [u8], flags: u64) {
    let at = rec.len() - 8;
    rec[at..].copy_from_slice(&flags.to_le_bytes());
}

/// A band of AC coefficients of a block, first scan (§G.1.2.2, Figure
/// G.3; with the band 1..=63 and no EOB runs, §F.2.2.2).
#[allow(clippy::too_many_arguments)]
fn ac_first<S: ByteSource>(
    inp: &mut Input<S>,
    table: &HuffTable,
    c: &CompPlan,
    ss: u8,
    se: u8,
    al: u8,
    eob_run: &mut u32,
    rec: &mut [u8],
) {
    if *eob_run > 0 {
        *eob_run -= 1;
        return;
    }
    let mut flags = 0u64;
    let se = se as usize;
    let mut k = ss as usize;
    // Without flags no refinement scan will be applied to this block:
    // the `al` low bits of every magnitude stay unknown, and the value
    // is put in the middle of the interval they leave open.
    let centre = if c.flags { 0 } else { ((1i32 << al) - 1) >> 1 };
    let kmax = c.kmax as usize;
    while k <= se {
        if k > kmax {
            // Nothing from here on is kept: symbol and amplitude bits
            // go together.
            let rs = inp.skip_coefficient(table) as usize;
            let run = rs >> 4;
            if rs & 15 == 0 {
                if run == 15 {
                    k += 16;
                    continue;
                }
                *eob_run = (1u32 << run) - 1 + inp.bits(run as u32);
                break;
            }
            k += run;
            if k > se {
                inp.bad = true;
                break;
            }
            flags |= 1 << k;
            k += 1;
            continue;
        }
        let rs = inp.symbol(table) as usize;
        let (run, size) = (rs >> 4, (rs & 15) as u32);
        if size == 0 {
            if run == 15 {
                k += 16;
                continue;
            }
            *eob_run = (1u32 << run) - 1 + inp.bits(run as u32);
            break;
        }
        k += run;
        if k > se {
            inp.bad = true;
            break;
        }
        let slot = c.slot[k];
        if slot != DROPPED {
            let v = inp.receive_extend(size);
            let mut value = v.wrapping_shl(al as u32);
            if centre != 0 {
                value = value.wrapping_add(if v < 0 { -centre } else { centre });
            }
            save(rec, slot as usize, value as i16);
        } else {
            inp.skip_bits(size);
        }
        flags |= 1 << k;
        k += 1;
    }
    if c.flags && flags != 0 {
        save_flags(rec, load_flags(c, rec) | flags);
    }
}

/// A band of AC coefficients of a block, refinement scan (§G.1.2.3,
/// Figure G.7): every coefficient of the band that is already non-zero
/// gets one correction bit, read as the band is walked; the Huffman
/// symbols say how many still-zero coefficients to pass before the
/// next one that becomes ±1, or that the band (of this block and of
/// the following EOB run) has no more of those. The walk goes by the
/// block's flags; a value is touched only when its correction bit is
/// set and the scale keeps it.
#[allow(clippy::too_many_arguments)]
fn ac_refine<S: ByteSource>(
    inp: &mut Input<S>,
    table: &HuffTable,
    c: &CompPlan,
    ss: u8,
    se: u8,
    al: u8,
    eob_run: &mut u32,
    rec: &mut [u8],
) {
    if !c.flags {
        // Never scheduled without flags; a refinement scan cannot be
        // parsed without them.
        inp.bad = true;
        return;
    }
    let plus = 1i16 << al;
    let minus = (-1i16) << al;
    let before = load_flags(c, rec);
    let mut flags = before;
    let se = se as usize;
    let mut k = ss as usize;
    // Past `kmax` no value is kept: the correction bits there are
    // counted and dropped together. They follow the bits of the lower
    // positions in the stream, as the positions do.
    let kmax = c.kmax as usize;

    /// The correction bit of the non-zero coefficient `k`.
    #[inline(always)]
    fn correct<S: ByteSource>(
        inp: &mut Input<S>,
        c: &CompPlan,
        rec: &mut [u8],
        k: usize,
        plus: i16,
        minus: i16,
    ) {
        if inp.bit() == 0 {
            return;
        }
        let slot = c.slot[k];
        if slot == DROPPED {
            return;
        }
        let v = load(rec, slot as usize);
        if v & plus == 0 {
            let step = if v >= 0 { plus } else { minus };
            save(rec, slot as usize, v.wrapping_add(step));
        }
    }

    if *eob_run == 0 {
        while k <= se {
            let rs = inp.symbol(table);
            let (run, size) = (rs >> 4, rs & 15);
            let mut fresh = 0i16;
            if size == 0 {
                if run != 15 {
                    *eob_run = (1u32 << run) + inp.bits(run as u32);
                    break;
                }
            } else {
                if size != 1 {
                    inp.bad = true;
                }
                fresh = if inp.bit() != 0 { plus } else { minus };
            }
            // Pass `run` zero coefficients, correcting the non-zero ones
            // on the way; stop on the zero after them. `ahead` holds
            // the flags of the positions from `k` to the band's end, so
            // each step covers a whole stretch of zeros.
            let mut run = run as usize;
            let mut ahead = (flags >> k) & ((1u64 << (se - k + 1)) - 1);
            let mut unkept = 0;
            loop {
                let zeros = (ahead.trailing_zeros() as usize).min(se + 1 - k);
                if run < zeros {
                    k += run;
                    break;
                }
                run -= zeros;
                k += zeros;
                if k > se {
                    break;
                }
                ahead >>= zeros;
                if k > kmax {
                    unkept += 1;
                } else {
                    correct(inp, c, rec, k, plus, minus);
                }
                ahead >>= 1;
                k += 1;
            }
            inp.skip_many(unkept);
            if fresh != 0 {
                if k <= se {
                    let slot = c.slot[k];
                    if slot != DROPPED {
                        save(rec, slot as usize, fresh);
                    }
                    flags |= 1 << k;
                } else {
                    inp.bad = true;
                }
            }
            k += 1;
        }
    }
    if *eob_run > 0 {
        // The band's remaining non-zero coefficients.
        if k <= se {
            let mut ahead = (flags >> k) & ((1u64 << (se - k + 1)) - 1);
            while ahead != 0 {
                let zeros = ahead.trailing_zeros() as usize;
                k += zeros;
                ahead >>= zeros;
                if k > kmax {
                    break;
                }
                correct(inp, c, rec, k, plus, minus);
                ahead >>= 1;
                k += 1;
            }
            inp.skip_many(ones(ahead));
        }
        *eob_run -= 1;
    }
    if flags != before {
        save_flags(rec, flags);
    }
}

/// Number of set bits, by shifts and adds alone.
#[inline]
fn ones(x: u64) -> u32 {
    fn half(mut v: u32) -> u32 {
        v -= (v >> 1) & 0x5555_5555;
        v = (v & 0x3333_3333) + ((v >> 2) & 0x3333_3333);
        v = (v + (v >> 4)) & 0x0F0F_0F0F;
        v += v >> 8;
        v += v >> 16;
        v & 0x3F
    }
    half(x as u32) + half((x >> 32) as u32)
}

/// Brings a chroma band buffer to 4:2:0 in place. `slices` MCU rows
/// were reconstructed into it; the band has `luma_rows` luma rows.
fn to_420(c: &CompPlan, plan: &Plan, buf: &mut [u8], slices: u32, luma_rows: u32) {
    let stride = c.stride;
    let made_w = (plan.mcux * c.h * c.nh) as usize;
    let made_rows = (slices * c.v * c.nv) as usize;
    let mean2 = |a: u8, b: u8| ((a as u16 + b as u16 + 1) >> 1) as u8;
    if c.post_h == Post::Halve && c.post_v == Post::Halve {
        let w = made_w.min(plan.out_w as usize);
        let rows = made_rows.min(luma_rows as usize);
        for r in 0..rows.div_ceil(2) {
            let (r0, r1) = (2 * r * stride, (2 * r + 1).min(rows - 1) * stride);
            for i in 0..w.div_ceil(2) {
                let (x0, x1) = (2 * i, (2 * i + 1).min(w - 1));
                let sum = buf[r0 + x0] as u16
                    + buf[r0 + x1] as u16
                    + buf[r1 + x0] as u16
                    + buf[r1 + x1] as u16;
                buf[r * stride + i] = ((sum + 2) >> 2) as u8;
            }
        }
        return;
    }
    let mut rows = made_rows;
    match c.post_v {
        Post::None => {}
        Post::Halve => {
            let have = made_rows.min(luma_rows as usize);
            rows = have.div_ceil(2);
            for r in 0..rows {
                let (r0, r1) = (2 * r * stride, (2 * r + 1).min(have - 1) * stride);
                for x in 0..made_w {
                    buf[r * stride + x] = mean2(buf[r0 + x], buf[r1 + x]);
                }
            }
        }
        Post::Double => {
            for r in (0..made_rows).rev() {
                buf.copy_within(r * stride..r * stride + made_w, (2 * r + 1) * stride);
                buf.copy_within(r * stride..r * stride + made_w, 2 * r * stride);
            }
            rows = 2 * made_rows;
        }
    }
    match c.post_h {
        Post::None => {}
        Post::Halve => {
            let w = made_w.min(plan.out_w as usize);
            for row in buf.chunks_mut(stride).take(rows) {
                for i in 0..w.div_ceil(2) {
                    row[i] = mean2(row[2 * i], row[(2 * i + 1).min(w - 1)]);
                }
            }
        }
        Post::Double => {
            for row in buf.chunks_mut(stride).take(rows) {
                for i in (0..made_w).rev() {
                    row[2 * i + 1] = row[i];
                    row[2 * i] = row[i];
                }
            }
        }
    }
}

/// Hands one band to the callback. `slices` MCU rows of band number
/// `band` are in the buffers.
fn emit<F>(
    plan: &Plan,
    bufs: &mut [&mut [u8]; 3],
    band: u32,
    slices: u32,
    preview: bool,
    sink: &mut F,
) -> Flow
where
    F: FnMut(&Band<'_>) -> Flow,
{
    let luma = &plan.comps[0];
    let y0 = band * plan.y_rows;
    let rows = (slices * luma.v * luma.nv).min(plan.out_h - y0);
    let (mut c_rows, mut c_width, mut c_stride) = (0, 0, 0);
    if plan.ncomp == 3 {
        c_rows = rows.div_ceil(2);
        c_width = plan.c_w;
        c_stride = plan.comps[1].stride;
        for ci in 1..3 {
            to_420(&plan.comps[ci], plan, bufs[ci], slices, rows);
        }
    }
    sink(&Band {
        y: &bufs[0][..luma.stride * rows as usize],
        cb: &bufs[1][..c_stride * c_rows as usize],
        cr: &bufs[2][..c_stride * c_rows as usize],
        y_stride: luma.stride,
        c_stride,
        y0,
        rows,
        width: plan.out_w,
        c_y0: y0 / 2,
        c_rows,
        c_width,
        preview,
    })
}
