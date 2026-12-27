# oxideav-mjpeg

[![CI](https://github.com/OxideAV/oxideav-mjpeg/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-mjpeg/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-mjpeg.svg)](https://crates.io/crates/oxideav-mjpeg) [![docs.rs](https://docs.rs/oxideav-mjpeg/badge.svg)](https://docs.rs/oxideav-mjpeg) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust **JPEG** still-image codec and **Motion-JPEG** video codec,
zero C dependencies. One decoder behind two doors:

* a **standalone still-image API** at the crate root — `probe` / `info`
  / `decode` / `decode_rgb8` / `decode_rgba8` / `encode` / `encode_rgb8`
  / `encode_rgba8` over `JpegImage`, usable with
  `default-features = false` and no `oxideav-core` (the workspace
  image-crate API contract, `IMAGE_CRATE_API.md`);
* the **framework video codec** (`registry` feature, default-on): the
  `mjpeg` codec + `jpeg` / `mjpeg-raw` containers in the `oxideav-core`
  registry, each video packet one complete JPEG.

Next to it, a **streaming core for small machines**
(`oxideav_mjpeg::stream`, `no_std`, no allocation, integers only):
one pass over the file, scaled decode into 4:2:0 bands, one
caller-provided work buffer of a size known beforehand — see
[Streaming core](ENGINEERING.md#streaming-core-no_std-bounded-memory).

Decodes every T.81 SOFn family — baseline (SOF0), extended-sequential
(SOF1 / SOF9), progressive (SOF2 / SOF10), lossless (SOF3 / SOF11) and
the full hierarchical mode (Annex J, DHP-introduced spatial-lossless and
DCT progressions) — at 8 / 12-bit DCT precision and `P ∈ 2..=16`
lossless, with any §A.1.1 sampling layout, Huffman or arithmetic entropy
coding, JFIF / Adobe APP14 colour signalling and CMYK / YCCK. Encodes
sequential (8 / 12-bit), progressive, lossless, arithmetic and
hierarchical streams; **the general T.81 writer** (`oxideav_mjpeg::t81`)
is the one JPEG encoder sibling crates build on.

Part of the [oxideav](https://github.com/OxideAV/oxideav-workspace)
framework but usable standalone.

[Engineering notes](ENGINEERING.md) cover scaled decoding, streaming, JPEG coefficients, marker handling, conformance and benchmarks.

## Standalone use

```toml
[dependencies]
oxideav-mjpeg = { version = "0.1.16", default-features = false }
```

```rust
fn main() -> Result<(), oxideav_mjpeg::Error> {
    let bytes = std::fs::read("in.jpg").map_err(oxideav_mjpeg::Error::from)?;
    if oxideav_mjpeg::probe(&bytes) {
        let info = oxideav_mjpeg::info(&bytes)?;      // header only: dims, layout, precision, metadata presence
        let img  = oxideav_mjpeg::decode(&bytes)?;    // JpegImage, native layout (e.g. YuvJ420P)
        let rgba: Vec<u8> = img.to_rgba8();           // tightly packed RGBA, 4 × width bytes per row
        let (w, h) = (img.width(), img.height());
        assert_eq!(info.format, img.format());

        let opts = oxideav_mjpeg::EncodeOptions::default().with_quality(90);
        let out: Vec<u8> = oxideav_mjpeg::encode_rgba8(w, h, &rgba, &opts)?; // alpha dropped (JPEG has none)
        std::fs::write("out.jpg", out).map_err(oxideav_mjpeg::Error::from)?;
    }
    Ok(())
}
```

| Item | What it does |
|---|---|
| `probe(&[u8]) -> bool` | `SOI` + marker-prefix sniff; no allocation, never panics. |
| `info(&[u8]) -> Result<ImageInfo>` | Header walk up to the first `SOS`: `width`, `height`, `format` (the layout `decode` will produce), `precision`, `components`, `progressive` / `lossless` / `arithmetic` / `hierarchical`, `color`, `has_jfif` / `has_adobe` / `has_icc` / `has_exif` / `has_xmp`, `comments` (the `COM` count); `frames = 1`, `has_alpha = false`. |
| `decode(&[u8]) -> Result<JpegImage>` | Native layout, `color` + `metadata` filled. `decode_with(&[u8], &DecodeOptions)` adds limits, strict mode and a §B.5 tables stream. |
| `decode_rgb8` / `decode_rgba8` | One call to `RgbImage { width, height, data }` / `RgbaImage` (3 / 4 bytes per pixel, alpha `255`). |
| `decode_packed_into` | Decode and convert into the caller's buffer at the caller's stride, as `R G B`, `B G R`, `R G B A` or `B G R A` (`PackedLayout`); `JpegImage::to_packed_with` / `write_packed` do the same from a decoded image. |
| `decode_from<R: Read>(r)` | Reads to end, then `decode`. |
| `encode(&JpegImage, &EncodeOptions) -> Result<Vec<u8>>` | Writes the image **as given** (layout → stream table below); layouts the chosen process cannot carry are `Error::Unsupported`, never converted silently. |
| `encode_rgb8(w, h, &[u8], &opts)` | RGB → full-range YCbCr (T.871 §7), chroma box-filtered to `opts.chroma` (4:2:0 default), JFIF APP0 written. |
| `encode_rgba8(w, h, &[u8], &opts)` | Same, **alpha dropped** — JPEG has no alpha mechanism. |
| `encode_to<W: Write>(&img, &opts, w)` | Streaming variant of `encode`. |
| `read_coefficients(&[u8]) -> Result<JpegCoefficients>` | The quantised DCT coefficients and quantisation tables of a DCT frame (sequential / progressive, Huffman / arithmetic, `P` = 8 / 12), entropy-decoded only: no dequantisation, no IDCT (see *Coefficient level*). Also notes the scan script of a progressive source and the entropy-table destinations its scans selected. `read_coefficients_with` takes `DecodeOptions` limits / tables. A plain `decode` does none of this work. |
| `decode_coefficients(&JpegCoefficients, &DecodeOptions)` / `encode_coefficients(&JpegCoefficients, &EncodeOptions)` | Render a record with this crate's dequantisation + IDCT; entropy-code one (sequential or progressive, Huffman or arithmetic, any scan script) without touching a coefficient — a lossless transcode. With `StreamLayout::LibjpegCompatible` the file is byte for byte what `jpegtran` writes for the same coefficients (see *Coefficient level*). |

`JpegImage { width, height, format: PixelFormat, planes: Vec<Plane>,
color: ColorInfo, metadata: Metadata, precision }` with `new` /
`from_rgb8` / `from_rgba8` (alpha dropped) — each a `Result`, refusing
a geometry outside T.81's `1..=65535`, a wrong plane count, a short
stride or a short buffer with `InvalidData` — / `with_color` /
`with_metadata` / `with_precision`, `as_bytes()` (packed layouts),
`into_raw()` (planes concatenated), `to_rgb8()` / `to_rgba8()`.
`Plane { stride, data }`; `PixelFormat = MjpegPixelFormat`; `Error =
MjpegError` (`InvalidData`, `Unsupported`, `LimitExceeded`,
`Io(std::io::Error)`, plus
the video path's `Eof` / `NeedMore`). Every public record is
`#[non_exhaustive]` with constructors / `with_*` builders.

## Framework use

```toml
[dependencies]
oxideav-core = "0.1"
oxideav-mjpeg = "0.1.16"          # `registry` feature on by default
```

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use oxideav_core::{Frame, RuntimeContext};

    let mut ctx = RuntimeContext::new();
    oxideav_mjpeg::register(&mut ctx);           // codec `mjpeg` + containers `jpeg`, `mjpeg-raw`

    let input: Box<dyn oxideav_core::ReadSeek> = Box::new(
        std::io::Cursor::new(std::fs::read("photo.jpg")?),
    );
    let mut dmx = ctx.containers.open_demuxer("jpeg", input, &ctx.codecs)?;
    let params = dmx.streams()[0].params.clone();
    let mut dec = ctx.codecs.first_decoder(&params)?;

    let pkt = dmx.next_packet()?;
    dec.send_packet(&pkt)?;
    if let Ok(Frame::Video(vf)) = dec.receive_frame() {
        // vf.planes[..] carry the planar samples; the pixel format and
        // dimensions travel in `params` (slim VideoFrame).
        let _ = vf;
    }
    Ok(())
}
```

`register(&mut RuntimeContext)` (also `register_codecs` /
`register_containers`), `make_decoder` / `make_encoder`, the
`MjpegEncoder` knobs (`set_progressive`, `set_lossless`,
`set_arithmetic`, `set_restart_interval`, `set_adobe_transform`,
`set_jfif_policy`, `set_stream_metadata`,
`set_encode_options(EncodeOptions)`) and the `MjpegEncoderOptions`
`CodecOptions` schema. Metadata rides as core blobs: the demuxer
declares the picture's ICC / Exif / XMP on `params.blobs`, the decoder
puts each frame's own on `vf.blobs()`, the encoder embeds
`params.blobs` into every frame with a frame's blobs overriding per
kind — see *Metadata and colour*. The encoder declares every input layout it
accepts through `CodecCapabilities::accepted_pixel_formats`
(`registry::ACCEPTED_PIXEL_FORMATS`, 19 layouts; `coded_pixel_format`
says what the decoder reports for each) and stamps its output
parameters with that coded label and colour signal — see the [registry encoder contract](ENGINEERING.md). The registry `Decoder` is a thin adapter over
the standalone `decode_with` — one implementation — and the conversions
`From<JpegImage> for VideoFrame`, `From<MjpegPixelFormat> for
PixelFormat` / `TryFrom<PixelFormat>` (1:1 by name) and
`From<ColorInfo> for ColorSignal` connect the two layers; the frame
bridge back is `JpegImage::from_video_frame(&VideoFrame,
&CodecParameters)` (geometry, pixel format and colour signal from the
parameters, plane count validated) or `JpegImage::try_from((&frame,
&params))`. The Motion-JPEG path keeps the crate-local
`MjpegFrame::from(img)` / `JpegImage::from_frame(frame, w, h, format)`.

**Motion-JPEG.** The same decoder serves video: AVI / MOV / AMV `MJPG`
packets are complete JPEG interchange streams, the `mjpeg-raw`
container splits concatenated `SOI … EOI` frames (with seek), TIFF
`JPEGTables` abbreviated streams arrive through `CodecParameters::
extradata`, and RFC 2435 RTP/JPEG is reassembled by `rtp::
JpegDepacketizer`. The historical `decoder::decode_jpeg(bytes, pts)` /
`decode_jpeg_with_tables` and `t81::JpegEncodeOptions` names remain as
`#[deprecated]` wrappers / alias for one release.

**Mid-stream shape changes.** Every Motion-JPEG frame carries its own
frame header, so a stream may change size, component count or sampling
(and with them the output pixel format) at any frame. The decoder
states the shape up front through `output_params()` (from the first
packet's frame header) and, at each change, returns one
`Frame::StreamParams` event immediately before the first frame of the
new shape — `output_params()` and `output_params_generation()` have
moved by then and the event's payload equals `output_params()`. No
event for the first shape or for a constant stream; the same rule
holds after `reset()` (which drops the undecoded packet and a frame
held behind its event) and while draining after `flush()`. A packet
carrying an interlaced field pair (two interchange streams of one
frame header) is one picture of the first field's shape.
`receive_arena_frame` skips the event; a consumer that only watches
the counter skips it with `Frame::is_stream_params()`. The encoder
accepts the event in `send_frame`: MJPEG is intra-only, so it
re-configures for the new size / input layout from the next frame on
(knobs and option bag kept, `output_params()` relabelled); an
abbreviated stream refuses it with `Error::Unsupported` (its tables
are published once in `extradata`).

## Supported layouts

Decode — the layout `decode` / `info` report for a stream. Every YCbCr
JPEG is full range (T.871 §7; T.872 §6.1 extends the relationship to
streams without a JFIF segment), so the 8-bit planar layouts are always
the `YuvJ*` family, JFIF or not; the range-agnostic `Yuv*` names are
accepted on encode as the same layouts:

| Stream | `PixelFormat` | Notes |
|---|---|---|
| 1 component, `P = 8` | `Gray8` | |
| 1 component, `P = 12` DCT; lossless `P = 10 / 12` | `Gray12Le` / `Gray10Le` | 16-bit LE storage |
| 1 component, lossless other `P` | `Gray16Le` | sample in the low `P` bits; `JpegImage::precision` says which |
| 3 components YCbCr, `P = 8` | `YuvJ444P` / `YuvJ422P` / `YuvJ420P` / `Yuv411P` | luma `(Hmax, Vmax)` over `1×1` chroma; every other §A.1.1 combination is resampled to 4:4:4 (`DecodeOptions::upsampling`) |
| 3 components YCbCr, `P = 12` | `Yuv444P12Le` / `Yuv422P12Le` / `Yuv420P12Le` | |
| 3 components RGB-coded (Adobe `transform = 0` or ids `R G B`), `P = 8` | `Rgb24` | packed |
| 3 components lossless, `P = 10 / 12 / 14` | `Gbrp10Le` / `Gbrp12Le` / `Gbrp14Le` | planes in scan order |
| 3 components lossless, other `P` | `Rgb48Le` | low `P` bits |
| 4 components (CMYK / Adobe-inverted CMYK / YCCK), `P = 8` | `Cmyk` | plain ink amounts, `(0,0,0,0)` = white; Adobe complement / YCCK undone |

Encode (`encode(&JpegImage, …)`, `Auto` signalling):

| Layout | Components | Signalling | Processes |
|---|---|---|---|
| `Gray8` | 1 | JFIF | sequential / progressive / lossless |
| `Gray12Le` | 1 | JFIF | sequential / progressive / lossless (`P = 12`) |
| `Gray10Le` / `Gray16Le` | 1 | JFIF | lossless only |
| `Yuv4xxP` / `YuvJ4xxP` | 3 subsampled | JFIF | sequential / progressive / lossless |
| `Yuv4xxP12Le` | 3 subsampled | JFIF | sequential / progressive / lossless (`P = 12`) |
| `Rgb24` | 3 | Adobe APP14 `transform = 0`, ids `R G B` | sequential / progressive / lossless |
| `Rgb48Le` | 3 | Adobe RGB | lossless only |
| `Gbrp10Le` / `Gbrp12Le` / `Gbrp14Le` | 3 (order kept, ids 1..3) | none | lossless only |
| `Cmyk` | 4 | Adobe APP14 `transform = 0`, samples complemented on the wire | sequential / progressive / lossless |

Lossless round trips (`decode(encode(img))`) reproduce planes and
metadata exactly for every layout above (`tests/standalone_api.rs`,
`src/api.rs` tests).

## Options

`EncodeOptions` (`Default` + `with_*`; the renamed `t81::JpegEncodeOptions`):

| Field | Default | Meaning |
|---|---|---|
| `quality` | 75 | `1..=100`, Annex K quantiser scaling (DCT processes). |
| `process` | `Sequential` | `with_progressive(bool)`, `with_lossless(predictor)`, `with_process(JpegProcess)`. |
| `tables` | `Optimal` | Annex K.2 `Optimal` tables from the frame's own statistics (one quantisation pass feeds both the counting and the emission), K.3 `Typical` (`with_optimal_tables(false)`; RTP/JPEG carries only these), or `PerScan`: K.2 tables fitted to each scan of a progressive frame and defined ahead of it. |
| `quantisation` | `RateDistortion` | `RateDistortion`: AC levels chosen per block for least squared error + λ · bits (see *Encoder quality*); `Nearest`: T.81 §A.3.4 rounding. |
| `chroma` | `Yuv420` | Layout `encode_rgb8` / `encode_rgba8` convert to (`Yuv444` / `Yuv422` / `Yuv420` / `Yuv411` / `GrayscaleOnly`). `encode(&JpegImage)` uses the image's own layout. |
| `restart_interval` | 0 | `DRI` + `RSTm` every *n* MCUs. |
| `signalling` | `Auto` | `Jfif`, `Rgb`, `Cmyk { adobe_transform }`, `None`. |
| `metadata` | empty | ICC / Exif / XMP blobs and `COM` comments to embed (merged with `JpegImage::metadata`, the option winning per blob — `Metadata::with_overrides`). |
| `jfif` | `Auto` | JFIF `APP0` / Exif `APP1` slot rule (`JfifPolicy::Auto` / `Always` / `Never`, see *Metadata and colour*). |
| `entropy` | `Huffman` | `EntropyCoding::Arithmetic` (`with_arithmetic(true)`) codes with the Annex D arithmetic coder: `SOF9` sequential, `SOF10` progressive, `SOF11` lossless, no `DHT`. |
| `conditioning` | `L = 0`, `U = 1`, `Kx = 5` | `ArithConditioning` of the arithmetic models (§F.1.4.4.1.4 / §F.1.4.4.2.1); a non-default value is written as a `DAC` segment (the lossless process uses `L` / `U` only). |
| `marker_order` | `QuantFrameHuffman` | Where the tables sit relative to the frame header (§B.2.1 allows all three): `QuantFrameHuffman` = `DQT SOFn DHT`, `TablesBeforeFrame` = `DQT DHT SOFn`, `FrameBeforeTables` = `SOFn DQT DHT`. Scan data is identical. |
| `scans` | `None` | The scans of a progressive frame. `None`: one interleaved DC scan, then per component the bands `1..=5` and `6..=63`, full precision, no end-of-band runs. A `ScanScript` (`spectral(n)`, `successive(n)`, `successive_ycbcr()`, or any list of `ScanSpec { components, ss, se, ah, al }` that passes `validate`) chooses components, band and bit positions per scan — successive approximation under Huffman and arithmetic coding — and codes end-of-band runs when the tables are fitted (`Optimal` / `PerScan`). |
| `layout` | `Native` | `StreamLayout::LibjpegCompatible` lays the stream out as the libjpeg family of writers does: `DHT` grouped by destination, tables fitted and defined per scan in a progressive Huffman frame, the successive-approximation script by default, a `DAC` ahead of every arithmetic scan, unused scan-header selectors zero, one entropy-table destination for R, G, B and for the K of YCCK. Same levels and samples either way. |
| `threads` | 1 | Workers for one picture: the RGB → YCbCr conversion and the transform + quantisation run in that many row bands (entropy coding stays serial). Byte-identical output for every value. The registry encoder takes it from `Encoder::set_execution_context`. |
| `precision`, `sampling`, `table_ids`, `abbreviated` | 8, `[]`, `[]`, `false` | Plane-level writer knobs (`EncodeOptions::encode(w, h, planes)`); `encode(&JpegImage)` derives precision and sampling from the image. |

The registry encoder's `MjpegEncoderOptions` (`CodecOptions` keys
`quality`, `tables`, `process` (`auto` / `sequential` / `progressive` /
`lossless`), `precision`, `restart`, `abbreviated`, `predictor`,
`point_transform`, `sampling`, `chroma`, `adobe_transform`, `jfif`,
`quantisation` (`nearest` / `rd`), `entropy` (`huffman` / `arithmetic`),
`marker_order` (`quant_frame_huffman` / `tables_first` / `frame_first`),
`scans` (`spectral` / `successive` / `successive_ycbcr`), `layout`
(`native` / `libjpeg`); `tables` also takes `per_scan`) is the string-bag twin of this
record (`#[non_exhaustive]`, `new()` / `with_*`). Its defaults stay
`typical` tables and `nearest` levels, the streams RTP/JPEG and
table-less Motion-JPEG consumers expect. `chroma` applies the `encode_rgb8` conversion to `Rgb24`
frames (or keeps the luma of YCbCr ones) and `adobe_transform`
(`none` / `cmyk` / `ycck`) selects the four-component signalling —
neither has a plane-level field. Metadata is not an option: the
registry encoder embeds the stream's `CodecParameters::blobs`.

`DecodeOptions` (`Default` + `with_*`):

| Field | Default | Meaning |
|---|---|---|
| `max_width` / `max_height` | `Some(65535)` | Frame-header caps (checked before allocation, on every frame of a hierarchical sequence); `None` = unlimited. |
| `max_pixels` | `Some(1 << 28)` | `width × height` cap (≈ 1 GiB of decoded 4:4:4 samples); `None` = unlimited. |
| `max_bytes` | `None` | Input length cap; `None` = unlimited. |
| `strict` | `false` | Reject stray bytes after `SOI`, trailing bytes after `EOI`, truncated segment lengths and malformed JFIF / Adobe / ICC segments. |
| `tables` | `None` | A §B.5 tables-only stream (TIFF `JPEGTables`) preloaded ahead of the image. |
| `idct` | `IdctMethod::Float` | Inverse DCT of 8- and 12-bit DCT frames: `Float` (factorised separable f32 transform, the most accurate and the fastest: 13 samples of 2 073 600 off the rounded f64 definition on a 1080p q85 frame) or `AccurateInteger` (13-bit fixed point, two passes, 2 extra fraction bits between them). |
| `upsampling` | `ChromaUpsampling::LumaGuided` | Chroma reconstruction: `LumaGuided` (centred linear + luma-guided detail, the best picture and the slowest), `Linear` (centred linear, every ratio; about twice as fast as the default on a 4:2:0 `decode_rgb8`), `Triangular` (the same ¾ / ¼ weights rounded to whole samples, the reference-compatible kernel for 2:1, 1:2 and 2 × 2) or `Replicate` (nearest sample, the fastest). See *Chroma reconstruction* for the mathematics and the cost of each. Used by the decoder for layouts it resamples to 4:4:4 and by `decode_rgb8` / `decode_rgba8` / `decode_packed_into` / `to_rgb8` and their `_with` forms. |
| `ycbcr` | `YcbcrKernel::Exact` | YCbCr → RGB of `decode_rgb8_with` / `decode_rgba8_with`: `Exact` (T.871 §7, one rounding) or `FixedPoint16` (coefficients scaled by 2^16, each product rounded). |
| `deblock` | `false` | Opt-in block-edge smoothing of 8-bit DCT frames (see *Deblocking*). |
| `scale` | `DecodeScale::Full` | `Half`, `Quarter` or `Eighth`: decode an 8-bit DCT frame at 1/2, 1/4 or 1/8 of its size (see *Reduced-size decode*). |
| `threads` | 1 | Workers per picture: an interleaved sequential Huffman scan with a restart interval decodes its intervals in parallel (T.81 §E.1.4), byte-identical to the serial decode, which is used whenever the `RSTm` markers do not delimit the intervals exactly; a frame decoded scan by scan into coefficients (progressive, arithmetic, non-interleaved) is reconstructed in block rows shared among the workers; `decode_rgb8_with` / `decode_rgba8_with` also convert to RGB in that many row bands (`ConvertOptions::threads`), with the same pixels. The registry decoder takes it from `Decoder::set_execution_context`. |

Breaches are `Error::LimitExceeded`.

## Coefficient level

```rust
use oxideav_mjpeg::{EncodeOptions, HuffmanTables, StreamLayout, encode_coefficients, read_coefficients};

fn rotate(bytes: &[u8]) -> Result<Vec<u8>, oxideav_mjpeg::Error> {
    let coefs = read_coefficients(bytes)?;          // quantised levels + tables, nothing decoded further
    let turned = coefs.rotated(1)?;                 // exact, in the DCT domain (also transposed / flipped_* / cropped)
    let opts = EncodeOptions::default()
        .with_layout(StreamLayout::LibjpegCompatible)
        .with_tables(HuffmanTables::Typical)        // what `jpegtran` without `-optimize` writes
        .with_progressive(true);
    encode_coefficients(&turned, &opts)             // the file `jpegtran -rotate 90 -progressive` writes
}
```

`JpegCoefficients { width, height, precision, kind, quant_tables,
components, adobe_transform, jfif, metadata, scans, entropy_tables }`;
each `CoefficientComponent { id, h, v, quant_id, blocks }` holds its
MCU-padded block grid in raster order, 64 levels per block in natural
order (`v × 8 + u`), as do the quantisation tables. Multiply by the
table and run your own inverse DCT, or call `decode_coefficients`.

Writing a record back never changes a level. What the options choose:

| Option | Effect on the file |
|---|---|
| `process`, `entropy` | `SOF0` / `SOF1` / `SOF2` (Huffman), `SOF9` / `SOF10` (arithmetic). |
| `tables` | Typical, optimal, or optimal per scan. |
| `scans` | The progression: any valid `ScanScript`; `coefs.scans` is the source's own. |
| `restart_interval`, `marker_order`, `conditioning`, `metadata`, `jfif` | As in `encode`. |
| `layout` | `Native`, or `LibjpegCompatible`: the record's entropy-table destinations are kept and the segments are laid out as `jpegtran` lays them out. |

Measured against the black-box transcoder `jpegtran` (libjpeg-turbo
3.2.1), each file compared byte for byte with `encode_coefficients`
under `LibjpegCompatible` of the same record: 1 116 transcodes of
`cjpeg` sources from 7 × 9 to 640 × 480 (4:4:4, 4:2:2, 4:2:0, 4:4:0,
mixed chroma factors; YCbCr, RGB, grey; quality 20 to 97; Huffman,
arithmetic and progressive sources) under nine switch sets (plain,
`-optimize`, `-progressive`, `-arithmetic`, `-arithmetic -progressive`,
and plain / progressive / both arithmetic forms with `-restart`), 684
more of four 1280 × 720 to 2048 × 1536 test pictures at quality 3 to
100, and an ImageMagick YCCK file: identical in every case. The test
suite keeps 33 of those files (`tests/libjpeg_layout.rs`) and repeats a
1 240-transcode matrix live when the tools are installed. T.81 leaves
one choice of the progressive Huffman coder to the writer — when to
close an end-of-band run that has correction bits waiting (Figure G.7
bounds only the run length); the compatible layout closes it where
`jpegtran` was observed to (the first block that brings the buffer past
937 bits), the native layout lets it run to the Table G.1 limit and is
smaller.

The exact transforms keep the agreement: `rotated`, `flipped_*`,
`transposed` and `cropped` of a 48 × 32 4:2:0 file, written under six
switch sets each, are the files `jpegtran -rotate` / `-flip` /
`-transpose` / `-transverse` / `-crop` writes (44 files).

From pixels, the same layout gives:

* **lossless** — the file `cjpeg -lossless psv[,Pt]` writes from the
  same samples, byte for byte: RGB and grey, 8 and 12 bits, predictors
  1 to 7, point transform, restart intervals (four committed files;
  checked on pictures up to 1920 × 1080);
* **sequential DCT, typical tables** — the header `cjpeg` writes at the
  same quality and sampling (`JFIF`, `DQT`, `SOF0`, `DHT`, `SOS`), byte
  for byte. The entropy-coded data is not `cjpeg`'s: against it, 0.03 %
  to 0.11 % of the luma levels and 0.05 % to 0.84 % of the chroma
  levels of two 1600 × 1200 / 1920 × 1080 test pictures differ at
  quality 85 (rounding in the colour conversion, the chroma
  downsampling and the forward transform, none of which T.81 fixes).

## Metadata and colour

* `Metadata { icc, exif, xmp, gamma, comments }` — the three carried blobs,
  one set of bytes seen from both layers: `read_metadata(bytes)` ==
  `decode(bytes).metadata` == `Metadata::from_blobs(frame.blobs())`,
  and `Metadata::to_blobs()` is what the `jpeg` / `mjpeg-raw`
  demuxers put on `CodecParameters::blobs` and the registry decoder on
  the frame record. `gamma` is always `None`.

  | Blob | Segment | Identifier | Payload (the blob bytes) | Limit (typed `Unsupported`) |
  |---|---|---|---|---|
  | `icc` / `BlobKind::ICC` | `APP2`, one per chunk | `"ICC_PROFILE\0"`, chunk number from 1, chunk count | the profile, split in sequence order; dropped when a chunk is missing, repeated or disagrees on the count (an error in strict mode) | 65 519 bytes per chunk, 255 chunks, 16 707 345 bytes (ICC.1 Annex B.4) |
  | `exif` / `BlobKind::EXIF` | `APP1` | `"Exif\0\0"` | the TIFF structure from its byte-order mark; the first segment wins | 65 527 bytes, one segment (Exif §4.7.2) |
  | `xmp` / `BlobKind::XMP` (`mime` `application/rdf+xml`) | `APP1` | `"http://ns.adobe.com/xap/1.0/\0"` | the standard packet (UTF-8 RDF/XML); the first wins; extended-XMP continuation segments are neither written nor reassembled | 65 502 bytes |

  `comments` (#21) is the payload of every `COM` segment (T.81
  §B.2.4.5) before the first scan, verbatim and in order —
  `read_metadata` / `decode(bytes).metadata` report them, `info` counts
  them (`ImageInfo::comments`), and `Metadata::with_comment("…")` /
  `with_comments(…)` on `EncodeOptions::metadata` writes them (one `COM`
  each, at most 65 533 bytes, after the `APPn` segments and ahead of the
  tables; a decoded image re-encodes with its own comments). They have
  no framework blob form: a Motion-JPEG writer stamps a `COM` into
  every frame, and carrying it would attach a side-channel record to
  each decoded frame.

  JFIF `APP0` and Adobe `APP14` are not blobs — they signal the colour
  model and the decoder interprets them. Blobs of other kinds (IPTC,
  cover art, custom) have no JPEG carriage here and are ignored on
  write.
* **Marker order** (`oxideav_mjpeg::metadata`, the one rule every
  writer finishes through — general T.81 writer, historical per-layout
  encoders, arithmetic knob, abbreviated frames): `SOI`, then **`APP1
  Exif` when present** (Exif §4.5.4 / §4.7.2.1: immediately after
  `SOI`), **else `APP0 JFIF`** (T.871 §6.3: the same claim), then
  `APP1 XMP`, the `APP2 ICC` chunks, then every other segment (Adobe
  `APP14`, `COM`, foreign `APPn`, tables, frame header) in its original
  order. The two carriage specs cannot both be satisfied, so
  `JfifPolicy` decides: `Auto` (default) drops the JFIF segment when
  Exif takes the slot — the file is an Exif file; `Always` keeps JFIF
  right after the Exif `APP1` (Exif §4.5.5 Table 2 row 6 placement,
  not T.871's); `Never` writes none. Every policy decodes to the same
  picture here (the colour-model segments are read wherever they sit
  before `SOS`); the policy only changes which outside reader
  recognises the file by its first segment. `embed_metadata(jpeg,
  &meta, policy)` applies the rule to any stream (same-kind segments
  replaced wherever they sat, the picture untouched; a non-empty
  `comments` list replaces the `COM` segments), `strip_metadata`
  removes the three kinds and the `COM` segments.
* **Precedence** (`Metadata::with_overrides`): per kind, a frame's
  blobs over the stream's `params.blobs` over the `EncodeOptions`
  metadata of a direct caller; on the contract side the option's
  `metadata` over `JpegImage::metadata`. Motion-JPEG frames may each
  carry their own; a still's frame blobs equal its stream blobs.
* `ColorInfo { range, primaries, transfer, matrix }` — range plus H.273
  code points. YCbCr-coded frames report `jfif_ycbcr()` = full range,
  matrix 5 (BT.601 / sYCC, `KR = 0.299`, `KB = 0.114`), primaries 1 and
  transfer 13 (sRGB): T.871 §7 derives its Y/CB/CR from BT.601-625 and
  its NOTE 3 records that practice follows sYCC with negligible
  difference, so consumers treat decoded JPEG RGB as sRGB. RGB-coded
  frames report `srgb()` (matrix 0), grayscale `gray()`, CMYK `cmyk()`
  (code points unspecified — T.872 §3.1 leaves ink values device
  dependent). The range is full for every YCbCr frame, JFIF or not
  (T.872 §6.1 extends the T.871 relationship to every three-component
  JPEG without an Adobe RGB flag). An embedded ICC profile takes
  precedence for colour-managed consumers.
* `to_rgb8` / `to_rgba8` — T.871 §7 inverse equations in exact integer
  arithmetic (`Round(x) = ⌊x + 0.5⌋`, one rounding, clamped; the
  interpolated chroma enters with its fraction to 1/256 of a sample);
  chroma **luma-guided reconstruction** at the T.871 §9 centred siting
  ([Chroma reconstruction](ENGINEERING.md#chroma-reconstruction); T.871 leaves the filter to the
  decoder, and the result is deterministic — a stream always yields the
  same bytes); grayscale replicated; CMYK by `R = Round((255
  − C)(255 − K) / 255)` (a documented convention, not a spec formula);
  deep samples rescaled by `Round(v · 255 / (2^P − 1))` with the
  frame's `precision`; `Gbrp*` re-ordered to R, G, B. Grayscale, RGB
  and 12-bit corpus fixtures reproduce the reference PPMs bit-exactly.
  `to_rgb8_with` / `to_rgba8_with` take a `ConvertOptions` (triangular
  upsampling, 16-bit fixed-point YCbCr — see *Reference-compatible
  output*).

## Limits

* Dimensions `1..=65535` (T.81 `X`, `Y`; `Y = 0` resolved through
  `DNL`). Default `DecodeOptions` accept up to 268 Mpixel; the decoder
  additionally caps `X × Y × Nf` at 64 M samples per frame.
* `encode` rejects (never converts): plane count / size mismatches,
  `sampling` disagreeing with the image layout, `Gbrp*` / `Rgb48Le` /
  `Gray10Le` / `Gray16Le` under a DCT process, an Exif block over
  65 527 bytes, an XMP packet over 65 502 bytes, an ICC profile over
  16 707 345 bytes (255 chunks).
* Marker segments are read in any order §B.2.1 allows: `DQT`, `DHT`,
  `DAC`, `DRI`, `COM` and `APPn` ahead of or behind the frame header
  and between scans, several tables in one segment, tables repeated or
  redefined between scans, fill bytes ahead of any marker
  (`tests/marker_tolerance.rs`: every rotation of the header segments
  of five kinds of stream decodes to the same samples).
* Hostile input returns `Error`, never panics — sixteen fuzz targets
  (`fuzz/`), `standalone_api` and `metadata_embed` among them, run
  daily.
* Not decoded: bare differential frames (SOF5–7 / SOF13–15) outside a
  DHP sequence; 12-bit 4-component frames (no 12-bit CMYK layout).

## License

MIT — see [LICENSE](LICENSE).
