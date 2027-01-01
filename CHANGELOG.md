# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.21](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.20...v0.1.21) - 2027-01-01

### Other

- compare mixed sampling and Adobe CMYK against live TurboJPEG

## [0.1.20](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.19...v0.1.20) - 2026-12-27

### Other

- Require oxideav-core 0.3

## [0.1.19](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.18...v0.1.19) - 2026-12-27

### Other

- Compatible layout: one entropy-table destination for R, G, B and the K of YCCK; lossless and transform files of the validators ([#21](https://github.com/OxideAV/oxideav-mjpeg/pull/21))
- Scan scripts, stream layout and marker tolerance: registry keys, tests, bench, docs ([#21](https://github.com/OxideAV/oxideav-mjpeg/pull/21))
- scan scripts with successive approximation, per-scan Huffman tables, libjpeg-compatible stream layout ([#21](https://github.com/OxideAV/oxideav-mjpeg/pull/21))

### Added

- `ScanScript` / `ScanSpec` (`EncodeOptions::scans` / `with_scans`, registry encoder key `scans` = `spectral` / `successive` / `successive_ycbcr`): the scans of a progressive frame are chosen by the caller (#21) — components, zig-zag band and bit positions `Ah` / `Al` of each — and checked against T.81 §G.1.1.1 before anything is written (`ScanScript::validate`: DC apart from AC, one component per AC scan, DC first, each later scan of a coefficient adding exactly one bit, every coefficient brought to full precision). Successive approximation is coded under both entropy coders: point transform (§A.4), DC refinement bits, Huffman AC first scans with end-of-band runs (Table G.1, Figures G.3 – G.6), Huffman AC refinement with buffered correction bits (§G.1.2.3, Figures G.7 – G.9), arithmetic AC refinement (§G.1.3.3, Figures G.10 / G.11, Table G.2). Presets `ScanScript::spectral(n)`, `successive(n)`, `successive_ycbcr()`. Without a script the progressive process writes the streams it wrote before, byte for byte.
- `HuffmanTables::PerScan` (registry `tables` = `per_scan`): Annex K.2 tables fitted to each scan of a progressive frame and defined ahead of it. On a 320 × 240 4:2:0 picture at quality 85 under the ten-scan script: 31 144 bytes, against 32 834 with one optimal table per destination and 38 678 with the typical tables.
- `StreamLayout` (`EncodeOptions::layout` / `with_layout`, registry key `layout` = `native` / `libjpeg`): `LibjpegCompatible` lays the entropy-table segments and scan headers out as the libjpeg family of writers does — `DHT` grouped by destination, per-scan tables and the successive-approximation script in a progressive Huffman frame, a `DAC` ahead of every arithmetic scan, zero in unused scan-header selectors, the record's entropy-table destinations in `encode_coefficients`. With it `encode_coefficients` writes, byte for byte, the file the black-box transcoder `jpegtran` (libjpeg-turbo 3.2.1) writes for the same coefficients: 1 800 transcodes compared while developing (sizes 7 × 9 to 2048 × 1536, five sampling layouts, YCbCr / RGB / grey / YCCK, quality 3 to 100, plain / `-optimize` / `-progressive` / `-arithmetic` / both / `-restart`), all identical; 41 validator files are committed (`tests/libjpeg_layout.rs`) and a 1 240-transcode matrix is repeated live when the tools are installed. The exact transforms keep the agreement (`rotated` / `flipped_*` / `transposed` / `cropped` against `jpegtran -rotate` / `-flip` / `-transpose` / `-transverse` / `-crop`, 44 files). From pixels: a lossless encode is the file `cjpeg -lossless psv[,Pt]` writes from the same samples, byte for byte (RGB and grey, 8 and 12 bits, point transform, restart intervals; pictures up to 1920 × 1080), and a sequential DCT encode with typical tables carries the header `cjpeg` writes at the same quality and sampling (JFIF, `DQT`, `SOF0`, `DHT`, `SOS`); its entropy-coded data is not `cjpeg`'s (0.03 % to 0.84 % of the levels differ at quality 85).
- `JpegCoefficients::scans` (the scan script of a progressive source) and `JpegCoefficients::entropy_tables` (per component, the `Td` / `Ta` its scans selected), filled by `read_coefficients`; `with_entropy_tables`.
- `tests/scan_scripts.rs` (900+ scripted streams read back to their coefficients and their script; the 8-bit ones decoded identically here and by `djpeg`; 22 malformed scripts refused), `tests/libjpeg_layout.rs`, `tests/marker_tolerance.rs` (header segments of five kinds of stream in every rotation, reversed and sorted; comments, unknown `APPn` and fill bytes ahead of every segment; tables merged into one segment and repeated; `COM` segments of every declared / real length; Adobe `APP14` of every length and flag ahead of and behind the frame header; every single-byte change and truncation of three small streams through the coefficient reader).
- `coefficients` bench group: reading the record of a 1600 × 1200 4:2:0 baseline stream (1.45 ms) and writing it back under each entropy coding and scan structure (sequential typical 3.2 ms, optimal 3.6 ms, built-in progressive 4.0 ms, ten-scan successive approximation 8.5 ms, arithmetic sequential 15 ms).
- The `t81_roundtrip` fuzz target samples scan scripts, per-scan tables and the stream layout.


## [0.1.18](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.17...v0.1.18) - 2026-12-24

### Other

- Move libturbojpeg interop to dlsym 0.2 and clean up the fuzz targets

## [0.1.17](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.16...v0.1.17) - 2026-12-13

### Other

- keep mjpeg engineering examples compilable
- Fail opt-in JPEG corpus tests on missing inputs and decoder errors
- Repair rustdoc links and mark literal notation as code
- Repair rustdoc links and mark literal notation as code
- separate mjpeg usage from engineering notes
- transform shift constants named for what they hold
- README / CHANGELOG: the streaming core — API, packaging, memory table, multiplication counts, measured agreement, speed and code size
- stream_bench lifts the whole-picture decoder's limits and says when it declines
- stream_bench takes a case filter and reports the PSNR of the approximate modes
- faster entropy decode and reconstruction; products without a multiplier on RISC-V lacking M
- stream_bench times the streaming core against the whole-picture decoder
- build the streaming core for three bare-metal RISC-V targets and inspect the linked program
- stream_decode target for the streaming core
- ReadSource over std readers; tests over foreign scan layouts and a local corpus hook
- scans of part of a frame's components, and single components with sampling factors
- a streaming, bounded-memory, integer-only decoder core written against core alone
- luma-guided rows at the 4:1 ratio of 4:1:1 formed boundary by boundary
- README / CHANGELOG: the four chroma reconstructions by their mathematics, packed layouts, registry scale, measured RGB output times and stage shares
- guided rows of a 4:2:0 pair interpolated together; bench cases for the opt-in reconstructions
- decode_packed_into; Linear at 4:1 in integers; guided hand-over rounded without limiting
- registry decoder: scale option (1, 1/2, 1/4, 1/8)
- 8-bit YCbCr to packed pixels row by row; BGR / BGRA layouts and write into a caller buffer
- RGB / RGBA output of every chroma reconstruction and YCbCr kernel pinned by hash
- reduced-size decode cases in the full_size group
- stage shares of a serial decode, before / after of the entropy and block-reconstruction pass, worker and reduced-size timings
- coefficient frames reconstructed in block rows under the thread budget; 4 x 4 corner path in the float IDCT
- decode at 1/2, 1/4 or 1/8 size: DecodeScale, reduced inverse transform per block
- symbols read off a buffered word with no per-symbol checks, top-up in bulk; component grids become the output planes
- last coefficient read off the stop position; README / CHANGELOG re-measured on a quiet machine
- x86-64 ratios re-measured on a quiet machine
- lossless arithmetic tail as a settled class-pair table
- decode-mode golden pins on coefficient-built streams; SA vs SS progressive equivalence replaces the ignored debug test
- arithmetic coding of the lossless process (SOF11) in the general writer
- empty columns left out; bench: replicated-chroma and grey decode; README: decode tables and stage shares
- luma-guided reconstruction as a row stream, grey / packed RGB by rows
- settled tail of an ended lossless arithmetic code string, call-free rounding on the remaining paths, deblock on an empty frame
- extent-bounded IDCT, call-free sample store, running non-zero masks for refinement scans
- shared luma statistics, integer 16-pixel YCbCr kernel, call-free rounding
- skip notes name the validators generically
- exact transpose / mirror / rotate / crop on a coefficient record ([#21](https://github.com/OxideAV/oxideav-mjpeg/pull/21))
- t81_roundtrip samples arithmetic coding, DAC conditioning, marker orders and worker counts
- row-slice 4:4:4 / replicated RGB conversion, ConvertOptions::threads, mask-driven progressive refinement; full_size bench group
- exact integer RGB conversion, zig-zag 16-bit blocks with non-zero masks, monomorphised Huffman sinks, EncodeOptions::threads
- arithmetic entropy coding (SOF9/SOF10) + DAC conditioning + marker order option ([#21](https://github.com/OxideAV/oxideav-mjpeg/pull/21))
- metadata_embed + t81_roundtrip oracles follow COM carriage and Auto CMYK signalling

### Added

- `stream`: a streaming, bounded-memory, integer-only decoder core written against `core` alone (no `std`, no allocation, no floating point, no `unsafe`). The file is pulled once, front to back, through a `ByteSource` (`&[u8]`, `ReadSource` over `std::io::Read`, or your own); the picture is reduced by 1, 2, 4 or 8 in the transform domain while it is decoded (`Scale`, `Scale::for_target`); bands of 8-bit Y, Cb, Cr in 4:2:0 (one MCU row at a time) leave through a callback that can stop the decode (`Band`, `Flow`, `Outcome`); and everything whose size depends on the picture lives in one caller-provided work buffer whose exact size `memory_needed(&Header, &Options)` states beforehand. `Decoder::read_header` reports size, process, sampling, restart interval and the Exif orientation (reported, not applied). Decodes 8-bit Huffman baseline, extended sequential and progressive frames (spectral selection and successive approximation), 1 or 3 components, restart intervals, any scan layout, every sampling that reduces to 4:2:0 chroma; everything else is `Error::Unsupported`. A sequential frame in one scan needs one MCU row of reduced output (96 000 bytes for 12 MP 4:2:0 at full size, 1 500 at 1/8); a progressive frame keeps only the coefficients the scale uses plus eight bytes of non-zero flags per block (12 MP 4:2:0: 11.3 MB at 1/2, 4.5 MB at 1/4, 0.57 MB at 1/8), and scans the scale does not need are passed over by marker search (at 1/8 no AC scan is entropy-decoded). `Options::dc_only()` (1/8 from DC alone; a progressive file is read no further than its first DC scan), `Options::with_preview_pass` (a progressive picture delivered once from DC, then complete, in one pass) and `Options::with_ac_refinement(false)` (no flags, AC refinement scans skipped: half the memory at 1/4 and several times faster, coarser picture). Inverse transforms at 8, 4, 2 and 1 points per axis in 32-bit fixed point: 11, 3, 0 and 0 multiplications per pass; on RISC-V without the `M` extension products are formed from shifts and additions.
- On bare-metal targets (`target_os = "none"`) the crate is `#![no_std]` and consists of the `stream` module alone; hosted builds are unchanged with or without default features. CI job `ci-bare-metal` builds the crate for `riscv32i-unknown-none-elf`, `riscv32im-unknown-none-elf` and `riscv64imac-unknown-none-elf`, links a minimal program (`tests/baremetal`) and fails if it contains an allocator or a floating-point support routine.
- `tests/stream.rs`: the streaming core against the whole-picture decoder and against an `f64` evaluation of the reduced transform over each stream's own coefficients, every plane at every scale (270 streams of this crate's encoder, 120 hand-built coefficient records with other sampling factors, 38 foreign fixtures); chunking invariance (1, 7, 512, 65 536 bytes per read), exact memory accounting, early stop, DC-only, preview pass, truncated and damaged input, Exif orientation in both byte orders.
- Fuzz target `stream_decode` (arbitrary bytes through every option of the streaming core; band contract and memory accounting asserted).
- `examples/stream_bench.rs`: times the streaming core against the whole-picture decoder per scale, in thread CPU time.
- `PackedLayout` (`Rgb8`, `Bgr8`, `Rgba8`, `Bgra8`) with `JpegImage::to_packed_with`, `JpegImage::write_packed` (the caller's buffer and stride; padding bytes untouched) and `decode_packed_into` (decode and convert into the caller's buffer): the conversions write straight into the layout asked for. `to_rgb8` / `to_rgba8` and their `_with` forms are the `Rgb8` / `Rgba8` cases.
- Registry decoder option `scale` (`1`, `1/2`, `1/4`, `1/8`; `MjpegDecoderOptions::scale` / `with_scale`): the reduced-size decode through the registry. The frames, `output_params()` and the description announced from the first packet's frame header carry the reduced size.
- `tests/rgb_output_pins.rs` (hashes of every chroma reconstruction under both YCbCr kernels: synthetic planar pictures of every layout from 1 × 1 up and the committed fixtures at full and half size, RGB and RGBA, on 1, 2, 3 and 8 workers) and `tests/chroma_modes.rs` (constant colours, hand-computed one- and two-axis cases, ramps, agreement of the four reconstructions on flat areas, the packed layouts, caller-buffer output).
- `full_size` bench: `Triangular` and `Linear` `decode_rgb8`, and `decode_packed_into` a padded BGRA buffer.
- `DecodeScale` (`DecodeOptions::scale` / `with_scale`): decode an 8-bit DCT frame (sequential or progressive, Huffman or arithmetic, any sampling layout, 1 to 4 components) at 1/2, 1/4 or 1/8 of its size. Each block is reconstructed directly as 4 × 4, 2 × 2 or 1 sample(s) from its low-frequency corner through the `N`-point form of the §A.3.3 inverse transform (per axis the same `C(u) / 2 · cos((2x+1)uπ / 2N)` terms), so the full-size picture is never produced; a `W × H` frame gives `⌈W / d⌉ × ⌈H / d⌉` in the same layout. `DecodeScale::for_target` picks the largest reduction that still covers a wanted size. 12-bit, lossless and hierarchical streams refuse a reduced decode (`Error::Unsupported`). `tests/scaled.rs` checks geometry on every layout and fixture, the samples against the cell means of the full decode, and that every entropy coding of one picture reduces to the same samples.
- Arithmetic coding of the lossless process in the general writer: `JpegProcess::Lossless` with `EntropyCoding::Arithmetic` writes `SOF11` (T.81 §H.1.2.3) — `P ∈ 2..=16`, 1 to 4 components, interleaved sampling layouts, all predictors, point transform, restart intervals, one statistics area per table destination, `L` / `U` conditioning through `DAC` (`Tc = 0` entries only). It was refused before. 400+ streams over the Huffman lossless matrix decode bit-exact here under default and non-default conditioning, and a single-component frame carries the same entropy-coded segment, byte for byte, as `encode_lossless_arith_jpeg_grayscale_with_opts`. The `t81_roundtrip` fuzz target samples it.
- `EntropyCoding` (`EncodeOptions::entropy` / `with_entropy` / `with_arithmetic`, `JpegFrame::entropy`, registry encoder key `entropy` = `huffman` / `arithmetic`): the general writer and `encode_coefficients` code the DCT processes with the Annex D arithmetic coder (#21): `SOF9` sequential, `SOF10` progressive, 8- and 12-bit, 1 to 4 components, restart intervals, no `DHT`. A coefficient record can now be written back arithmetically: re-coding a black-box transcoder's sequential arithmetic stream reproduces its entropy-coded segment byte for byte, and a black-box decoder reads every re-code of the fixture set identically. The lossless process is refused (`Error::Unsupported`); the dedicated lossless arithmetic encoders are unchanged.
- Exact transforms on a coefficient record (#21): `JpegCoefficients::transposed`, `flipped_horizontal`, `flipped_vertical`, `rotated(quarter_turns)` (clockwise), `cropped(left, top, width, height)` and `mcu_size`. No coefficient is requantised. A mirror refuses a frame whose mirrored dimension is not a multiple of the MCU size, a crop an origin off the MCU grid (`Error::Unsupported`). Each matches a black-box lossless transcoder coefficient for coefficient.
- `ArithConditioning` (`EncodeOptions::conditioning`, `JpegFrame::conditioning`): DC bounds `L` / `U` and AC threshold `Kx` of the arithmetic models. A non-default value is written as a `DAC` segment (T.81 §B.2.4.3). A black-box decoder returns the same pixels for the default and three non-default conditionings.
- `MarkerOrder` (`EncodeOptions::marker_order` / `with_marker_order`, `JpegFrame::marker_order`, registry encoder key `marker_order` = `quant_frame_huffman` / `tables_first` / `frame_first`) (#21): where `DQT` / `DHT` sit relative to `SOFn`. `QuantFrameHuffman` (default, unchanged bytes) is `DQT SOFn DHT`; `TablesBeforeFrame` is `DQT DHT SOFn`; `FrameBeforeTables` is `SOFn DQT DHT`. T.81 §B.2.1 admits all three. The entropy-coded segments are the same bytes in every order; `encode_coefficients` honours it too.
- `tests/arith_matrix.rs`: 540 sequential and progressive arithmetic streams from a black-box encoder (5 sizes × 6 sampling layouts × 3 restart settings × 3 qualities) read to the coefficients of their lossless Huffman transcode and decode to the black-box decoder's pixels byte for byte under `DecodeOptions::libjpeg_compatible()`; 360 streams of this crate's arithmetic writer decode identically here and in the black-box decoder.

### Changed

- Faster RGB / RGBA output of 8-bit subsampled pictures, identical pixels in every mode. Each chroma reconstruction forms an output row from row-sized scratch and stores it once into the pixel layout (no full-resolution chroma planes); `ConvertOptions::threads` splits the rows into bands as before. `Replicate` computes the colour offsets once per chroma sample; `Triangular`, 4:4:4 and the fixed-point kernel use one multiply and shift per term, with constants that equal the rounded T.871 §7 quotients for all 65 536 `(Cb, Cr)` pairs; `Linear` (2:1, 2 × 2 and 4:1) interpolates in integers and converts sixteenths of a sample with an exact quotient; the luma-guided default keeps luma in 8 bits, interpolates the rows of a 4:2:0 pair together, hands rows over as kernel offsets and forms 4:1:1 rows boundary by boundary like 2:1 ones (4:1:1 conversion 15.5 → 5.4 ms). 1600 × 1200 baseline 4:2:0 `decode_rgb8`, thread CPU time on a loaded machine, before → after: default 9.62 → 8.84 ms (1.09×), `Linear` 8.79 → 4.56 (2.11× faster than the previous default), `Triangular` 17.95 → 4.19 (2.30×), `Replicate` 5.76 → 3.67 (2.62×); 12 MP: 61.0 → 57.0, 56.5 → 28.6, 111.9 → 26.3, 36.0 → 23.3. The default's arithmetic is pinned by its output, which bounds its gain; README, *RGB output of subsampled pictures*.
- The float IDCT has a path for blocks whose coefficients lie in the low-frequency 4 × 4 corner: the column pass runs its four non-empty lanes only, the transposes of the empty half are left out and only the corner is dequantised. Each lane is computed as before, so the samples are the same (`bounded_idct_is_the_full_idct` covers every extent rectangle).
- `DecodeOptions::threads` also covers frames decoded scan by scan into coefficients (progressive, arithmetic, non-interleaved sequential): dequantisation, inverse transform and sample store run in block rows shared out among the granted workers (serial by default, identical samples for every budget; `tests/threads.rs`).
- Faster entropy decode with identical output. Sequential blocks, progressive DC and first AC passes and refinement symbols are read with one table load, a magnitude extraction off the buffered word and one shift while the symbol and its magnitude are buffered; away from stuffed bytes and markers the bit buffer lives in locals and is topped up eight bytes at a time on every coefficient, the next table index being read before the top-up. Next to a marker or the end of the data, and for anything irregular, the checked steps take over at the same position. Refinement corrections come off the buffered word, and a symbol whose run crosses no coded coefficient skips the mask walk. The end of a scan is found eight bytes at a time, and a component grid whose rows are as wide as its plane is handed over as the plane instead of copied. Byte-identical on the fixture corpus, the fuzz corpus and the bench pictures in every decode mode; two differential tests run the new block and refinement steps against the checked ones on streams with stuffed bytes, fill bytes and markers.
- Faster encode with identical bytes. The RGB entry points convert with exact 32-bit integer arithmetic row by row (constant divisors) instead of 64-bit sums and a per-cell division. Quantised blocks are kept in zig-zag order as 16-bit levels with a non-zero mask, so the entropy coders visit only the non-zero levels; the Huffman block coders are compiled once for the counting pass and once for the emitting pass, with the pending bits held in registers. The rate-distortion search takes its inputs in zig-zag order with the per-position terms vectorised and the `λ ·` rate table computed once per component. 1600 × 1200 quality-85 4:2:0 `encode_rgb8`: 33.7 → 19.6 ms with the defaults, 16.1 → 8.5 ms with typical tables and nearest levels (4:4:4: 49.1 → 27.7 ms; 12 MP 4:2:0: 203 → 120 ms).
- `EncodeOptions::threads` / `with_threads` (default 1): the colour conversion of `encode_rgb8` / `encode_rgba8` and the transform + quantisation of the DCT processes run on that many scoped workers; entropy coding stays serial and the stream is byte-identical for every value. The registry encoder takes the budget from `Encoder::set_execution_context`. 1600 × 1200 defaults: 19.6 ms serial, 9.4 ms on 4 workers, 8.4 ms on 8 (12 MP: 120 → 54 → 41 ms).

- Faster RGB output with identical pixels. 4:4:4 frames and `ChromaUpsampling::Replicate` convert row by row on slices with the 8-bit exact kernel (checked equal to the integer kernel for all 65 536 chroma pairs): 1600 × 1200 4:4:4 `decode_rgb8` 12.5 → 8.1 ms. `ConvertOptions::threads` / `with_threads` (default 1; `DecodeOptions::threads` feeds it in `decode_rgb8_with` / `decode_rgba8_with`) builds the two chroma planes of the interpolating reconstructions on two workers and converts the rows in bands: 1600 × 1200 4:2:0 `decode_rgb8` 12.5 ms serial, 7.8 ms on 4 workers (5.1 ms when the stream also has restart intervals).
- Progressive AC refinement scans (T.81 §G.1.2.3) take the block's non-zero positions as a zig-zag bit mask and visit only those, with a branch-free correction step; a differential test runs 60 000 random blocks and bit streams against the position-by-position form (result, block, EOB run and reader state). 1600 × 1200 progressive decode 11.5 → 10.7 ms.
- `full_size` Criterion group (1600 × 1200 `encode_rgb8`, `decode`, `decode_rgb8` per chroma layout, serial and on four workers).
- `IdctMethod::AccurateInteger` leaves empty coefficient columns out of its column pass and writes a row whose data is all in column 0 as one value (same samples; 20 000-block differential test). 1600 × 1200 4:4:4 reference-compatible `decode`: 7.6 → 6.5 ms.
- `full_size` bench: replicated-chroma and grey decode cases.
- `tests/golden_modes.rs`: hashes of nine decode modes (planar float / integer IDCT / deblocked, RGB with each chroma reconstruction, reference-compatible RGB, RGBA) for seven sampling layouts, on streams entropy-coded from synthetic coefficients so the pins do not depend on the encoder's transform; every entropy coding of a record (Huffman typical / optimal / restart, progressive, arithmetic) and every worker count must give the pinned output. The pins were recorded on 0.1.16 plus the previous commit and hold unchanged. The one `#[ignore]`d debug test of `tests/roundtrip.rs` is replaced by a check that the successive-approximation and spectral-selection encoders' streams read back to the same coefficients and planes.
- The luma-guided reconstruction runs as a stream of rows: the statistics of a chroma row (cell means of luma, regression slope, neighbourhood bounds) are formed when an output row first needs them and kept for the three rows the interpolation touches, instead of nine whole `f32` planes (about 21 MB at 1600 × 1200, 130 MB at 12 MP) built ahead of the conversion. Same pixels; with `threads` every worker now forms the statistics of its own band. Grey and packed-RGB pictures convert by rows (1600 × 1200 grey `to_rgb8` 1.4 → 0.1 ms). Whole `decode_rgb8`, serial, 1600 × 1200: baseline 4:2:0 9.5 → 6.9 ms, 4:2:2 12.3 → 8.6 ms, progressive 4:2:0 13.7 → 10.1 ms; 12 MP 4:2:0 63.9 → 49.3 ms.
- A lossless arithmetic frame whose code string ends before its samples do (an encoder's flush drops trailing zero bytes, T.81 §D.1.8, so a few bytes can stand for a frame of any size) stops running the arithmetic decoder once the remaining differences no longer depend on data: the code register is zero, only zero bytes remain, and every decision reachable from the line above is taken in a context that can no longer exchange (no state on its `NMPS` chain has `Qe > X'4000'`). The difference each pair of neighbour classes codes is then fixed, and the rest of the frame is a table walk. Same samples (differential test against the decision-by-decision decode over 3 000 valid, enlarged, truncated, noise, all-zero and re-conditioned streams). A 51-byte stream declaring 8000 × 8000: 390 → 90 ms; a 64-byte three-component stream declaring 4600 × 4600 whose tail cycles through non-zero differences: 760 → 140 ms. Subsampled lossless arithmetic frames keep the decision-by-decision path.
- The 12-bit sample store, the resample-to-4:4:4 layouts, deblocking and the general writer's quantiser round without a library call (baseline x86-64 has no rounding instruction).
- Faster block reconstruction and progressive scans with identical samples. The sequential entropy decoder reports where a block's last coefficient lies (read off the position it stopped at, not tracked per coefficient), and the float IDCT leaves out the terms of rows / columns 4..=7 that are known to be zero (a DC-only block is one rounded value stored 64 times); the sample store rounds without a library call. A progressive frame keeps each block's non-zero AC positions as a running bit mask, so a refinement scan no longer reads a block's 64 coefficients back to find them. 1600 × 1200 progressive 4:2:0 `decode`: 7.3 → 5.8 ms on a 64-bit Arm desktop core (baseline 2.9 → 2.7 ms, 4:4:4 4.3 → 3.9 ms); built for baseline x86-64 under binary translation, baseline 4:2:0 `decode` 9.3 → 3.4 ms and progressive 13.5 → 7.7 ms.
- Faster RGB conversion with identical pixels. The luma-guided reconstruction forms its luma statistics once for both chroma components (cell means from integer sums, box means over three cached rows) and interpolates 2:1 rows boundary by boundary on slices; the YCbCr kernel runs 16 pixels at a time in 32-bit integers with no division (R, G and B offsets by multiply-and-shift, each checked against the exact quotient; G over every chroma pair); sample rounding and minima / maxima need no library call on targets without a rounding instruction, where they did not vectorise. 1600 × 1200 `to_rgb8` on a 64-bit Arm desktop core: 4:2:0 7.1 → 4.4 ms (with the row stream below), 4:2:0 replicated 4.7 → 2.1 ms, 4:4:4 2.3 → 1.5 ms; the same code built for baseline x86-64 and run under binary translation, whole `decode_rgb8`: 4:2:0 37 → 13 ms.

### Fixed

- A sequential scan naming two of a frame's three components (luma in one scan, then Cb and Cr together) was decoded as a scan of its first component alone, in the whole-picture decoder and in `read_coefficients`, with Huffman and with arithmetic coding. A scan of more than one component is interleaved (T.81 §A.2): its MCU holds the `Hi × Vi` data units of the components it names.
- A sequential frame of one component declaring sampling factors other than 1 × 1 was decoded as `Hi × Vi` block groups. A single component is never interleaved (§A.2.2): its blocks are in raster order whatever the factors. `tests/scan_layouts.rs` pins both with fixtures holding the same coefficients in different layouts.
- `DecodeOptions::deblock` panicked on a frame header declaring `X = 0` (a zero-width plane was split into rows); such a frame now passes through unsmoothed, as it decodes without the option.
- Fuzz workflow red on two harness oracles that predate 0.1.16 behaviour (library unchanged). `metadata_embed` expected the registry frame's blob record to equal `read_metadata`, comments included; `COM` segments have no blob form, so the comparison is now against the ICC / Exif / XMP part. `t81_roundtrip` expected four lossless components under `ColorSignalling::Auto` to come back as `(v >> Pt) << Pt`; `Auto` is Adobe `transform = 0` since 0.1.16, so the point transform acts on the complemented wire value. The marker-less layout is now sampled explicitly. Both rules are pinned in `tests/comments.rs` and `tests/t81_encoder.rs`.

## [0.1.16](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.15...v0.1.16) - 2026-11-07

### Other

- before/after decode table, factorised IDCT wording, deblock threshold note
- opt-in deblocking (DecodeOptions::deblock, registry key deblock)
- optimal tables + rate-distortion levels by default, exact chroma average, one DCT pass
- restart-interval-parallel sequential scans (DecodeOptions::threads, set_execution_context)
- factorised float IDCT, 64-bit bit reader, combined Huffman lookahead, fused guided conversion
- luma-guided reconstruction by default, centred linear for every ratio
- read / render / write quantised DCT coefficients and tables ([#21](https://github.com/OxideAV/oxideav-mjpeg/pull/21))
- Adobe APP14 transform 0 by default, YCCK per T.872 §7, triangular 4-component upsampling ([#21](https://github.com/OxideAV/oxideav-mjpeg/pull/21))
- COM (comment) segments read, counted, written, replaced, stripped ([#21](https://github.com/OxideAV/oxideav-mjpeg/pull/21))
- DQT ahead of the frame header, DHT after it, only referenced tables ([#21](https://github.com/OxideAV/oxideav-mjpeg/pull/21))
- sequential arithmetic (SOF9) at P = 12 and with four components ([#21](https://github.com/OxideAV/oxideav-mjpeg/pull/21))
- reference-compatible decode as one switch + registry option bag, fitted-parameter notes, 87-stream djpeg oracle ([#19](https://github.com/OxideAV/oxideav-mjpeg/pull/19))
- API hygiene: non_exhaustive option/kind enums + records, builders

### Added

- `DecodeOptions::deblock` / `with_deblock` (default `false`) and registry decoder key `deblock`: opt-in smoothing of 8 × 8 block edges whose step is below the first-AC quantiser step along that axis and whose sides are flat (8-bit sequential and progressive frames, each component with its own table). On photographs it gains +0.54 dB at quality 10, +0.62 dB at 30, +0.56 dB at 50 and +0.32 dB at 75 (SSIM +0.026 to +0.002). Measurements are in the README *Deblocking* section.
- `Quantisation` (`EncodeOptions::quantisation` / `with_quantisation`): `Nearest` (§A.3.4 rounding) or `RateDistortion`. `RateDistortion` keeps the DC level and chooses each block's AC levels by dynamic programming. A level keeps its rounded value, moves one step towards zero, or becomes zero, so as to minimise squared error + λ · Huffman bits. Registry encoder key `quantisation` = `nearest` / `rd`.
- `DecodeOptions::threads` / `with_threads` (default 1): an interleaved sequential Huffman scan with a restart interval decodes one group of intervals per worker. The output is byte-identical to the serial decode, which also takes over whenever the markers do not delimit the frame's intervals exactly, an interval fails, or an interval needs bits past its own data. The registry decoder takes its budget from `Decoder::set_execution_context`. On a 4K quality-85 frame with a restart every 5 MCUs, decode takes 18.9 ms serial and 6.0 ms on 8 workers (1080p, one MCU row per interval: 6.8 to 2.0 ms).
- `ChromaUpsampling::Linear`: centred-siting (T.871 §9) linear chroma interpolation for every sampling ratio (2:1, 4:1, 4:4:0, and the non-integer ratios of mixed layouts), edges replicated, chroma kept fractional into the YCbCr kernel. Registry decoder option `upsampling = linear`.
- `ChromaUpsampling::LumaGuided`: linear interpolation plus the luma detail lost to subsampling, scaled by the local chroma-on-luma regression slope and clamped to the chroma neighbourhood range. Registry decoder option `upsampling = guided`. The README *Chroma reconstruction* section has the measurements.

- Coefficient-level API (#21): `read_coefficients` / `read_coefficients_with` return a `JpegCoefficients` record of a DCT frame. It holds the quantised DCT coefficients per component on the MCU-padded block grid (natural order within a block), the quantisation tables, the SOF kind, the Adobe flag, JFIF presence and metadata. It covers sequential and progressive, Huffman and arithmetic, 8- and 12-bit, 1 to 4 components. `decode_coefficients` renders a record with this crate's dequantisation + IDCT. `encode_coefficients` entropy-codes one (Huffman sequential / progressive, typical / optimal tables, restarts) without touching a coefficient. Re-codes of every fixture read back to the same coefficients and decode to the same samples, and `djpeg` decodes them byte-identically. Coefficient-domain mirror and transpose reproduce `jpegtran -flip horizontal` / `-transpose` exactly. Lossless and hierarchical frames are refused.
- `COM` (comment) segments (#21): `Metadata::comments` holds every `COM` payload before the first scan, in order, and `read_metadata` / `decode` fill it. `ImageInfo::comments` counts them. `Metadata::with_comment` / `with_comments` on `EncodeOptions::metadata` write one `COM` each (at most `metadata::COM_MAX_BYTES` = 65 533 bytes), after the `APPn` segments and ahead of the tables. `embed_metadata` replaces a stream's comments when the list is non-empty. A decoded image re-encodes with its own comments. `rdjpgcom` reads back what is written. Comments have no framework blob form.
- Reference-compatible decode as one switch (#19): `DecodeOptions::with_reference_compat(bool)` / `is_reference_compat()` and the `ConvertOptions` twins set (or reset) the integer IDCT, triangular chroma upsampling and fixed-point YCbCr knobs together; the existing `libjpeg_compatible()` presets are now defined through it. Defaults unchanged.
- Registry decoder option bag `MjpegDecoderOptions` (#19), declared with `CodecInfo::decoder_options`: `reference_compat` (bool), `idct` (`float` / `integer`) and `upsampling` (`replicate` / `triangular`) from `CodecParameters::options`. Keys of other schemas, such as the encoder bag an encoder's output parameters carry, are ignored. Bad values are refused.
- `notes/reference-compat.md` (#19): every fitted parameter of the compatible mode, with the black-box experiment and mismatch table that pinned it. The IDCT `(13, 2)` choice is unique over 3 456 crafted blocks. The YCbCr constants were checked over all 65 536 `(Cb, Cr)` pairs. The upsampling biases and edge rule were fitted on noise at 2 to 64 px. The notes also measure the residual on incomplete progressive streams.
- `tests/fixtures/libjpeg/` grows from 25 to 87 `djpeg`-hashed streams (#19). New are crafted coefficient-level IDCT impulse / random / DC-sweep streams, this crate's own encodes (odd sizes; 4:4:4 / 4:2:2 / 4:2:0 / 4:1:1 / grey; sequential / progressive / restart) and 2–7 px chroma-edge streams. There is also a test against `djpeg`'s RGB for every `(Cb, Cr)` pair, and the live shared-library comparison (`tests/libjpeg_compat.rs`) now covers every RGB-input layout of the own encoder; it used to cover only 4:2:0, because the other sampling requests were silently rejected. Black-box total: 2 621 streams, 0 differing bytes.
- `rgb_decode` bench group: default vs reference-compatible RGB decode.
- `Default` on `MjpegFrame`, `JpegComponent`, `EncodedJpeg` and `InspectedComponent`; full-field `JpegFrame::new`, `QuantTableInfo::new` and `JpegInfo::new`; `with_<field>` setters on every newly `#[non_exhaustive]` record.

### Fixed

- Adobe YCCK (APP14 `transform = 2`) decoded C / M / Y complemented (#21). T.872 §7 builds the YCC channels from C / M / Y substituted for R / G / B, so YCbCr → RGB gives the ink directly; only K is complemented. YCCK streams written by ImageMagick now decode to the ink it was given. Under `DecodeOptions::libjpeg_compatible()` they render to `djpeg -pnm`'s RGB byte for byte: 400 ImageMagick YCCK streams (Huffman and arithmetic, sequential and progressive, 4:4:4 and subsampled) match, with 5 new oracle fixtures.
- Subsampled four-component frames ignored `ChromaUpsampling::Triangular` and were always replicated (#21). A 2:1 / 1:2 / 2 × 2 component now goes through the same triangular kernel as the three-component path when the options ask for it.
- Sequential arithmetic-coded JPEGs (SOF9) at 12-bit precision and with four components (CMYK / YCCK) were refused as unsupported (#21). They now decode through the same Q-coder scan path as 8-bit SOF9 and the same 12-bit / CMYK render as the other DCT processes. Each new fixture decodes to the same samples as its Huffman twin (`jpegtran -arithmetic`, a lossless transcode). A wider sweep of 170 `cjpeg -arithmetic` / `jpegtran -arithmetic` streams (sequential and progressive, every sampling layout, restarts, grey / RGB / YCCK, 8- and 12-bit) finds no differences: the 8-bit ones match `djpeg` byte for byte under `DecodeOptions::libjpeg_compatible()`, and the 12-bit and 4-component ones match their Huffman twins.

### Changed

- **Default encoded bytes change** (`EncodeOptions::new()`, `encode`, `encode_rgb8` / `encode_rgba8`). The default tables are now `HuffmanTables::Optimal` (was `Typical`) and the default quantisation is `Quantisation::RateDistortion`. `encode_rgb8` averages the exact chroma over each subsampled cell and rounds once (it used to round per sample, then average). At equal PSNR the files are 24.0 % smaller than with the previous defaults (BD-rate over quality 20…95; −26.6 % at equal SSIM), and 5.1 % below `cjpeg -optimize`. At a given `quality` the PSNR is 0.1 to 0.3 dB lower. The registry encoder keeps typical tables and §A.3.4 rounding by default, since RTP/JPEG and table-less Motion-JPEG need the Annex K tables. Its option bag gains `quantisation`. Tests comparing registry and standalone bytes now set those registry defaults explicitly.
- `EncodeOptions::encode` (and the RGB / `JpegImage` entry points) transform and quantise once when optimal tables are derived; the statistics and emission passes used to repeat the DCT. The entropy coder's bit writer appends a code and its magnitude bits together and flushes four bytes at a time. 1080p quality-85 encode: 21.5 to 18.3 ms with typical tables, 32.0 to 25.0 ms with optimal ones. Output is unchanged for given options.
- RTP/JPEG `packetize` refuses a stream whose `DHT` segments are not the Annex K typical tables. RFC 2435 types 0 / 1 imply those tables, so the receiver would have decoded such a stream wrongly.
- **Default decoded RGB changes.** The default chroma upsampling is now `ChromaUpsampling::LumaGuided` (was `Replicate`), for `to_rgb8` / `to_rgba8`, `decode_rgb8` / `decode_rgba8`, `ConvertOptions::new()`, `DecodeOptions::new()` and the layouts the decoder resamples to 4:4:4 (4:4:0, mixed factors; registry decoder too). On photographs it gains +1.5 dB PSNR over replication at 4:2:0 (45.03 vs 43.50 dB) and has the best SSIM on every tested set. Native planar output (4:2:0 / 4:2:2 / 4:1:1 frames) is untouched, and so are lossless frames. Replication remains available as `ChromaUpsampling::Replicate`. The reference-compatible set (`libjpeg_compatible()` / `with_reference_compat(true)`) is unchanged, and `with_reference_compat(false)` now restores the new default. Tests that compared against replicating oracles (`djpeg -nosmooth`, replicated sources) now ask for `Replicate` explicitly, and the 4:4:0 registry matrix compares against centred linear interpolation.
- `IdctMethod::Float` uses a factorised separable transform (even/odd split by the basis symmetry, 22 multiplications per 1-D pass instead of 64, eight lanes at a time). It replaces the direct cosine-matrix product. Against the f64 evaluation of the §A.3.3 definition it is as accurate as before: 13 differing samples of 2 073 600 on a 1080p quality-85 frame, against 17 before and 39 162 for the accurate-integer kernel. A few samples of `Float` output change by ±1 where f32 rounding lands differently.
- Faster sequential Huffman decode with identical output. The bit reader keeps 64 bits and refills from one 8-byte load whenever the next bytes hold no `0xFF`. A combined 10-bit lookahead resolves a short code together with its magnitude bits in one table load (`HuffTable::lut`). On a 1080p 4:2:0 quality-85 frame (577 KB), planar decode drops from 11.0 to 5.2 ms (4K: 42.6 to 21.2 ms). Progressive scans use the same lookahead (DC first, AC first, and the sign bit of AC refinement) and a one-bit read fast path: 1080p progressive drops from 18.0 to 14.5 ms.
- Faster luma-guided RGB conversion with identical output: per-row reconstruction fused with the colour conversion, separable neighbourhood statistics, a vectorisable 2:1 path, and the 8-bit YCbCr kernel in constant-divisor integer and exact f64 arithmetic. 1080p `decode_rgb8` takes 12.4 ms.
- `strip_metadata` also removes `COM` segments (#21).
- Four-component encodes default to Adobe CMYK (#21): `ColorSignalling::Auto` and the registry encoder (`adobe_transform` empty / `set_adobe_transform` default) now write an Adobe APP14 `transform = 0` segment and complement the samples on the wire (T.872 §6.5.3). Marker-less CMYK used to be the default. T.872 §6.1 reads it as plain CMYK, but `djpeg` and ImageMagick read it as complemented, so it came back inverted there. Plain CMYK stays available as `ColorSignalling::Cmyk { adobe_transform: None }` / `adobe_transform = none`. The explicit-argument helpers (`encoder::encode_jpeg_cmyk(…, None)` and friends) are unchanged.
- The general writer (`t81`, behind `encode` / `encode_rgb8` / the registry encoder) writes `DQT` ahead of the frame header and the `DHT` segments after it (#21): `SOI APPn… DQT… SOFn DHT… [DRI] SOS …`, the order `cjpeg` uses. Progressive frames carry each `DHT` in front of the first scan that uses its destination, and only the table destinations the frame references are written (a grey frame no longer carries the chroma tables). Entropy-coded data is unchanged. The §B.5 tables-only stream is unchanged.
- Triangular upsampling indexes a materialised component row by row instead of calling a per-sample closure. On 1080p 4:2:0 the compatible RGB decode drops from 30.3 ms to 22.8 ms (default: 22.1 ms). Output is unchanged.
- Corrected the documentation of the fixed-point YCbCr G constants (`22 554`, `46 802`): they are the measured `0.344146` / `0.714142` (T.871's coefficients held to 15 bits), not the 16-bit-nearest full-precision values, which miss 59 `(Cb, Cr)` pairs.
- API hygiene: enums `MjpegPixelFormat`, `JpegProcess`, `HuffmanTables`, `ColorSignalling`, `SofKind`, `ChromaSubsampling` and `ColorHint`, and records `MjpegFrame`, `JpegComponent`, `JpegFrame`, `EncodedJpeg`, `PacketizeOpts`, `InspectedComponent`, `QuantTableInfo` and `JpegInfo` are now `#[non_exhaustive]`. Spec-fixed enums (`JfifUnits`, `JfxxThumbnail`, `AdobeColorTransform`, RTP `QMode` / `Progress`) and the RFC 2435 header records stay exhaustive. Internal `jpeg::*` modules were already `#[doc(hidden)]`.

## [0.1.15](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.14...v0.1.15) - 2026-11-06

### Other

- raw Motion-JPEG fixtures (*.mjpeg) are binary too
- Frame::StreamParams at each mid-stream shape change (decoder event, reset, encoder re-configure)

### Added

- Registry decoder emits the in-band `Frame::StreamParams` event (oxideav-core 0.1.43) once per mid-stream output-shape change — size, component count, sampling or colour coding of a Motion-JPEG frame — immediately before the first frame of the new shape, with `output_params()` / `output_params_generation()` already moved and the payload equal to `output_params()`. None for the first shape or a constant stream; a field-pair packet is one picture shape. `tests/stream_params.rs` pins it on a black-box ffmpeg splice (4 segments, 3 events) and hand-assembled streams.
- Registry decoder implements `reset()`: drops the undecoded packet and a frame held behind its event and leaves end-of-stream (the default drained through `flush()` and stayed at `Eof`).
- Registry encoder accepts `Frame::StreamParams` in `send_frame` and re-configures for the new size / input layout from the next frame (knobs and option bag kept, `output_params()` relabelled); abbreviated streams refuse it with `Error::Unsupported`; an unacceptable shape is refused with nothing changed.

### Other

- fuzz lockfile follows oxideav-core 0.1.43 (the library now names `Frame::StreamParams`).
- `.gitattributes` marks the raw Motion-JPEG fixtures (`*.mjpeg`) binary too.

## [0.1.14](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.13...v0.1.14) - 2026-10-25

### Other

- lockfile follows oxideav-core 0.1.42 (the harness failed to build against the pinned 0.1.40 once the decoder implements output_params)
- reject sampling factors outside 1-4 (T.81 Table B.2); a zero factor panicked native_yuv_format (fuzz crash e0ba1f33)
- registry decoder: output_params + output_params_generation (stream-level output description)
- accurate-integer IDCT for 12-bit frames (one fraction bit between passes, observed range limit)
- libjpeg-compatible decode ([#19](https://github.com/OxideAV/oxideav-mjpeg/pull/19)) — fixed-point IDCT, triangular chroma upsampling, 16-bit YCbCr kernel
- planar YCbCr layout by luma : chroma ratio (ffmpeg's Y 2x2 / C 1x2 4:2:2 is YuvJ422P); .gitattributes marks fixtures binary
- arithmetic statistics areas follow the table destination (T.81 §B.2.3); R/G/B and CMYK encodes drop the JFIF APP0
- edition 2024, MSRV 1.95
- mjpeg tests: the seek fixture is generated once per process (the parallel seek tests removed and rewrote the same file under each other — flaky "packet after seek"); CHANGELOG spacing
- README (blob carriage table, marker order and JFIF / Exif slot rule, precedence, limits, `metadata_embed`) + CHANGELOG for the metadata round
- `metadata_embed` fuzz target (header splitter, ICC chunk reassembly, registry frame record); TEM is read as a length-prefixed segment, as the decoder reads it
- JPEG metadata through the registry — stream blobs from the demuxer, frame blobs from the decoder, the encoder embeds `params.blobs` with frame blobs overriding per kind; the still demuxer walks segments to find EOI
- `metadata` module — one marker-order rule for ICC / Exif / XMP, the JFIF / Exif slot policy, embed / strip / read helpers

### Fixed

- SOF parsing rejects component sampling factors outside 1–4 (T.81 Table B.2). A factor of 0 reached `native_yuv_format` and panicked with a division by zero (fuzz finding, `standalone_api` target).

### Added

- The registry decoder reports its output stream parameters (oxideav-core 0.1.42 `Decoder::output_params` / `output_params_generation`; `output_pixel_format` forwards to it): width / height (T.81 `X` × `Y`, or the DNL line count), the `pixel_format` the frame planes have (`YuvJ420P` / `YuvJ422P` / `YuvJ444P` / `Yuv411P`, `Gray8` / `Gray12Le` / `Gray16Le`, 12-bit YCbCr, `Rgb24`, `Cmyk`, the lossless carriers) and the colour signal (JFIF: full-range BT.601). An AVI `MJPG` stream states no sampling, so this is where its layout is reported: answered as soon as the first packet is sent (header-only `info` walk), then the description of the frame last returned; the generation bumps when the first frame of a new shape is returned (a sent-but-not-received packet never moves the answer). `tests/output_params.rs` pins ffmpeg-encoded `yuvj420p` / `yuvj422p` / `yuvj444p` fixtures (`tests/fixtures/output_params/gen.sh`) and the crate's own grey / 12-bit / 4:1:1 / RGB / CMYK / lossless streams against `ffprobe -show_streams` and the emitted plane shapes, plus a size / sampling switch stream.

### Fixed

- **Arithmetic-coded colour JPEGs.** Statistics areas are now bound to
  the `Td` / `Ta` table destination the scan names (T.81 §B.2.3), not to
  the component, so components sharing a destination (`Cb` and `Cr` on
  destination 1) share one area; the DC prediction and `Da` stay per
  component (`jpeg::arith::DcPredictor`). `cjpeg -arithmetic` colour
  files (sequential, progressive, restart intervals) used to decode to
  noise and now decode to exactly the samples of their Huffman twin; the
  same rule applies to the lossless arithmetic models. The arithmetic
  encoders had the mirror defect — `djpeg` could not read their colour
  output — and now emit the very entropy-coded segment `jpegtran
  -arithmetic` produces from the same coefficients
  (`tests/arith_destinations.rs`). Golden byte hashes of the arithmetic
  YCbCr / RGB encodes re-recorded (decode-back hashes unchanged).
- **Planar YCbCr layout by sampling ratio.** `Y 2×2, C 1×2` — the way
  ffmpeg codes 4:2:2 — was resampled to 4:4:4 by nearest neighbour; the
  decoder now picks the planar format from the luma : chroma ratio (both
  chroma components equal and dividing the luma factors), so it is
  `YuvJ422P` like `Y 2×1, C 1×1`, with chroma planes at their coded
  extent.
- `.gitattributes` marks the PNM / JPEG fixtures binary so Windows
  checkouts with `core.autocrlf` cannot rewrite the small PPM / PGM
  oracles.
- **R/G/B and CMYK encodes no longer carry a JFIF APP0.** T.871 §6.2 ties
  JFIF to one Y or three YCbCr components, so libjpeg-family readers
  applied the inverse colour transform to the Adobe `transform = 0`
  R/G/B streams (wrong colours in `djpeg`). The Adobe APP14 alone now
  signals R/G/B / CMYK / YCCK; the hierarchical lossless writer emits
  JFIF only for grey and YCbCr-class stacks.

### Changed

- edition 2024, MSRV 1.95; tests / fuzz harness load their black-box reference (libturbojpeg) through dlsym instead of libloading

### Added

- **libjpeg-compatible decode** (#19). Three independent
  `#[non_exhaustive]` reconstruction knobs on `DecodeOptions`
  (`idct`, `upsampling`, `ycbcr` + `with_*`) and a new
  `ConvertOptions` (`upsampling`, `ycbcr`) for
  `JpegImage::to_rgb8_with` / `to_rgba8_with`, plus
  `decode_rgb8_with` / `decode_rgba8_with`:
  - `IdctMethod::AccurateInteger` — fixed-point 8×8 IDCT derived from
    T.81 §A.3.3 (`√8`-scaled 1-D passes, 3-product even rotation,
    9-product odd half sharing one `k3` product; 13-bit constants, 2
    fraction bits between the column and row passes, round-half-up
    shifts) with the out-of-range saturation observed in `djpeg`;
    12-bit frames keep one fraction bit between the passes (bit-exact
    against `djpeg -grayscale`'s 16-bit luma);
  - `ChromaUpsampling::Triangular` — ¾ / ¼ linear interpolation at
    T.871 §9 siting for 2:1, 1:2 and 2 × 2 ratios, edge replication,
    alternating rounding biases (1 / 2 per quarter, 8 / 7 per
    sixteenth), narrow horizontally-subsampled components replicated;
    applied by the decoder to layouts it resamples to 4:4:4 too;
  - `YcbcrKernel::FixedPoint16` — the T.871 §7 full-precision
    coefficients scaled by 2^16, each product rounded half-up.
  `DecodeOptions::libjpeg_compatible()` / `ConvertOptions::
  libjpeg_compatible()` select all of them and reproduce `djpeg`'s
  default output (libjpeg-turbo 3.2.0) with 0 differing samples over a
  1 143-file black-box corpus; defaults are unchanged.
  `tests/libjpeg_compat.rs` checks a committed 25-file oracle and,
  when libturbojpeg is installed, compares live against
  `tjDecompress2` on the fixtures and on 100+ streams from this
  crate's own encoder.

- **JPEG metadata through the registry (core 0.1.40 blobs).** The
  `jpeg` and `mjpeg-raw` demuxers declare the (first) picture's ICC
  profile (`APP2 ICC_PROFILE` chunk sequence reassembled in order),
  Exif block (`APP1 Exif\0\0` payload: the TIFF structure from its
  byte-order mark) and XMP standard packet (`APP1` after the
  `http://ns.adobe.com/xap/1.0/\0` namespace, `mime`
  `application/rdf+xml`) on `CodecParameters::blobs` as
  `BlobKind::ICC / EXIF / XMP`; the decoder puts each frame's own
  segments on the frame record (`VideoFrame::blobs`), so Motion-JPEG
  frames may differ and a still's frame blobs equal its stream blobs.
  The registry encoder embeds the stream blobs into every frame, a
  frame blob overriding the stream blob of the same kind (the
  `EncodeOptions` metadata of a direct caller sits under both;
  `MjpegEncoder::set_stream_metadata` / `stream_metadata`). Blobs of
  other kinds (IPTC, cover art, custom names) have no JPEG carriage
  here and are ignored. `Metadata::to_blobs` / `from_blobs` convert;
  the contract record and the blobs are two views of one set of bytes
  (`read_metadata(bytes) == decode(bytes).metadata ==
  Metadata::from_blobs(frame.blobs())`).
- **`oxideav_mjpeg::metadata` — one marker-order rule for every
  writer.** `embed_metadata(jpeg, &Metadata, JfifPolicy)` rewrites a
  stream's header (every segment before the first `SOS`): `APP1 Exif`
  takes the slot after `SOI` when present (Exif §4.5.4 / §4.7.2.1),
  else `APP0 JFIF` (T.871 §6.3 — both specs claim the same slot), then
  `APP1 XMP`, the `APP2 ICC_PROFILE` chunks (≤ 65 519 profile bytes
  each, numbered from 1, count in every chunk — ICC.1 Annex B.4), then
  every other segment (Adobe `APP14`, `COM`, foreign `APPn`, tables,
  frame header) in its original order; same-kind segments the stream
  already had are replaced wherever they sat, kinds left `None` are
  kept. `strip_metadata` removes the three kinds; `read_metadata`
  reports what `decode` reports. The general T.81 writer, the
  historical per-layout encoders, the arithmetic knob and abbreviated
  frames all finish through it, so frames without blobs are
  byte-identical to before and frames with blobs carry the same
  segments in the same order on every path.
- `JfifPolicy { Auto, Always, Never }` (`EncodeOptions::jfif` /
  `with_jfif`, registry option `jfif = auto | always | never`,
  `MjpegEncoder::set_jfif_policy`): `Auto` (default) drops the JFIF
  segment when an Exif block takes the slot — the file is an Exif
  file; `Always` keeps it right after the Exif `APP1` (where Exif
  §4.5.5 Table 2 row 6 lets other `APPn` go, not where T.871 wants
  it); `Never` writes none. Every policy decodes to the same picture
  (this decoder reads the colour-model segments wherever they sit
  before `SOS`).
- Carriage limits as typed `Unsupported` refusals on every path
  (`metadata::EXIF_MAX_BYTES` 65 527 — one `APP1`; `XMP_MAX_BYTES`
  65 502 — the standard packet, no extended-XMP continuation is
  written; `ICC_MAX_CHUNKS` 255 × `ICC_CHUNK_DATA` 65 519 =
  `ICC_MAX_BYTES` 16 707 345, the ICC.1 Annex B.4 figure). The
  16 707 345-byte profile round-trips through the registry.
- `Metadata::with_overrides(&over)` — the per-field precedence rule
  (an option over an image's record, a frame's blobs over the
  stream's); `encode` uses it for its option layer.
- `metadata_embed` fuzz target (header splitter, ICC chunk reassembly
  with hostile sequence numbers / repeats / disagreeing counts /
  zero-length chunks, the registry frame record); `tests/
  metadata_blobs.rs` (demux → decode → encode → demux chain, every
  path's segment order, override precedence, Motion-JPEG per-frame
  blobs, the `jfif` policies, limits, muxer pass-through) and
  `tests/metadata_contract.rs` (standalone surface, corpus profile
  fixture, hostile sequences in lenient and strict mode).

### Fixed

- **The still `jpeg` demuxer cut files short at a marker pair inside a
  segment payload.** It located `EOI` by scanning bytes, so an `APP1`
  Exif block holding a thumbnail (a complete `SOI … EOI` inside the
  segment — every camera file with a preview) or an ICC chunk
  containing `FF D9` ended the packet early ("EOI before the first
  SOS"). It now skips every length-prefixed segment whole, as the
  decoder does, and scans byte by byte only inside the entropy-coded
  data; a length running past the buffer falls back to the byte scan.
- The header splitter behind `embed_metadata` read `TEM` as a bare
  marker while the decoder reads it as a length-prefixed segment
  (found by `metadata_embed` in its first minutes); the splitter now
  reads every marker other than SOI / EOI / RSTn / SOS with its
  length, as the decoder does.

## [0.1.13](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.12...v0.1.13) - 2026-10-17

### Other

- test-oracle comments cite T.871 and the fixture-observed rounding, not an external implementation's internals
- `adobe_transform` option (none / cmyk / ycck) on the registry encoder; abbreviated-pair sweep over every declared layout; 16-bit carriers at every lossless precision
- `send_frame` checks every plane's extent before any path (short planes panicked in the historical 8-bit writers); `registry_encoder` fuzz target
- the registry encoder declares its contract — 19 accepted layouts, coded-label output params, typed refusals, chroma option, 355-cell matrix

### Added

- **The registry encoder declares its contract.** `register_codecs`
  publishes every input layout the encoder accepts through
  `CodecCapabilities::accepted_pixel_formats`
  (`registry::ACCEPTED_PIXEL_FORMATS` / `accepted_pixel_formats()`,
  19 layouts: `YuvJ444P` / `YuvJ422P` / `YuvJ420P` / `Yuv411P` /
  `Yuv440P`, `Gray8` / `Gray10Le` / `Gray12Le` / `Gray16Le`,
  `Yuv444P12Le` / `Yuv422P12Le` / `Yuv420P12Le`, `Rgb24` / `Rgb48Le` /
  `Gbrp10Le` / `Gbrp12Le` / `Gbrp14Le`, `Cmyk` / `CmykInverted`), so
  the `oxideav-image` gateway converts to one of them instead of
  guessing (it declared nothing before: `heic → jpg` from a grey / RGB
  / 4:4:4 / deep source failed with "expected 3 planes").
  `registry::coded_pixel_format(input)` says what the decoder reports
  for each. `Yuv411P`, `Yuv440P`, the 12-bit YCbCr family, `Rgb48Le`,
  the `Gbrp*Le` planes and `CmykInverted` encode through the registry
  for the first time; `Gray10Le` / `Gray12Le` / `Gray16Le` encode
  without `set_lossless(true)` (12-bit DCT; lossless for 10 / 16).
  `tests/registry_matrix.rs` proves every layout × 1×1 / odd /
  MCU-unaligned / aligned sizes × option sets (385 cells; 355 also
  through the black-box reference decoder with the declared geometry,
  component count and precision), every layout as a §B.5 abbreviated
  pair through `extradata` tables, the 16-bit carriers at every
  lossless precision, and pins registry-bytes ==
  `encode(&JpegImage, &EncodeOptions)` for 49 requests.
- `MjpegEncoderOptions` gains `chroma` (`yuv444` / `yuv422` / `yuv420`
  / `yuv411` / `gray`): converts `Rgb24` frames to that JFIF layout
  with the T.871 §7 forward equations, byte-identical to
  `encode_rgb8`, or keeps the luma of a YCbCr frame. `process` gains
  `auto` (the default: sequential DCT, lossless on the lossless-only
  carriers). The record is `#[non_exhaustive]` with `new()` / `with_*`
  setters; `to_encode_options_for(lossless_only)`, `chroma_request()`
  and `adobe_transform_request()` expose the resolution.
- `MjpegEncoderOptions::adobe_transform` (`none` / `cmyk` / `ycck`):
  the four-component signalling as a string option, so Adobe APP14
  CMYK and YCCK streams no longer need the `set_adobe_transform`
  knob (four-component input only; refused by type elsewhere).

### Changed

- The encoder's `output_params()` carry the layout the decoder reports
  for the stream (`YuvJ420P` for a `Yuv420P` input, `YuvJ444P` for
  `Yuv440P`, `Cmyk` for `CmykInverted`, `Gray8` for `chroma = gray`, …)
  and the matching colour signal, as the `jpeg` demuxer declares them
  (it kept the caller's label before).
- Refusals are typed and name the layout: an undeclared pixel format is
  `Error::Unsupported` (alpha layouts say JPEG has no alpha), a frame
  with too few planes `InvalidData` with the layout and the count, and
  combinations the decoder would relabel or refuse (a DCT process on a
  lossless-only carrier, lossless 4:4:4 YCbCr, lossless 12-bit
  subsampled YCbCr, `precision` 10 / 12 / 14 on `Rgb48Le`) are refused
  at `from_params` / `set_encode_options` instead of producing a
  stream whose label lies.
- `set_adobe_transform` now also updates the signalling of options
  already set with `set_encode_options`.

### Fixed

- A frame plane shorter than its rows panicked inside the historical
  8-bit writers (found by the new `registry_encoder` fuzz target in
  its first seconds); `send_frame` now checks every plane's extent
  against the layout first and returns `InvalidData` naming the
  layout, plane and byte counts. 10 minutes / 7.3 M runs of the target
  found nothing else.

## [0.1.12](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.11...v0.1.12) - 2026-10-05

### Other

- demuxers declare what the decoder emits (pixel_format + colour signal); registry encoder publishes its option schema

### Fixed

- **The `jpeg` and `mjpeg-raw` demuxers declare what the decoder
  emits.** The stream's `pixel_format` and `color_signal` now come from
  the same header rules the standalone `info` / `decode` apply
  (`stream_shape`: one implementation), for every process and colour
  case: an Adobe `transform = 0` / `'R' 'G' 'B'` three-component frame
  is `Rgb24` (it was labelled `Yuv444P` while the decoder emitted one
  packed plane, which the `oxideav-image` gateway rejected as
  inconsistent), YCbCr frames carry the full-range `YuvJ444P` /
  `YuvJ422P` / `YuvJ420P` / `Yuv411P` labels with the sYCC signal
  (T.871; they were `Yuv*`, a limited-range label), 12-bit frames their
  `*12Le` labels, lossless frames the `Gray10Le` / `Gray12Le` /
  `Gray16Le` / `Gbrp10Le` / `Gbrp12Le` / `Gbrp14Le` / `Rgb48Le`
  carriers, four-component frames `Cmyk`. The stream geometry is
  `DNL`-aware. A layout the decoder refuses opens with `pixel_format`
  unset instead of a guess. Pinned over every in-repo fixture and
  sixteen synthesized process / colour cases: declared label ==
  `decode().format`, frame plane count == label, image rebuilt from the
  frame + stream == the standalone decode byte for byte.
- **The registry encoder publishes its option schema**
  (`CodecInfo::encoder_options::<MjpegEncoderOptions>()`), so
  `encoder_options_schema("mjpeg")` lists `quality` / `tables` /
  `process` / `precision` / `restart` / `abbreviated` / `predictor` /
  `point_transform` / `sampling` and generic callers (the
  `oxideav-image` gateway's `SaveOptions::quality`) can forward them.

## [0.1.11](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.10...v0.1.11) - 2026-10-04

### Other

- fallible JpegImage constructors (image-crate API fleet sweep)
- README examples use the current registry API

### Changed

- **Fallible constructors (`IMAGE_CRATE_API` fleet sweep, breaking).**
  `JpegImage::new` / `from_rgb8` / `from_rgba8` return
  `Result<JpegImage, MjpegError>` and reject a geometry outside T.81's
  `1..=65535` per axis, a plane count other than the format's, a stride
  shorter than the plane's tight row, or a plane buffer shorter than
  `(rows − 1) × stride + row` with `InvalidData`, so an image that
  exists is always consistent (`from_frame` / `from_video_frame` share
  the check). Callers append `?` (or `.unwrap()` for literal test
  data); the infallible signatures are not kept.

## [0.1.10](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.9...v0.1.10) - 2026-10-03

### Added

- *(registry)* frame bridge — JpegImage::from_video_frame(&VideoFrame, &CodecParameters) + TryFrom
- still-image contract API — probe/info/decode/encode root vocabulary, JpegImage, exact T.871 to_rgb8

### Fixed

- CI-green standalone corpus test, ci-standalone job, standalone_api fuzz target, decode limits on every frame header, differential-DCT table overflow

### Other

- harmonise with the contract rulings — Io(std::io::Error), Option limits, YuvJ for every YCbCr JPEG
- README in the contract's section order, CHANGELOG Added / Changed / Deprecated / Fixed, manifest notes

### Added

- *(api)* the workspace image-crate contract at the crate root, usable with `default-features = false`: `probe`, `info -> ImageInfo`, `decode -> JpegImage`, `decode_with(&DecodeOptions)`, `decode_rgb8 -> RgbImage`, `decode_rgba8 -> RgbaImage`, `decode_from<R: Read>`, `encode(&JpegImage, &EncodeOptions)`, `encode_rgb8` (full-range YCbCr 4:2:0 by default, `with_chroma`), `encode_rgba8` (alpha dropped — JPEG has none), `encode_to<W: Write>`
- *(api)* `JpegImage { width, height, format, planes, color, metadata, precision }` with `new` / `from_rgb8` / `from_rgba8` / `with_*` / `as_bytes` / `into_raw` / `to_rgb8` / `to_rgba8` / `from_frame`; `Plane`, `RgbImage`, `RgbaImage`, `ColorInfo` + `ColorRange` (H.273 code points), `Metadata { icc, exif, xmp, gamma }`, `ImageInfo`, `DecodeOptions` (`max_width` / `max_height` / `max_pixels` / `max_bytes` as `Option`, `None` = unlimited; `strict`; `tables`), `PixelFormat` alias, `Error` alias; all records `#[non_exhaustive]`
- *(api)* `to_rgb8` / `to_rgba8` kernels: T.871 §7 inverse equations in exact integer arithmetic, nearest-neighbour chroma replication, CMYK ink inversion, deep samples rescaled by the frame precision, `Gbrp*` re-ordered — grayscale / RGB / 12-bit corpus fixtures reproduce the reference output bit-exactly
- *(api)* `MjpegPixelFormat::{YuvJ420P, YuvJ422P, YuvJ444P}` — the decoder labels every 8-bit planar YCbCr frame full-range `YuvJ*` (T.871 §7 / T.872 §6.1, JFIF or not; contract ruling 2026-10-03); helpers `plane_count` / `bytes_per_sample` / `nominal_bits` / `chroma_divisors` / `plane_dimensions` / `tight_stride` / `name` / `Display`
- *(api)* `MjpegError::{LimitExceeded, Io(std::io::Error)}` (+ `From<std::io::Error>`, `source()`)
- *(encode)* `EncodeOptions::{chroma, metadata}` + `with_*` builders; APP1 Exif / APP1 XMP / APP2 ICC chunk writer
- *(registry)* `JpegImage::from_video_frame(&VideoFrame, &CodecParameters)` + `TryFrom<(&VideoFrame, &CodecParameters)>` (geometry / format / colour signal from the parameters, plane count validated); `From<JpegImage> for VideoFrame`, `TryFrom<PixelFormat> for MjpegPixelFormat`, `From<ColorInfo> for ColorSignal` and back, `From<VideoPlane> for MjpegPlane`; the encoder accepts `YuvJ4xxP` input (encoded as its range-agnostic twin, label kept on the output parameters)
- *(decode)* `DecodeOptions` limits are enforced on every frame header inside the decoder (hierarchical sequences included); the completed hierarchical image must match the DHP geometry (B.3.2)
- *(fuzz)* `standalone_api` target (probe / info / decode_with / decode_rgba8 / encode round trip, asserting `info == decode`)
- *(ci)* `ci-standalone` job: build + clippy + tests with `--no-default-features`
- *(tests)* `tests/standalone_api.rs` over the docs fixture corpus and in-repo fixtures (info == decode shape, metadata, colour, one-call paths, registry planes identical); lossless round trips for every encodable layout with embedded metadata

### Changed

- *(decode)* the decoder's return type no longer depends on the `registry` feature: the core produces the crate-local `JpegImage` (geometry and format travel with the planes) and the framework adapter converts with `From<JpegImage> for VideoFrame`; the registry `Decoder` calls the standalone `decode_with` — one implementation
- *(encode)* `t81::JpegEncodeOptions` renamed `EncodeOptions` (`#[non_exhaustive]`; construct with `EncodeOptions::new()` / `default()` + `with_*`, fields stay readable)
- *(image)* `MjpegPlane` is now an alias of `Plane` (same fields; `#[non_exhaustive]`, `Plane::new`)
- *(error)* `MjpegError` is `#[non_exhaustive]` and no longer derives `Clone` / `PartialEq` / `Eq` (its `Io` variant carries `std::io::Error`); match on variants or `Display`
- *(bench)* the Criterion harness builds without the `registry` feature (empty `main`)
- *(deps)* the `registry` feature needs `oxideav-core` ≥ 0.1.37 (`ColorSignal`); `fuzz/Cargo.lock` refreshed

### Deprecated

- `decoder::decode_jpeg(bytes, pts)` and `decoder::decode_jpeg_with_tables(tables, bytes, pts)` — thin wrappers returning what they returned before (a framework `VideoFrame` with `registry`, an `MjpegFrame` without); use `decode` / `decode_with(bytes, &DecodeOptions::new().with_tables(tables))` and `VideoFrame::from(image)`
- `JpegEncodeOptions` (root and `t81`) — alias of `EncodeOptions`

### Fixed

- *(encode)* hierarchical DCT Huffman pyramids: differential-stage quantised coefficients are clamped to the Annex K typical-table range (DC category ≤ 11, AC ≤ 10) before coding and before the mirrored reconstruction; a high-quality pyramid of noisy samples produced an AC category-11 coefficient the K.5 table cannot code and the decoder lost the block ("JPEG AC: run out of block") — found by the `hierarchical_roundtrip` fuzz target, regression test added, lossless-final stage still bit-exact

## [0.1.9](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.8...v0.1.9) - 2026-09-11

### Added

- *(decode)* hierarchical arithmetic spatial-lossless progression (SOF11 + SOF15)
- *(decode)* hierarchical DCT progression — differential progressive SOF6 frame
- *(decode)* hierarchical DCT progression terminated by a differential lossless SOF7 frame

### Fixed

- *(decode)* reject over-subscribed Huffman table (fuzz crash, never-panic)

### Other

- README frame-level snippet compiles (fn instead of a borrowing closure)
- general T.81 writer section (API tiff calls, consumer re-point note), decoder coverage for any sampling layout / abbreviated streams / non-interleaved extents, twelve fuzz targets
- rustfmt the t81_roundtrip target
- t81_roundtrip — writer→reader pair over process × precision × layout × tables × restart × abbreviated
- gate registry_options behind the registry feature (standalone build)
- typed encoder options (CodecOptions ↔ JpegEncodeOptions) + §B.5 abbreviated decode via extradata tables
- general T.81 writer — sequential 8/12-bit, progressive, lossless; any sampling; optimal K.2 tables; abbreviated streams; typed options
- non-interleaved scans cover ceil(xi/8) × ceil(yi/8) blocks, not the MCU-padded grid (T.81 §A.2.2 / §A.2.4)
- decode every T.81 §A.1.1 sampling-factor combination (4×2 luma, mixed chroma, …)
- apply the T.81 §H.1.2.1 restart rule, reserve the all-ones code (§C.2), fix RGB/CMYK signalling (T.871)
- clippy 1.98: needless_late_init in the progressive AC refiner (toolchain drift)
- hide internal pub surface from rustdoc/semver (fleet rule 2026-09-01)
- fuzzing section covers the eleven-target harness
- probe Homebrew install paths for libturbojpeg so macOS cross-decode isn't blind
- lossless + hierarchical targets close the coverage gap; budget 1800s -> 3300s
- accept a legal empty final restart segment in arithmetic scans
- re-resolve lock to oxideav-core 0.1.34 + drop obsolete Decoder trait imports
- r410 performance round — CHANGELOG rollup + README bench section refresh
- byte_char_slices in tests/hierarchical_dct.rs — iterate *b"RGB"
- branchless vectorisable quantise + fill_block interior fast path (~11% faster encode)
- byte_char_slices — CI toolchain (1.97) flags [b'R', b'G', b'B']
- BitReader two-byte bulk refill + specialised flat lossless raster loop
- shared render_block_8bit — hoisted f32 quantisers + row-sliced stores (6-16% faster decode)
- whole-block interleaved accumulation for the forward DCT (~6% faster encode)
- add decode-side coverage — baseline variants, progressive, arithmetic, lossless
- pin golden output hashes for decode corpus + all encoder families
- fix SA progressive AC scans — band-terminating EOB + §A.4 integer-divide point transform
- docs + tests: hierarchical encode rollup — crate docs, README intro, inspector interop, black-box findings
- hierarchical progressive arithmetic DCT emit — SOF10 + SOF14 + optional SOF15 terminator (T.81 §K.7.2.1 / §G.1.3 / §J.2.3.1)
- allow too_many_arguments on hier_encode_prog_frame_huff
- hierarchical progressive-DCT emit — SOF2 + SOF6 + optional SOF7 terminator (T.81 §K.7.2.1 / §J.2.3.1)
- hierarchical arithmetic DCT-progression emit — SOF9 + SOF13 + optional SOF15 terminator (T.81 §K.7.2.1 / §J.2.3.1 / §J.2.4)
- lossless-terminated hierarchical DCT progressions — SOF7 final frame (T.81 §K.7.2)
- hierarchical DCT-progression emit — DHP + SOF0 + EXP + SOF5 (T.81 §K.7.2.1 / §J.2.3.1)
- hierarchical spatial-lossless arithmetic emit — SOF11 + SOF15 (T.81 Annex J / §H.1.2.3)
- hierarchical spatial-lossless emit — DHP + SOF3 + EXP + SOF7 (T.81 Annex J / §K.7.2.2)
- add CI / crates.io / docs.rs / MIT-license badges
- progressive arithmetic DCT emit (SOF10), grayscale (T.81 §G.1.3)
- MjpegEncoder::set_arithmetic — SOF9 emit via the trait API
- SOF9 arithmetic DCT emit for packed RGB24
- SOF9 arithmetic DCT emit for 3-component YCbCr (4:4:4/4:2:2/4:2:0)
- sequential arithmetic DCT emit (SOF9), grayscale (T.81 §F.2 / Annex D)
- hierarchical arithmetic DCT progression — SOF9/10 + SOF13/14 (T.81 §K.7.2.1 / §J.2.3.1)
- lock in 12-bit grayscale + RGB-class hierarchical DCT progressions
- two-stage hierarchical DCT progression — 12-bit YUV-class (§J.2.1)
- hierarchical DCT progression — 12-bit 3-component YUV-class (§K.7.2.1)
- *(decode)* Huffman fast-table + IDCT DC/zero short-circuits (~1.5× baseline decode, bit-identical)
- hierarchical DCT YCCK (Adobe transform=2) coverage + doc fixup
- hierarchical DCT progression — 4-component CMYK-class frames (T.81 §K.7.2.1)
- hierarchical DCT progression — 3-component YUV-class frames (T.81 §K.7.2.1)
- document hierarchical DCT progression decode (§K.7.2.1)
- hierarchical DCT progression — differential SOF5 frames (T.81 §J.2.3.1)
- hierarchical DCT progression — non-differential frames (T.81 §K.7.2.1)
- hierarchical spatial lossless — 3/4-component progressions
- hierarchical-mode spatial lossless progression (T.81 Annex J)
- typed DQT quantization-table view (T.81 §B.2.4.1) on JpegInfo
- SOF11 subsampled YUV-class lossless arithmetic encode + decode
- SOF3 subsampled YUV-class lossless encode + decode (T.81 A.2.3)
- typed COM (comment) segments view (T.81 §B.2.4.5) on JpegInfo
- refresh to current status, drop per-round changelog cruft

**Consumers: `oxideav-tiff` (and any other T.81 producer) re-point to
`oxideav_mjpeg::t81` — the `JpegFrame` / `JpegComponent` /
`JpegTableSet` / `HuffStats` / `gather_stats` / `encode_frame` surface
mirrors the r457 in-crate tiff writer one-to-one (plus `id` on the
component), and `decoder::decode_jpeg_with_tables` reads the
abbreviated pair back.**

### Added

- **`t81_roundtrip` fuzz target** (`fuzz/` only): fuzz-derived pixels
  and fuzz-chosen options through the general writer — sequential /
  progressive / lossless, 8- and 12-bit (lossless 2..=16), every §A.1.1
  layout, typical vs optimal tables, restarts, §B.5 abbreviated pairs
  via `decode_jpeg_with_tables`, JFIF / RGB / CMYK signalling — and back
  through the public decoder; lossless asserts bit-exact reconstruction
  (incl. the Adobe-inverted CMYK + point-transform composition). Daily
  Fuzz budget 3300 s → 3600 s for the twelve targets. First 300 s
  foreground run: 2.08 M executions, no findings.
- **§B.5 abbreviated streams decode, and the registry encoder speaks
  the typed options.** `decoder::decode_jpeg_with_tables(tables, data,
  pts)` preloads an abbreviated table-specification stream (DQT / DHT /
  DAC / DRI, TIFF `JPEGTables`) and decodes a table-less image stream
  against it; the registry decoder does the same with a tables stream in
  `CodecParameters::extradata`. On the encode side `MjpegEncoderOptions`
  (`quality`, `tables`, `process`, `precision`, `restart`,
  `abbreviated`, `predictor`, `point_transform`, `sampling`) is the
  strict `CodecOptions` schema mirroring `JpegEncodeOptions`; any key in
  the bag routes `make_encoder` through the general T.81 writer, and
  `MjpegEncoder::set_encode_options` / `encode_options` expose the typed
  struct directly (precision / sampling resolved from — and checked
  against — the pixel format; JFIF / RGB / CMYK signalling from the
  pixel format and `set_adobe_transform`). With `abbreviated` the shared
  tables stream is published in `output_params().extradata` (before the
  first frame for typical tables, after it for optimal ones) and every
  frame is coded against it.
- **`oxideav_mjpeg::t81` — the general T.81 writer, the one JPEG
  encoder sibling crates build on** (`oxideav-tiff`'s `Compression = 7`
  writer re-points here next round; every item is re-exported at the
  crate root). One engine codes an arbitrary frame description:
  sequential DCT (`SOF0` baseline at `P = 8` / `SOF1` extended sequential
  incl. `P = 12`), progressive DCT (`SOF2`, `P = 8` / `12`) and lossless
  (`SOF3`, `P ∈ 2..=16`, predictors 1..=7, point transform), 1..=4
  components, per-component sampling factors (any §A.1.1 combination
  under the §B.2.3 `Σ Hi × Vi ≤ 10` bound — 4×2 luma included),
  per-component quantisation / entropy table destinations, restart
  intervals on every process (§E.1.3, Table B.7 row alignment enforced
  for lossless), Annex K.3 typical **or** Annex K.2 *optimal* Huffman
  tables (Figures K.1–K.4 from the frame's own symbol statistics, 16-bit
  length limiting, all-ones code reserved per §C.2), and the §B.5
  abbreviated formats (tables-only stream + table-less frame streams —
  TIFF `JPEGTables` carriage).
  - Frame API: `JpegFrame` / `JpegComponent` / `JpegProcess` /
    `JpegTableSet` (`typical`, `optimise_huffman`, `write_tables`,
    `tables_stream`) / `HuffSpec` (Tables K.3–K.6, `lossless_dc`,
    `validate`) / `HuffStats` (`count`, `merge`, `to_spec`) /
    `scaled_quant_table` / `gather_stats` / `encode_frame` /
    `encode_frame_with_meta`.
  - Typed options: `JpegEncodeOptions { quality, tables, process,
    precision, restart_interval, abbreviated, signalling, sampling,
    table_ids }` with `encode(width, height, &[&[u16]])` /
    `encode_u8(...)` → `EncodedJpeg { data, tables }`, and
    `ColorSignalling` (JFIF, RGB via Adobe APP14 `transform = 0` +
    `'R'/'G'/'B'` ids, CMYK / YCCK via Adobe APP14, none).
  - Oracles: every process × precision × layout decodes in this crate's
    decoder (bit-exact lossless, PSNR for DCT) and in `djpeg` (lossless
    byte-exact at 8 / 12 / 16 bits, DCT within the quantisation floor).
- **`decoder::decode_jpeg` is public** (`decode_jpeg(&[u8], Option<i64>)
  -> Result<VideoFrame>`): the framework-free single-image decode entry
  point the crate docs always advertised, now reachable without going
  through the `registry` trait plumbing (and available in the
  `--no-default-features` build, where it returns `MjpegFrame`).
- **Three new fuzz targets close the lossless / hierarchical coverage
  gap** (`fuzz/` only, no library surface change): `lossless_decode`
  (SOF3/SOF11 envelope robustness — full precision ladder 2..=16, raw
  predictor / point-transform nibbles, DNL `Y = 0` resolution incl.
  the `NL = 0` reject, restart + DAC control bits),
  `lossless_self_roundtrip` (encoder-in-loop, bit-exact oracle across
  Huffman/arithmetic × grayscale/3-component × predictor × Pt ×
  restart), and `hierarchical_roundtrip` (encoder-in-loop over eight
  Annex J modes — spatial-lossless pyramids, DCT pyramids, and
  DCT-with-lossless-final — exercising DHP / EXP / differential-SOF
  decode with bit-exact oracles on the lossless modes). Daily Fuzz
  workflow budget raised 1800 s → 3300 s to keep ~5 min per target
  across the 11 targets.

### Fixed

- **Non-interleaved scans cover the component's own block extent
  (T.81 §A.2.2 / §A.2.4).** A.2.4 pads a component to a whole number of
  `Hi × Vi` block groups only "if the component is to be interleaved",
  so a scan with `Ns = 1` walks `ceil(xi / 8) × ceil(yi / 8)` data units.
  The four accumulator scan decoders (sequential non-interleaved,
  progressive Huffman, sequential and progressive arithmetic) and the
  legacy progressive encoders' luma AC scans (`encode_jpeg_progressive*`,
  the SA variant, the 12-bit helper) walked the MCU-padded grid
  `mcus_x × Hi` instead — identical whenever the frame width is a
  multiple of `8 × Hmax`, desynchronised otherwise (a 37-pixel-wide
  4:2:2 progressive stream has 5 true luma blocks per row, 6 padded).
  Verified black-box with `cjpeg -progressive -sample 2x1 / 2x2` and a
  three-scan non-interleaved sequential script at 37×29
  (`tests/fixtures/noninterleaved/`): luma within ±1 of `djpeg`.
- **Every T.81 §A.1.1 sampling-factor combination now decodes.** The
  three-component paths (baseline fast path, sequential / progressive /
  arithmetic coefficient renderers at `P = 8` and `P = 12`, and the
  SOF3 / SOF11 lossless YUV-class path) only accepted luma layouts with
  a planar `PixelFormat` (1×1 / 2×1 / 2×2 / 4×1 over 1×1 chroma) and
  rejected everything else with `Unsupported` — 4×2 luma in particular,
  although Table B.2 allows `Hi, Vi ∈ 1..=4` bounded only by the §B.2.3
  `Σ Hi × Vi ≤ 10` interleave rule. A shared `yuv_layout` policy now
  keeps the native planar formats for those layouts and resamples every
  other legal combination (4×2 or 1×2 luma, mixed chroma factors, chroma
  oversampled relative to luma, …) onto the frame grid by nearest-
  neighbour replication (the inverse of the §A.1.1 component-dimension
  expressions), emitting `Yuv444P` / `Yuv444P12Le`. Verified black-box
  against `cjpeg -sample …` / `djpeg -nosmooth` with the new
  `tests/fixtures/sampling/` corpus (luma within ±1 IDCT rounding, RGB
  PSNR > 45 dB, 8- and 12-bit). `MjpegPixelFormat` gains no variant
  (1×2 luma lands in 4:4:4 rather than a `Yuv440P` shape — a
  semver-minor addition left for the next breaking release).
- **Lossless restart intervals now follow T.81 §H.1.2.1 on both sides.**
  "The one-dimensional horizontal predictor (Ra) is used for the first
  line of samples at the start of the scan and at the beginning of each
  restart interval" — the Huffman SOF3 decoder and the four Huffman
  lossless encoders (grayscale / RGB-class / subsampled YUV-class /
  CMYK-class) only reset the *first sample* of an interval to
  `2^(P − Pt − 1)` and then fell straight back to the 2-D predictor
  (Px 2–7) against the previous interval's line, so every restart
  stream with a predictor other than 1 diverged from conformant readers
  (the subsampled YUV pair additionally predicted the origin for every
  sample of the first MCU). The interval's first line now uses `Ra`,
  later lines use `Rb` at the line start and the selected predictor
  elsewhere. Verified black-box against `cjpeg`/`djpeg` (libjpeg-turbo
  3.2) with the new `tests/fixtures/lossless_restart/` corpus: the
  validator's one-row-interval streams for predictors 1 / 4 / 7 are
  byte-identical (every line is a first line), decode byte-exact here,
  and our own restart streams for every predictor × interval decode
  byte-exact in `djpeg`. The arithmetic SOF11 paths already applied the
  rule and are unchanged.
- **Lossless DC Huffman table no longer uses the all-ones code word.**
  The shared SOF3 table (`BITS = 0,0,0,15,2`) filled the code space
  exactly, so `SSSS = 16` was coded as `11111` — T.81 §C.2 requires
  "the all-1-bits code word of any length is reserved as a prefix for
  longer code words" (§K.2 reserves a code point for the same reason)
  and conformant decoders reject the DHT as bogus. The table is now
  `BITS = 0,0,0,14,3` (14 four-bit codes + `11100`/`11101`/`11110`);
  every lossless Huffman stream changes byte-wise, reconstruction stays
  bit-exact (golden decode hashes unchanged, byte hashes re-pinned).
- **Lossless RGB-class and CMYK-class streams no longer carry a JFIF
  APP0.** T.871 defines JFIF for `Nf = 1 or 3` with components
  `Y / Cb / Cr` only, so validators applied a YCbCr→RGB conversion (or
  refused it in lossless mode) to our three-component RGB streams.
  The RGB-class lossless encoders (SOF3 + SOF11) now emit Adobe APP14
  `transform = 0` and `'R' / 'G' / 'B'` component ids — the same
  signalling as the baseline `encode_jpeg_rgb24_*` path — and the
  CMYK-class ones emit only the configured Adobe APP14. Both decode in
  `djpeg` / `magick` sample-exact.
- **Arithmetic-coded scans rejected a legal empty final restart
  segment.** T.81 §D.1.8 lets the encoder discard trailing zero bytes
  before a marker, so a restart interval whose entropy data flushes to
  all-zero bytes occupies zero bytes on the wire (`.. FF RSTn` directly
  followed by EOI). The restart resync helper returned "byte after the
  marker" and callers treated an offset equal to the scan length as a
  *missing* marker, failing such streams with `missing restart marker
  mid-scan` — including streams our own lossless arithmetic encoder
  produces (found by the new `lossless_self_roundtrip` fuzz target
  within its first minute). The helper now distinguishes "no marker
  found" from "marker found, next segment empty"; the empty segment
  decodes against Q-coder zero padding as the spec requires. Applies to
  all four arithmetic restart paths (sequential, progressive, and both
  lossless scan decoders); regression-pinned in
  `lossless_arith_empty_final_restart_segment_decodes`.

- **Fuzz harness re-resolved against oxideav-core 0.1.34.** The fuzz/
  sub-crate resolves oxideav-core independently of the library, so its
  lockfile had silently drifted to 0.1.26; the scheduled Fuzz workflow
  was building against a nine-releases-old core. Re-locked and dropped
  the three `Decoder as _` trait imports the 0.1.34 API no longer
  needs.

- **Successive-approximation progressive encoder produced undecodable /
  corrupt streams on rough content.** Two bugs in the SA scan writers,
  both invisible to the smooth-gradient roundtrip test and exposed by a
  noisy fixture:
  1. `emit_ac_refine_block` never terminated the band with EOB when the
     last new-nonzero event landed before `Se` — the decoder's RS loop
     re-enters whenever `k <= se`, so the tail correction bits (or the
     next block's first symbol) were misparsed as a Huffman code and the
     scan desynced (`progressive AC refine: k past se`).
  2. `write_ac_scan_sa` applied an arithmetic shift as the AC point
     transform where T.81 §A.4 requires an integer divide truncating
     toward zero: `-3 >> 1 = -2` overstated negative odd coefficients by
     one step in the first pass, which the magnitude-growing refinement
     model can never undo (reconstructed as -4/-5 instead of -3). The
     magnitude/pre-existing classification in the refinement writer had
     the matching error (`-1` was misclassified as pre-existing instead
     of new-nonzero).
  SA and spectral-selection encodes of the same frame now decode
  bit-identically; the roundtrip suite asserts exact plane equality on
  both the smooth and the noisy fixture.

### Changed

- **Hot-path performance round (bit-transparent — every pinned golden
  hash unchanged).** Measured on Apple Silicon with the extended
  Criterion suite, 256×256 q75 unless noted:
  * forward DCT restructured to whole-block interleaved accumulation
    (16 independent vector chains instead of one serial reduction per
    output): baseline encode −15%, progressive encode −13%;
  * shared `render_block_8bit` (per-scan f32 quantiser conversion +
    row-sliced stores) for the sequential and accumulator render paths:
    baseline decode −6 to −10% across 4:2:0/4:2:2/4:4:4/gray/RGB/restart;
  * `BitReader` two-plain-byte bulk refill in `fill`/`peek_bits`, and a
    predictor-monomorphised flat raster loop for plain SOF3 grayscale:
    lossless decode −10 to −12%;
  * branchless (vectorisable) quantise in `encode_block` + `fill_block`
    interior fast path: further −11% on baseline encode.
  Negative results (tried, measured slower, reverted): the same
  interleave applied to the *inverse* DCT (the per-row zero-skip plus
  64 independent scalar chains already win on sparse blocks), and a
  source-level predictor specialisation of the lossless *encoder*
  (LLVM already unswitches the predictor match; the restructure cost
  ~18%).

### Added

- **Decode-side benches.** `benches/codec.rs` grows from 6 to 14
  scenarios: baseline decode across chroma layouts / grayscale /
  restart / packed-RGB, progressive decode, arithmetic (SOF9 Q-coder)
  decode, and lossless decode with predictors 1 and 4 — all driven
  through the public `Decoder` trait.

- **Golden output pins (`tests/golden.rs`).** FNV-1a-64 hashes of (a) the
  decoded planes of all 16 `docs/image/jpeg/fixtures/` corpus entries
  (skipped when `docs/` is absent, e.g. in CI) and (b) the encoded byte
  stream *plus* decode-back planes for 19 self-contained encoder cases
  covering every public encode family. Safety net for performance work:
  any change to rounding, accumulation order, or bitstream emission now
  trips a hash mismatch instead of slipping through PSNR floors.

- **Decoder panic on an over-subscribed Huffman table (fuzz crash).**
  `HuffTable::build` walked the canonical code counter without verifying
  the BITS list defines a valid prefix code. A crafted DHT with more
  short codes than the code space admits drove the counter past `2^len`,
  and the `FAST_BITS`-wide fast-lookup fill (added last round) computed an
  index of 512 into the 512-entry table → `index out of bounds` panic at
  `src/jpeg/huffman.rs`. `build` now rejects an over-subscribed table
  (Kraft sum greater than 1, T.81 Annex C) up front with `InvalidData`, so
  the public decode path errors cleanly instead of panicking. Adds the
  minimised crash input to the `decode` fuzz corpus plus unit + integration
  regressions.

### Added

- **Hierarchical encoder docs + inspector interop coverage.** Crate-level
  docs and the README intro now describe the full Annex J encode surface;
  a new integration test drives `inspect_jpeg` over all six hierarchical
  progression families and locks in the documented behaviour (the
  inspector reports the *first-stage* frame's kind and geometry — the
  lowest pyramid resolution — since it walks the marker prefix to the
  first SOS). Black-box note: hierarchical JPEG is unimplemented across
  the external ecosystem — `djpeg` rejects the `DHP` marker (`0xDE`) and
  `ffmpeg` rejects the differential coding types (`SOF5`/`SOF7`), both
  verified empirically — so hierarchical conformance is validated by the
  crate's own independently-built T.81 decode path (flat control encodes
  decode cleanly in both tools).

- **Hierarchical progressive arithmetic DCT encoder (SOF10 + SOF14,
  optional SOF15 terminator)** (T.81 §K.7.2.1 / §G.1.3 / §J.2.3.1).
  `encoder::encode_hierarchical_dct_progressive_arith_jpeg_grayscale` /
  `_yuv444` complete the hierarchical stage-frame matrix: progressive
  Q-coder stages (non-differential `SOF10` + differential `SOF14`), each
  scan a fresh arithmetic segment with re-initialised statistics per
  §G.1.3 (interleaved §G.1.3.1 DC-first scan + one §G.1.3.2 full-band AC
  scan per component), differential DC scans zeroing the per-block
  prediction (§J.2.3.1 / §J.2.4). With this, the encode side emits
  **every SOFn family the hierarchical decoder consumes** — SOF0/1-class,
  SOF2, SOF3, SOF9, SOF10, SOF11 non-differential and SOF5, SOF6, SOF7,
  SOF13, SOF14, SOF15 differential. Tests: pixel-identity against the
  Huffman progressive progression and bit-exact SOF15-terminated
  grayscale + YUV 4:4:4 round-trips.

- **Hierarchical progressive-DCT encoder (SOF2 + SOF6, optional SOF7
  terminator)** (T.81 §K.7.2.1 / §J.2.3.1).
  `encoder::encode_hierarchical_dct_progressive_jpeg_grayscale` /
  `_yuv444` emit the DCT pyramid with **progressive** stage frames: a
  non-differential `SOF2` lowest stage and `EXP`-expanded differential
  progressive `SOF6` refinements, each stage decomposed as one
  interleaved DC-first scan (`Ss = Se = 0`) plus one full-band AC scan
  (`Ss = 1, Se = 63`) per component (progressive AC scans are
  single-component per §B.2.3). A differential frame's DC scan codes each
  block's coefficient directly (§J.2.3.1). The `lossless_final` flag
  appends the `SOF7` lossless terminator for bit-exact output. Tests: a
  pixel-identity check against the sequential SOF0+SOF5 progression (same
  coefficients, different scan decomposition), ≥ 35 dB 3-plane YUV 4:4:4,
  and bit-exact SOF7-terminated round-trips for grayscale and YUV.

- **Hierarchical arithmetic DCT-progression encoder (SOF9 + SOF13,
  optional SOF15 terminator)** (T.81 §K.7.2.1 / §J.2.3.1 / §J.2.4). The
  Q-coder counterparts of the Huffman DCT hierarchical entry points —
  `encoder::encode_hierarchical_dct_arith_jpeg_grayscale` /
  `_yuv444` — emit a non-differential extended-sequential `SOF9` lowest
  stage plus `EXP`-expanded differential sequential `SOF13` refinements:
  one arithmetic-coded segment per stage, per-component DC/AC statistics
  areas under the default conditioning (no DHT / DAC), and the §J.2.3.1
  differential model implemented by zeroing the per-block DC prediction
  (§J.2.4 keeps the statistics conditioning itself unchanged). A
  `lossless_final` flag terminates the progression with a differential
  lossless `SOF15` frame (§K.7.2) coding the exact modulo-2^8 residual
  under the §H.1.2.3 lossless statistical model → **bit-exact**
  reconstruction. Tests: ≥ 35 dB two-stage grayscale + YUV 4:4:4, a
  pixel-identity check against the Huffman SOF0+SOF5 progression (same
  quantised coefficients, different entropy coder), and bit-exact
  SOF15-terminated round-trips at q10/q90 (grayscale) and q80 (YUV).

- **Lossless-terminated hierarchical DCT progressions** (T.81 §K.7.2 —
  the final differential frame of a hierarchical sequence may use a
  differential lossless process even when the earlier frames were
  DCT-based). `encoder::encode_hierarchical_dct_jpeg_grayscale_lossless_final`
  and `encode_hierarchical_dct_jpeg_yuv444_lossless_final` append one
  differential lossless `SOF7` frame after the last DCT stage (same
  resolution — no EXP) coding the exact modulo-2^8 difference between the
  source and the encoder's mirror of the decoder's reconstruction
  (§J.2.3.2, `Ss = 0`; the terminator's SSSS categories cap at 8, inside
  the already-emitted Annex K DC table's coverage). The complete
  progression — a DCT pyramid for progressive display with a truly
  lossless final stage — reconstructs **bit-exact** at every quality.
  Tests: full-range noisy grayscale at q10/q75/q95 over 1–2 stages and a
  3-plane YUV 4:4:4 progression, all byte-identical.

- **Hierarchical DCT-progression encoder (DHP + SOF0 + EXP + SOF5)**
  (T.81 §K.7.2.1 / §J.2.3.1). New public entry points
  `encoder::encode_hierarchical_dct_jpeg_grayscale` and
  `encode_hierarchical_dct_jpeg_yuv444` emit a `DHP`-introduced DCT
  pyramid at `P = 8`: a non-differential baseline `SOF0` lowest stage
  (Annex K luma quantiser scaled by `quality`, shared DC/AC tables, every
  component `H = V = 1`) plus `EXP`-expanded differential sequential
  `SOF5` refinement stages coded under the §J.2.3.1 model — forward DCT of
  the raw signed stage residual with **no level shift** and the DC
  coefficient coded **directly** (no inter-block prediction). Because a
  DCT stage is lossy, the encoder mirrors the decoder's reconstruction
  between stages (same `f32` dequantise, shared `idct8x8`, same rounding /
  clamp / modulo-2^16 fold), so each refinement corrects the accumulated
  quantisation error of the stages below it. New integration tests: 2- and
  3-stage grayscale ≥ 35 dB at q90, single-stage parity with the flat
  baseline encoder (±1 dB), a truncation test proving the differential
  stage carries > 3 dB of correction energy, and a 3-plane YUV 4:4:4
  progression ≥ 35 dB per plane.

- **Hierarchical spatial-lossless arithmetic encoder (SOF11 + SOF15)**
  (T.81 Annex J / §K.7.2.2 / §H.1.2.3). The Q-coder counterparts of the
  Huffman hierarchical entry points —
  `encoder::encode_hierarchical_lossless_arith_jpeg_grayscale` / `_rgb` /
  `_cmyk` — emit the same `DHP` + `EXP` pyramid with a non-differential
  lossless `SOF11` lowest stage and differential lossless `SOF15`
  refinement stages. Every stage is a single arithmetic-coded entropy
  segment: each component keeps its own §H.1.2.3.2 statistics area and
  `L_Context(Da, Db)` / `X1_Context(Db)` difference history, the
  differential stages code the modulo-2^P stage residual directly
  (§J.2.3.2, `Ss = 0`), and no DAC is emitted (default conditioning
  `(L, U) = (0, 1)`, §H.1.2.3.3). Bit-exact reconstruction for grayscale /
  RGB-class at every precision `P ∈ 2..=16` and CMYK-class at `P = 8`
  (all three Adobe APP14 conventions). 7 new round-trip integration tests
  (P = 8/12/14/16, 1–3 stages, full-range 16-bit extremes).

- **Hierarchical spatial-lossless encoder (DHP + SOF3 + EXP + SOF7)**
  (T.81 Annex J / §K.7.2.2). Three new public entry points —
  `encoder::encode_hierarchical_lossless_jpeg_grayscale` (any precision
  `P ∈ 2..=16`), `encode_hierarchical_lossless_jpeg_rgb` (`Nf = 3`,
  `P ∈ 2..=16`) and `encode_hierarchical_lossless_jpeg_cmyk` (`Nf = 4`,
  `P = 8`, Adobe APP14 transform flag as in the flat CMYK encoders) — emit
  a `DHP`-introduced resolution pyramid: a non-differential lossless `SOF3`
  lowest stage (Annex H predictors `1..=7`) plus `levels − 1` refinement
  stages, each an `EXP` (`Eh = Ev = 1`, §B.3.3) followed by a differential
  lossless `SOF7` frame coding the modulo-2^P difference against the ×2
  bi-linearly upsampled previous stage (§J.1.1.2 / §J.2.1, difference coded
  directly with `Ss = 0` per §J.2.3.2). The pyramid downsampling filter is
  the truncating 2×2 mean (T.81 does not standardise it — only the
  upsampling filter is normative, and the encoder mirrors the decoder's
  exactly). Full-resolution dimensions must be divisible by
  `2^(levels − 1)`; `levels = 1` emits a single non-differential frame
  inside the DHP envelope. Reconstruction through the crate's hierarchical
  decode path is **bit-exact** for every precision / predictor / component
  count (YCCK stays a lossy interop convention; its K plane round-trips
  exactly). New integration suite `tests/hierarchical_encode.rs` (11
  round-trips: P = 2/8/12/16 grayscale over 1–3 stages, RGB at P = 8/12,
  CMYK across all three Adobe transform conventions, plus geometry /
  predictor rejection paths).

- **Progressive arithmetic DCT encoder (SOF10), grayscale.**
  `encoder::encode_arith_jpeg_progressive_grayscale` emits a standalone
  SOF10 grayscale JPEG — the Q-coder counterpart of
  `encode_jpeg_progressive_grayscale`. Spectral-selection decomposition (no
  successive approximation): one DC-first scan (`Ss=Se=0`) then two AC band
  scans (`Ss=1..=5`, `Ss=6..=63`) at `Ah=Al=0`, each a fresh Q-coder segment
  with re-initialised statistics (§G.1.3). Round-trip test asserts pixels
  byte-identical to the Huffman progressive (SOF2) grayscale path.

- **`MjpegEncoder::set_arithmetic(bool)` trait-API toggle.** The
  registry/`Encoder`-trait encoder now exposes the SOF9 arithmetic DCT path:
  `set_arithmetic(true)` routes `Gray8`, `Yuv420P/422P/444P` and `Rgb24`
  input through the new `encode_arith_jpeg_*` functions (restart interval
  honoured). The lossless and progressive flags take precedence — when
  either is set the arithmetic flag is ignored — and CMYK / high-bit-depth
  grayscale keep their existing paths. New trait-API tests confirm SOF9 vs
  SOF0 pixel identity and the progressive-wins precedence.

- **Sequential arithmetic DCT encoder (SOF9), packed RGB24.**
  `encoder::encode_arith_jpeg_rgb24` emits a standalone SOF9 RGB JPEG (three
  `'R'/'G'/'B'` components, Adobe APP14 `transform = 0`, no colour
  transform) — the Q-coder counterpart of `encode_jpeg_rgb24`. Optional
  restart-interval framing. Round-trip test asserts byte-identical pixels
  against the baseline SOF0 RGB path. This completes the SOF9 arithmetic DCT
  encode trio (grayscale / YCbCr / RGB) matching the baseline encoders.

- **Sequential arithmetic DCT encoder (SOF9), 3-component YCbCr.**
  `encoder::encode_arith_jpeg_yuv` emits a standalone SOF9 (sequential
  arithmetic DCT) YCbCr JPEG across 4:4:4 / 4:2:2 / 4:2:0 subsampling — the
  Q-coder counterpart of the baseline `encode_jpeg`. The MCU interleave,
  forward DCT and quality-scaled quantisation match the baseline path; each
  block is coded through the Q-coder under per-component statistics areas
  with default conditioning. Optional restart-interval framing. New
  integration round-trips assert the three planes decode byte-identical to
  the baseline SOF0 YUV path at every subsampling, plus a restart-framing
  invariance test.

- **Sequential arithmetic DCT encoder (SOF9), grayscale.**
  `encoder::encode_arith_jpeg_grayscale` emits a standalone SOF9
  (extended-sequential DCT, arithmetic-coded) grayscale JPEG — the Q-coder
  counterpart of the baseline `encode_jpeg_grayscale`. Forward DCT and
  quality-scaled quantisation are shared with the baseline path; the entropy
  stage codes each block's DC difference (§F.1.4.1) and full AC band
  (§F.1.4) through the binary Q-coder with default conditioning
  (`(L,U)=(0,1)`, `Kx=5`, no DAC). Optional restart-interval framing emits
  DRI + cycling `RST0..=RST7` with per-interval re-initialisation of the
  coder, statistics and DC predictor (§F.2.4.4). The Q-coder DC-diff / AC
  band / block encode procedures were promoted into `jpeg::arith` as
  `pub(crate)` (`encode_dc_diff`, `encode_ac`, `encode_block`). New tests:
  a module-level encode→decode block round-trip, and integration round-trips
  asserting SOF9 output decodes **byte-identical** to the baseline SOF0 path
  (and that restart framing does not change the rendered image).

- **Hierarchical arithmetic DCT progression (SOF9/SOF10 + SOF13/SOF14)**
  (T.81 §K.7.2.1 / §J.2.3.1 / §J.2.4). The `DHP` control loop now decodes
  the arithmetic-coded DCT hierarchical progression — the Q-coder
  counterpart of the Huffman SOF0/1/2 + SOF5/6 path. A non-differential
  `SOF9` (extended-sequential, arithmetic) or `SOF10` (progressive,
  arithmetic) first frame seeds the reference planes; one or more
  differential `SOF13` (differential-sequential) / `SOF14`
  (differential-progressive) frames refine the image. Per §J.2.3.1 the
  differential frames decode each block's DC coefficient **directly** (the
  per-component arithmetic DC prediction is zeroed before each block) and
  IDCT without the level shift; the signed difference is added modulo 2^16
  to the EXP-upsampled reference (§J.2.1) and folded into the displayable
  `0..2^P` range. §J.2.4: the arithmetic coding models already carry the
  precision differential frames need, so only the prediction is suppressed.
  A differential frame whose coder (Huffman vs arithmetic) disagrees with
  the non-differential first frame is rejected as a malformed coder mix
  (§K.7.2). The sequential (`decode_arith_scan`) and progressive
  (`decode_progressive_arith_scan`) Q-coder scan decoders gained a
  `differential` flag; new `decode_hierarchical_dct_arith_frame` routes a
  hierarchical DCT frame through them. Adds four lib round-trip tests
  (single-stage SOF9, two-stage SOF9+SOF13, two-stage SOF10+SOF14, and a
  coder-mismatch rejection) built with the in-crate Q-coder encoder
  scaffolding, all sample-exact against the §J.2.1 reference reconstruction,
  plus inspector classification coverage for the `HierarchicalArith`
  family. This is the last uncovered SOFn decode family.

- **Hierarchical arithmetic spatial-lossless progression (SOF11 + SOF15)**
  (T.81 Annex J / §H.1.2.3). The `DHP` control loop now decodes an
  arithmetic spatial-lossless progression — the Q-coder counterpart of the
  Huffman SOF3 + SOF7 path: a non-differential `SOF11` first frame seeds the
  reference and one or more differential `SOF15` frames refine resolution via
  `EXP` ×2 bi-linear upsampling, with the difference added modulo
  `2^precision` (§J.2.1). The differential `SOF15` frame decodes under the
  §J.2.3.2 model (difference coded directly, predictor `Ss = 0`); a `SOF15`
  may also *terminate* a DCT progression (§K.7.2, modulo `2^16` + fold to
  `0..2^P`, like `SOF7`). The flat (`H = V = 1`) arithmetic lossless decode
  is refactored into a shared `decode_lossless_arith_scan_planes` with a
  `differential` flag (the public SOF11 path is byte-identical). The hier
  loop also now parses `DAC` so the §H.1.2.3.3 DC-conditioning `(L, U)`
  bounds carry into the arithmetic frames (default `(0, 1)` absent a DAC).
  1 / 3 / 4 components, `P ∈ 2..=16` (CMYK-class `P = 8`); `markers::SOF13`
  / `SOF14` / `SOF15` constants added. New `tests/hierarchical_arith.rs`
  hand-builds two-stage grayscale + RGB streams (Q-coder scan bytes produced
  with the crate's own `jpeg::arith` encoder primitives) and round-trips them
  bit-exactly. The differential DCT arithmetic variants (`SOF13` / `SOF14`)
  remain `Unsupported`.
- **Hierarchical DCT progression: differential progressive (SOF6) frame**
  (T.81 §K.7.2.1 / §J.2.3.1). A `SOF6` differential progressive frame
  refining a DCT progression now decodes: its scans route through the same
  spectral-selection / successive-approximation accumulator as the
  non-hierarchical SOF2 path (`decode_progressive_scan_diff`), but the
  first DC scan (`Ah = 0`) decodes the DC coefficient **directly** — no
  inter-block prediction — per the §J.2.3.1 differential-frame
  modification, while AC scans and DC refinement scans are unchanged. The
  IDCT runs without the level shift and the signed difference is added to
  the ×2 EXP-upsampled reference modulo `2^16` (§J.2.1), then folded into
  `0..2^P`, identically to the SOF5 differential-sequential path. Covered
  by two hand-built two-stage `tests/hierarchical_dct.rs` cases (grayscale
  + YUV-class) plus a `prog_decode_dc` unit test asserting the differential
  DC path ignores prediction. Previously SOF6 returned `Unsupported`. The
  arithmetic hierarchical variants (SOF13..SOF15) remain `Unsupported`.
- **Hierarchical DCT progression terminated by a differential lossless
  (SOF7) frame** (T.81 §K.7.2). The final differential frame of a
  hierarchical sequence may legally use a differential *lossless* process
  even when the earlier frames were DCT-based; the decoder previously
  returned `Unsupported` for that mixed terminating frame. The `SOF7`
  handler now accepts a SOF7 frame closing a DCT progression: the
  difference is decoded with the §J.2.3.2 lossless model (coded directly,
  predictor `Ss = 0`), added to the ×2 EXP-upsampled reference modulo
  `2^16` (§J.2.1 — every DCT-progression reference plane already
  accumulates modulo `2^16`), and the running value folds into the
  displayable `0..2^P` range, mirroring the SOF5 differential path's fold.
  The colour class is fixed by the DCT first frame, so a YUV-class
  progression still shapes to planar `Yuv444P`, an RGB-class one to packed
  `Rgb24`, a grayscale one to `Gray8` / `Gray*Le`, and a four-component
  one to packed `Cmyk` (Adobe APP14 transform honoured). Spatial-lossless
  (SOF3 + SOF7) progressions are unaffected — they keep the `2^precision`
  modulus. `tests/hierarchical_dct.rs` adds three hand-built two-stage
  cases (grayscale, YUV-class, CMYK-class) that reconstruct bit-exactly.
  Still `Unsupported`: the differential progressive (SOF6) frame and the
  arithmetic hierarchical variants (SOF13..SOF15).
- **Hierarchical DCT progression: 12-bit 3-component YUV-class frames**
  (T.81 §K.7.2.1). The `DHP` control loop now decodes a 3-component
  YUV-class DCT progression at `P = 12` to planar `Yuv444P12Le` (16-bit
  little-endian per sample, high 4 bits zero), mirroring the
  non-hierarchical 12-bit YUV shaping. All hierarchical DCT frames are
  `H = V = 1`, so the YUV-class output is always full-resolution 4:4:4.
  Both an extended-sequential (SOF1) and a progressive (SOF2) first
  frame are covered. Previously this case returned `Unsupported`; the
  workspace `PixelFormat::Yuv444P12Le` variant already existed, so the
  gate was a stale wiring restriction, not a missing format.

### Tests

- **Hierarchical DCT `P = 12` coverage.** New single-stage roundtrips for
  the previously-untested 12-bit grayscale (`Gray12Le`) and RGB-class
  (`Gbrp12Le`) hierarchical DCT progressions, plus a hand-built two-stage
  (DHP + EXP ×2 + differential SOF5) 12-bit YUV-class progression that
  exercises the §J.2.1 modulo-2^16 reconstruction at `P = 12`.

### Performance

- **Baseline decode hot path ~1.5× faster** (`baseline_decode/yuv420_256x256_q75`
  Criterion bench: ≈255 µs → ≈170 µs, −33%) with **bit-identical output**
  (full suite green, zero test edits). Two changes:
  - **Huffman fast-lookup table.** `HuffTable::build` now also fills a
    `512`-entry (`FAST_BITS = 9`) table mapping each `9`-bit prefix to
    `(length, symbol)` for every canonical code of length ≤ 9, built from
    the same Annex C length walk that fills the encode table. The decode
    hot path peeks 9 bits and resolves short codes in one load instead of a
    16-iteration bit-by-bit walk; codes longer than 9 bits fall back to the
    canonical `min_code`/`max_code` length walk. The peek is
    marker-non-destructive — it never speculatively consumes a restart
    marker — and only commits a fast hit when the matched code is fully
    backed by real (non-padded) buffered bits, so restart-interval streams
    decode identically.
  - **IDCT short-circuits (exact-rounding).** `idct8x8` adds a DC-only fast
    path (all-AC-zero block → constant fill computed in the same multiply
    order as the two-pass transform) and a per-row all-zero / DC-only skip
    in the row pass. Both rest on `cos(0) = 1` making every `t[0][·]` the
    same f32 and on `x + 0.0` being the exact f32 identity, so the f32
    formulation and its rounding are preserved byte-for-byte.

### Other

- hierarchical-mode (T.81 Annex J) **DCT progression** decode now
  covers **4-component CMYK-class** frames (§K.7.2.1) at `P = 8`. A
  `DHP`-routed DCT progression with four components (`SOF0` / `SOF1` /
  `SOF2` non-differential + `SOF5` differential, every component
  `H = V = 1`) reconstructs each plane modulo 2^16 (§J.2.1) and shapes
  the completed image to packed `Cmyk`, honouring the Adobe APP14
  colour-transform flag identically to the non-hierarchical and
  hierarchical-lossless four-component paths (`transform = 0`
  un-inverts Adobe-CMYK, `transform = 2` YCCK decodes YCbCr → RGB).
  Previously these returned `Unsupported`; `P = 12` four-component
  progressions stay `Unsupported` (no high-bit-depth CMYK
  `PixelFormat`). `tests/hierarchical_dct.rs` adds single-stage and
  two-stage differential CMYK cases.
- hierarchical-mode (T.81 Annex J) **DCT progression** decode now
  covers **3-component YUV-class** frames (§K.7.2.1). A `DHP`-routed
  DCT progression whose non-differential first frame is `SOF0` /
  `SOF1` / `SOF2` with component IDs other than `R`/`G`/`B` (and no
  Adobe APP14 `transform = 0`) is treated as YUV-class: every
  component reconstructs in its own sample space modulo 2^16 (§J.2.1)
  exactly as the RGB-class path does — colour interpretation is
  deferred to display — and the completed image is shaped to planar
  `Yuv444P` (every component `H = V = 1`, `P = 8`). Differential
  `SOF5` refinement stages with `EXP` ×2 upsampling refine each
  Y/Cb/Cr plane independently. Previously these returned
  `Unsupported`. `P = 12` YUV-class progressions stay `Unsupported`
  (no high-bit-depth planar YCbCr `PixelFormat`).
  `tests/hierarchical_dct.rs` adds single-stage `SOF0` / `SOF2` and
  two-stage differential `SOF5` YUV-class cases.

- hierarchical-mode (T.81 Annex J) **spatial lossless progression**
  decode: a `DHP` marker (§B.3.2) before the first frame routes the
  stream to a new hierarchical control loop; the non-differential
  first frame is `SOF3` (lossless Huffman) and each refinement frame
  is `SOF7` (differential lossless Huffman), with `EXP` (§B.3.3) ×2
  bi-linear reference upsampling (§J.1.1.2) and modulo-2^P
  reconstruction (§J.2.1). Differential frames decode with the
  §J.2.3.2 model (difference coded directly, predictor `Ss = 0`).
  Single-component (grayscale, `P ∈ 2..=16`), three-component
  (RGB-class, `P ∈ 2..=16`) and four-component (CMYK-class, `P = 8`,
  Adobe APP14 transform honoured) progressions — every component
  `H = V = 1` — reconstruct bit-exactly with the point transform
  constrained to `Pt = 0`. Subsampled / DCT / arithmetic hierarchical
  variants still return `Unsupported`. `tests/hierarchical.rs` builds
  conformant two-stage single- and multi-component streams by hand
  (including horizontal-only `EXP` expansion) and round-trips them
  bit-exactly.
- SOF11 subsampled three-component (YUV-class) lossless **arithmetic**
  encode + decode (T.81 A.2.3 interleaved-MCU ordering, §H.1.2.3
  per-component statistical model over each component's own padded grid)
  — luma 1×1/2×1/2×2/4×1, planar Yuv444P/Yuv422P/Yuv420P/Yuv411P output;
  new `encoder::encode_lossless_arith_jpeg_yuv` / `_with_opts`
- SOF3 subsampled three-component (YUV-class) lossless encode + decode
  (T.81 A.2.3 interleaved-MCU ordering) — luma 1×1/2×1/2×2/4×1, planar
  Yuv444P/Yuv422P/Yuv420P/Yuv411P output
- typed COM (comment) segments view (T.81 §B.2.4.5) on JpegInfo

## [0.1.8](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.7...v0.1.8) - 2026-06-15

### Other

- JFIF extension APP0 (JFXX) thumbnail view (T.871 §10.2-10.5)
- SOF11 four-component (CMYK-class) lossless arithmetic encode
- SOF11 three-component (RGB-class) lossless arithmetic encode (T.81 §H.1.2.3)
- lossless arithmetic (SOF11) grayscale encode via T.81 §H.1.2.3
- DNL (Define Number of Lines) support for SOF Y = 0 (T.81 §B.2.5)
- progressive arithmetic JPEG (SOF10) via T.81 §G.1.3 scan procedures
- lossless arithmetic JPEG (SOF11) via T.81 §H.1.2.3 statistical model
- skip ICC-fixture inspect test when docs/ absent (CI fix)
- typed APP2 ICC_PROFILE chunks view (T.872 / Annex L) on JpegInfo
- typed Adobe APP14 view (T.872 §6.5.3) on JpegInfo
- typed JFIF APP0 view (T.871 §10.1) on JpegInfo
- drop release-plz.toml — use release-plz defaults across the workspace
- progressive (SOF2) single-component grayscale encode
- decode-free JPEG SOF discriminator + metadata inspector
- baseline (SOF0) packed-Rgb24 lossy encode + decoder RGB tag
- baseline (SOF0) single-component Gray8 lossy encode
- four-component lossless (SOF3, P=8) round trip
- restart-interval-aligned scan splitting for the packetizer
- criterion harness for encode + decode hot paths
- scrub decorative external-implementation attribution
- add arith_decode cargo-fuzz target for SOF9 Q-coder surface
- gate cmyk_roundtrip on the `registry` feature
- promote 4-component CMYK / YCCK helpers to the public API

### Added

- **JFIF extension APP0 (JFXX) inspector view (T.871 §10.2-10.5)** — the
  decode-free inspector now surfaces the JFIF *extension* APP0 segment
  (identifier `"JFXX\0"`) that conformant writers use to carry a
  thumbnail (the JFIF APP0's own inline thumbnail is rarely populated —
  most files emit a JFXX segment instead). A new `JfxxApp0` typed view
  on `JpegInfo::jfxx` reports the thumbnail-storage variant via a
  `JfxxThumbnail` enum exhaustive over the three `extension_code` bytes
  T.871 §10.2 defines: `JpegEncoded { jpeg_len }` (`0x10`, §10.3 — an
  embedded baseline JPEG, length reported without recursion),
  `PaletteRgb { width, height }` (`0x11`, §10.4 — a 768-byte palette +
  one-byte indices), and `Rgb24 { width, height }` (`0x13`, §10.5 —
  packed 24-bit RGB, same layout as the §10.1 inline thumbnail).
  `JfxxThumbnail::extension_code()` recovers the literal byte for
  re-serialisation. A top-level `parse_jfxx_app0(payload) ->
  Result<JfxxApp0>` validator is exported for callers that already hold
  the APP0 payload bytes; it enforces the structural invariants
  (identifier `"JFXX\0"`, defined `extension_code`, non-zero thumbnail
  dimensions for `0x11`/`0x13`, declared body fits the payload) and
  never copies the thumbnail body. `inspect_jpeg` populates the view
  automatically when a JFXX extension APP0 follows the JFIF APP0; the
  extension segment carries no colour-convention signal so it does not
  influence `color_hint` (independent of `jfif`, which keeps reporting
  the leading JFIF segment). Standalone surface — no `registry` feature,
  no `oxideav-core` dep. Eleven new tests cover the three storage
  variants, the short-payload / bad-identifier / reserved-code /
  zero-dimension / body-overflow rejection paths, the JFIF+JFXX
  dual-APP0 inspector aggregation, and the no-JFXX baseline.

- **Lossless arithmetic (SOF11) four-component (CMYK-class) encode (T.81
  Annex H + §H.1.2.3)** — `encoder::encode_lossless_arith_jpeg_cmyk(width,
  height, planes, strides, predictor, adobe_transform)` and its
  `_with_opts(..., restart_interval, point_transform)` companion emit a
  standalone four-component interleaved SOF11 (lossless, arithmetic-coded)
  JPEG at `P = 8`. This is the Q-coder counterpart of the existing Huffman
  `encode_lossless_jpeg_cmyk` and the four-component extension of
  `encode_lossless_arith_jpeg_rgb`: each component is modelled independently
  (§H.1.2) with its own `LosslessStats` area and `L_Context(Da, Db)` /
  `X1_Context(Db)` difference history (§H.1.2.3.2), while a single
  arithmetic-coded segment carries one residual per component per pixel
  position in scan-component order (each component declared `H_i = V_i = 1`).
  The Adobe APP14 colour-transform flag is honoured identically to the
  Huffman CMYK helper — `None` (no APP14, plain CMYK), `Some(0)` (Adobe
  CMYK, samples inverted on the wire), `Some(2)` (Adobe YCCK, K inverted) —
  with the segment emitted before SOF11 so the decoder's existing
  four-component un-inversion / YCCK → CMYK path applies on output. Output
  decodes to packed `PixelFormat::Cmyk` (4 bytes/pixel), bit-exact on the
  no-APP14 / Adobe-CMYK paths for every predictor, the half-modulus
  `Di = 32768` case (§H.1.2.2), non-zero point transforms, and
  restart-interval emission (each `RSTn` boundary flushes the Q-coder,
  cycles `RST0..=RST7` modulo 8, and re-seeds every component's statistical
  model + difference history + predictor to `2^(P − Pt − 1)`, §H.1.1 /
  §H.1.2.3.4). The matching SOF11 four-component decode path already
  existed. Covered by six new round-trips in `tests/lossless_roundtrip.rs`.

- **Lossless arithmetic (SOF11) three-component encode (T.81 Annex H +
  §H.1.2.3)** — `encoder::encode_lossless_arith_jpeg_rgb(width, height,
  planes, strides, precision, predictor)` and its
  `_with_opts(..., restart_interval, point_transform)` companion emit a
  standalone three-component interleaved SOF11 (lossless, arithmetic-coded)
  JPEG. This is the Q-coder counterpart of the existing Huffman
  `encode_lossless_jpeg_rgb` and the multi-component extension of the
  single-component `encode_lossless_arith_jpeg_grayscale`: each component is
  modelled independently (§H.1.2) with its own `LosslessStats` area and its
  own `L_Context(Da, Db)` / `X1_Context(Db)` difference history (§H.1.2.3.2),
  while a single arithmetic-coded entropy segment carries one residual per
  component per pixel position in scan-component order (each component
  declared `H_i = V_i = 1`, so a lossless MCU is one pixel). The Annex H
  Table H.1 predictors `1..=7` are applied per component over that
  component's own `Ra` / `Rb` / `Rc`; no DAC segment is emitted so the
  decoder uses the default conditioning bounds `(L, U) = (0, 1)`
  (§H.1.2.3.3). Output is bit-exact for every precision `P ∈ 2..=16`
  (decode maps `P = 8` → packed `Rgb24`, `P ∈ {10, 12, 14}` → planar
  `Gbrp*Le`, every other `P` → packed `Rgb48Le`), every predictor, the
  half-modulus `Di = 32768` case (§H.1.2.2), non-zero point transforms, and
  restart-interval emission (each `RSTn` boundary flushes the Q-coder,
  byte-aligns, cycles `RST0..=RST7` modulo 8, and re-seeds every component's
  statistical model + difference history + predictor to the scan-origin
  default `2^(P − Pt − 1)`, §H.1.1 / §H.1.2.3.4). The matching SOF11
  multi-component decode path already existed. Covered by six new
  round-trips in `tests/lossless_roundtrip.rs`.

- **Lossless arithmetic (SOF11) grayscale encode (T.81 Annex H + §H.1.2.3)** —
  `encoder::encode_lossless_arith_jpeg_grayscale(width, height, samples,
  stride, precision, predictor)` and its
  `_with_opts(..., restart_interval, point_transform)` companion emit a
  standalone single-component SOF11 (lossless, arithmetic-coded) JPEG.
  The spatial model reuses the Annex H Table H.1 predictors `1..=7` over
  `Ra` / `Rb` / `Rc`, but each prediction difference is coded with the
  Q-coder arithmetic statistical model of §H.1.2.3 (Table H.3 —
  `L_Context(Da, Db)` / `X1_Context(Db)` conditioning over neighbouring
  differences) rather than a Huffman magnitude category. No DAC segment
  is emitted, so the decoder applies the default conditioning bounds
  `(L, U) = (0, 1)` per §H.1.2.3.3. Output is bit-exact for every
  precision `P ∈ 2..=16`, every predictor, the half-modulus
  `Di = 32768` case (§H.1.2.2), non-zero point transforms, and
  restart-interval emission (each `RSTn` boundary flushes the Q-coder,
  byte-aligns, cycles `RST0..=RST7` modulo 8, and re-seeds the
  statistical model + difference history + predictor to the scan-origin
  default `2^(P − Pt − 1)`, §H.1.1 / §H.1.2.3.4). This is the
  encoder-side counterpart to the existing SOF11 decode path and the
  first arithmetic-coded entry point on the encoder side. Covered by
  six new round-trips in `tests/lossless_roundtrip.rs`.

- **DNL (Define Number of Lines) decode support (T.81 §B.2.2 / §B.2.5)** —
  JPEG frames may code the number of lines `Y = 0` in the SOF header, in
  which case the real line count is supplied by a mandatory DNL segment
  (`0xFFDC`) immediately after the first scan. The decoder now performs an
  up-front marker-stream pre-pass (`resolve_dnl_height`) that, when it
  sees `Y = 0`, walks to the first scan, reads `NL` from the following
  DNL segment, and patches the frame height before any scan decoder runs —
  so every path (baseline fast path, sequential / progressive / arithmetic
  accumulators, lossless) decodes at the correct height with no per-path
  changes. A `Y = 0` stream with no following DNL is rejected (the segment
  is mandatory there), as is a malformed DNL carrying `NL = 0`
  (Table B.10 constrains `NL ∈ 1..=65535`). New `parse_dnl` parser entry,
  `markers::DNL` constant, and explicit DNL handling in the main marker
  loop. Covered by `tests/dnl.rs` (YUV 4:4:4 / 4:2:2 / 4:2:0 round-trips,
  a non-MCU-aligned height, plus the two negative cases) and four
  `decoder::dnl_unit_tests` unit tests.
- **Progressive arithmetic JPEG (SOF10) decode** — the SOF2 multi-scan
  spectral-selection / successive-approximation structure with the
  Annex D Q-coder as the entropy layer, per T.81 §G.1.3:
  - DC first scans (`Ss = Se = 0`, `Ah = 0`) reuse the sequential
    §F.1.4.1 DC statistical model on the point-transformed values
    (DC point transform = arithmetic shift right); the decoded
    difference accumulates into the per-component prediction and lands
    left-shifted by `Al` (§G.1.3.1).
  - DC refinement scans (`Ah > 0`) decode one binary decision per
    block with the fixed 0.5 probability estimate (`Qe = 0x5A1D`,
    `MPS = 0`, non-adapting) and OR the bit into the existing DC value
    at bit position `Al`.
  - AC first scans (`Ss > 0`, `Ah = 0`) run the §F.1.4 sequential AC
    procedure with `Kmin = Ss` and the EOB decision meaning
    end-of-*band* (§G.1.3.2); decoded values land left-shifted by
    `Al`. The DAC marker's `Kx` conditioning is honoured (default 5).
  - AC refinement scans (`Ah > 0`) follow the §G.1.3.3 coding model
    (Figures G.10 / G.11) under the Table G.2 statistics layout — a
    new 189-bin `jpeg::arith::AcRefineStats` area with `SE / S0 / SC`
    bins per coefficient index, the end-of-band decision bypassed
    while `K < EOBx` (recovered from the coefficient history), newly
    nonzero coefficients signed by the fixed estimate, and correction
    bits growing existing magnitudes by `2^Al`
    (`jpeg::arith::decode_ac_refine`).
  - Restart intervals re-initialise the coder, the statistics areas
    and the DC predictions at every `RSTn`, in every scan kind.
  - Same frame constraints and output shaping as the Huffman
    progressive (SOF2) path: `P = 8` and `P = 12` (Annex G processes
    4 and 8), 1- and 3-component plus 4-component CMYK / YCCK at
    `P = 8` (Adobe APP14 transform flag honoured), shared coefficient
    accumulator + EOI render.
  - Round-trip tests drive every scan kind from an encoder-side
    mirror of the §G.1.3 procedures (spectral selection only, full
    progression, two successive-approximation levels, interleaved
    4:2:0 DC, restart intervals, DAC `Kx` override, 12-bit, and
    4-component CMYK), comparing the decoded pixels sample-exact
    against a direct IDCT of the source coefficients.
- `SofKind::is_supported_by_decoder` now reports `ProgressiveArith`
  (SOF10) and `LosslessArith` (SOF11) as supported — the SOF11 decode
  path landed previously but the inspector helper had not been
  updated alongside it.
- **Lossless arithmetic JPEG (SOF11) decode** — the Annex H predictor
  coding model with the modulo-2^16 prediction differences
  entropy-coded by the Annex D Q-coder under the T.81 §H.1.2.3
  two-dimensional statistical model. Each binary decision is
  conditioned on the classifications of the differences coded for the
  sample to the left (Da) and the sample in the line above (Db) via
  the 5 × 5 `L_Context(Da, Db)` array of Figure H.2, with the
  magnitude bins selected by `X1_Context(Db)` — 158 statistics bins
  per scan component per §H.1.2.3.2 / Table H.3
  (`jpeg::arith::LosslessStats`). The DAC marker's DC-conditioning
  `(L, U)` bounds are honoured (defaults `(0, 1)` per §H.1.2.3.3;
  small/zero boundary `2^(L−1)` exclusive, small/large boundary `2^U`
  inclusive per F.1.4.4.1.2). Coverage matches the SOF3 Huffman path:
  single-component grayscale and three-component RGB-class at every
  precision `P ∈ 2..=16`, four-component CMYK-class at `P = 8`, all
  Table H.1 predictors, point transform, and restart intervals
  (statistics + conditioning + prediction re-initialised at each RSTn
  per §H.1.2.3.4 / §H.2.1, with the coder re-initialised past the
  marker). Prediction follows §H.1.2.1: origin `2^(P−Pt−1)` at
  scan/interval start, the 1-D horizontal predictor across the first
  line of the scan *and of each restart interval*, `Rb` at the start
  of every other line. The precision-driven output shaping is shared
  with SOF3 via the extracted `shape_lossless_frame` helper, so the
  pixel-format policy is identical (`Gray8` / `Gray10Le` / `Gray12Le`
  / `Gray16Le`, packed `Rgb24` / planar `Gbrp*Le` / packed `Rgb48Le`,
  packed `Cmyk`).
- **Q-coder arithmetic *encoder*** (`jpeg::arith::ArithEncoder`) per
  T.81 Annex D §D.1: Initenc (Figure D.12), Code_MPS / Code_LPS with
  conditional MPS/LPS exchange (Figures D.3 / D.4), Renorm_e
  (Figure D.7), Byte_out with carry resolution, `0xFF` stacking and
  `0xFF 0x00` stuffing (Figures D.8–D.11), and the Flush /
  Clear_final_bits / Discard_final_zeros termination sequence
  (Figures D.13–D.15) — validated byte-exactly against the Annex K.4.1
  256-bit test sequence (the encoder reproduces the spec's listed
  compressed stream, stuffed byte included), plus
  `encode_lossless_diff` / `encode_magnitude` mirrors of the Table H.3
  decision tree used by the SOF11 round-trip tests.
- Eleven new tests: K.4.1 encode reproduction, multi-context
  encode/decode self-consistency, lossless-diff round-trip across
  default + DAC-overridden bounds, Figure H.2 context-base /
  classification checks, and SOF11 decode round-trips (grayscale
  `P = 8` across all seven predictors, grayscale `P = 16` with
  pseudorandom samples through the deep end of the magnitude tree,
  three-component RGB `P = 8`, line-aligned restart intervals,
  DAC `(L = 2, U = 5)` conditioning, non-zero point transform) plus a
  SOF10 still-rejected guard.

- `IccProfileChunks` aggregated view of every APP2 `"ICC_PROFILE\0"`
  marker segment seen in the prefix (T.872 / Annex L of T.871; see
  `docs/image/jpeg/jpeg-fixtures-and-traces.md` §3.11) on
  `JpegInfo::icc_profile`. The summary reports the declared chunk
  `total` (every segment must agree — mismatches drop the dissenting
  chunks), the cumulative `total_payload_len` of profile bytes seen
  across the segments, and the per-segment `(seq_no, payload_len)`
  ordering in source order, plus `is_complete()` returning true when
  the chunks cover every sequence number `1..=total` exactly once. A
  borrowing `IccProfileApp2Chunk<'a>` (`seq_no`, `total`,
  `profile_bytes: &'a [u8]`) plus a new top-level
  `parse_icc_profile_app2(payload) -> Result<IccProfileApp2Chunk<'_>>`
  validator are exported for callers that already hold the APP2 payload
  bytes; the validator enforces the structural invariants (identifier
  equals `"ICC_PROFILE\0"`, payload ≥ 14 bytes, `total ≥ 1`,
  `1 ≤ seq_no ≤ total`) and never allocates or copies the ICC body.
  `inspect_jpeg` populates the summary automatically; APP2 segments
  whose identifier is not `"ICC_PROFILE\0"` (FPXR, IPTC-bearing APP2,
  etc.) are silently ignored and APP2 does not influence `color_hint`
  (the ICC profile is colour-management metadata, separate from the
  YCbCr/RGB mapping signalled by APP0 JFIF / APP14 Adobe). Twelve new
  tests cover the minimal one-chunk success path, body propagation,
  payload-too-short / bad-identifier / `total = 0` / zero-seq /
  seq-above-total rejection, the inspector's aggregation across one
  / three / partial / duplicate / mismatched-total streams, the
  non-ICC APP2 ignore path, the no-APP2 baseline, plus an integration
  test against the docs corpus' `with-icc-profile-embedded` Ghostscript
  sRGB fixture (one chunk of `total_payload_len = 2576`).

- `markers::APP2 = 0xE2` constant, the standard JPEG APPn byte that
  carries the embedded ICC profile (in addition to the existing APP0
  / APP14 constants).

- `AdobeApp14` typed view of the Adobe APP14 marker segment (T.872
  §6.5.3 / Adobe Technical Note 5116 §18) on `JpegInfo::adobe`.
  Carries the raw `dct_encode_version` `u16` (commonly `100`), the
  two encoder-hint flag words `flags_0` and `flags_1`, and an
  `AdobeColorTransform` enum (`Unknown` / `YCbCr` / `Ycck`,
  exhaustive over the spec's three legal `transform` bytes with
  `as_byte()` for re-encoding), plus `is_standard_version()` (true
  for the universally-used `100`) and an `as_color_hint()`
  projection back to the inspector-level `ColorHint` enum. A new
  top-level `parse_adobe_app14(payload) -> Result<AdobeApp14>`
  validator is exported for callers that already hold the APP14
  payload bytes; it enforces the three structural invariants
  (`identifier == "Adobe"`, payload ≥ 12 bytes, `transform ∈
  {0, 1, 2}`) and never allocates. `inspect_jpeg` populates
  `JpegInfo.adobe` automatically when an APP14 carries a structurally
  valid Adobe segment; reserved `transform` bytes leave the typed
  view as `None` but the inspector's coarse `ColorHint` path still
  flips to `AdobeUntransformed` as before, since the colour-hint
  signal is more tolerant by design. Independent of the JFIF view —
  streams with both an APP0 JFIF and an APP14 Adobe populate both
  typed views, and the colour hint continues to prefer Adobe when
  both are present (existing inspector precedence). Eight new tests
  cover the standard-version success path, the encoder-flag bits,
  payload-too-short / bad-identifier / reserved-transform rejection,
  the inspector's reserved-transform tolerance, the JFIF+Adobe
  dual-segment case, and the only-first-segment-wins rule for
  duplicate APP14s.

- `JfifApp0` typed view of the JFIF APP0 marker segment (T.871 §10.1)
  on `JpegInfo::jfif`. Carries the `version_major` / `version_minor`
  bytes, a `JfifUnits` enum (`AspectRatio` / `DotsPerInch` /
  `DotsPerCm`, exhaustive per the spec's "shall be one of" wording
  with `as_byte()` for re-encoding), `h_density` / `v_density`, and
  the `thumbnail_width` / `thumbnail_height` pair, plus
  `has_thumbnail()`, `thumbnail_payload_len()`, `version()`,
  `pixel_aspect_ratio()`, and `h_density_dpi()` / `v_density_dpi()`
  unit-aware accessors that convert `DotsPerCm` to dots-per-inch via
  integer `(d × 254 + 50) / 100` and return `None` for the
  aspect-ratio case where DPI has no meaning. A new top-level
  `parse_jfif_app0(payload) -> Result<JfifApp0>` validator is
  exported for callers that already hold the APP0 payload bytes; it
  enforces the four T.871 §10.1 invariants (`identifier == "JFIF\0"`,
  `units ∈ {0, 1, 2}`, both densities non-zero, trailing
  `3 × Hthumb × Vthumb` bytes fit in the payload) and never
  allocates. `inspect_jpeg` populates `JpegInfo.jfif` automatically
  when the leading APP0 carries valid JFIF; structurally malformed
  JFIF segments still flip the existing `ColorHint::JfifYCbCr` hint
  but leave the typed view as `None` (the magic alone is a sufficient
  colour-convention signal). Nine new tests cover the DPI / DPCM /
  aspect-ratio variants, illegal-units / zero-density / truncated-
  header / bad-identifier / thumbnail-overflow rejection paths, the
  2×2-thumbnail success case, the only-first-segment-wins rule for
  duplicate APP0s, the malformed-but-magic-present hint-still-set
  case, and a JFIF-disjoint Adobe-only stream.

- `encoder::encode_jpeg_progressive_grayscale(width, height, samples,
  stride, quality)` emits a standalone progressive (SOF2)
  single-component grayscale JPEG at 8-bit precision. T.81 §G.1.1
  permits the progressive coding process at every `Nf ∈ 1..=4`; the
  single-component case ships every block's DC and AC coefficients
  across three spectral-selection scans with `(Ss, Se) = (0, 0)` /
  `(1, 5)` / `(6, 63)`, all at `Ah = 0, Al = 0`. The bitstream layout
  is `SOI / JFIF APP0 / DQT (luma) / SOF2 (Nf = 1, H = V = 1, P = 8)
  / DHT (Annex K luma DC + AC) / SOS_DC / scan / SOS_AC_low / scan /
  SOS_AC_high / scan / EOI` — one DQT, one DC + one AC DHT, no chroma
  table, no DRI / `RSTn`. The companion variant
  `encode_jpeg_progressive_grayscale_with_meta(.., meta)` replaces
  the default JFIF APP0 with caller-supplied APP/COM segments
  harvested via [`extract_app_segments`]. The trait-API encoder
  (`MjpegEncoder::send_frame`) now routes `Gray8` input +
  `set_progressive(true)` through the new path; `set_lossless(true)`
  continues to win over progressive (SOF3 lossless takes priority) and
  `set_restart_interval` is ignored on the progressive path (the
  3-component progressive encoder doesn't expose DRI emission either,
  kept consistent so the flag has the same meaning across every
  progressive variant). Six new unit tests cover the SOF2 single-
  component header walker (SOF2 + single DQT + luma DC+AC DHT only +
  exactly three SOS scans at `(0,0)`/`(1,5)`/`(6,63)`), Q=100 ±4 LSB
  near-lossless ceiling, Q=75 ≥30 dB PSNR floor, short-stride and
  short-buffer rejection, and the `_with_meta` APP1 pass-through; one
  new integration test in `tests/roundtrip.rs` covers the trait-API
  routing (SOF2 present, SOF0 + SOF3 absent, round-trip ≥ 20 dB).

- `inspect_jpeg(bytes) -> Result<JpegInfo>` — decode-free typed
  inspector. Walks the JPEG marker prefix (T.81 §B.1) up to the first
  SOS and returns a `JpegInfo` carrying a `SofKind` discriminator
  (Baseline / ExtendedSequential / Progressive / Lossless /
  ExtendedSequentialArith / ProgressiveArith / LosslessArith /
  HierarchicalDct / HierarchicalArith) plus precision / width / height /
  per-component sampling and quant-table selectors, a
  `ChromaSubsampling` discriminator (4:4:4 / 4:2:2 / 4:2:0 / 4:1:1 /
  GrayscaleOnly / Custom) derived from the SOF sampling factors per
  T.81 §A.1.1, a `ColorHint` from the APP0 JFIF (T.871) and APP14
  Adobe (T.872 §6.5.3) tags, and the `restart_interval` from any DRI
  segment before SOS. No entropy decoding, no DCT, no allocation
  proportional to the scan body — the walk is O(prefix-length) and
  stops at the first SOS marker. `SofKind::is_supported_by_decoder` /
  `is_dct` / `is_arithmetic` expose the routing-relevant predicates so
  callers can negotiate fallback without matching every variant by
  hand. Standalone surface — built without the `registry` Cargo
  feature, no `oxideav-core` dep. Exercised by 23 new unit tests in
  `src/jpeg/inspect.rs` covering all SOFn variants + all chroma-
  subsampling classes + APP0/APP14 colour-hint extraction +
  malformed-input rejection (missing SOI, EOI before SOS, SOS before
  SOF, malformed SOF length), plus 8 new integration tests in
  `tests/inspect.rs` that round-trip the inspector against the
  in-tree encoder's baseline / progressive / lossless outputs at
  multiple chroma subsamplings.
- `encoder::encode_jpeg_rgb24(width, height, samples, stride, quality)`
  emits a standalone baseline (SOF0) three-component RGB JPEG at 8-bit
  precision from a packed RGB triple buffer. Components are written with
  IDs `'R' / 'G' / 'B'` (`82 / 71 / 66`), each declared `H = V = 1`, and
  all three bind the single luma quantiser table — the chroma table is
  never emitted. An Adobe APP14 segment with `transform = 0` flags the
  stream as plain R/G/B for conformant decoders. The companion variants
  `encode_jpeg_rgb24_with_opts(.., restart_interval)` and
  `encode_jpeg_rgb24_with_meta(.., restart_interval, meta)` add `DRI +
  RSTn` emission (same `RST0..=RST7` cycling and per-component predictor
  reset the YUV / grayscale paths use, per T.81 §F.1.1.5.2) and APP /
  COM pass-through respectively. The companion baseline decoder now
  detects 3-component RGB via either the Adobe APP14 `transform = 0`
  flag or the `'R'/'G'/'B'` component-id triple and emits a single
  packed `PixelFormat::Rgb24` plane (`stride = width * 3`) instead of
  reinterpreting the planes as YCbCr. The matching `tests/docs_corpus.rs`
  helpers (`infer_pix_fmt` + `flatten_frame`) gain an `Rgb24` branch so
  the `baseline-rgb-32x32` corpus fixture passes its `PsnrFloor`
  threshold without the planar-YUV reinterpretation fallback. The
  registry-side trait API (`MjpegEncoder::send_frame`) accepts
  `PixelFormat::Rgb24` input and routes it through the new baseline RGB
  path; `set_lossless(true)` is ignored for RGB input (lossless mode
  stays grayscale-only). Seven new unit tests cover the encoder shape
  (SOF0 RGB header walker, APP14 transform=0 emission, single DQT, luma
  DC + AC DHT only), Q=100 ±4 LSB near-lossless ceiling, Q=75 ≥30 dB
  PSNR floor, short stride / short buffer rejection, DRI + RSTn
  emission round-trip, and APP1 pass-through (with component-id
  fallback signalling RGB to the decoder). Three new integration tests
  in `tests/roundtrip.rs` cover the trait-API default-quality round
  trip, the lossless-flag-ignored-on-RGB path, and the short-stride
  rejection.
- `encoder::encode_jpeg_grayscale(width, height, samples, stride, quality)`
  emits a standalone baseline (SOF0) single-component grayscale JPEG at
  8-bit precision. The bitstream layout is the usual `SOI / JFIF APP0 /
  DQT (one luma table, scaled by quality) / SOF0 (Nf=1, H=V=1, P=8) /
  DHT (Annex K luma DC + AC) / SOS (Ns=1) / scan / EOI`. The companion
  variants `encode_jpeg_grayscale_with_opts(..., restart_interval)` and
  `encode_jpeg_grayscale_with_meta(..., restart_interval, meta)` add DRI
  + `RSTn` emission (same once-per-`restart_interval`-MCUs scheme the
  YUV baseline path uses, with predictor reset and `RST0..=RST7`
  cycling per T.81 §F.1.1.5.2) and APP/COM pass-through respectively.
  Bitstreams round-trip through the existing SOF0 single-component
  decode path: high quality stays within ±4 LSB on smooth content,
  default quality (75) sits above 30 dB PSNR on synthetic gradients,
  and `Q = 100` collapses to the all-1 luma quantiser so any residual
  error comes from f32 DCT/IDCT rounding alone.
- `MjpegEncoder::send_frame` (registry-side trait API) now accepts
  `PixelFormat::Gray8` without `set_lossless(true)` and routes it to
  the new baseline grayscale path. `set_lossless(true)` keeps the
  bit-exact SOF3 path for the same input. Higher-precision grayscale
  (`Gray10Le` / `Gray12Le` / `Gray16Le`) still requires
  `set_lossless(true)` — the DCT path is 8-bit by spec — and a clear
  `Unsupported` error surfaces when callers forget. Three new
  integration tests in `tests/roundtrip.rs` cover the trait-API
  baseline path (default quality round-trip with PSNR floor), the
  lossless-flag-still-bit-exact path, and the
  high-bit-depth-without-lossless rejection. The existing
  `registry_encoder_gray8_without_lossless_flag_errors` test is
  rewritten as `registry_encoder_gray8_without_lossless_flag_takes_baseline`
  to assert the new SOF0 emission shape, paired with a fresh
  `registry_encoder_gray12_without_lossless_flag_errors` to lock in
  the high-bit-depth rejection contract.

### Changed

- docs: scrub decorative external-implementation attribution from
  `src/encoder.rs` (DEFAULT_QUALITY, `encode_jpeg`, `encode_jpeg_progressive`,
  `encode_jpeg_progressive_sa`), `src/jpeg/quant.rs` (`scale_for_quality`),
  and `src/mjpeg_container.rs` (DEFAULT_FRAME_RATE). Quality-factor scaling
  is described against the Annex K Q=50 base tables; conformant-SOF2 round
  trip phrased neutrally.
- README: paraphrase the residual decorative external-implementation
  attribution from the encoder + progressive sections so the JPEG
  quality-factor scaling and SOF2 round-trip claim match the language used
  in `src/`.

### Added

- `encoder::encode_lossless_jpeg_cmyk(width, height, [c, m, y, k], strides,
  predictor, adobe_transform)` and its
  `encode_lossless_jpeg_cmyk_with_opts(.., restart_interval,
  point_transform)` companion expose a public four-component lossless
  (SOF3) encoder at 8-bit precision. The four planes share one DC Huffman
  table and one predictor selector, all components are declared
  `H_i = V_i = 1` per T.81 §H.1.2, and the Adobe APP14 colour-transform
  flag is honoured identically to the lossy CMYK helpers (`None` → no
  APP14 / plain "regular" CMYK, `Some(0)` → Adobe CMYK with on-the-wire
  inversion, `Some(2)` → Adobe YCCK with K-only on-the-wire inversion).
  Output: a standalone SOF3 JPEG with one interleaved SOS scan.
- Decoder side: SOF3 now accepts a 4-component scan at `P = 8` and the
  shared `decode_lossless_scan` packs the resulting four sample planes
  into a `PixelFormat::Cmyk` `VideoFrame` (4 bytes/pixel `C M Y K`).
  The Adobe APP14 colour transform on the resulting frame is applied
  identically to the existing lossy CMYK render: no APP14 passes the
  four bytes through, transform=0 un-inverts the Adobe-CMYK convention,
  and transform=2 (YCCK) decodes BT.601 YCbCr → RGB → CMY and
  un-inverts K. Wider precisions (`P > 8`) on a 4-component SOF3 are
  rejected with `Error::Unsupported` because the workspace
  `PixelFormat` enum has no high-bit-depth CMYK variant.
- New `lossless_cmyk_*` tests exercise predictor 1..=7 bit-exact
  roundtrip with no APP14, Adobe-CMYK (transform = 0) bit-exact
  roundtrip on a representative predictor sample, the DRI + `RSTn`
  emission path on a width-not-evenly-divided restart interval, the
  point-transform quantisation path (Pt = 2 / output equals input with
  the low Pt bits cleared), and the invalid-predictor + invalid-
  Adobe-transform-byte rejection paths.

- `rtp::packetize_with_opts` + `rtp::PacketizeOpts` add restart-interval
  -aligned scan splitting (opt-in via
  `PacketizeOpts::new(qmode).with_restart_align(true)`) to the RFC 2435
  packetizer. When the source JPEG carries DRI > 0 the aligned path walks
  the entropy-coded scan for `RSTn` boundaries (T.81 §B.1.1.2 byte
  stuffing respected), packs as many complete intervals per fragment as
  the MTU allows, and writes a §3.1.7 Restart Marker header with `F = L
  = 1` plus the index of each fragment's first interval in the 14-bit
  Restart Count (wrapping modulo `0x3FFF`, the value reserved for
  whole-frame reassembly). A single oversize interval returns
  `MjpegError::Unsupported` instead of falling back silently to byte
  boundaries. When the source has no DRI the flag is a no-op and the
  output equals `rtp::packetize(jpeg, max_payload, qmode)`. New tests
  cover the interval walker (3-interval whole-scan walk + 0xFF-stuffed
  intra-interval byte), the tight-MTU one-interval-per-packet path, the
  loose-MTU multiple-intervals-per-packet path, the no-DRI fallthrough,
  the oversize-interval rejection, the qtable-header carriage on the
  first fragment, and a round-trip through `JpegDepacketizer` that
  shows the reassembled scan preserves every source `RSTn` position.

- New `benches/codec.rs` Criterion harness (`cargo bench -p oxideav-mjpeg
  --bench codec`) measures the baseline SOF0 encode (4:2:0 256x256 q75,
  4:4:4 64x64 q75), baseline SOF0 decode (4:2:0 256x256 q75 through
  the `Decoder` trait), progressive SOF2 encode (4:2:0 64x64 q75), and
  SOF3 lossless grayscale encode with predictors 1 (Ra) and 4
  (Ra + Rb − Rc) at 256x256. Every fixture is built deterministically
  in-bench from an xorshift32 seed plus a low-amplitude triangle-wave
  gradient (so the entropy coder sees realistic run-length patterns
  rather than degenerate random-noise worst cases) — no committed
  payload files, no `docs/` reads, no third-party library calls. Pinned
  to `criterion = "0.5"` to match the existing cross-codec
  bench fleet (flac / tta / tiff / magicyuv / huffyuv / pcx / qoi).

- New `arith_decode` cargo-fuzz target wraps fuzz-supplied bytes in a
  minimal SOF9 (extended-sequential arithmetic-coded) JPEG envelope so
  the `src/jpeg/arith.rs` Q-coder (`ArithDecoder::new` / `Initdec` /
  `Renorm_d` / `Byte_in` / `decode_dc_diff` / `decode_ac` /
  `decode_magnitude`) and the `decode_arith_scan` per-component
  statistics + restart bookkeeping execute on every iteration. A
  fuzz-driven control nibble varies component count (1 vs 3), optional
  DAC conditioning, optional DRI (restart interval = 1 MCU), the
  luma sampling factor (4:4:4 vs 4:2:2), and the image dimension
  (8..=64 px square). Bar is "no panic", same as the existing six
  robustness targets in `fuzz/fuzz_targets/`.

## [0.1.7](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.6...v0.1.7) - 2026-05-30

### Other

- 4-component CMYK / YCCK progressive (SOF2) decode
- 12-bit precision progressive (SOF2 P=12) decode
- encoder docstring: refresh stale "P=8 only" note for lossless RGB
- lossless (SOF3) three-component decode at every P in 2..=16
- rustfmt — split InBand q if-else across lines
- fuzz packetizer + close five wire-length panic surfaces
- add rtp_depacketize cargo-fuzz target for RFC 2435 surface
- gate fixture corpus on Tier::Exact + Tier::PsnrFloor
- fix i32 overflow in dequantise when Pq=1 (16-bit quantiser)
- 12-bit 4:2:2 (Yuv422P12Le) + 4:4:4 (Yuv444P12Le) YUV
- add decode robustness target + fix seven panic surfaces
- cache static-Q in-band quantization tables across frames (RFC 2435 §4.2)
- add RFC 2435 RTP/JPEG packetizer (encode side)
- add RFC 2435 RTP/JPEG depacketizer
- lossless encoder: restart markers + non-zero point transform
- rewrite library-citation comments to remove external-library references
- lossless (SOF3) three-component encoder + decoder
- lossless (SOF3) grayscale encoder: P=2..=16 + all 7 predictors
- add multi-frame demuxer with seek_to + marker-aware scanner
- compare libjpeg cross-decode in YUV space, not RGB

### Added

- Public 4-component CMYK / YCCK encoder API. The two
  back-end entry points landed for the round-186 CMYK decoder tests —
  `encode_jpeg_cmyk_1111` (baseline SOF0) and
  `encode_jpeg_progressive_cmyk_1111` (SOF2) — were `pub(crate)` and
  gated behind `#[cfg(test)]`, so the production surface only allowed
  CMYK input through the *decode* side. They are now `pub` and
  always-on, joined by two packed-buffer convenience wrappers that
  accept the same `[C, M, Y, K]` interleaved layout (4 bytes per pixel,
  `stride` bytes per row) the decoder produces:
  - `encoder::encode_jpeg_cmyk(width, height, packed, stride, quality,
    adobe_transform)` — baseline SOF0 path.
  - `encoder::encode_jpeg_cmyk_progressive(width, height, packed,
    stride, quality, adobe_transform)` — SOF2 path with the 9-segment
    spectral-selection-only scan decomposition (1 interleaved DC scan
    + 2 per-component AC bands `[1..=5]` then `[6..=63]` for each of
    the four components, `Ah = Al = 0`).

  The `adobe_transform: Option<u8>` argument carries the Adobe APP14
  colour-transform marker: `None` writes no APP14 segment (plain
  "regular" CMYK); `Some(0)` selects Adobe CMYK and inverts every
  sample on the wire; `Some(2)` selects Adobe YCCK, interpreting the
  packed input as `[Y, Cb, Cr, K]` and inverting only the K plane
  (the decoder un-does both transforms on output). Any other `Some(t)`
  is rejected with `Error::InvalidData` since the decoder only
  round-trips `0` and `2`.

  The `MjpegEncoder` trait-API path now accepts
  `PixelFormat::Cmyk` input as well. A new
  `MjpegEncoder::set_adobe_transform(Option<u8>)` knob configures the
  APP14 marker (defaults to `None`); `set_progressive(true)` switches
  the CMYK path from SOF0 to SOF2. The plane stride must be at least
  `width * 4` (the decoder's output stride); shorter strides are
  rejected with a clear `Error::InvalidData`.

  A new `tests/cmyk_roundtrip.rs` integration suite (14 tests) drives
  each combination of `{baseline, progressive} × {None, Some(0)} ×
  {packed wrapper, planar back-end, trait API}` through encode→decode
  and asserts per-component PSNR ≥ 30 dB at Q = 90 — the same
  tolerance the internal `decoder::cmyk_tests` suite enforces, so the
  public-API surface inherits the same correctness floor as the
  previously test-only back-end paths. Error paths (short stride,
  short buffer, invalid Adobe transform on both the free-function and
  trait-API surfaces) are also covered.

- 4-component (CMYK / Adobe YCCK) progressive (SOF2 with `P = 8`)
  decode. T.81 §G.1.1 permits the progressive coding process at every
  component-count the spec admits (`Nf ∈ 1..=4`), but the decoder was
  previously rejecting `SOF2` with `Nf = 4` even though every
  downstream stage already supported the geometry:
  `decode_progressive_scan` is component-count agnostic (interleaved
  DC walks every SOS component, AC scans are always non-interleaved
  per the spec), `init_coef_buffers` already sizes for up to 4
  components, and `render_from_coefs` already produces a packed
  `PixelFormat::Cmyk` plane for `Nf = 4` honouring the Adobe APP14
  colour-transform flag (plain CMYK, Adobe-inverted CMYK at
  transform=0, YCCK at transform=2). The SOF2 4-component path
  therefore lights up by removing the `Nf > 3` rejection; the
  `Nf = 4 & P = 12` combination is still rejected with
  `Error::Unsupported` because the workspace `PixelFormat` enum
  carries no 12-bit CMYK variant.

  A new test-only encoder helper `encode_jpeg_progressive_cmyk_1111`
  emits a 4-component SOF2 progressive JPEG at `P = 8` with the same
  spectral-selection-only scan decomposition the existing
  three-component progressive YUV helpers use: one interleaved DC
  scan (`Ss = Se = 0, Ah = Al = 0`) followed by per-component AC
  bands `[1..=5]` then `[6..=63]` for each of the four components
  (1 + 4 + 4 = 9 SOS segments total). Each component is declared
  `H_i = V_i = 1` so the MCU equals one data unit per component;
  component 1 binds quant table 0 (`luma_q`), components 2/3/4 share
  quant table 1 (`chroma_q`), mirroring the baseline
  `encode_jpeg_cmyk_1111` policy. The helper accepts the same
  `adobe_transform: Option<u8>` parameter as the baseline path
  (`None` → no APP14, `Some(0)` → Adobe CMYK inverted-on-wire,
  `Some(2)` → Adobe YCCK with K-inversion).

  Three new tests under `decoder::cmyk_tests`
  (`cmyk_progressive_plain_roundtrip`,
  `cmyk_progressive_adobe_inverted_roundtrip`,
  `ycck_progressive_k_plane_matches`) drive each transform variant
  through the helper and decode it back, asserting per-component
  PSNR ≥ 30 dB at Q = 90 (same tolerance as the baseline tests they
  mirror). A fourth test (`cmyk_progressive_p12_rejected`) hand-
  crafts a minimal SOF2 segment with `P = 12, Nf = 4` and confirms
  the parser still rejects the unsupported combo with
  `Error::Unsupported` before any scan is read.

- 12-bit precision progressive (SOF2 with `P = 12`) decode. T.81 §G.1.1
  permits the progressive coding process at precision 8 or 12, but the
  decoder previously rejected `SOF2` at `P = 12` with `Error::Unsupported`
  even though `init_coef_buffers` already allocated 12-bit-shaped
  coefficient accumulator planes and `render_from_coefs` already routed
  `P = 12` to the dedicated `render_from_coefs_12bit` path (level shift
  2048, clamp `[0, 4095]`, 16-bit-LE output planes). The progressive
  scan path itself (`decode_progressive_scan` + `prog_decode_dc` /
  `prog_decode_ac_first` / `prog_decode_ac_refine`) operates entirely on
  `i32` coefficient planes, so the increased DC/AC residual magnitude
  range at `P = 12` fits without numeric changes. The `BitReader::get_bits`
  24-bit ceiling accommodates the wider DC categories (up to 15) and AC
  magnitudes (up to 14) the spec admits at `P = 12`.

  Output shape matches the sequential `P = 12` path:
  - Grayscale → `Gray12Le` (one 16-bit-LE plane, low 12 bits carry the
    sample).
  - Three-component YUV at 4:4:4 → `Yuv444P12Le`.
  - Three-component YUV at 4:2:2 → `Yuv422P12Le`.
  - Three-component YUV at 4:2:0 → `Yuv420P12Le`.
  Non-2x luma sampling factors at `P = 12` continue to be rejected with
  `Error::Unsupported` (no `PixelFormat` enum entry for, e.g., 4:1:1 at
  12-bit).

  A new test-only encoder helper `encode_yuv_jpeg_progressive_12bit`
  emits a three-component SOF2 progressive JPEG at `P = 12` with the
  spectral-selection-only scan decomposition (interleaved DC pass +
  Y/Cb/Cr AC bands `[1..=5]` then `[6..=63]`, `Ah = Al = 0`), reusing
  the same Annex K Huffman tables and `DEFAULT_LUMA_Q50` /
  `DEFAULT_CHROMA_Q50` quant tables as the existing 12-bit baseline
  helper `encode_yuv_jpeg_12bit`. Three new tests under
  `decoder::precision_12_tests` (`yuv444_12bit_progressive_roundtrip`,
  `yuv422_12bit_progressive_roundtrip`, `yuv420_12bit_progressive_roundtrip`)
  drive a smooth gradient through the helper and decode it back,
  asserting per-sample closeness against the originals (`diff < 24`,
  same tolerance as the existing baseline 12-bit YUV roundtrip tests).

- High-bit-depth lossless (SOF3) three-component decode. Previously the
  decoder accepted SOF3 RGB-class scans only at `P = 8` (output:
  packed `Rgb24`); decoding at higher precisions raised
  `Error::Unsupported`. The decoder now covers every precision in
  `2..=16` for three-component lossless, with output shape selected by
  precision:
  - `P = 8`      → packed `Rgb24` (one plane, 3 bytes/pixel) —
    unchanged.
  - `P = 10`     → planar `Gbrp10Le` (3 planes, 16-bit LE per sample,
    low 10 bits carry the sample).
  - `P = 12`     → planar `Gbrp12Le`.
  - `P = 14`     → planar `Gbrp14Le`.
  - any other `P` in `2..=16` (i.e. 2..=7, 9, 11, 13, 15, 16)
                 → packed `Rgb48Le` (one plane, 6 bytes/pixel; samples
    narrower than 16 bits sit in the low bits of each 16-bit word).
  Per-component buffer ordering is preserved end-to-end: planes pass
  through encoder → decoder in the same SOS scan order (mirroring the
  existing colour-agnostic `Rgb24` behaviour), so a caller that wants
  canonical `Gbrp*Le` G-B-R layout passes its G, B, R planes to the
  encoder in that order. Roundtrip bit-exactness verified by five new
  integration tests in `tests/lossless_roundtrip.rs`:
  `lossless_rgb_10bit_every_predictor_planar_gbrp10` (every Annex H
  predictor 1..=7), `lossless_rgb_12bit_predictor_4_planar_gbrp12`,
  `lossless_rgb_14bit_predictor_7_planar_gbrp14`,
  `lossless_rgb_16bit_predictor_1_packed_rgb48`, and
  `lossless_rgb_odd_precision_9_widens_to_rgb48`. The previous
  `lossless_rgb_rejects_higher_precision_decode` test (which asserted
  the `Error::Unsupported` for P > 8) is removed in the same commit
  per the workspace "rewrite, don't `#[ignore]`" guardrail.
- `MjpegPixelFormat` (standalone API) gains `Rgb48Le`, `Gbrp10Le`,
  `Gbrp12Le`, and `Gbrp14Le` variants, with bidirectional
  `From<MjpegPixelFormat> for oxideav_core::PixelFormat` / reverse
  mapping in `registry.rs` so the registry-side `CodecParameters`
  surface accepts and produces them.
- `fuzz/fuzz_targets/rtp_packetize.rs`: cargo-fuzz harness covering
  the RFC 2435 RTP/JPEG packetizer (`oxideav_mjpeg::rtp::packetize`).
  Drives arbitrary bytes (≤ 16 KiB) through the encode-side JPEG
  segment walker (`fn parse_jpeg`), which indexes into the input by
  the big-endian length field of each SOI / SOF / DQT / DRI / SOS /
  catch-all segment. The harness samples both `QMode::Quality(1..=99)`
  and `QMode::InBand(128..=255)` (and the rejection paths outside
  those ranges) and a range of `max_payload` MTUs so the
  header-room rejection and the fragment-split loop both run on
  every iteration. Contract: no panic, slice OOB, debug-build
  integer overflow, or infinite loop from a zero-length segment.
  Successful returns are shape-checked: first fragment offset 0,
  marker bit set on the final packet, no payload exceeds the
  caller's `max_payload`. This is now the seventh fuzz harness in
  `fuzz/` alongside `decode`, `jpeg_self_roundtrip`,
  `jpeg_progressive_self_roundtrip`, `libjpeg_encode_oxideav_decode`,
  `oxideav_encode_libjpeg_decode`, and `rtp_depacketize`. Last
  local 15 s baseline (debug binary, no sanitizer instrumentation):
  21 819 067 runs, 0 crashes; the daily reusable fuzz workflow runs
  the release-instrumented build with proper coverage and pulls the
  new harness in automatically via `fuzz/Cargo.toml` auto-discovery.

- `fuzz/fuzz_targets/rtp_depacketize.rs`: cargo-fuzz harness covering
  the RFC 2435 RTP/JPEG depacketizer (`oxideav_mjpeg::rtp`). Feeds
  arbitrary bytes through `parse_main_header`, `parse_restart_header`,
  and `JpegDepacketizer::push` — the latter as a sequence of
  synthetic "packets" so the §3.1.2 fragment-offset reassembly
  buffer, the §3.1.7 Restart Marker header parser, the §3.1.8
  Quantization Table header parser, the §4.2 static-Q table cache,
  the marker-bit close path, and the `reset()` cache-retention
  invariant are all exercised on every iteration. Contract: no
  panic, slice OOB, debug-build integer overflow, or buffer
  allocation the input couldn't plausibly back. Assembled frames
  (when the marker bit closes a frame) are asserted to begin with
  SOI and end with EOI; their interior bytes are not validated
  (round-trip correctness is owned by the unit tests in
  `src/rtp.rs`). This is now the sixth fuzz harness in `fuzz/`
  alongside `decode`, `jpeg_self_roundtrip`,
  `jpeg_progressive_self_roundtrip`,
  `libjpeg_encode_oxideav_decode`, and
  `oxideav_encode_libjpeg_decode`.
- `tests/docs_corpus.rs`: the fixture-corpus harness now gates on
  numerical floors instead of merely reporting. Two new `Tier` variants:
  - `Tier::Exact` asserts every sample matches the reference. Five
    fixtures land here today — `tiny-baseline-1x1`,
    `baseline-grayscale-32x32`, `lossless-1986-mode`,
    `arithmetic-coded` (SOF9 Q-coder Decode path), and
    `baseline-yuv411-32x32` — all already at 100 % exact.
  - `Tier::PsnrFloor { db, exact_pct }` asserts both `total.psnr >= db`
    and `total.match_pct() >= exact_pct`. Eleven lossy fixtures land here
    with floors set ~0.5–2 dB below the observed PSNR and ~1–2 pp
    below the observed exact-sample percentage; tight enough to catch
    a real regression, loose enough to absorb normal floating-point
    jitter.
  Both new tiers fail CI on a regression rather than silently
  degrading the corpus baseline. `ReportOnly` and `Ignored` remain for
  forward-flexibility but are unused at present.
- 12-bit precision decoder: 4:2:2 (`Yuv422P12Le`) and 4:4:4 (`Yuv444P12Le`)
  chroma sampling, alongside the previously-supported 4:2:0
  (`Yuv420P12Le`). All three formats run through the shared
  `render_from_coefs_12bit` path with the spec's `P=12` level shift of
  `2^(P-1) = 2048` and a `[0, 4095]` output clamp (T.81 §A.3.1). The
  decoder accepts any sequential 12-bit JPEG (SOF0/SOF1) declaring
  three components with `Cb`/`Cr` at `H=V=1` and luma at `(1,1)`,
  `(2,1)`, or `(2,2)`; non-2x luma sampling at 12-bit (e.g. 4:1:1)
  still returns `Error::Unsupported`. `MjpegPixelFormat::Yuv422P12Le`
  and `MjpegPixelFormat::Yuv444P12Le` join the standalone enum with
  `From` conversions against `oxideav_core::PixelFormat` in both
  directions. New roundtrip tests in `decoder::precision_12_tests`
  cover all three sampling factors plus the 4:1:1-rejection contract.
- `encoder::encode_yuv_jpeg_12bit` (test-only crate helper): emits a
  standalone three-component SOF1 JPEG at `P=12` for any sampling
  factor in `{(1,1), (2,1), (2,2), (4,1)}`. Reuses the Annex K luma /
  chroma Huffman tables (callers must keep per-block DC/AC categories
  ≤ 11). Drives the decoder-side roundtrip tests; not exposed in the
  public API.
- `fuzz/fuzz_targets/decode.rs`: cargo-fuzz robustness target that drives
  arbitrary bytes (capped at 64 KiB) through the public `Decoder` trait
  (`make_decoder` → `send_packet` → `receive_frame`). The contract is
  "no panic": any malformed input must yield `Err(_)` rather than an
  unwrap, slice-OOB, integer overflow, or unbounded `Vec::with_capacity`
  / `vec![0; n]` allocation. 60 000 runs reach coverage 1 830 / 6 667
  without a crash. The harness is registered as a fifth bin in
  `fuzz/Cargo.toml` alongside the existing round-trip / cross-decode
  targets, so the daily reusable fuzz workflow's auto-discovery picks
  it up without further wiring.

### Fixed

- **RTP/JPEG packetize parser panic surfaces** in `fn parse_jpeg`
  (`oxideav_mjpeg::rtp`):
  - **SOF0/SOF1 `len < 2`** previously underflowed `len - 2` in the
    payload bounds calculation (`body + len - 2 > jpeg.len()`); the
    check now refuses `len < 8` (the SOF fixed-header minimum, T.81
    §B.2.2) up-front before any subtraction.
  - **SOF0/SOF1 with `Nf = 3`** but a declared length too short to
    carry the three 3-byte component records (`8 + 3 * Nf = 17`)
    previously indexed `jpeg[body + 13]` past the segment end. A
    new `len < 8 + 3 * nc` check rejects the truncated header before
    the component-records read.
  - **DQT `len < 2`** previously underflowed `len - 2` when computing
    the table-body slice end; explicit `len < 2` guard added.
  - **SOS `len < 2`** previously yielded a `scan_start = pos + len`
    underflow (and the subsequent `&jpeg[scan_start..scan_end]` slice
    panic inside `packetize`). Bounds-checked.
  - **Catch-all length-prefixed segment with `len == 0`** (any
    unsupported marker — APPn, COM, DHT, …) previously caused
    `pos += 0`, an infinite loop. The arm now requires `len >= 2`
    (the segment must at least carry its own length field) and
    refuses any `pos + len > jpeg.len()`. Five regression tests
    cover the SOF length/component, DQT, SOS, and APP0 cases.

- **Decoder dequantise i32 overflow** (`render_from_coefs` ×3 sites): when a
  DQT carries `Pq = 1` (16-bit precision, T.81 §B.2.4.1) the quant value can
  be up to 65535, and a coefficient at the high end of the DCT range
  (progressive `Al`-shifted, or accumulated DPCM DC) can multiply past
  `i32::MAX`. The 8-bit, 12-bit, and progressive render paths now perform the
  dequantise multiplication in `f32` directly — the IDCT input is `f32`
  either way, and `f32` carries the product well past 24 bits of mantissa
  without overflow. Fuzz-found regression (`crash-ee0cdd45`); replaying the
  artifact through the patched `decode` target now completes in 0 ms.

- Decoder panic surfaces uncovered during fuzz harness bring-up:
  - **SOS `Tdj` / `Taj` selectors** outside `0..=3` no longer panic
    indexing the 4-wide `dc_huff` / `ac_huff` / `arith_dc` / `arith_ac`
    arrays; a new `validate_sos` rejects them as `Error::Invalid`
    before scan dispatch.
  - **SOF `Tq` selectors** outside `0..=3` no longer panic indexing
    `state.quant`; a new `validate_sof` rejects them up-front.
  - **SOS `Ns = 0` / `Ns > 4`** rejected by `validate_sos` (an empty
    component list otherwise produced an empty `prev_dc` whose first
    index panicked).
  - **SOF `Nf = 0` / `Nf > 4`** and **`Hi/Vi` outside `1..=4`**
    rejected by `validate_sof` (zero sampling factors previously hit
    `unwrap_or(1)` fallbacks before downstream MCU arithmetic divided
    by them).
  - **Repeated SOF segments** in a single JPEG now return
    `Error::Invalid("JPEG: multiple SOF segments")` rather than
    overwriting `state.sof` while a stale `coef_buf` allocated against
    the prior SOF stayed live — the geometry mismatch would later
    OOB the per-block accumulator.
  - **SOF pixel-budget DoS**: `Wt × Ht × Nf > 64 Mpx` rejected as
    `Error::Unsupported("SOF: pixel budget exceeded")`. A 16-byte SOF
    segment could previously request `~17 GiB` of per-component output
    buffers.
  - **`BitReader::get_bits(n)` underflow**: a Huffman-decoded SSSS of
    `0` was a `>> 32` UB on `u32` (debug-panic, release-wrap);
    `n > 24` underflowed the `24 - self.nbits` shift in the refill
    loop. Both bounds are now checked: `n == 0` short-circuits to
    `Ok(0)`, `n > 24` returns `Error::Invalid`.
  - **Lossless SSSS > 16**: Annex H Table H.2 limits SSSS to `0..=16`,
    but a crafted DHT can deliver any byte; the lossless scan decoder
    now rejects out-of-range SSSS rather than calling `get_bits(s)`
    with a value the `extend` / shift machinery has no defined
    behaviour for.

- `rtp::JpegDepacketizer`: cross-frame in-band quantization-table caching
  (RFC 2435 §4.2). For a *static* Q value (128..=254) the sender may carry the
  Quantization Table header once and then omit the tables (`Length = 0`) on
  subsequent frames; the depacketizer now caches the tables per Q value and
  reuses them when a later frame's header is empty, so a multi-frame static-Q
  stream decodes past the first frame. A `Length = 0` frame with no cached
  tables for that Q (e.g. a receiver that joined mid-stream) still returns
  `Unsupported`, matching the §4.2 startup caveat. Q = 255 is dynamic and never
  populates the cache (the spec forbids depending on a previous frame's tables
  for Q = 255). `reset()` clears the in-progress reassembly buffer but retains
  the table cache; `new()` starts fully fresh. Five tests cover cache reuse,
  the no-prior-cache error, per-Q keying, the Q = 255 non-caching rule, and
  cache survival across `reset()`.

- `rtp` module: RFC 2435 RTP/JPEG **packetization** (the encode-side inverse
  of the depacketizer). `rtp::packetize(jpeg, max_payload, qmode)` parses a
  complete baseline (SOF0/SOF1) three-component YUV JPEG, strips the frame and
  scan headers, and fragments the entropy-coded scan into `rtp::JpegPacket`
  RTP/JPEG payloads. Luma sampling `2x1` maps to the well-known type 0 (4:2:2)
  and `2x2` to type 1 (4:2:0); a DRI segment promotes the type to 64/65 and
  emits the §3.1.7 Restart Marker header (whole-frame reassembly, F=L=1,
  count=0x3FFF). `rtp::QMode` selects table carriage: `Quality(1..=99)` puts an
  IJG-quality Q value in the Q field (receiver regenerates Annex K tables), or
  `InBand(128..=255)` carries the JPEG's own two DQT tables in a §3.1.8
  Quantization Table header on the first fragment (offset 0). Fragments are
  byte-contiguous; the first has fragment offset 0, the last has
  `JpegPacket::marker == true` (caller sets the RTP marker bit). The caller
  still owns RTP transport (12-byte fixed header, sequence numbers, 90 kHz
  timestamp). Progressive/lossless/grayscale/CMYK, non-2:x luma sampling, and
  16-bit DQT return `Unsupported` — RTP/JPEG has no well-known type for them.
  Tests cover header layout, type 0/1 selection, restart-bit promotion, scan
  fragmentation, the unsupported-input rejections, a structural
  packetize→depacketize scan round trip, and end-to-end
  encode→packetize→depacketize→decode for both the in-band and Q-field paths.
- `rtp` module: RFC 2435 RTP/JPEG depacketization. `rtp::JpegDepacketizer`
  reassembles fragmented RTP/JPEG payloads (keyed on the §3.1.2 Fragment
  Offset, so misordered intra-frame delivery is tolerated) and
  reconstructs the absent SOI / DQT / SOF0 / DHT / [DRI] / SOS / EOI
  marker segments into a complete JPEG interchange stream the existing
  decoder consumes directly. Covers the well-known fixed type mappings
  0/64 (4:2:2, `H=2 V=1` luma) and 1/65 (4:2:0, `H=2 V=2` luma) with the
  three-component YUV interleaved scan (§4.1). Quantization tables are
  recovered from the Q field via the Independent JPEG Group scale formula
  over Annex K.1 / K.2 for `Q ∈ 1..=99` (§4.2), or read in-band from the
  §3.1.8 Quantization Table header for `Q ∈ 128..=255` (8- and 16-bit
  precision, the latter saturated to the emitted 8-bit DQT). Types
  64..=127 consume the §3.1.7 Restart Marker header and emit a DRI
  segment with the carried interval. Annex K typical Huffman tables are
  written for the abbreviated-format scan. The standalone helpers
  `rtp::parse_main_header` / `rtp::parse_restart_header` expose the wire
  header layout (`MainHeader` / `RestartHeader`). End-to-end tests encode
  a frame, strip it to an RTP/JPEG payload (both Q-field and in-band-table
  paths), depacketize, and decode the result back to a valid frame.
  Out-of-band table negotiation (Q ≥ 128 with no in-band tables) and the
  non-well-known dynamic types 128..=255 return `Unsupported`. RTP
  transport framing (the 12-byte RTP fixed header, sequence ordering)
  stays the caller's responsibility.
- `encoder::encode_lossless_jpeg_grayscale_with_opts(width, height,
  samples, stride, precision, predictor, restart_interval,
  point_transform)` and `encoder::encode_lossless_jpeg_rgb_with_opts(...)`:
  public lossless (SOF3) encoder variants that emit DRI + `RST0..=RST7`
  every `restart_interval` MCUs (cycling modulo 8 per T.81 §F.1.1.5.2)
  and honour a non-zero `point_transform` (`Pt`, the SOS `Al` nibble).
  On every restart boundary the encoder byte-aligns the stream and
  re-seeds every component's predictor history to the per-component
  origin `2^(P − Pt − 1)` per T.81 §H.1.2.1; with `Pt > 0` every input
  sample is right-shifted by `Pt` before prediction, and the decoder
  side reconstructs `(sample >> Pt) << Pt`. Bit-exact roundtrips at
  every supported predictor / restart interval / Pt combination across
  the grayscale 2..=16-bit precisions and the 8-bit three-component
  path. The default-options entry points
  `encode_lossless_jpeg_grayscale` / `encode_lossless_jpeg_rgb` are
  unchanged (now thin wrappers passing `restart_interval = 0`,
  `point_transform = 0`).
- `encoder::encode_lossless_jpeg_rgb(width, height, [r, g, b], strides,
  precision, predictor)`: public three-component (RGB-class) lossless
  JPEG (SOF3) encoder. Emits a standalone SOF3 stream with one
  interleaved SOS scan, each component declared `H_i = V_i = 1` per
  T.81 §H.1.2 (lossless data unit is one sample, so the natural MCU is
  one residual per component at each pixel position). Each component
  is modeled with its own independent predictor buffer (per H.1.2:
  "each component in the scan is modeled independently, using
  predictions derived from neighbouring samples of that component").
  Supports every precision `P ∈ 2..=16` and every Annex H Table H.1
  predictor `1..=7`. Bit-exact roundtrip at `P = 8` against the
  packed `Rgb24` decoder output.
- SOF3 lossless decoder: accept three-component interleaved scans at
  `P = 8` and emit packed `PixelFormat::Rgb24`. Per-component sample
  buffers track independent predictor history; restart markers reset
  every component's predictor together. Four-component CMYK-class
  lossless and non-unit sampling factors stay rejected with
  `Unsupported`.
- `MjpegPixelFormat::Rgb24` (8-bit packed R-G-B) added to the
  standalone-build pixel-format enum, with `From` conversions in both
  directions against `oxideav_core::PixelFormat::Rgb24`.
- `encoder::encode_lossless_jpeg_grayscale(width, height, samples,
  stride, precision, predictor)`: public single-component grayscale
  lossless JPEG (SOF3) encoder. Supports every precision `P ∈ 2..=16`
  and every Annex H Table H.1 predictor `1..=7`. Output is bit-exact —
  the existing SOF3 grayscale decoder recovers every sample verbatim,
  including the special SSSS=16 / Di=32768 half-modulus case (T.81
  §H.1.2.2). Uses a single canonical wide-symbol DC Huffman table
  (`STD_DC_LOSSLESS_*`) that is Kraft-complete over symbols 0..=16, so
  the same table is valid at every supported precision without
  per-image tuning.
- `MjpegEncoder::set_lossless(bool)` /
  `MjpegEncoder::set_lossless_predictor(u8)` on the registry-side
  encoder. With `set_lossless(true)` the trait-API encoder accepts
  `Gray8` / `Gray10Le` / `Gray12Le` / `Gray16Le` `VideoFrame` input
  and dispatches to the lossless path; without the flag, grayscale
  input is rejected with a clear error so the historical YUV-only
  contract stays explicit.
- Raw Motion-JPEG container demuxer (`mjpeg-raw`, owns the `.mjpeg` /
  `.mjpg` extensions). One packet per JPEG frame in the stream, marker-
  aware boundary scanner (T.81 §B.1.1.2 / §B.1.1.4) that honours
  length-prefixed segment bodies — APP1 thumbnails, COM segments, etc.
  cannot false-trigger an SOI / EOI match. Default time base is `1/25`
  (frame `i` carries `pts = i`); callers that know the real rate can
  post-process the emitted `StreamInfo::time_base`.
- `Demuxer::seek_to(stream_index, pts)` on the raw MJPEG demuxer.
  Lazy `(pts, byte_offset)` index pushed every 5 frames (anchor at
  frame 0 seeded at open time); binary-search-then-linear-scan to the
  exact target frame. Past-end targets clamp to the last frame and
  surface `Error::Eof` from the following `next_packet`. Integration
  tests in `tests/seek.rs` cover zero-reset, mid-stream seek, past-end
  clamp, byte-stuffed `FF D8` false-positives, and byte-for-byte
  parity with a baseline drain.

## [0.1.6](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.5...v0.1.6) - 2026-05-06

### Other

- drop stale REGISTRARS / with_all_features intra-doc links
- drop dead `linkme` dep
- re-export __oxideav_entry from registry sub-module
- add SA progressive + metadata pass-through API
- auto-register via oxideav_core::register! macro (linkme distributed slice)

### Added

- `encode_jpeg_progressive_sa` / `encode_jpeg_progressive_sa_with_meta`: full
  successive-approximation (SA) progressive JPEG encoder using a 1-bit point
  transform (`Al=1` initial, `Ah=1,Al=0` refinement). Produces 14 SOS scans
  (1 DC initial + 6 AC initial + 1 DC refine + 6 AC refine) that round-trip
  through ffmpeg, libjpeg, and ImageMagick with PSNR ≥ 40 dB relative to the
  source. Implements T.81 §G.1.2.3 AC refinement with correction bits
  interleaved inline during the decoder's zero-history walk.
- `encode_jpeg_with_meta` / `encode_jpeg_progressive_with_meta`: variants of
  the baseline and spectral-selection progressive encoders that accept a `meta`
  byte slice of pre-serialised APP0-APP15 and COM segments to embed verbatim,
  replacing the default JFIF APP0 marker.
- `extract_app_segments(jpeg: &[u8]) -> Vec<u8>`: walks a JPEG byte stream and
  returns a contiguous buffer of all APP (0xFF 0xEn) and COM (0xFF 0xFE)
  segment bytes, ready to pass as `meta` to the `*_with_meta` encoder family.

## [0.1.5](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.4...v0.1.5) - 2026-05-05

### Other

- unify entry point on register(&mut RuntimeContext) ([#502](https://github.com/OxideAV/oxideav-mjpeg/pull/502))

## [0.1.4](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.3...v0.1.4) - 2026-05-04

### Fixed

- *(clippy)* drop unused Decoder import + div_ceil + doc lints

### Other

- cargo fmt: collapse import + match-arm wrap in registry.rs
- add default-on `registry` cargo feature for standalone-friendly builds
- end-to-end cross-codec roundtrip via libturbojpeg

### Added

- Default-on `registry` Cargo feature gates the `oxideav-core`
  dependency, the `Decoder` / `Encoder` trait implementations, the
  still-image JPEG container demuxer / muxer / probe, and the
  `register_codecs` / `register` / `register_containers` entry points.
  Image-library consumers can now depend on `oxideav-mjpeg` with
  `default-features = false` and skip the `oxideav-core` dep tree
  entirely; the standalone path exposes `decoder::decode_jpeg` and the
  `encoder::encode_jpeg_*` family plus crate-local `MjpegFrame` /
  `MjpegPlane` / `MjpegPixelFormat` / `MjpegError` types built only on
  `std`.
- Inline `ci-standalone` CI job verifies `cargo build --lib
  --no-default-features` and `cargo test --no-default-features` stay
  green on every change.

## [0.1.3](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.2...v0.1.3) - 2026-05-03

### Other

- allow dead Tier::Ignored variant
- drop no-op u32 mask + replace MSRV-1.87 is_multiple_of
- cargo-fuzz harness with libjpeg-turbo cross-decode oracle
- drop unused loop binding in K.4 test
- align QE_TABLE comments to column 28 to satisfy rustfmt
- fmt QE_TABLE column alignment to single-space
- add SOF9 arithmetic-coded JPEG entropy decoder
- cargo fmt rustfmt 1.95 if-expression wrap
- fancy chroma upsampling + green-channel rounding fix
- emit Yuv411P for JPEG 4:1:1 sampling (luma 4x1)
- cargo fmt: collapse single-line panic! in tests/docs_corpus.rs
- wire docs/image/jpeg/ fixture corpus into integration suite

## [0.1.2](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.1...v0.1.2) - 2026-05-03

### Other

- drop unused PixelFormat imports + ignore unused let-else binds
- cargo fmt: collapse double-blank lines after let-else (tests/)
- replace never-match regex with semver_check = false
- disable semver_check to prevent 0.2 bump
- migrate to centralized OxideAV/.github reusable workflows
- adopt slim VideoFrame shape
- pin release-plz to patch-only bumps

## [0.1.1](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.1.0...v0.1.1) - 2026-04-25

### Other

- drop oxideav-codec/oxideav-container shims, import from oxideav-core
- add progressive (SOF2) encoder
- bump usage example to oxideav-mjpeg = "0.1"
- drop Cargo.lock — this crate is a library
- release v0.0.4

## [0.1.0](https://github.com/OxideAV/oxideav-mjpeg/compare/v0.0.3...v0.1.0) - 2026-04-19

### Other

- set version to 0.1.0
- bump oxideav-container dep to 0.1
- bump to oxideav-core 0.1.2
- decode SOF3 lossless grayscale JPEGs
- decode 12-bit precision sequential JPEGs
- decode 4-component CMYK / Adobe YCCK JPEGs
- support non-interleaved baseline/extended-sequential scans
- bump oxideav-core / oxideav-codec dep examples to "0.1"
- bump to oxideav-core 0.1.1 + codec 0.1.1
- migrate register() to CodecInfo builder
- bump oxideav-core + oxideav-codec deps to "0.1"
- thread &dyn CodecResolver through open()
- claim AVI FourCCs via oxideav-codec CodecTag registry
- emit DRI + RSTn restart markers in encoder
- drop dead branch in encoder `category`
- decode SOF1 (extended sequential), refresh docs
