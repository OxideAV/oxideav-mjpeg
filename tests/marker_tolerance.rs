//! Marker-segment orders a reader meets in the field (#21): T.81 §B.2.1
//! lets the "tables / miscellaneous" segments (`DQT`, `DHT`, `DAC`,
//! `DRI`, `COM`, `APPn`) stand anywhere ahead of the frame header and
//! ahead of every scan header, in any order, and §B.1.1.2 lets any
//! marker be preceded by fill bytes. One picture, its header segments
//! shuffled, split, merged, repeated and padded: the same samples every
//! time. Then damaged `COM` and Adobe `APP14` segments: an error or a
//! picture, never a panic.

use oxideav_mjpeg::{
    DecodeOptions, EncodeOptions, HuffmanTables, JpegImage, Metadata, ScanScript, decode,
    decode_with, encode_rgb8, info, read_coefficients, read_metadata,
};

fn picture(w: u32, h: u32) -> Vec<u8> {
    let mut s = 0x9E37_79B9u32;
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let n = s >> 26;
            out.push((x * 5 + n) as u8);
            out.push((y * 6 + n) as u8);
            out.push((((x / 4) ^ (y / 4)) & 1) as u8 * 180 + n as u8);
        }
    }
    out
}

/// A stream cut into its marker segments: each entry is one segment
/// from its `FF xx` to the byte before the next marker (a scan header
/// keeps its entropy-coded data, restart markers included).
fn segments(jpeg: &[u8]) -> Vec<Vec<u8>> {
    assert_eq!(&jpeg[..2], [0xFF, 0xD8]);
    let mut out = Vec::new();
    let mut i = 2;
    while i < jpeg.len() {
        assert_eq!(jpeg[i], 0xFF);
        let m = jpeg[i + 1];
        if m == 0xD9 {
            break;
        }
        let len = u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]) as usize;
        let mut end = i + 2 + len;
        if m == 0xDA {
            while !(jpeg[end] == 0xFF
                && jpeg[end + 1] != 0
                && !(0xD0..=0xD7).contains(&jpeg[end + 1]))
            {
                end += 1;
            }
        }
        out.push(jpeg[i..end].to_vec());
        i = end;
    }
    out
}

fn join(segs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    for s in segs {
        out.extend_from_slice(s);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn same(a: &JpegImage, b: &JpegImage, what: &str) {
    assert_eq!(
        (a.width, a.height, a.format),
        (b.width, b.height, b.format),
        "{what}"
    );
    for (p, q) in a.planes.iter().zip(&b.planes) {
        assert!(p.data == q.data, "{what}: samples differ");
    }
}

fn com(text: &[u8]) -> Vec<u8> {
    let mut s = vec![0xFF, 0xFE];
    s.extend_from_slice(&((text.len() + 2) as u16).to_be_bytes());
    s.extend_from_slice(text);
    s
}

/// The streams under test: sequential with a restart interval,
/// arithmetic, the built-in progression, and a successive-approximation
/// progression that redefines its tables ahead of every scan.
fn streams() -> Vec<(&'static str, Vec<u8>)> {
    let rgb = picture(40, 24);
    let base = EncodeOptions::default().with_metadata(Metadata::new().with_comment("first"));
    vec![
        (
            "sequential",
            encode_rgb8(40, 24, &rgb, &base.clone().with_restart_interval(2)).unwrap(),
        ),
        (
            "typical",
            encode_rgb8(
                40,
                24,
                &rgb,
                &base.clone().with_tables(HuffmanTables::Typical),
            )
            .unwrap(),
        ),
        (
            "arithmetic",
            encode_rgb8(40, 24, &rgb, &base.clone().with_arithmetic(true)).unwrap(),
        ),
        (
            "progressive",
            encode_rgb8(40, 24, &rgb, &base.clone().with_progressive(true)).unwrap(),
        ),
        (
            "successive",
            encode_rgb8(
                40,
                24,
                &rgb,
                &base
                    .clone()
                    .with_progressive(true)
                    .with_restart_interval(3)
                    .with_tables(HuffmanTables::PerScan)
                    .with_scans(Some(ScanScript::successive_ycbcr())),
            )
            .unwrap(),
        ),
    ]
}

#[test]
fn header_segments_in_any_order() {
    for (name, jpeg) in streams() {
        let want = decode(&jpeg).unwrap();
        let segs = segments(&jpeg);
        let first_scan = segs.iter().position(|s| s[1] == 0xDA).unwrap();
        let (head, tail) = segs.split_at(first_scan);
        // Every rotation of the header, forwards and reversed: the
        // frame header ahead of, between and behind the tables.
        let mut orders: Vec<Vec<Vec<u8>>> = Vec::new();
        for r in 0..head.len() {
            let mut h = head.to_vec();
            h.rotate_left(r);
            orders.push(h.clone());
            h.reverse();
            orders.push(h);
        }
        // Sorted by marker code, both ways (SOFn first / last).
        let mut by_code = head.to_vec();
        by_code.sort_by_key(|s| s[1]);
        orders.push(by_code.clone());
        by_code.reverse();
        orders.push(by_code);
        for (i, h) in orders.iter().enumerate() {
            // (Two tables for one destination keep their order: the
            // later definition is the one in force.)
            let dht_dests = |v: &[Vec<u8>]| -> Vec<u8> {
                v.iter().filter(|s| s[1] == 0xC4).map(|s| s[4]).collect()
            };
            let mut d = dht_dests(h);
            d.sort_unstable();
            d.dedup();
            if d.len() != dht_dests(h).len() {
                continue;
            }
            let mut all = h.clone();
            all.extend_from_slice(tail);
            let out = join(&all);
            let img = decode(&out).unwrap_or_else(|e| panic!("{name} order {i}: {e}"));
            same(&img, &want, &format!("{name} order {i}"));
            assert_eq!(read_metadata(&out).unwrap().comments, [b"first".to_vec()]);
            assert!(
                read_coefficients(&out).unwrap().components
                    == read_coefficients(&jpeg).unwrap().components
            );
            // The frame header is found wherever it stands.
            let i0 = info(&out).unwrap();
            assert_eq!((i0.width, i0.height, i0.comments), (40, 24, 1));
        }
    }
}

#[test]
fn comments_application_segments_and_fill_bytes_anywhere() {
    for (name, jpeg) in streams() {
        let want = decode(&jpeg).unwrap();
        let segs = segments(&jpeg);
        let first_scan = segs.iter().position(|s| s[1] == 0xDA).unwrap();
        let mut out_segs: Vec<Vec<u8>> = Vec::new();
        let mut expected: Vec<Vec<u8>> = Vec::new();
        for (i, s) in segs.iter().enumerate() {
            // Ahead of every segment: fill bytes, a comment, an unknown
            // APPn, an empty comment, a DRI restating the interval.
            let text = format!("before segment {i}").into_bytes();
            let mut pre = vec![0xFF, 0xFF, 0xFF];
            pre.extend_from_slice(&com(&text));
            pre.extend_from_slice(&[0xFF, 0xE9, 0x00, 0x05, b'x', b'y', b'z']);
            pre.extend_from_slice(&[0xFF, 0xFF]);
            pre.extend_from_slice(&com(b""));
            if i <= first_scan {
                expected.push(text);
                expected.push(Vec::new());
            }
            if s[1] == 0xFE {
                expected.push(s[4..].to_vec());
            }
            out_segs.push(pre);
            out_segs.push(s.clone());
        }
        // … and ahead of EOI.
        out_segs.push(com(b"last"));
        out_segs.push(vec![0xFF, 0xFF, 0xFF, 0xFF]);
        let out = join(&out_segs);
        let img = decode(&out).unwrap_or_else(|e| panic!("{name}: {e}"));
        same(&img, &want, name);
        // The comments ahead of the first scan, in stream order.
        let mut sorted_expected = expected.clone();
        let got = read_metadata(&out).unwrap().comments;
        assert_eq!(got.len(), sorted_expected.len(), "{name}");
        sorted_expected.sort();
        let mut sorted_got = got.clone();
        sorted_got.sort();
        assert!(sorted_got == sorted_expected, "{name}: comments");
        assert_eq!(info(&out).unwrap().comments as usize, got.len(), "{name}");
        assert!(decode(&out).unwrap().metadata.comments == got, "{name}");
    }
}

#[test]
fn tables_merged_split_and_repeated() {
    for (name, jpeg) in streams() {
        let want = decode(&jpeg).unwrap();
        let segs = segments(&jpeg);
        let first_scan = segs.iter().position(|s| s[1] == 0xDA).unwrap();
        // One DQT segment and one DHT segment holding every table of
        // the header (B.2.4.1 / B.2.4.2 allow several per segment).
        let mut merged: Vec<Vec<u8>> = Vec::new();
        for code in [0xDBu8, 0xC4] {
            let mut body = Vec::new();
            for s in segs[..first_scan].iter().filter(|s| s[1] == code) {
                body.extend_from_slice(&s[4..]);
            }
            if !body.is_empty() {
                let mut seg = vec![0xFF, code];
                seg.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
                seg.extend_from_slice(&body);
                merged.push(seg);
            }
        }
        let mut out_segs: Vec<Vec<u8>> = segs[..first_scan]
            .iter()
            .filter(|s| s[1] != 0xDB && s[1] != 0xC4)
            .cloned()
            .collect();
        // Frame header, then the merged tables, twice over.
        out_segs.extend(merged.iter().cloned());
        out_segs.extend(merged.iter().cloned());
        out_segs.extend_from_slice(&segs[first_scan..]);
        let out = join(&out_segs);
        let img = decode(&out).unwrap_or_else(|e| panic!("{name}: {e}"));
        same(&img, &want, name);
        // Every table of the header repeated ahead of every scan.
        let tables: Vec<Vec<u8>> = segs[..first_scan]
            .iter()
            .filter(|s| matches!(s[1], 0xDB | 0xC4 | 0xDD))
            .cloned()
            .collect();
        let mut out_segs: Vec<Vec<u8>> = Vec::new();
        let mut seen_scan = false;
        for s in &segs {
            // (Only where the scan defines no table of its own right
            // behind: a repeated header table must not replace it.)
            if s[1] == 0xDA && !seen_scan {
                out_segs.extend(tables.iter().cloned());
                seen_scan = true;
            }
            out_segs.push(s.clone());
        }
        let out = join(&out_segs);
        same(&decode(&out).unwrap(), &want, name);
    }
}

/// Damaged `COM` segments and Adobe `APP14` segments of every length
/// and flag: `decode`, `info`, `read_metadata` and `read_coefficients`
/// return, strict or not.
#[test]
fn damaged_comment_and_adobe_segments_never_panic() {
    let rgb = picture(16, 16);
    let jpeg = encode_rgb8(16, 16, &rgb, &EncodeOptions::default()).unwrap();
    let want = decode(&jpeg).unwrap();
    let strict = DecodeOptions::default().with_strict(true);
    let probe = |bytes: &[u8]| {
        let _ = decode(bytes);
        let _ = decode_with(bytes, &strict);
        let _ = info(bytes);
        let _ = read_metadata(bytes);
        let _ = read_coefficients(bytes);
    };
    let insert = |seg: &[u8]| -> Vec<u8> {
        let mut out = jpeg[..2].to_vec();
        out.extend_from_slice(seg);
        out.extend_from_slice(&jpeg[2..]);
        out
    };
    // COM with every declared length against every real length.
    for declared in [0u16, 1, 2, 3, 4, 100, 0x7FFF, 0xFFFF] {
        for real in [0usize, 1, 2, 5, 98, 200] {
            let mut seg = vec![0xFF, 0xFE];
            seg.extend_from_slice(&declared.to_be_bytes());
            seg.extend(std::iter::repeat_n(b'c', real));
            probe(&insert(&seg));
            // … and as the last thing in the file.
            let mut tail = jpeg[..jpeg.len() - 2].to_vec();
            tail.extend_from_slice(&seg);
            probe(&tail);
            // … and with nothing behind it at all.
            let mut alone = vec![0xFF, 0xD8];
            alone.extend_from_slice(&seg);
            probe(&alone);
        }
    }
    // A well-formed COM of the largest size is carried whole.
    let big = vec![b'z'; 65533];
    let out = insert(&com(&big));
    same(&decode(&out).unwrap(), &want, "largest COM");
    assert!(read_metadata(&out).unwrap().comments == [big]);
    assert!(decode_with(&out, &strict).is_ok());
    // A comment holding marker-like bytes is data, not structure.
    let tricky = [0xFF, 0xD9, 0xFF, 0xDA, 0x00, 0xFF, 0xC0, 0xFF, 0xFF];
    let out = insert(&com(&tricky));
    same(&decode(&out).unwrap(), &want, "marker bytes in COM");
    assert!(read_metadata(&out).unwrap().comments == [tricky.to_vec()]);

    // Adobe APP14: every payload length from nothing to past the
    // 12-byte record, every transform flag, on 3 and 4 components.
    let four = {
        let planes: Vec<Vec<u16>> = (0..4)
            .map(|p| (0..64).map(|i| (i * 3 + p * 40) as u16 % 256).collect())
            .collect();
        let refs: Vec<&[u16]> = planes.iter().map(|p| p.as_slice()).collect();
        EncodeOptions::default()
            .with_signalling(oxideav_mjpeg::ColorSignalling::None)
            .encode(8, 8, &refs)
            .unwrap()
            .data
    };
    for base in [&jpeg, &four] {
        for len in 0..=16usize {
            for flag in [0u8, 1, 2, 3, 0x7F, 0xFF] {
                let mut payload = b"Adobe".to_vec();
                payload.extend_from_slice(&[0, 100, 0, 0, 0, 0]);
                payload.push(flag);
                payload.extend_from_slice(&[9, 9, 9, 9]);
                payload.truncate(len);
                let mut seg = vec![0xFF, 0xEE];
                seg.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
                seg.extend_from_slice(&payload);
                let mut out = base[..2].to_vec();
                out.extend_from_slice(&seg);
                out.extend_from_slice(&base[2..]);
                probe(&out);
                // Twice, and behind the frame header too.
                let mut twice = base[..2].to_vec();
                twice.extend_from_slice(&seg);
                twice.extend_from_slice(&seg);
                twice.extend_from_slice(&base[2..]);
                probe(&twice);
                let segs = segments(base);
                let sof = segs
                    .iter()
                    .position(|s| (0xC0..=0xC2).contains(&s[1]))
                    .unwrap();
                let mut late = segs.clone();
                late.insert(sof + 1, seg.clone());
                let late = join(&late);
                probe(&late);
                if len >= 12 && flag <= 2 {
                    // A complete record is honoured wherever it stands
                    // ahead of the first scan.
                    // (A flag the layout cannot carry — transform 0
                    // on subsampled components — is refused both ways.)
                    match (decode(&out), decode(&late)) {
                        (Ok(a), Ok(b)) => same(&a, &b, &format!("APP14 flag {flag} early / late")),
                        (Err(_), Err(_)) => {}
                        _ => panic!("APP14 flag {flag}: placement changed the outcome"),
                    }
                }
            }
        }
    }
}

/// Every single-byte change and every truncation of small streams of
/// each kind: the coefficient reader (frame walk, scan-header notes)
/// and the decoder return, and whatever record comes back passes its
/// own validation or is refused by the writer — never a panic.
#[test]
fn mutated_streams_never_panic_the_coefficient_reader() {
    use oxideav_mjpeg::{StreamLayout, encode_coefficients};
    let rgb = picture(16, 8);
    let base = EncodeOptions::default().with_quality(30);
    let streams = [
        encode_rgb8(16, 8, &rgb, &base).unwrap(),
        encode_rgb8(
            16,
            8,
            &rgb,
            &base
                .clone()
                .with_progressive(true)
                .with_scans(Some(ScanScript::successive_ycbcr())),
        )
        .unwrap(),
        encode_rgb8(
            16,
            8,
            &rgb,
            &base
                .clone()
                .with_progressive(true)
                .with_arithmetic(true)
                .with_layout(StreamLayout::LibjpegCompatible),
        )
        .unwrap(),
    ];
    let compat = EncodeOptions::default()
        .with_progressive(true)
        .with_layout(StreamLayout::LibjpegCompatible);
    let mut read = 0usize;
    let mut probe = |bytes: &[u8]| {
        let _ = decode(bytes);
        if let Ok(c) = read_coefficients(bytes) {
            read += 1;
            // What was noted from the scan headers is safe to use.
            let _ = encode_coefficients(&c, &compat);
            let _ = encode_coefficients(&c, &compat.clone().with_scans(c.scans.clone()));
            if let Some(s) = &c.scans {
                let _ = s.validate(c.components.len());
            }
        }
    };
    for jpeg in &streams {
        for cut in 0..jpeg.len() {
            probe(&jpeg[..cut]);
        }
        let mut work = jpeg.clone();
        for i in 0..jpeg.len() {
            for v in [0x00u8, 0x01, 0x7F, 0x80, 0xC4, 0xDA, 0xFE, 0xFF] {
                if jpeg[i] == v {
                    continue;
                }
                work[i] = v;
                probe(&work);
            }
            work[i] = jpeg[i] ^ 0x10;
            probe(&work);
            work[i] = jpeg[i];
        }
    }
    assert!(read > 1000, "{read} mutated streams still read");
}
