//! Scan scripts of the progressive process (#21): `ScanScript` /
//! `ScanSpec`, successive approximation under Huffman and arithmetic
//! coding (T.81 §G.1.2 / §G.1.3), end-of-band runs and tables fitted
//! scan by scan.
//!
//! Every stream written here is read back to the coefficients it was
//! written from; when `djpeg` is installed it also decodes them to the
//! samples of the sequential stream of the same coefficients.

use oxideav_mjpeg::{
    ChromaSubsampling, CoefficientComponent, DecodeOptions, EncodeOptions, HuffmanTables,
    JpegCoefficients, JpegProcess, Quantisation, ScanScript, ScanSpec, decode, decode_with,
    encode_coefficients, encode_rgb8, read_coefficients,
};

fn picture(w: u32, h: u32, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let n = (s >> 24) as i32 / 5;
            out.push(((x * 255 / w) as i32 + n).clamp(0, 255) as u8);
            out.push(((y * 255 / h) as i32 + n / 2).clamp(0, 255) as u8);
            out.push(((((x / 5) ^ (y / 7)) & 1) as i32 * 200 + n).clamp(0, 255) as u8);
        }
    }
    out
}

/// Records over whole MCUs (so every block is coded by every scan
/// layout): pictures at several samplings and qualities, a grey one, a
/// four-component one and levels at the edge of the range.
fn records() -> Vec<(String, JpegCoefficients)> {
    let mut v = Vec::new();
    for (chroma, name) in [
        (ChromaSubsampling::Yuv444, "444"),
        (ChromaSubsampling::Yuv422, "422"),
        (ChromaSubsampling::Yuv420, "420"),
        (ChromaSubsampling::Yuv411, "411"),
        (ChromaSubsampling::GrayscaleOnly, "grey"),
    ] {
        for q in [12u8, 75, 100] {
            let o = EncodeOptions::default()
                .with_quality(q)
                .with_chroma(chroma)
                .with_quantisation(Quantisation::Nearest);
            let jpg = encode_rgb8(64, 48, &picture(64, 48, q as u32 * 7 + 1), &o).unwrap();
            v.push((format!("{name} q{q}"), read_coefficients(&jpg).unwrap()));
        }
    }
    // Extremes: the largest levels an 8-bit frame holds, dense blocks,
    // empty blocks, isolated last coefficients.
    let mut s = 0x1234_5678u32;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    let mut blocks = vec![[0i32; 64]; 6 * 5];
    for (i, b) in blocks.iter_mut().enumerate() {
        match i % 6 {
            0 => {}
            1 => b
                .iter_mut()
                .for_each(|c| *c = (next() % 2047) as i32 - 1023),
            2 => {
                b[0] = -2047;
                b[63] = 1023;
            }
            3 => b.iter_mut().for_each(|c| *c = (next() % 5) as i32 - 2),
            4 => b
                .iter_mut()
                .for_each(|c| *c = if next() % 9 == 0 { 1 } else { 0 }),
            _ => b
                .iter_mut()
                .skip(1)
                .for_each(|c| *c = (next() % 3) as i32 * 2 - 2),
        }
    }
    let extreme = JpegCoefficients::new(48, 40, 8)
        .with_quant_table(0, [1; 64])
        .with_component(CoefficientComponent::new(1, 1, 1, 0).with_blocks(blocks.clone()));
    v.push(("extreme".into(), extreme));
    let mut four = JpegCoefficients::new(48, 40, 8).with_quant_table(0, [3; 64]);
    for id in 1..=4u8 {
        let mut b = blocks.clone();
        b.rotate_left(id as usize);
        four = four.with_component(CoefficientComponent::new(id, 1, 1, 0).with_blocks(b));
    }
    v.push(("four".into(), four));
    // 12-bit: levels beyond the 8-bit range.
    let wide: Vec<[i32; 64]> = blocks
        .iter()
        .map(|b| std::array::from_fn(|k| b[k] * if k == 0 { 8 } else { 16 }))
        .collect();
    let deep = JpegCoefficients::new(48, 40, 12)
        .with_quant_table(0, [1; 64])
        .with_component(CoefficientComponent::new(1, 1, 1, 0).with_blocks(wide));
    v.push(("deep".into(), deep));
    v
}

/// Scripts for `n` components: the presets and two unusual ones.
fn scripts(n: usize) -> Vec<(&'static str, ScanScript)> {
    let all: Vec<u8> = (0..n as u8).collect();
    let mut v = vec![
        ("spectral", ScanScript::spectral(n)),
        ("successive", ScanScript::successive(n)),
    ];
    if n == 3 {
        v.push(("successive_ycbcr", ScanScript::successive_ycbcr()));
    }
    // DC component by component, three bits of approximation, bands of
    // one coefficient, bands out of zig-zag order.
    let mut deep = Vec::new();
    for &c in &all {
        deep.push(ScanSpec::dc(&[c], 0, 3));
    }
    for &c in &all {
        deep.push(ScanSpec::ac(c, 40, 63, 0, 3));
        deep.push(ScanSpec::ac(c, 1, 1, 0, 3));
        deep.push(ScanSpec::ac(c, 2, 39, 0, 2));
    }
    for bit in [2u8, 1, 0] {
        deep.push(ScanSpec::dc(&all, bit + 1, bit));
        for &c in &all {
            deep.push(ScanSpec::ac(c, 1, 1, bit + 1, bit));
            deep.push(ScanSpec::ac(c, 40, 63, bit + 1, bit));
            if bit < 2 {
                deep.push(ScanSpec::ac(c, 2, 39, bit + 1, bit));
            }
        }
    }
    v.push(("deep", ScanScript::new(deep)));
    // No approximation at all, one band per coefficient group, DC of a
    // subset of the components interleaved.
    let mut flat = Vec::new();
    if n > 1 {
        flat.push(ScanSpec::dc(&all[..n - 1], 0, 0));
        flat.push(ScanSpec::dc(&all[n - 1..], 0, 0));
    } else {
        flat.push(ScanSpec::dc(&all, 0, 0));
    }
    for &c in all.iter().rev() {
        flat.push(ScanSpec::ac(c, 1, 63, 0, 0));
    }
    v.push(("flat", ScanScript::new(flat)));
    v
}

fn codings() -> Vec<(&'static str, EncodeOptions)> {
    let p = EncodeOptions::default().with_progressive(true);
    vec![
        ("typical", p.clone().with_tables(HuffmanTables::Typical)),
        ("optimal", p.clone().with_tables(HuffmanTables::Optimal)),
        ("per_scan", p.clone().with_tables(HuffmanTables::PerScan)),
        ("arithmetic", p.clone().with_arithmetic(true)),
    ]
}

#[test]
fn every_script_carries_the_coefficients_exactly() {
    let mut streams = 0;
    for (name, coefs) in records() {
        let n = coefs.components.len();
        for (sname, script) in scripts(n) {
            script
                .validate(n)
                .unwrap_or_else(|e| panic!("{sname}: {e}"));
            for (cname, coding) in codings() {
                // (The typical tables stop at the categories of 8-bit
                // pictures; these two records go past them.)
                if cname == "typical" && (name == "extreme" || name == "four") {
                    continue;
                }
                for restart in [0u16, 1, 7] {
                    let o = coding
                        .clone()
                        .with_scans(Some(script.clone()))
                        .with_restart_interval(restart);
                    let tag = format!("{name} {sname} {cname} ri{restart}");
                    let out =
                        encode_coefficients(&coefs, &o).unwrap_or_else(|e| panic!("{tag}: {e}"));
                    let back = read_coefficients(&out).unwrap_or_else(|e| panic!("{tag}: {e}"));
                    assert!(back.components == coefs.components, "{tag}: coefficients");
                    assert!(
                        back.scans.as_ref() == Some(&script),
                        "{tag}: script read back"
                    );
                    streams += 1;
                }
            }
        }
    }
    assert!(streams > 900, "{streams}");
}

/// The picture a scripted stream decodes to is the picture of the
/// sequential stream — whole-picture decoder, any worker count, and the
/// reduced-size decode.
#[test]
fn scripted_streams_decode_to_the_sequential_picture() {
    for (name, coefs) in records() {
        if coefs.components.len() == 4 || coefs.precision > 8 {
            continue;
        }
        let seq = encode_coefficients(&coefs, &EncodeOptions::default()).unwrap();
        let want = decode(&seq).unwrap();
        let n = coefs.components.len();
        for (sname, script) in scripts(n) {
            for (cname, coding) in codings() {
                if cname == "typical" && name == "extreme" {
                    continue;
                }
                let o = coding
                    .with_scans(Some(script.clone()))
                    .with_restart_interval(5);
                let out = encode_coefficients(&coefs, &o).unwrap();
                for threads in [1usize, 3] {
                    let img =
                        decode_with(&out, &DecodeOptions::default().with_threads(threads)).unwrap();
                    assert_eq!(img.format, want.format, "{name} {sname} {cname}");
                    for (a, b) in img.planes.iter().zip(&want.planes) {
                        assert!(a.data == b.data, "{name} {sname} {cname} threads {threads}");
                    }
                }
            }
        }
    }
}

/// Pixels in: a script changes the scans, not the levels.
#[test]
fn pixel_encodes_follow_the_script() {
    let (w, h) = (320u32, 240u32);
    let rgb = picture(w, h, 99);
    let base = EncodeOptions::default().with_quality(85);
    let seq = read_coefficients(&encode_rgb8(w, h, &rgb, &base).unwrap()).unwrap();
    let mut sizes = Vec::new();
    for (sname, script) in scripts(3) {
        for (cname, coding) in codings() {
            let o = coding.with_quality(85).with_scans(Some(script.clone()));
            let out = encode_rgb8(w, h, &rgb, &o).unwrap();
            let back = read_coefficients(&out).unwrap();
            assert!(back.components == seq.components, "{sname} {cname}");
            sizes.push((sname, cname, out.len()));
        }
    }
    let size = |s: &str, c: &str| sizes.iter().find(|x| x.0 == s && x.1 == c).unwrap().2;
    // Tables fitted to each scan never lose to one table per destination.
    for s in ["spectral", "successive", "successive_ycbcr", "deep"] {
        eprintln!(
            "{s}: typical {} optimal {} per_scan {} arithmetic {}",
            size(s, "typical"),
            size(s, "optimal"),
            size(s, "per_scan"),
            size(s, "arithmetic")
        );
        assert!(size(s, "per_scan") <= size(s, "optimal"), "{s}");
    }
    // A script is ignored by the other processes.
    let o = base.clone().with_scans(Some(ScanScript::successive(3)));
    assert!(encode_rgb8(w, h, &rgb, &o).unwrap() == encode_rgb8(w, h, &rgb, &base).unwrap());
    // Without a script the progressive process writes what it always
    // wrote: 1 + 2 scans per component, no approximation.
    let plain = encode_rgb8(w, h, &rgb, &base.clone().with_progressive(true)).unwrap();
    let c = read_coefficients(&plain).unwrap();
    assert_eq!(c.scans, Some(ScanScript::spectral(3)));
    // … and the same script by name adds the end-of-band runs.
    let named = base
        .clone()
        .with_progressive(true)
        .with_scans(Some(ScanScript::spectral(3)));
    assert!(encode_rgb8(w, h, &rgb, &named).unwrap().len() <= plain.len());
}

/// What a script must satisfy (T.81 §G.1.1.1), and what it is refused
/// for.
#[test]
fn hostile_scripts_are_refused() {
    for n in 1..=4 {
        ScanScript::spectral(n).validate(n).unwrap();
        ScanScript::successive(n).validate(n).unwrap();
        assert!(ScanScript::successive(n).validate(n + 1).is_err() || n == 4);
    }
    ScanScript::successive_ycbcr().validate(3).unwrap();
    assert!(ScanScript::successive_ycbcr().validate(2).is_err());
    assert!(ScanScript::successive(1).validate(0).is_err());
    assert!(ScanScript::successive(1).validate(5).is_err());
    assert_eq!(
        ScanScript::parse("successive", 2).unwrap(),
        ScanScript::successive(2)
    );
    assert_eq!(
        ScanScript::parse("spectral", 4).unwrap(),
        ScanScript::spectral(4)
    );
    assert!(ScanScript::parse("successive_ycbcr", 1).is_err());
    assert!(ScanScript::parse("zigzag", 3).is_err());

    let dc = ScanSpec::dc(&[0], 0, 0);
    let full = ScanSpec::ac(0, 1, 63, 0, 0);
    let bad: Vec<(&str, Vec<ScanSpec>)> = vec![
        ("empty", vec![]),
        (
            "no components",
            vec![ScanSpec::new(&[], 0, 0, 0, 0), full.clone()],
        ),
        (
            "five components",
            vec![ScanSpec::new(&[0, 0, 0, 0, 0], 0, 0, 0, 0)],
        ),
        (
            "component out of range",
            vec![ScanSpec::dc(&[1], 0, 0), full.clone()],
        ),
        ("component 255", vec![ScanSpec::dc(&[255], 0, 0)]),
        (
            "repeated component",
            vec![ScanSpec::dc(&[0, 0], 0, 0), full.clone()],
        ),
        (
            "band reversed",
            vec![dc.clone(), ScanSpec::ac(0, 9, 3, 0, 0)],
        ),
        (
            "band past 63",
            vec![dc.clone(), ScanSpec::ac(0, 1, 64, 0, 0)],
        ),
        (
            "band 255",
            vec![dc.clone(), ScanSpec::ac(0, 255, 255, 0, 0)],
        ),
        ("DC with AC", vec![ScanSpec::new(&[0], 0, 63, 0, 0)]),
        ("AC first", vec![full.clone(), dc.clone()]),
        ("DC twice", vec![dc.clone(), dc.clone(), full.clone()]),
        (
            "band twice",
            vec![dc.clone(), full.clone(), ScanSpec::ac(0, 5, 9, 0, 0)],
        ),
        ("AC missing", vec![dc.clone(), ScanSpec::ac(0, 1, 62, 0, 0)]),
        (
            "DC short of full precision",
            vec![ScanSpec::dc(&[0], 0, 1), full.clone()],
        ),
        (
            "AC short of full precision",
            vec![dc.clone(), ScanSpec::ac(0, 1, 63, 0, 1)],
        ),
        (
            "refinement skips a bit",
            vec![
                dc.clone(),
                ScanSpec::ac(0, 1, 63, 0, 2),
                ScanSpec::ac(0, 1, 63, 2, 0),
            ],
        ),
        (
            "refinement of nothing",
            vec![dc.clone(), ScanSpec::ac(0, 1, 63, 1, 0)],
        ),
        (
            "refinement at the wrong bit",
            vec![
                dc.clone(),
                ScanSpec::ac(0, 1, 63, 0, 2),
                ScanSpec::ac(0, 1, 63, 3, 2),
            ],
        ),
        ("Al 14", vec![ScanSpec::dc(&[0], 0, 14)]),
        ("Ah 255", vec![ScanSpec::dc(&[0], 255, 254)]),
        ("Al 255", vec![ScanSpec::dc(&[0], 0, 255)]),
    ];
    let coefs = JpegCoefficients::new(8, 8, 8)
        .with_quant_table(0, [1; 64])
        .with_component(CoefficientComponent::new(1, 1, 1, 0).with_blocks(vec![[1; 64]]));
    let progressive = EncodeOptions::default().with_progressive(true);
    for (what, scans) in bad {
        let script = ScanScript::new(scans);
        assert!(script.validate(1).is_err(), "{what}: accepted");
        // … and the writers refuse it instead of writing a broken file.
        let o = progressive.clone().with_scans(Some(script));
        assert!(encode_coefficients(&coefs, &o).is_err(), "{what}: written");
        assert!(
            encode_rgb8(
                8,
                8,
                &[7; 192],
                &o.clone().with_chroma(ChromaSubsampling::GrayscaleOnly)
            )
            .is_err(),
            "{what}: encoded"
        );
    }
    // An AC scan of two components, on a two-component script.
    let two = ScanScript::new(vec![
        ScanSpec::dc(&[0, 1], 0, 0),
        ScanSpec::new(&[0, 1], 1, 63, 0, 0),
    ]);
    assert!(two.validate(2).is_err());
    // A long but valid script is bounded by its own rules: every scan
    // must advance a coefficient, so 4 × 64 × 14 scans at most.
    let mut long = vec![ScanSpec::dc(&[0], 0, 13)];
    for k in 1..=63u8 {
        long.push(ScanSpec::ac(0, k, k, 0, 13));
    }
    for bit in (0..13u8).rev() {
        long.push(ScanSpec::dc(&[0], bit + 1, bit));
        for k in 1..=63u8 {
            long.push(ScanSpec::ac(0, k, k, bit + 1, bit));
        }
    }
    let long = ScanScript::new(long);
    long.validate(1).unwrap();
    let out =
        encode_coefficients(&coefs, &progressive.clone().with_scans(Some(long.clone()))).unwrap();
    let back = read_coefficients(&out).unwrap();
    assert!(back.components == coefs.components);
    assert_eq!(back.scans.unwrap().scans.len(), 14 * 64);
    // Tables fitted per scan cannot precede the frame header, nor be
    // shared by an abbreviated stream.
    let per_scan = progressive.clone().with_tables(HuffmanTables::PerScan);
    assert!(
        encode_coefficients(
            &coefs,
            &per_scan
                .clone()
                .with_marker_order(oxideav_mjpeg::MarkerOrder::TablesBeforeFrame)
        )
        .is_err()
    );
    assert!(encode_coefficients(&coefs, &per_scan).is_ok());
    assert_eq!(per_scan.process, JpegProcess::Progressive);
}

/// Black box: `djpeg` reads every scripted stream as it reads the
/// sequential stream of the same coefficients.
#[test]
fn djpeg_decodes_scripted_streams_identically() {
    let dir = std::env::temp_dir().join(format!("oxideav-mjpeg-scripts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let djpeg = |bytes: &[u8]| -> Option<Vec<u8>> {
        let p = dir.join("x.jpg");
        std::fs::write(&p, bytes).unwrap();
        let o = std::process::Command::new("djpeg")
            .arg("-pnm")
            .arg(&p)
            .output()
            .ok()?;
        o.status.success().then_some(o.stdout)
    };
    let mut checked = 0;
    'all: for (name, coefs) in records() {
        if coefs.components.len() == 4 || coefs.precision > 8 {
            continue;
        }
        let seq = encode_coefficients(&coefs, &EncodeOptions::default()).unwrap();
        let Some(want) = djpeg(&seq) else {
            break 'all; // validator not installed
        };
        for (sname, script) in scripts(coefs.components.len()) {
            for (cname, coding) in codings() {
                if cname == "typical" && name == "extreme" {
                    continue;
                }
                for restart in [0u16, 3] {
                    let o = coding
                        .clone()
                        .with_scans(Some(script.clone()))
                        .with_restart_interval(restart);
                    let out = encode_coefficients(&coefs, &o).unwrap();
                    let got = djpeg(&out);
                    assert!(
                        got.as_ref() == Some(&want),
                        "{name} {sname} {cname} ri{restart}: djpeg output differs"
                    );
                    checked += 1;
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(checked == 0 || checked > 400, "{checked}");
}
