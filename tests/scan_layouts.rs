//! One picture, one set of quantised coefficients, several ways to lay
//! out its scans and declare its sampling: the whole-picture decoder
//! gives the same samples for all of them.

use oxideav_mjpeg::decode;

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/fixtures/stream/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// A sequential frame may code its components in one scan, one scan
/// each, or — `1 < Ns < Nf` — luma alone and then Cb and Cr together.
/// That last scan is interleaved (§A.2): its MCU is one Cb block and
/// one Cr block on the frame's MCU grid. Huffman and arithmetic coding.
#[test]
fn a_scan_of_two_of_three_components_is_interleaved() {
    let reference = decode(&fixture("pic_420.jpg")).unwrap();
    assert_eq!((reference.width, reference.height), (96, 60));
    assert_eq!(reference.planes.len(), 3);
    for name in [
        "pic_420_three_scans.jpg",
        "pic_420_y_then_cbcr.jpg",
        "pic_420_arith.jpg",
        "pic_420_arith_y_then_cbcr.jpg",
    ] {
        let img = decode(&fixture(name)).unwrap();
        assert_eq!(img.format, reference.format, "{name}");
        for (i, (a, b)) in img.planes.iter().zip(&reference.planes).enumerate() {
            assert_eq!(a.stride, b.stride, "{name} plane {i}");
            assert!(a.data == b.data, "{name}: plane {i} differs");
        }
    }
}

/// A frame of one component is not interleaved (§A.2.2): its blocks are
/// in raster order, `⌈X / 8⌉` to a row, whatever sampling factors the
/// frame header declares for it. The picture is 49 × 33, so an MCU walk
/// of `H × V` block groups would also read a different number of blocks.
#[test]
fn sampling_factors_of_a_single_component_do_not_reorder_blocks() {
    let reference = decode(&fixture("grey_1x1.jpg")).unwrap();
    assert_eq!((reference.width, reference.height), (49, 33));
    assert_eq!(reference.planes.len(), 1);
    for name in [
        "grey_2x2.jpg",
        "grey_2x2_rst.jpg",
        "grey_4x1.jpg",
        "grey_1x2_prog.jpg",
        "grey_3x3_arith.jpg",
    ] {
        let img = decode(&fixture(name)).unwrap();
        assert_eq!((img.width, img.height), (49, 33), "{name}");
        assert_eq!(img.planes[0].stride, reference.planes[0].stride, "{name}");
        assert!(
            img.planes[0].data == reference.planes[0].data,
            "{name}: samples differ"
        );
    }
}
