//! Integer inverse DCT at 8, 4, 2 and 1 points per axis (T.81 §A.3.3).
//!
//! # The transform
//!
//! §A.3.3 is separable; along one axis it reads
//!
//! ```text
//! s(x) = ½ · [ S(0)/√2 + Σ S(u) · cos((2x + 1)uπ / 16) ]      u = 1..7
//! ```
//!
//! The first `N` coefficients of that axis, taken as the `N`-point
//! transform of the samples' `8/N`-fold low-pass reduction, give
//!
//! ```text
//! s(x) = ½ · [ S(0)/√2 + Σ S(u) · cos((2x + 1)uπ / 2N) ]      u = 1..N-1
//! ```
//!
//! Every kernel here returns `y(x) = 2√2 · s(x) = S(0) + √2 · Σ …`, so
//! two passes give `8 · s` whatever the two sizes are, and the two
//! axes may use different sizes.
//!
//! * `N = 1`: `y0 = S0`.
//! * `N = 2`: `cos(π/4) = 1/√2`, so `y0 = S0 + S1`, `y1 = S0 − S1`.
//! * `N = 4`: `cos((2x+1)·2π/8) = ±1/√2` turns the `S2` term into
//!   `±S2`; `S1` and `S3` meet in one plane rotation by `π/8` scaled by
//!   `√2`, which three multiplications evaluate.
//! * `N = 8`: the even coefficients form the 4-point kernel of
//!   `(S0, S2, S4, S6)`. For the odd ones, multiplying the sum
//!   `O(x) = √2 · Σ S(2k+1) · cos((2x+1)(2k+1)π/16)` by
//!   `2·cos((2x+1)π/16)` and applying `2·cos a·cos b = cos(a+b) +
//!   cos(a−b)` leaves cosines of multiples of `(2x+1)π/8` only:
//!
//!   ```text
//!   O(x) · √2·cos((2x+1)π/16) = S1 + (S1+S3)·cos((2x+1)π/8)
//!                                  + (S3+S5)·cos((2x+1)2π/8)
//!                                  + (S5+S7)·cos((2x+1)3π/8)
//!   ```
//!
//!   (the `S7` term of the highest multiple has `cos((2x+1)π/2) = 0`).
//!   The right side is again a 4-point sum: one multiplication by
//!   `1/√2`, one three-multiplication rotation; four more divide by
//!   `√2·cos((2x+1)π/16)`. Eleven multiplications per 8-point pass.
//!
//! # Arithmetic
//!
//! 32-bit integers, constants with 12 fraction bits. The column pass
//! hands the row pass values with two fraction bits; the row pass
//! rounds once, adds the level shift (§A.3.1) and clamps. The four
//! divisors of the odd part are written as `1 − c`, `1 + c` or `4 − c`
//! with `c < 0.38` so their products fit 32 bits while the operand
//! keeps five fraction bits. Sums wrap instead of trapping: a stream
//! whose coefficients exceed what 8-bit samples can produce decodes to
//! garbage, never to a fault.

use core::num::Wrapping as W;

type I = W<i32>;

/// `√2·cos(3π/8)`.
const ROT4_B: I = W(2217);
/// `√2·(cos(π/8) − cos(3π/8))`.
const ROT4_A_MINUS_B: I = W(3135);
/// `√2·(cos(π/8) + cos(3π/8))`.
const ROT4_A_PLUS_B: I = W(7568);
/// `1/√2`.
const INV_SQRT2: I = W(2896);
/// `cos(3π/8)`.
const ROT8_B: I = W(1567);
/// `cos(π/8) − cos(3π/8)`.
const ROT8_A_MINUS_B: I = W(2217);
/// `cos(π/8) + cos(3π/8)`.
const ROT8_A_PLUS_B: I = W(5352);
/// `1 − 1/(√2·cos(π/16))`.
const ONE_MINUS_D0: I = W(1143);
/// `1 − 1/(√2·cos(3π/16))`.
const ONE_MINUS_D1: I = W(613);
/// `1/(√2·cos(5π/16)) − 1`.
const D2_MINUS_ONE: I = W(1117);
/// `4 − 1/(√2·cos(7π/16))`.
const FOUR_MINUS_D3: I = W(1538);

/// Fraction bits the column pass leaves for the row pass.
const PASS_BITS: usize = 2;
/// Fraction bits of the constants.
const CONST_BITS: usize = 12;

/// The 4-point kernel: `y(x)` with [`CONST_BITS`] fraction bits.
#[inline(always)]
fn four(s0: I, s1: I, s2: I, s3: I) -> [I; 4] {
    let e0 = (s0 + s2) << CONST_BITS;
    let e1 = (s0 - s2) << CONST_BITS;
    let z = (s1 + s3) * ROT4_B;
    let o0 = z + s1 * ROT4_A_MINUS_B;
    let o1 = z - s3 * ROT4_A_PLUS_B;
    [e0 + o0, e1 + o1, e1 - o1, e0 - o0]
}

/// The 8-point kernel: `y(x)` with [`CONST_BITS`] fraction bits.
#[inline(always)]
fn eight(s: [I; 8]) -> [I; 8] {
    let e = four(s[0], s[2], s[4], s[6]);
    let t1 = s[1] + s[3];
    let t2 = s[3] + s[5];
    let t3 = s[5] + s[7];
    let base = s[1] << CONST_BITS;
    let mid = t2 * INV_SQRT2;
    let z = (t1 + t3) * ROT8_B;
    let ra = z + t1 * ROT8_A_MINUS_B;
    let rb = z - t3 * ROT8_A_PLUS_B;
    let g0 = base + mid + ra;
    let g1 = base - mid + rb;
    let g2 = base - mid - rb;
    let g3 = base + mid - ra;
    // Five fraction bits into the product, twelve out of it.
    let part = |g: I, c: I| ((g >> 7) * c + W(16)) >> 5;
    let o0 = g0 - part(g0, ONE_MINUS_D0);
    let o1 = g1 - part(g1, ONE_MINUS_D1);
    let o2 = g2 + part(g2, D2_MINUS_ONE);
    let o3 = (g3 << 2) - part(g3, FOUR_MINUS_D3);
    [
        e[0] + o0,
        e[1] + o1,
        e[2] + o2,
        e[3] + o3,
        e[3] - o3,
        e[2] - o2,
        e[1] - o1,
        e[0] - o0,
    ]
}

#[inline(always)]
fn clamp8(v: I) -> u8 {
    v.0.clamp(0, 255) as u8
}

/// Rounding and level shift of a row-pass result that carries the
/// constants' fraction bits.
const ROW_SHIFT: usize = CONST_BITS + PASS_BITS + 3;
const ROW_BIAS: I = W((128 << ROW_SHIFT) + (1 << (ROW_SHIFT - 1)));
/// The same for a row pass without multiplications.
const PLAIN_SHIFT: usize = PASS_BITS + 3;
const PLAIN_BIAS: I = W((128 << PLAIN_SHIFT) + (1 << (PLAIN_SHIFT - 1)));
const COL_SHIFT: usize = CONST_BITS - PASS_BITS;
const COL_BIAS: I = W(1 << (COL_SHIFT - 1));

/// The sample a block has everywhere when only its DC coefficient is
/// non-zero: `S(0,0)/8`, rounded, level-shifted.
#[inline(always)]
pub(super) fn flat_sample(dc: i32) -> u8 {
    ((dc.wrapping_add(4) >> 3).wrapping_add(128)).clamp(0, 255) as u8
}

/// Bit of [`idct_into`]'s `mask` for a non-zero AC coefficient at
/// natural index `pos` (`v·8 + u`): bit `u` when `v > 0`, bit 8 for the
/// first row.
#[inline(always)]
pub(super) fn mask_bit(pos: usize) -> u32 {
    if pos >= 8 { 1 << (pos & 7) } else { 0x100 }
}

/// Reconstructs `nh × nv` samples (each 1, 2, 4 or 8) of a dequantised
/// block from its coefficients `S(v, u)`, `u < nh`, `v < nv`, held at
/// natural index `v·8 + u`. Sample `(x, y)` goes to `out[y·stride + x]`.
/// `mask` says where non-zero AC coefficients are ([`mask_bit`]); it
/// may claim more than there are.
pub(super) fn idct_into(
    blk: &[i32; 64],
    nh: usize,
    nv: usize,
    mask: u32,
    out: &mut [u8],
    stride: usize,
) {
    if mask == 0 {
        let v = flat_sample(blk[0]);
        for y in 0..nv {
            out[y * stride..y * stride + nh].fill(v);
        }
        return;
    }
    let mut t = [W(0i32); 64];
    for u in 0..nh {
        if mask & (1 << u) == 0 {
            let v = W(blk[u]) << PASS_BITS;
            for y in 0..nv {
                t[y * 8 + u] = v;
            }
            continue;
        }
        match nv {
            8 => {
                let y = eight([
                    W(blk[u]),
                    W(blk[8 + u]),
                    W(blk[16 + u]),
                    W(blk[24 + u]),
                    W(blk[32 + u]),
                    W(blk[40 + u]),
                    W(blk[48 + u]),
                    W(blk[56 + u]),
                ]);
                for (i, v) in y.into_iter().enumerate() {
                    t[i * 8 + u] = (v + COL_BIAS) >> COL_SHIFT;
                }
            }
            4 => {
                let y = four(W(blk[u]), W(blk[8 + u]), W(blk[16 + u]), W(blk[24 + u]));
                for (i, v) in y.into_iter().enumerate() {
                    t[i * 8 + u] = (v + COL_BIAS) >> COL_SHIFT;
                }
            }
            2 => {
                let (a, b) = (W(blk[u]), W(blk[8 + u]));
                t[u] = (a + b) << PASS_BITS;
                t[8 + u] = (a - b) << PASS_BITS;
            }
            _ => t[u] = W(blk[u]) << PASS_BITS,
        }
    }
    for y in 0..nv {
        let row = &mut out[y * stride..y * stride + nh];
        let r = &t[y * 8..y * 8 + 8];
        match nh {
            8 => {
                let v = eight([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]);
                for (o, v) in row.iter_mut().zip(v) {
                    *o = clamp8((v + ROW_BIAS) >> ROW_SHIFT);
                }
            }
            4 => {
                let v = four(r[0], r[1], r[2], r[3]);
                for (o, v) in row.iter_mut().zip(v) {
                    *o = clamp8((v + ROW_BIAS) >> ROW_SHIFT);
                }
            }
            2 => {
                row[0] = clamp8((r[0] + r[1] + PLAIN_BIAS) >> PLAIN_SHIFT);
                row[1] = clamp8((r[0] - r[1] + PLAIN_BIAS) >> PLAIN_SHIFT);
            }
            _ => row[0] = clamp8((r[0] + PLAIN_BIAS) >> PLAIN_SHIFT),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// §A.3.3 at `nh × nv` points in `f64`, level-shifted, unrounded.
    fn definition(blk: &[i32; 64], nh: usize, nv: usize) -> Vec<f64> {
        let c = |k: usize| if k == 0 { 0.5f64.sqrt() } else { 1.0 };
        let mut out = vec![0.0; nh * nv];
        for y in 0..nv {
            for x in 0..nh {
                let mut acc = 0.0;
                for v in 0..nv {
                    for u in 0..nh {
                        let cx = ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI
                            / (2 * nh) as f64)
                            .cos();
                        let cy = ((2 * y + 1) as f64 * v as f64 * std::f64::consts::PI
                            / (2 * nv) as f64)
                            .cos();
                        acc += c(u) * c(v) * blk[v * 8 + u] as f64 * cx * cy;
                    }
                }
                out[y * nh + x] = acc / 4.0 + 128.0;
            }
        }
        out
    }

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Blocks that are the forward transform of 8-bit samples, coarsely
    /// quantised: every size pair stays within one level of the `f64`
    /// definition, and mostly agrees with its rounding.
    #[test]
    fn every_size_pair_follows_the_definition() {
        let sizes = [1usize, 2, 4, 8];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let (mut worst, mut differing, mut total) = (0f64, 0u32, 0u32);
        for round in 0..400 {
            // Samples: noise of varying strength around a random level.
            let level = (next(&mut seed) % 256) as f64;
            let strength = [4.0, 30.0, 128.0, 255.0][round % 4];
            let mut samples = [0f64; 64];
            for s in samples.iter_mut() {
                let noise = (next(&mut seed) % 1024) as f64 / 1024.0 - 0.5;
                *s = (level + noise * strength).clamp(0.0, 255.0).round() - 128.0;
            }
            let c = |k: usize| if k == 0 { 0.5f64.sqrt() } else { 1.0 };
            let mut blk = [0i32; 64];
            let q = [1, 3, 16][round % 3];
            for v in 0..8 {
                for u in 0..8 {
                    let mut acc = 0.0;
                    for y in 0..8 {
                        for x in 0..8 {
                            acc += samples[y * 8 + x]
                                * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0)
                                    .cos()
                                * ((2 * y + 1) as f64 * v as f64 * std::f64::consts::PI / 16.0)
                                    .cos();
                        }
                    }
                    let coef = acc * c(u) * c(v) / 4.0;
                    blk[v * 8 + u] = (coef / q as f64).round() as i32 * q;
                }
            }
            for nh in sizes {
                for nv in sizes {
                    let mut mask = 0;
                    for v in 0..nv {
                        for u in 0..nh {
                            if v * 8 + u != 0 && blk[v * 8 + u] != 0 {
                                mask |= mask_bit(v * 8 + u);
                            }
                        }
                    }
                    let mut out = [0u8; 64];
                    idct_into(&blk, nh, nv, mask, &mut out, 8);
                    let want = definition(&blk, nh, nv);
                    for y in 0..nv {
                        for x in 0..nh {
                            let w = want[y * nh + x].clamp(0.0, 255.0);
                            let got = out[y * 8 + x] as f64;
                            worst = worst.max((got - w).abs());
                            differing += (got != w.round()) as u32;
                            total += 1;
                        }
                    }
                }
            }
        }
        assert!(worst < 0.75, "worst distance from the definition: {worst}");
        assert!(
            differing * 50 < total,
            "{differing} of {total} samples differ from the rounded definition"
        );
    }

    /// Coefficients far outside what samples produce wrap; they do not
    /// trap.
    #[test]
    fn extreme_coefficients_do_not_trap() {
        for fill in [i32::MAX, i32::MIN, 1 << 20, -(1 << 20), 32767 * 255] {
            let blk = [fill; 64];
            for nh in [1usize, 2, 4, 8] {
                for nv in [1usize, 2, 4, 8] {
                    let mut out = [0u8; 64];
                    idct_into(&blk, nh, nv, 0x1FF, &mut out, 8);
                    idct_into(&blk, nh, nv, 0, &mut out, 8);
                }
            }
        }
    }
}
