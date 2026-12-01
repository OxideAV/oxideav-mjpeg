//! Huffman decoding tables (T.81 Annex C code assignment, §F.2.2.3).

/// One table of a `DHT` segment, in decoding form.
///
/// A 16-bit window of the bit stream (next bit most significant) is
/// looked up by its top eight bits; codes longer than eight bits are
/// found by comparing the window against the first window value past
/// each code length. 908 bytes per table.
pub(super) struct HuffTable {
    /// By the next eight bits: `length << 8 | symbol` of a code of at
    /// most eight bits, 0 when the code is longer.
    pub(super) lut: [u16; 256],
    /// `limit[len]`: the smallest 16-bit window that does not start
    /// with a code of `len` bits or fewer.
    pub(super) limit: [u32; 17],
    /// `offset[len]`: what turns a `len`-bit code into its index in
    /// `vals`.
    pub(super) offset: [i32; 17],
    /// HUFFVAL: the symbols in order of increasing code.
    pub(super) vals: [u8; 256],
    pub(super) defined: bool,
}

impl HuffTable {
    pub(super) const EMPTY: Self = Self {
        lut: [0; 256],
        limit: [0; 17],
        offset: [0; 17],
        vals: [0; 256],
        defined: false,
    };

    /// Builds the decoding form from BITS (`counts[len - 1]` codes of
    /// `len` bits) with `vals` already holding HUFFVAL. `false` when
    /// the lengths do not form a prefix code, or (`dc`) a symbol is not
    /// a difference category.
    pub(super) fn build(&mut self, counts: &[u8; 16], dc: bool) -> bool {
        self.defined = false;
        self.lut = [0; 256];
        let mut code = 0u32;
        let mut next = 0usize;
        for len in 1..=16usize {
            self.offset[len] = next as i32 - code as i32;
            for _ in 0..counts[len - 1] {
                if next >= 256 {
                    return false;
                }
                let symbol = self.vals[next];
                if dc && symbol > 15 {
                    return false;
                }
                if len <= 8 {
                    let first = (code << (8 - len)) as usize;
                    let span = 1usize << (8 - len);
                    if first + span > 256 {
                        return false;
                    }
                    let entry = (len as u16) << 8 | symbol as u16;
                    self.lut[first..first + span].fill(entry);
                }
                code += 1;
                next += 1;
            }
            if code > 1 << len {
                return false;
            }
            self.limit[len] = code << (16 - len);
            code <<= 1;
        }
        self.defined = true;
        true
    }
}
