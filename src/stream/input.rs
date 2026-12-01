//! Byte source, read buffer, marker scanning and the entropy-coded
//! segment bit reader (T.81 §B.1.1.5 byte stuffing, §F.2.2.5 NEXTBIT).

use super::Error;
use super::huff::HuffTable;

/// A sequential supply of the file's bytes.
///
/// The decoder pulls the stream front to back exactly once and never
/// seeks. `read` fills as much of `buf` as it likes and returns the
/// number of bytes written; `Ok(0)` means the end of the stream. A
/// short read is not an end.
pub trait ByteSource {
    /// What a failed read reports ([`super::Error::Source`] carries it).
    type Error;

    /// Copies the next bytes of the stream into `buf`.
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error>;
}

impl ByteSource for &[u8] {
    type Error = core::convert::Infallible;

    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        let n = buf.len().min(self.len());
        let (head, tail) = self.split_at(n);
        buf[..n].copy_from_slice(head);
        *self = tail;
        Ok(n)
    }
}

impl<S: ByteSource + ?Sized> ByteSource for &mut S {
    type Error = S::Error;

    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        (**self).read(buf)
    }
}

/// A [`ByteSource`] over any [`std::io::Read`] (hosted targets only).
#[cfg(not(target_os = "none"))]
#[derive(Debug)]
pub struct ReadSource<R>(pub R);

#[cfg(not(target_os = "none"))]
impl<R: std::io::Read> ByteSource for ReadSource<R> {
    type Error = std::io::Error;

    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        loop {
            match self.0.read(buf) {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                other => return other,
            }
        }
    }
}

/// Bytes the decoder asks its source for at a time (the size of the
/// read buffer inside [`super::Decoder`]).
pub const READ_BUFFER_LEN: usize = 512;

/// The bit accumulator: one machine word, most significant bit next.
#[cfg(all(target_pointer_width = "64", not(oxideav_mjpeg_acc32)))]
type Acc = u64;
#[cfg(any(not(target_pointer_width = "64"), oxideav_mjpeg_acc32))]
type Acc = u32;

const ACC_BITS: u32 = Acc::BITS;
const ACC_BYTES: usize = (Acc::BITS / 8) as usize;
/// `0x0101…`, `0x7F7F…` and `0x8080…` of the accumulator's width.
const ONES: Acc = Acc::MAX / 0xFF;
const LOW_SEVEN: Acc = ONES * 0x7F;
const TOP_BITS: Acc = ONES * 0x80;

/// Bits a refill guarantees: any run of reads that totals at most this
/// many bits needs one [`Input::ensure`] in front of it.
pub(super) const REFILL_BITS: u32 = ACC_BITS - 7;

pub(super) struct Input<S: ByteSource> {
    src: S,
    buf: [u8; READ_BUFFER_LEN],
    /// Next unread byte of `buf`.
    pos: usize,
    /// Bytes of `buf` that hold stream data.
    len: usize,
    /// End of what the bit reader may take without looking: `len`, or 0
    /// while a marker is pending (the bytes after it are not entropy
    /// data).
    lim: usize,
    acc: Acc,
    /// Valid bits in `acc`.
    n: u32,
    /// Zero bits supplied after the entropy data ran out (a marker or
    /// the end of the stream); they are the last bits of `acc`.
    over: u32,
    /// The marker that ended the entropy data, 0 when none is pending.
    marker: u8,
    /// The source is exhausted (or failed).
    ended: bool,
    /// The entropy data did not parse (an unassigned code, a run past
    /// the block, a missing restart marker).
    pub(super) bad: bool,
    io: Option<S::Error>,
}

impl<S: ByteSource> Input<S> {
    pub(super) fn new(src: S) -> Self {
        Self {
            src,
            buf: [0; READ_BUFFER_LEN],
            pos: 0,
            len: 0,
            lim: 0,
            acc: 0,
            n: 0,
            over: 0,
            marker: 0,
            ended: false,
            bad: false,
            io: None,
        }
    }

    pub(super) fn into_source(self) -> S {
        self.src
    }

    // ---- bytes ----------------------------------------------------

    /// Makes `buf[pos]` the next byte of the stream; `false` at its end.
    fn fill(&mut self) -> bool {
        if self.pos < self.len {
            return true;
        }
        if self.ended {
            return false;
        }
        self.pos = 0;
        self.len = 0;
        self.lim = 0;
        match self.src.read(&mut self.buf) {
            Ok(0) => self.ended = true,
            Ok(n) => {
                self.len = n.min(READ_BUFFER_LEN);
                if self.marker == 0 {
                    self.lim = self.len;
                }
            }
            Err(e) => {
                self.io = Some(e);
                self.ended = true;
            }
        }
        !self.ended
    }

    #[inline]
    fn raw(&mut self) -> Option<u8> {
        if self.fill() {
            let b = self.buf[self.pos];
            self.pos += 1;
            Some(b)
        } else {
            None
        }
    }

    /// The error behind a missing byte: the source's own, or the end of
    /// the stream.
    pub(super) fn end_error(&mut self) -> Error<S::Error> {
        match self.io.take() {
            Some(e) => Error::Source(e),
            None => Error::Truncated,
        }
    }

    /// A source failure met while reading entropy data, once.
    pub(super) fn take_source_error(&mut self) -> Option<S::Error> {
        self.io.take()
    }

    /// The source has nothing more to give.
    pub(super) fn ended(&self) -> bool {
        self.ended
    }

    pub(super) fn byte(&mut self) -> Result<u8, Error<S::Error>> {
        match self.raw() {
            Some(b) => Ok(b),
            None => Err(self.end_error()),
        }
    }

    pub(super) fn u16(&mut self) -> Result<u16, Error<S::Error>> {
        let hi = self.byte()?;
        let lo = self.byte()?;
        Ok(u16::from_be_bytes([hi, lo]))
    }

    pub(super) fn skip(&mut self, mut count: usize) -> Result<(), Error<S::Error>> {
        while count > 0 {
            if !self.fill() {
                return Err(self.end_error());
            }
            let step = count.min(self.len - self.pos);
            self.pos += step;
            count -= step;
        }
        Ok(())
    }

    // ---- markers --------------------------------------------------

    fn set_marker(&mut self, m: u8) {
        self.marker = m;
        self.lim = 0;
    }

    fn clear_marker(&mut self) {
        self.marker = 0;
        self.lim = self.len;
    }

    fn drop_bits_all(&mut self) {
        self.acc = 0;
        self.n = 0;
        self.over = 0;
    }

    /// The next marker code (§B.1.1.2: `0xFF` fill bytes, then a code
    /// other than `0x00` / `0xFF`): the one that ended the entropy data
    /// if one is pending, else the first one ahead; bytes in between
    /// are passed over.
    pub(super) fn next_marker(&mut self) -> Result<u8, Error<S::Error>> {
        self.drop_bits_all();
        if self.marker != 0 {
            let m = self.marker;
            self.clear_marker();
            return Ok(m);
        }
        loop {
            if self.byte()? != 0xFF {
                continue;
            }
            loop {
                match self.byte()? {
                    0xFF => continue,
                    0x00 => break,
                    m => return Ok(m),
                }
            }
        }
    }

    /// Passes over entropy-coded data without decoding it: up to the
    /// first marker that is not a restart marker, which stays pending
    /// for [`Self::next_marker`]. Stops at the end of the stream.
    pub(super) fn skip_entropy(&mut self) {
        self.drop_bits_all();
        if self.marker != 0 {
            if (0xD0..=0xD7).contains(&self.marker) {
                self.clear_marker();
            } else {
                return;
            }
        }
        while self.fill() {
            let window = &self.buf[self.pos..self.len];
            let Some(at) = window.iter().position(|&b| b == 0xFF) else {
                self.pos = self.len;
                continue;
            };
            self.pos += at + 1;
            loop {
                match self.raw() {
                    None => return,
                    Some(0xFF) => continue,
                    Some(0x00 | 0xD0..=0xD7) => break,
                    Some(m) => {
                        self.set_marker(m);
                        return;
                    }
                }
            }
        }
    }

    /// Start of an entropy-coded segment.
    pub(super) fn begin_entropy(&mut self) {
        self.drop_bits_all();
    }

    /// The restart boundary (§E.2.4, §F.2.2.5): drops the bits left in
    /// the interval and takes the `RSTm` marker. A boundary without its
    /// marker is noted in [`Self::bad`] and decoding goes on.
    pub(super) fn restart(&mut self) {
        if self.overrun() && !self.ended {
            self.bad = true;
        }
        self.drop_bits_all();
        if self.marker != 0 {
            if (0xD0..=0xD7).contains(&self.marker) {
                self.clear_marker();
            }
            return;
        }
        if !self.fill() {
            return;
        }
        if self.buf[self.pos] != 0xFF {
            self.bad = true;
            return;
        }
        self.pos += 1;
        loop {
            match self.raw() {
                None => return,
                Some(0xFF) => continue,
                Some(0xD0..=0xD7) => return,
                Some(0x00) => {
                    self.bad = true;
                    return;
                }
                Some(m) => {
                    self.set_marker(m);
                    return;
                }
            }
        }
    }

    /// Bits were consumed past the end of the entropy data.
    #[inline]
    pub(super) fn overrun(&self) -> bool {
        self.over > self.n
    }

    // ---- bits -----------------------------------------------------

    /// A `0xFF` at `buf[pos]` inside entropy data: a stuffed data byte
    /// (`FF 00`), fill bytes, or a marker — which ends the data.
    #[cold]
    fn after_ff(&mut self) -> u8 {
        self.pos += 1;
        loop {
            match self.raw() {
                None => break,
                Some(0x00) => return 0xFF,
                Some(0xFF) => continue,
                Some(m) => {
                    self.set_marker(m);
                    break;
                }
            }
        }
        self.over = self.over.saturating_add(8);
        0
    }

    #[cold]
    fn slow_byte(&mut self) -> u8 {
        if self.marker != 0 || !self.fill() {
            self.over = self.over.saturating_add(8);
            return 0;
        }
        let b = self.buf[self.pos];
        if b != 0xFF {
            self.pos += 1;
            b
        } else {
            self.after_ff()
        }
    }

    /// Tops the accumulator up to at least [`REFILL_BITS`] bits; past
    /// the end of the data the bits are zeros.
    ///
    /// When a whole word of plain data bytes (none of them `0xFF`) is
    /// buffered, it goes in with one shift: the bytes that fit are
    /// counted, and the leading bits of the next byte that come along
    /// below them are the bits that byte will put there again when its
    /// turn comes. Otherwise byte by byte, with the `0xFF` rules.
    #[inline(never)]
    fn refill(&mut self) {
        if self.pos + ACC_BYTES <= self.lim {
            let mut word = [0u8; ACC_BYTES];
            word.copy_from_slice(&self.buf[self.pos..self.pos + ACC_BYTES]);
            let word = Acc::from_be_bytes(word);
            // A byte is 0xFF when its low seven bits carry into a set
            // top bit.
            let carries = (word & LOW_SEVEN).wrapping_add(ONES) & word & TOP_BITS;
            if carries == 0 && self.n <= ACC_BITS - 8 {
                let bytes = (ACC_BITS - self.n) / 8;
                self.acc |= word >> self.n;
                self.pos += bytes as usize;
                self.n += bytes * 8;
                return;
            }
        }
        while self.n <= ACC_BITS - 8 {
            let b = if self.pos < self.lim {
                let b = self.buf[self.pos & (READ_BUFFER_LEN - 1)];
                if b != 0xFF {
                    self.pos += 1;
                    b
                } else {
                    self.after_ff()
                }
            } else {
                self.slow_byte()
            };
            self.acc |= (b as Acc) << (ACC_BITS - 8 - self.n);
            self.n += 8;
        }
    }

    /// At least `need` bits (`need <= REFILL_BITS`) are in the
    /// accumulator afterwards.
    #[inline(always)]
    pub(super) fn ensure(&mut self, need: u32) {
        if self.n < need {
            self.refill();
        }
    }

    /// The next `count` bits (`1..=16`), not consumed; the accumulator
    /// must hold them.
    #[inline]
    fn peek(&self, count: u32) -> u32 {
        (self.acc >> (ACC_BITS - count)) as u32
    }

    #[inline]
    fn consume(&mut self, count: u32) {
        debug_assert!(count <= self.n);
        self.acc <<= count;
        self.n -= count;
    }

    /// RECEIVE (§F.2.2.4): the next `count` bits, `count <= 16`.
    #[inline]
    pub(super) fn bits(&mut self, count: u32) -> u32 {
        if count == 0 {
            return 0;
        }
        self.ensure(count);
        let v = self.peek(count);
        self.consume(count);
        v
    }

    #[inline]
    pub(super) fn bit(&mut self) -> u32 {
        self.ensure(1);
        let v = self.peek(1);
        self.consume(1);
        v
    }

    /// Drops `count` bits, `count <= 16`.
    #[inline]
    pub(super) fn skip_bits(&mut self, count: u32) {
        if count != 0 {
            self.ensure(count);
            self.consume(count);
        }
    }

    /// Drops `count` bits, any `count`.
    #[inline]
    pub(super) fn skip_many(&mut self, mut count: u32) {
        while count > 16 {
            self.skip_bits(16);
            count -= 16;
        }
        self.skip_bits(count);
    }

    /// RECEIVE then EXTEND (§F.2.2.1, Figure F.12): the `size`-bit
    /// (`1..=15`) two's-complement-style amplitude.
    #[inline(always)]
    pub(super) fn receive_extend(&mut self, size: u32) -> i32 {
        self.ensure(size);
        let v = self.peek(size) as i32;
        self.consume(size);
        // A leading 0 bit marks a negative amplitude: `v − (2^size − 1)`.
        let negative = (v >> (size - 1)) - 1;
        v + (negative & ((-1 << size) + 1))
    }

    /// DECODE (§F.2.2.3): the next Huffman-coded symbol. An unassigned
    /// code sets [`Self::bad`] and reads as symbol 0.
    #[inline(always)]
    pub(super) fn symbol(&mut self, table: &HuffTable) -> u8 {
        self.ensure(16);
        let window = self.peek(16);
        let hit = table.lut[(window >> 8) as usize];
        if hit != 0 {
            self.consume((hit >> 8) as u32);
            return hit as u8;
        }
        self.long_symbol(table, window)
    }

    #[inline(never)]
    fn long_symbol(&mut self, table: &HuffTable, window: u32) -> u8 {
        for len in 9..=16usize {
            if window < table.limit[len] {
                self.consume(len as u32);
                let at = (window >> (16 - len)) as i32 + table.offset[len];
                return table.vals[(at & 255) as usize];
            }
        }
        self.bad = true;
        self.consume(16);
        0
    }

    /// One AC symbol and its amplitude bits, dropped: the symbol.
    #[inline]
    pub(super) fn skip_coefficient(&mut self, table: &HuffTable) -> u8 {
        if REFILL_BITS >= 8 + 15 {
            self.ensure(8 + 15);
            let window = self.peek(16);
            let hit = table.lut[(window >> 8) as usize];
            if hit != 0 {
                self.consume((hit >> 8) as u32 + (hit & 15) as u32);
                return hit as u8;
            }
        }
        let rs = self.symbol(table);
        self.skip_bits((rs & 15) as u32);
        rs
    }
}
