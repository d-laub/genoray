//! Byte cursor, varints, little-endian ints and packed 1/2/4/8/16/24-bit arrays.
use crate::{PgenError, Result};

/// Forward-only reader over a byte slice. A failed read never advances the position.
#[derive(Clone, Copy)]
pub struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn truncated(&self, what: &'static str) -> PgenError {
        PgenError::Truncated {
            what,
            offset: self.pos as u64,
        }
    }

    pub fn u8(&mut self, what: &'static str) -> Result<u8> {
        let b = *self.buf.get(self.pos).ok_or_else(|| self.truncated(what))?;
        self.pos += 1;
        Ok(b)
    }

    /// Unsigned little-endian integer of `width` ∈ 1..=8 bytes.
    pub fn uint_le(&mut self, width: usize, what: &'static str) -> Result<u64> {
        if !(1..=8).contains(&width) {
            return Err(PgenError::Invalid {
                what,
                detail: format!("integer width {width}"),
            });
        }
        let bytes = self.take(width, what)?;
        Ok(bytes
            .iter()
            .rev()
            .fold(0u64, |acc, &b| (acc << 8) | u64::from(b)))
    }

    /// Base-128 varint (little-endian groups of 7 bits, high bit = continue), at most 10
    /// bytes and at most 64 bits.
    #[inline]
    pub fn varint(&mut self, what: &'static str) -> Result<u64> {
        // One-byte fast path (most difflist deltas).
        if let Some(&b) = self.buf.get(self.pos)
            && b < 0x80
        {
            self.pos += 1;
            return Ok(u64::from(b));
        }
        self.varint_slow(what)
    }

    #[inline(never)]
    fn varint_slow(&mut self, what: &'static str) -> Result<u64> {
        let start = self.pos;
        let mut value = 0u64;
        for i in 0..10u32 {
            let Some(&b) = self.buf.get(start + i as usize) else {
                return Err(self.truncated(what));
            };
            let payload = u64::from(b & 0x7f);
            // Bit 63 is the only bit the tenth byte can still hold.
            if i == 9 && (payload > 1 || b & 0x80 != 0) {
                return Err(PgenError::Invalid {
                    what,
                    detail: "varint overflows 64 bits".into(),
                });
            }
            value |= payload << (7 * i);
            if b & 0x80 == 0 {
                self.pos = start + i as usize + 1;
                return Ok(value);
            }
        }
        unreachable!("loop returns or errors by the tenth byte")
    }

    pub fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(self.truncated(what));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
}

/// Bytes needed to store `x` itself (spec 2.3.1): 255→1, 256→2, 2^16→3, 2^24→4; minimum 1.
pub fn bytes_to_represent(x: u64) -> usize {
    ((64 - x.leading_zeros()) as usize).div_ceil(8).max(1)
}

/// Element `i` of a little-endian packed array with `width` ∈ {1, 2, 4, 8, 16, 24} bits.
///
/// Panics if `i` is out of range of `packed` (callers size-check via [`check_zero_tail`]).
///
/// An unsupported `width` is a programmer error, never a file-content error: every caller
/// passes a width derived from a closed set, proven by the `get_bits_widths_are_closed_*`
/// tests. Those are the header type-array widths (`Layout::type_bits`: 1, 2, 4, 8), the
/// constant 2 and 1 for difflist categories and bit flags, and the multiallelic
/// patch widths (`cat1_width` ∈ {0 (guarded), 1, 2, 4, 8, 16, 24}, `cat2_width` ∈ {2, 4, 8, 16, 24}).
/// So it is a `debug_assert!`, with no `Result` on the hot path.
pub fn get_bits(packed: &[u8], i: usize, width: u8) -> u64 {
    match width {
        1 | 2 | 4 => {
            let bit = i * usize::from(width);
            let b = u64::from(packed[bit / 8]);
            (b >> (bit % 8)) & ((1u64 << width) - 1)
        }
        8 | 16 | 24 => {
            let w = usize::from(width / 8);
            packed[i * w..(i + 1) * w]
                .iter()
                .rev()
                .fold(0u64, |acc, &b| (acc << 8) | u64::from(b))
        }
        _ => {
            debug_assert!(false, "unsupported packed width {width}");
            0
        }
    }
}

/// Checks `packed` holds `n_elems` elements of `width` bits and that unused bits of the final
/// byte are zero.
pub fn check_zero_tail(packed: &[u8], n_elems: usize, width: u8, what: &'static str) -> Result<()> {
    let bits = n_elems.saturating_mul(usize::from(width));
    let need = bits.div_ceil(8);
    if packed.len() < need {
        return Err(PgenError::Truncated {
            what,
            offset: packed.len() as u64,
        });
    }
    let used = bits % 8;
    if used != 0 && packed[need - 1] >> used != 0 {
        return Err(PgenError::Invalid {
            what,
            detail: "nonzero padding bits".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_to_represent_table() {
        assert_eq!(bytes_to_represent(0), 1);
        assert_eq!(bytes_to_represent(1), 1);
        assert_eq!(bytes_to_represent(255), 1);
        assert_eq!(bytes_to_represent(256), 2);
        assert_eq!(bytes_to_represent(65535), 2);
        assert_eq!(bytes_to_represent(1 << 16), 3);
        assert_eq!(bytes_to_represent((1 << 24) - 1), 3);
        assert_eq!(bytes_to_represent(1 << 24), 4);
        assert_eq!(bytes_to_represent(u64::MAX), 8);
    }

    #[test]
    fn varint_roundtrip_and_overflow() {
        let mut c = Cursor::new(&[
            0x4f, 0x88, 0x27, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
        ]);
        assert_eq!(c.varint("a").unwrap(), 79);
        assert_eq!(c.varint("b").unwrap(), 5000);
        assert_eq!(c.varint("c").unwrap(), u64::MAX);
        // 10 bytes whose last byte carries more than the one remaining bit.
        let mut c = Cursor::new(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02]);
        assert!(matches!(c.varint("x"), Err(PgenError::Invalid { .. })));
        // 11 bytes: continuation past the 10th.
        let mut c = Cursor::new(&[0x80; 11]);
        assert!(matches!(c.varint("x"), Err(PgenError::Invalid { .. })));
        // Cut off mid-varint.
        let mut c = Cursor::new(&[0x80]);
        assert!(matches!(c.varint("x"), Err(PgenError::Truncated { .. })));
    }

    #[test]
    fn take_past_end_is_truncated() {
        let mut c = Cursor::new(&[1, 2, 3]);
        assert_eq!(c.take(2, "t").unwrap(), &[1, 2]);
        assert_eq!(c.pos(), 2);
        assert_eq!(c.remaining(), 1);
        assert!(matches!(
            c.take(2, "t"),
            Err(PgenError::Truncated {
                what: "t",
                offset: 2
            })
        ));
        assert_eq!(c.pos(), 2, "failed take must not advance");
        assert!(matches!(
            c.take(usize::MAX, "t"),
            Err(PgenError::Truncated { .. })
        ));
    }

    #[test]
    fn uint_le_widths() {
        let mut c = Cursor::new(&[0x88, 0x13, 0x00, 0x88, 0xf5, 0x04, 0x07]);
        assert_eq!(c.uint_le(3, "a").unwrap(), 5000);
        assert_eq!(c.uint_le(3, "b").unwrap(), 325000);
        assert_eq!(c.u8("c").unwrap(), 7);
        assert!(matches!(c.u8("d"), Err(PgenError::Truncated { .. })));
    }

    #[test]
    fn get_bits_all_widths() {
        let p = [0b1110_0100u8, 0b0001_1011];
        assert_eq!(get_bits(&p, 0, 1), 0);
        assert_eq!(get_bits(&p, 2, 1), 1);
        assert_eq!(get_bits(&p, 8, 1), 1);
        assert_eq!(
            (0..4).map(|i| get_bits(&p, i, 2)).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        assert_eq!(
            (0..4).map(|i| get_bits(&p, i, 4)).collect::<Vec<_>>(),
            [4, 14, 11, 1]
        );
        assert_eq!(get_bits(&p, 1, 8), 0b0001_1011);
        assert_eq!(get_bits(&p, 0, 16), 0x1be4);
        assert_eq!(get_bits(&[1, 2, 3, 4, 5, 6], 1, 24), 0x060504);
    }

    #[test]
    fn zero_tail() {
        // 3 two-bit elements use 6 bits; bits 6-7 must be zero.
        assert!(check_zero_tail(&[0b0011_1111], 3, 2, "t").is_ok());
        assert!(matches!(
            check_zero_tail(&[0b0100_0000], 3, 2, "t"),
            Err(PgenError::Invalid { .. })
        ));
        assert!(matches!(
            check_zero_tail(&[], 3, 2, "t"),
            Err(PgenError::Truncated { .. })
        ));
        assert!(check_zero_tail(&[0xff, 0xff], 2, 8, "t").is_ok());
        assert!(check_zero_tail(&[0xff], 8, 1, "t").is_ok());
    }
}
