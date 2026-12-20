//! Hardcall phase track (§2.3.5).
//!
//! Layout: bit 0 of byte 0 says whether a `phasepresent` bitset is stored. If so it
//! occupies bits `1..=H` and `phaseinfo` (one bit per phased het, `P = popcount`) starts at
//! the next byte boundary; otherwise every het is phased and `phaseinfo` occupies bits
//! `1..=H` directly. Unused tail bits must be zero.

use crate::{PgenError, Result, bits::Cursor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HetPhase {
    Unphased,
    Unswapped,
    Swapped,
}

/// n_het, present bits (empty ⇒ all phased), swapped bits over phased hets.
#[derive(Default)]
pub struct Phase {
    n_het: u32,
    /// Empty ⇒ every het is phased. Otherwise one bit per het.
    present: Vec<u64>,
    /// One bit per phased het, in het order.
    swapped: Vec<u64>,
}

#[inline]
fn bit(words: &[u64], i: usize) -> bool {
    words.get(i / 64).is_some_and(|w| (w >> (i % 64)) & 1 != 0)
}

impl Phase {
    pub fn n_het(&self) -> u32 {
        self.n_het
    }

    /// `j`-th het in ascending sample order; O(1) when all are phased, O(j/64) otherwise
    /// (use [`Phase::iter`] for ordered access). Out-of-range `j` yields `Unphased`.
    pub fn het(&self, j: u32) -> HetPhase {
        if j >= self.n_het {
            return HetPhase::Unphased;
        }
        let j = j as usize;
        let rank = if self.present.is_empty() {
            j
        } else {
            if !bit(&self.present, j) {
                return HetPhase::Unphased;
            }
            let (full, rem) = (j / 64, j % 64);
            self.present[..full]
                .iter()
                .map(|w| w.count_ones() as usize)
                .sum::<usize>()
                + (self.present[full] & ((1u64 << rem) - 1)).count_ones() as usize
        };
        Self::classify(bit(&self.swapped, rank))
    }

    fn classify(swapped: bool) -> HetPhase {
        if swapped {
            HetPhase::Swapped
        } else {
            HetPhase::Unswapped
        }
    }

    /// Walks both bitsets in step: O(H/64 + P) total.
    pub fn iter(&self) -> impl Iterator<Item = HetPhase> + '_ {
        let mut rank = 0usize;
        (0..self.n_het as usize).map(move |j| {
            if !self.present.is_empty() && !bit(&self.present, j) {
                return HetPhase::Unphased;
            }
            let s = bit(&self.swapped, rank);
            rank += 1;
            Self::classify(s)
        })
    }
}

/// Bits `start..start + n` of `bytes` (LSB-first) as u64 words, bit `start` → bit 0.
/// `start` must be 0 or 1 (a sub-word shift).
fn extract(bytes: &[u8], start: usize, n: usize, out: &mut Vec<u64>) {
    debug_assert!(start < 64);
    out.clear();
    let raw = |k: usize| -> u64 {
        let mut buf = [0u8; 8];
        if let Some(chunk) = bytes.get(k * 8..) {
            let m = chunk.len().min(8);
            buf[..m].copy_from_slice(&chunk[..m]);
        }
        u64::from_le_bytes(buf)
    };
    let n_words = n.div_ceil(64);
    for k in 0..n_words {
        let w = if start == 0 {
            raw(k)
        } else {
            (raw(k) >> start) | (raw(k + 1) << (64 - start))
        };
        out.push(w);
    }
    if n % 64 != 0 {
        if let Some(last) = out.last_mut() {
            *last &= (1u64 << (n % 64)) - 1;
        }
    }
}

/// Bits of `bytes` at positions `>= n_bits` must be zero.
fn check_tail(bytes: &[u8], n_bits: usize, what: &'static str) -> Result<()> {
    let bad = bytes.iter().enumerate().any(|(i, &b)| {
        let valid = n_bits.saturating_sub(i * 8).min(8);
        valid < 8 && b >> valid != 0
    });
    if bad {
        return Err(PgenError::Invalid {
            what,
            detail: "nonzero unused tail bits".into(),
        });
    }
    Ok(())
}

/// Track #2 (§2.3.5). `n_het` = H > 0 (which calls count as "heterozygous" is fixed by the reader, Task 9).
pub fn parse_phase(cur: &mut Cursor, n_het: u32, out: &mut Phase) -> Result<()> {
    const WHAT: &str = "phase track";
    if n_het == 0 {
        return Err(PgenError::Invalid {
            what: WHAT,
            detail: "phase track with zero hets".into(),
        });
    }
    let h = n_het as usize;
    let first = cur.take((1 + h).div_ceil(8), WHAT)?;
    let present_stored = first[0] & 1 != 0;
    check_tail(first, 1 + h, WHAT)?;
    out.n_het = 0;
    if !present_stored {
        extract(first, 1, h, &mut out.swapped);
        out.present.clear();
        out.n_het = n_het;
        return Ok(());
    }
    extract(first, 1, h, &mut out.present);
    let p = out
        .present
        .iter()
        .map(|w| w.count_ones() as usize)
        .sum::<usize>();
    if p == 0 {
        return Err(PgenError::Invalid {
            what: WHAT,
            detail: "phasepresent has no set bits".into(),
        });
    }
    let info = cur.take(p.div_ceil(8), WHAT)?;
    check_tail(info, p, WHAT)?;
    extract(info, 0, p, &mut out.swapped);
    out.n_het = n_het;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::HetPhase::*;
    use super::*;

    fn parse(bytes: &[u8], h: u32) -> (Result<()>, Phase, usize) {
        let mut cur = Cursor::new(bytes);
        let mut ph = Phase::default();
        let r = parse_phase(&mut cur, h, &mut ph);
        (r, ph, cur.pos())
    }

    #[test]
    fn explicit_present() {
        // bit0=1; present bits 1..=5 = [1,0,1,1,0] -> bits 1,3,4 ; byte0 = 1+2+8+16 = 27
        // swapped [0,1,1] -> 0b110 = 6
        let (r, ph, pos) = parse(&[27, 6, 0xff], 5);
        r.unwrap();
        assert_eq!(pos, 2);
        let want = [Unswapped, Unphased, Swapped, Swapped, Unphased];
        assert_eq!(ph.iter().collect::<Vec<_>>(), want);
        for (j, w) in want.iter().enumerate() {
            assert_eq!(ph.het(j as u32), *w);
        }
        assert_eq!(ph.het(5), Unphased);
    }

    #[test]
    fn all_phased_crossing_byte() {
        // H=9: bits 1..=9; swapped at het 0, 7, 8 -> bits 1, 8, 9 -> byte0=2, byte1=0b11
        let (r, ph, pos) = parse(&[2, 3], 9);
        r.unwrap();
        assert_eq!(pos, 2);
        let got: Vec<_> = ph.iter().collect();
        for (j, g) in got.iter().enumerate() {
            let sw = matches!(j, 0 | 7 | 8);
            assert_eq!(*g, if sw { Swapped } else { Unswapped });
            assert_eq!(ph.het(j as u32), *g);
        }
    }

    #[test]
    fn present_all_zero_invalid() {
        assert!(parse(&[1, 0], 5).0.is_err());
    }

    #[test]
    fn errors() {
        assert!(parse(&[0], 0).0.is_err());
        assert!(parse(&[], 3).0.is_err()); // truncated
        assert!(parse(&[27], 5).0.is_err()); // missing phaseinfo
        assert!(parse(&[27, 8], 5).0.is_err()); // info tail bit (P=3, bit 3)
        assert!(parse(&[0x80], 5).0.is_err()); // tail bit in byte 0 (bit 7 > 5)
    }

    #[test]
    fn cur_left_at_end_and_reuse() {
        let bytes = [2u8, 3, 77];
        let mut cur = Cursor::new(&bytes);
        let mut ph = Phase::default();
        parse_phase(&mut cur, 9, &mut ph).unwrap();
        assert_eq!(cur.pos(), 2);
        let mut cur = Cursor::new(&[27, 6]);
        parse_phase(&mut cur, 5, &mut ph).unwrap();
        assert_eq!(ph.n_het(), 5);
        assert_eq!(ph.het(1), Unphased);
    }

    #[test]
    fn present_all_set() {
        // H=9, all present (P == H): byte0 = 1 | bits1..7, byte1 = bits 8,9 -> 0b11; info 9 bits
        let (r, ph, pos) = parse(&[0xff, 0x03, 0b0101_0101, 0x01], 9);
        r.unwrap();
        assert_eq!(pos, 4);
        for j in 0..9u32 {
            assert_eq!(ph.het(j), if j % 2 == 0 { Swapped } else { Unswapped });
        }
        assert_eq!(ph.iter().filter(|p| *p == Swapped).count(), 5);
    }

    #[test]
    fn large_present_matches_iter() {
        let h = 300usize;
        let present: Vec<bool> = (0..h).map(|j| j % 3 != 1).collect();
        let p = present.iter().filter(|&&x| x).count();
        let sw: Vec<bool> = (0..p).map(|k| k % 5 == 0).collect();
        let mut b0 = vec![0u8; (1 + h).div_ceil(8)];
        b0[0] |= 1;
        for (j, &x) in present.iter().enumerate() {
            if x {
                b0[(j + 1) / 8] |= 1 << ((j + 1) % 8);
            }
        }
        let mut b1 = vec![0u8; p.div_ceil(8)];
        for (k, &x) in sw.iter().enumerate() {
            if x {
                b1[k / 8] |= 1 << (k % 8);
            }
        }
        b0.extend(b1);
        let (r, ph, pos) = parse(&b0, h as u32);
        r.unwrap();
        assert_eq!(pos, b0.len());
        let it: Vec<_> = ph.iter().collect();
        let mut k = 0;
        for j in 0..h {
            let want = if !present[j] {
                Unphased
            } else {
                k += 1;
                if sw[k - 1] { Swapped } else { Unswapped }
            };
            assert_eq!(it[j], want);
            assert_eq!(ph.het(j as u32), want);
        }
    }
}
