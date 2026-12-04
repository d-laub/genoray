//! Site table and 16 kb sub-index of an SVAR3 chunk, plus the bitset and
//! bounds-checked cursor helpers the chunk codec shares. The byte layout of
//! both sections is documented in [`super::chunk`].

use std::ops::Range;

use super::chunk::{ChunkError, Class, SUBBLOCK_SHIFT, SiteIn, SiteOut};
use super::pack::{PackedView, pack_for, try_read_packed, write_packed};

// ---------------------------------------------------------------- bit helpers

#[inline]
pub(super) fn rd_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// u64 word `w` of an LE bitset; 0 past the end.
#[inline]
pub(super) fn word_at(bits: &[u8], w: usize) -> u64 {
    bits.get(w * 8..w * 8 + 8)
        .map_or(0, |s| u64::from_le_bytes(s.try_into().unwrap()))
}

/// Bit `i` of an LE, LSB-first bitset; `false` past the end.
#[inline]
pub(super) fn bit_at(bits: &[u8], i: usize) -> bool {
    bits.get(i >> 3).is_some_and(|b| (b >> (i & 7)) & 1 == 1)
}

/// Mask keeping bits `< lim` of a word (`lim` may exceed 64).
#[inline]
pub(super) fn low_mask(lim: usize) -> u64 {
    if lim >= 64 { !0 } else { (1u64 << lim) - 1 }
}

/// Set bits of `bits` in `[a, b)`.
pub(super) fn popcount_range(bits: &[u8], a: usize, b: usize) -> u32 {
    if a >= b {
        return 0;
    }
    let (wa, wb) = (a >> 6, (b - 1) >> 6);
    (wa..=wb)
        .map(|w| {
            let mut x = word_at(bits, w) & low_mask(b - w * 64);
            if w == wa {
                x &= !0u64 << (a & 63);
            }
            x.count_ones()
        })
        .sum()
}

pub(super) fn push_words(buf: &mut Vec<u8>, words: &[u64]) {
    for w in words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
}

/// Bounds-checked sequential reader over one section (`bytes` ends at the
/// section end).
pub(super) struct Cursor<'a> {
    pub bytes: &'a [u8],
    pub at: usize,
    pub what: &'static str,
}

impl<'a> Cursor<'a> {
    pub fn packed(&mut self, want_len: Option<u32>) -> Result<PackedView<'a>, ChunkError> {
        let (v, next) =
            try_read_packed(self.bytes, self.at).ok_or(ChunkError::Corrupt(self.what))?;
        if want_len.is_some_and(|w| w != v.len) {
            return Err(ChunkError::Corrupt(self.what));
        }
        self.at = next;
        Ok(v)
    }

    pub fn words(&mut self, n_words: usize) -> Result<&'a [u8], ChunkError> {
        let end = self.at + n_words * 8;
        let s = self
            .bytes
            .get(self.at..end)
            .ok_or(ChunkError::Corrupt(self.what))?;
        self.at = end;
        Ok(s)
    }

    pub fn finish(&self) -> Result<(), ChunkError> {
        (self.at == self.bytes.len())
            .then_some(())
            .ok_or(ChunkError::Corrupt(self.what))
    }
}

// -------------------------------------------------------------------- writers

fn write_class(buf: &mut Vec<u8>, sites: &[SiteIn]) {
    let col = |f: &dyn Fn(&SiteIn) -> u32| sites.iter().map(f).collect::<Vec<u32>>();
    let cont = |s: &SiteIn| s.cont_start.is_some();
    for c in [
        col(&|s| s.pos_off),
        col(&|s| s.key),
        col(&|s| s.cs_row),
        col(&|s| s.del_len),
        col(&|s| if cont(s) { 0 } else { s.carriers.len() as u32 }),
        col(&|s| if cont(s) { 0 } else { s.missing.len() as u32 }),
    ] {
        write_packed(buf, &pack_for(&c));
    }
    let (idx, start): (Vec<u32>, Vec<u32>) = sites
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.cont_start.map(|x| (i as u32, x as u32)))
        .unzip();
    write_packed(buf, &pack_for(&idx));
    write_packed(buf, &pack_for(&start));
}

/// Append the `site_table` section: both classes' columns, then the
/// `dense_c` / `dense_m` flag bitsets.
pub(super) fn write_site_table(
    buf: &mut Vec<u8>,
    snp: &[SiteIn],
    indel: &[SiteIn],
    flags: &[Vec<u64>; 2],
) {
    write_class(buf, snp);
    write_class(buf, indel);
    push_words(buf, &flags[0]);
    push_words(buf, &flags[1]);
}

/// Number of sub-index entries covering every site's `pos_off`.
pub(super) fn n_subblocks(snp: &[SiteIn], indel: &[SiteIn]) -> u32 {
    snp.iter()
        .chain(indel)
        .map(|s| (s.pos_off >> SUBBLOCK_SHIFT) + 1)
        .max()
        .unwrap_or(0)
}

/// Append the `site_subidx` section (`n_sb + 1` entries per column).
pub(super) fn write_subidx(
    buf: &mut Vec<u8>,
    snp: &[SiteIn],
    indel: &[SiteIn],
    flags: &[Vec<u64>; 2],
    n_sb: u32,
) {
    let flag_bytes = flags.each_ref().map(|f| {
        let mut b = Vec::with_capacity(f.len() * 8);
        push_words(&mut b, f);
        b
    });
    let mut class_off = 0usize;
    for class in [snp, indel] {
        let first: Vec<u32> = (0..=n_sb)
            .map(|sb| {
                (class_off + class.partition_point(|s| (s.pos_off >> SUBBLOCK_SHIFT) < sb)) as u32
            })
            .collect();
        write_packed(buf, &pack_for(&first));
        for fb in &flag_bytes {
            let ranks: Vec<u32> = first
                .iter()
                .map(|&i| popcount_range(fb, 0, i as usize))
                .collect();
            write_packed(buf, &pack_for(&ranks));
        }
        class_off += class.len();
    }
}

// --------------------------------------------------------------------- reader

#[derive(Debug, Clone, Copy)]
struct ClassCols<'a> {
    pos: PackedView<'a>,
    key: PackedView<'a>,
    cs_row: PackedView<'a>,
    del_len: PackedView<'a>,
    n_c: PackedView<'a>,
    n_m: PackedView<'a>,
    cont_idx: PackedView<'a>,
    cont_start: PackedView<'a>,
}

#[derive(Debug, Clone, Copy)]
struct SubCols<'a> {
    first: PackedView<'a>,
    /// Dense rank at `first`, per call kind (carrier, missing).
    rank: [PackedView<'a>; 2],
}

/// Parsed, validated site table + sub-index of one chunk.
#[derive(Debug, Clone, Copy)]
pub(super) struct SiteTable<'a> {
    n_snp: u32,
    n_indel: u32,
    n_sb: u32,
    n_dense: [u32; 2],
    cols: [ClassCols<'a>; 2],
    /// `dense_c`, `dense_m` flag bitsets over all sites.
    pub flags: [&'a [u8]; 2],
    sub: [SubCols<'a>; 2],
}

impl<'a> SiteTable<'a> {
    /// Parse `bytes[st]` (site_table) and `bytes[sub]` (site_subidx),
    /// checking every column against the header counts. `check_ranks`
    /// adds the O(sites / 64) checks that the dense flags and sub-index
    /// ranks agree; skip them only for bytes that already passed them.
    #[allow(clippy::too_many_arguments)]
    pub fn parse(
        bytes: &'a [u8],
        st: Range<usize>,
        sub: Range<usize>,
        n_snp: u32,
        n_indel: u32,
        n_sb: u32,
        n_dense: [u32; 2],
        check_ranks: bool,
    ) -> Result<Self, ChunkError> {
        let n = n_snp + n_indel;
        let mut cur = Cursor {
            bytes: &bytes[..st.end],
            at: st.start,
            what: "site_table",
        };
        let mut class_cols = |nk: u32| -> Result<ClassCols<'a>, ChunkError> {
            let [pos, key, cs_row, del_len, n_c, n_m] = [(); 6].map(|_| cur.packed(Some(nk)));
            let cont_idx = cur.packed(None)?;
            let cont_start = cur.packed(Some(cont_idx.len))?;
            if cont_idx.len > nk {
                return Err(ChunkError::Corrupt("site_table"));
            }
            Ok(ClassCols {
                pos: pos?,
                key: key?,
                cs_row: cs_row?,
                del_len: del_len?,
                n_c: n_c?,
                n_m: n_m?,
                cont_idx,
                cont_start,
            })
        };
        let cols = [class_cols(n_snp)?, class_cols(n_indel)?];
        let flag_words = (n as usize).div_ceil(64);
        let flags = [cur.words(flag_words)?, cur.words(flag_words)?];
        cur.finish()?;
        for k in 0..2 {
            if check_ranks && popcount_range(flags[k], 0, n as usize) != n_dense[k] {
                return Err(ChunkError::Corrupt("site_table"));
            }
        }

        // n_sb must be exactly what the writer derives from the last (largest)
        // pos_off of each class: 0 for an empty chunk, else at most
        // (u32::MAX >> 14) + 1. This bounds the validation loop below, since
        // width-0 packed columns cost 16 bytes whatever their length.
        let want_sb = [(n_snp, &cols[0]), (n_indel, &cols[1])]
            .iter()
            .filter(|(nk, _)| *nk > 0)
            .map(|(nk, c)| (c.pos.get(nk - 1) >> SUBBLOCK_SHIFT) + 1)
            .max()
            .unwrap_or(0);
        if n_sb != want_sb {
            return Err(ChunkError::Corrupt("site_subidx"));
        }
        let mut cur = Cursor {
            bytes: &bytes[..sub.end],
            at: sub.start,
            what: "site_subidx",
        };
        let mut sub_cols = |cr: Range<u32>| -> Result<SubCols<'a>, ChunkError> {
            let first = cur.packed(Some(n_sb + 1))?;
            let rank = [cur.packed(Some(n_sb + 1))?, cur.packed(Some(n_sb + 1))?];
            if !check_ranks {
                return Ok(SubCols { first, rank });
            }
            // Each rank must be exactly the dense flags set before `first`:
            // a dense rank derived from it then stays below `n_dense`.
            // `first` is nondecreasing, so count incrementally (O(n / 64)).
            let mut last = cr.start;
            let mut want = [
                popcount_range(flags[0], 0, last as usize),
                popcount_range(flags[1], 0, last as usize),
            ];
            for sb in 0..=n_sb {
                let f = first.get(sb);
                if f < last || f > cr.end {
                    return Err(ChunkError::Corrupt("site_subidx"));
                }
                for (k, w) in want.iter_mut().enumerate() {
                    *w += popcount_range(flags[k], last as usize, f as usize);
                    if rank[k].get(sb) != *w {
                        return Err(ChunkError::Corrupt("site_subidx"));
                    }
                }
                last = f;
            }
            if last != cr.end {
                return Err(ChunkError::Corrupt("site_subidx"));
            }
            Ok(SubCols { first, rank })
        };
        let sub = [sub_cols(0..n_snp)?, sub_cols(n_snp..n)?];
        cur.finish()?;

        Ok(SiteTable {
            n_snp,
            n_indel,
            n_sb,
            n_dense,
            cols,
            flags,
            sub,
        })
    }

    fn n_total(&self) -> u32 {
        self.n_snp + self.n_indel
    }

    pub fn class_range(&self, c: Class) -> Range<u32> {
        match c {
            Class::Snp => 0..self.n_snp,
            Class::Indel => self.n_snp..self.n_total(),
        }
    }

    /// (class, class-local index) of global site `i`.
    fn locate(&self, i: u32) -> (Class, u32) {
        if i < self.n_snp {
            (Class::Snp, i)
        } else {
            (Class::Indel, i - self.n_snp)
        }
    }

    /// Row `idx`; `idx` must be `< n_snp + n_indel`.
    pub fn row(&self, idx: u32) -> SiteOut {
        let (class, local) = self.locate(idx);
        let c = &self.cols[class as usize];
        let j = c.cont_idx.lower_bound(local);
        let cont_start =
            (j < c.cont_idx.len && c.cont_idx.get(j) == local).then(|| c.cont_start.get(j) as i32);
        SiteOut {
            pos_off: c.pos.get(local),
            key: c.key.get(local),
            cs_row: c.cs_row.get(local),
            cont_start,
            del_len: c.del_len.get(local),
            class,
            n_carrier: c.n_c.get(local),
            n_missing: c.n_m.get(local),
        }
    }

    /// First global site index of class `c` with `pos_off >= p`.
    pub fn first_ge(&self, c: Class, p: u32) -> u32 {
        let cr = self.class_range(c);
        let sb = p >> SUBBLOCK_SHIFT;
        if sb >= self.n_sb {
            return cr.end;
        }
        let s = &self.sub[c as usize];
        let lo = s.first.get(sb).clamp(cr.start, cr.end);
        let hi = s.first.get(sb + 1).clamp(lo, cr.end);
        let pos = &self.cols[c as usize].pos;
        let (mut a, mut b) = (lo - cr.start, hi - cr.start);
        while a < b {
            let mid = a + (b - a) / 2;
            if pos.get(mid) < p {
                a = mid + 1;
            } else {
                b = mid;
            }
        }
        a + cr.start
    }

    /// Number of `kind`-dense sites (0 = carrier, 1 = missing) before global
    /// site `i`: sub-index rank + popcount of the flags since the sub-block's
    /// first site.
    pub fn dense_rank(&self, kind: usize, i: u32) -> u32 {
        if i >= self.n_total() {
            return self.n_dense[kind];
        }
        let (class, local) = self.locate(i);
        let k = class as usize;
        let sb = (self.cols[k].pos.get(local) >> SUBBLOCK_SHIFT).min(self.n_sb - 1);
        let s = &self.sub[k];
        let first = s.first.get(sb).min(i);
        s.rank[kind].get(sb) + popcount_range(self.flags[kind], first as usize, i as usize)
    }
}
