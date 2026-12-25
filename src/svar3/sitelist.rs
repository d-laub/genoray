//! Compact callset site list (spec §5.2, decision 12; Wave C): one class's
//! sorted `(pos, key)` rows as `callsets/{i}/{snp,indel}/sites.bin`.
//!
//! Rows are grouped in blocks of [`ROWS_PER_BLOCK`]. Within a block, `pos`
//! is Elias-Fano coded relative to the block's first position, and `key` is
//! an index into the class's sorted key dictionary, frame-of-reference
//! packed. Every row is addressable in O(1) (a select over at most 6 words),
//! and a lookup by position or `(pos, key)` is a binary search over the
//! block heads, then over the rows of one block: O(log n), zero-copy over
//! the mmapped file.
//!
//! # Layout (little-endian, every part 8-byte aligned)
//!
//! | off | type    | field                                                  |
//! |-----|---------|--------------------------------------------------------|
//! | 0   | [u8; 8] | magic `b"SV3SITES"`                                    |
//! | 8   | u16     | version = 1 (major; readers refuse others)             |
//! | 10  | u16     | `flags`: bits 0-7 required, 8-15 optional (all 0 now)  |
//! | 12  | u32     | `n_rows`                                               |
//! | 16  | u32     | `n_dict`: distinct keys                                |
//! | 20  | u32     | `n_blocks` = `ceil(n_rows / 128)`                      |
//! | 24  | u64     | `n_words`: u64 words of block data                     |
//! | 32  | u32 × `n_dict` | the distinct keys, strictly ascending, then zero padding to 8 bytes |
//! |     | 16 B × `n_blocks` | block heads                                  |
//! |     | u64 × `n_words` | block data                                     |
//!
//! Block head (16 bytes): `first` u32 (the block's first position),
//! `word_off` u32 (its data's first word), `idx_base` u32, then u8 `l`
//! (<= 31), u8 `iw` (<= 32), u8 `n_high` (high-part words), u8 zero.
//!
//! Block data, for its `m` rows (128, the last block fewer) with
//! `rel[j] = pos[j] - first`: the low parts (`m` × `l` bits, `rel & (2^l -
//! 1)`), the high parts (`n_high` words: bit `(rel[j] >> l) + j` set for each
//! row), then the key indices (`m` × `iw` bits of `idx - idx_base`). Each
//! part is LSB-first in whole u64 words; blocks follow each other with no
//! gap (`word_off` is the running sum). The writer picks `l = floor(log2(
//! rel[m-1] / m))` (0 when that is below 1), so the high part needs at most
//! `3m` bits.
//!
//! Rows are sorted by `(pos, key)`, and the dictionary is sorted, so key
//! index order is key order. Duplicate rows (equal `(pos, key)`) are kept,
//! in list order (chunk records name them by ordinal, `dup`).
//!
//! # Format evolution (spec §6.1)
//!
//! As a chunk's header ([`super::chunk`]): an unknown required `flags` bit
//! makes a reader refuse the list; an optional bit may append a trailing
//! extension of whole u64 words after the block data, which readers that
//! do not know the bit skip. Without an optional bit the file ends exactly
//! at the block data. (Version 1 files written before the split read the
//! same: the old u32 version 1 is u16 version 1 and flags 0.)
//!
//! # Corruption
//!
//! [`SiteList::parse`] checks the header, the exact size, the dictionary
//! order and every block head in O(n_dict + n_blocks). Row accessors never
//! panic: bits past a part read as 0 and an index past the dictionary reads
//! as key 0, so corrupt rows give wrong answers, not a crash (as the raw
//! columns they replace did).

use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;

use rayon::prelude::*;

use super::pack::BitWriter;

/// Rows per block.
pub const ROWS_PER_BLOCK: usize = 128;
const MAGIC: &[u8; 8] = b"SV3SITES";
const VERSION: u16 = 1;
/// Required `flags` bits this build reads: none yet.
const KNOWN_REQUIRED_FLAGS: u16 = 0;
const REQUIRED_FLAGS_MASK: u16 = 0x00ff;
const HEADER: usize = 32;
const HEAD: usize = 16;

#[inline]
fn rd_u32(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4)
        .map_or(0, |s| u32::from_le_bytes(s.try_into().unwrap()))
}

/// u64 word `w` of `b` (0 past the end).
#[inline]
fn word(b: &[u8], w: usize) -> u64 {
    let at = w.checked_mul(8);
    at.and_then(|at| b.get(at..at.checked_add(8)?))
        .map_or(0, |s| u64::from_le_bytes(s.try_into().unwrap()))
}

/// `width` (<= 32) bits at bit `bit` of the word stream `b`.
#[inline]
fn bits(b: &[u8], bit: usize, width: u32) -> u32 {
    if width == 0 {
        return 0;
    }
    let (w, off) = (bit >> 6, bit & 63);
    let mut v = word(b, w) >> off;
    if off + width as usize > 64 {
        v |= word(b, w + 1) << (64 - off);
    }
    (v & ((1u64 << width) - 1)) as u32
}

/// Position of the `k`-th (0-based) set bit of `x`; `k < popcount(x)`.
#[inline]
fn select_in_word(mut x: u64, mut k: u32) -> u32 {
    let mut shift = 0;
    loop {
        let c = (x & 0xFF).count_ones();
        if k < c || x == 0 {
            break;
        }
        k -= c;
        x >>= 8;
        shift += 8;
    }
    for _ in 0..k {
        x &= x.wrapping_sub(1);
    }
    shift + x.trailing_zeros().min(63)
}

fn bit_width(v: u32) -> u32 {
    32 - v.leading_zeros()
}

// --------------------------------------------------------------------- writer

/// Rows encoded in parallel between two writes (a multiple of
/// [`ROWS_PER_BLOCK`]).
const BATCH_ROWS: usize = 8192 * ROWS_PER_BLOCK;
/// Rows of one parallel task.
const TASK_ROWS: usize = 256 * ROWS_PER_BLOCK;

/// One task's blocks: each block's head (without `word_off`) and word count,
/// and the blocks' words as file bytes.
struct Blocks {
    heads: Vec<([u8; HEAD - 4], u32)>,
    bytes: Vec<u8>,
}

fn encode_blocks(pos: &[u32], key: &[u32], dict: &[u32]) -> Blocks {
    let mut out = Blocks {
        heads: Vec::with_capacity(pos.len().div_ceil(ROWS_PER_BLOCK)),
        bytes: Vec::new(),
    };
    for (bp, bk) in pos.chunks(ROWS_PER_BLOCK).zip(key.chunks(ROWS_PER_BLOCK)) {
        let (head, words) = encode_block(bp, bk, dict);
        out.heads
            .push((head.try_into().unwrap(), words.len() as u32));
        for w in words {
            out.bytes.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

/// Streams one list to `out`: the header and dictionary, a gap for the block
/// heads, then the block data; [`Self::finish`] fills in the heads and the
/// word count.
struct ListWriter<'a, W> {
    out: &'a mut W,
    dict: &'a [u32],
    n_rows: u32,
    /// Where the list and its heads start in `out`.
    start: u64,
    heads_at: u64,
    heads: Vec<u8>,
    n_words: u64,
    rows: u64,
    last: Option<(u32, u32)>,
}

impl<'a, W: Write + Seek> ListWriter<'a, W> {
    fn new(n_rows: u32, dict: &'a [u32], out: &'a mut W) -> io::Result<Self> {
        let n_dict = u32::try_from(dict.len()).map_err(|_| invalid("site list dictionary"))?;
        if n_dict > n_rows || (n_rows > 0) != (n_dict > 0) {
            return Err(invalid("site list row and dictionary counts disagree"));
        }
        let n_blocks = (n_rows as usize).div_ceil(ROWS_PER_BLOCK);
        let start = out.stream_position()?;
        let mut head = Vec::with_capacity(HEADER + (4 * dict.len()).next_multiple_of(8));
        head.extend_from_slice(MAGIC);
        head.extend_from_slice(&VERSION.to_le_bytes());
        head.extend_from_slice(&0u16.to_le_bytes()); // flags
        head.extend_from_slice(&n_rows.to_le_bytes());
        head.extend_from_slice(&n_dict.to_le_bytes());
        head.extend_from_slice(&(n_blocks as u32).to_le_bytes());
        head.extend_from_slice(&0u64.to_le_bytes()); // n_words, patched
        for d in dict {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.resize(head.len().next_multiple_of(8), 0);
        out.write_all(&head)?;
        let heads_at = start + head.len() as u64;
        io::copy(&mut io::repeat(0).take((HEAD * n_blocks) as u64), out)?;
        Ok(Self {
            out,
            dict,
            n_rows,
            start,
            heads_at,
            heads: Vec::with_capacity(HEAD * n_blocks),
            n_words: 0,
            rows: 0,
            last: None,
        })
    }

    /// Append rows, sorted by `(pos, key)` after those before. Every call but
    /// the last takes whole blocks.
    fn push(&mut self, pos: &[u32], key: &[u32]) -> io::Result<()> {
        assert_eq!(pos.len(), key.len(), "pos/key length mismatch");
        if pos.is_empty() {
            return Ok(());
        }
        debug_assert!(self.rows.is_multiple_of(ROWS_PER_BLOCK as u64));
        if self.rows + pos.len() as u64 > self.n_rows as u64 {
            return Err(invalid("site list has more rows than declared"));
        }
        debug_assert!(
            self.last
                .into_iter()
                .chain(pos.iter().copied().zip(key.iter().copied()))
                .is_sorted(),
            "site list not sorted by (pos, key)"
        );
        self.last = Some((pos[pos.len() - 1], key[key.len() - 1]));
        self.rows += pos.len() as u64;
        let dict = self.dict;
        for (pos, key) in pos.chunks(BATCH_ROWS).zip(key.chunks(BATCH_ROWS)) {
            // Blocks are independent and word-aligned: encode them in
            // parallel and write them in order; each block's `word_off` is
            // the words before it.
            let parts: Vec<Blocks> = pos
                .par_chunks(TASK_ROWS)
                .zip(key.par_chunks(TASK_ROWS))
                .map(|(p, k)| encode_blocks(p, k, dict))
                .collect();
            for part in parts {
                for (head, n_words) in part.heads {
                    let word_off = u32::try_from(self.n_words)
                        .map_err(|_| invalid("site list exceeds u32 words"))?;
                    self.heads.extend_from_slice(&head[..4]);
                    self.heads.extend_from_slice(&word_off.to_le_bytes());
                    self.heads.extend_from_slice(&head[4..]);
                    self.n_words += n_words as u64;
                }
                self.out.write_all(&part.bytes)?;
            }
        }
        Ok(())
    }

    /// Fill in the heads and the word count; `out` is left at the list's end.
    fn finish(self) -> io::Result<()> {
        if self.rows != self.n_rows as u64 {
            return Err(invalid("site list has fewer rows than declared"));
        }
        let end = self.out.stream_position()?;
        self.out.seek(SeekFrom::Start(self.heads_at))?;
        self.out.write_all(&self.heads)?;
        self.out.seek(SeekFrom::Start(self.start + 24))?;
        self.out.write_all(&self.n_words.to_le_bytes())?;
        self.out.seek(SeekFrom::Start(end))?;
        Ok(())
    }
}

/// Write the site list of `n_rows` rows to `out`, from its current position,
/// taking the rows in batches: `next` fills the (empty) `pos` / `key` vectors
/// with the next rows, of any number, and returns `false` on the call after
/// which none remain (rows filled by that call are still taken). Rows are
/// sorted by `(pos, key)` across batches and `dict` is their distinct keys,
/// ascending. `out` is left at the list's end; it is not flushed.
///
/// A row count other than `n_rows`, or block data over `u32::MAX` words, is
/// [`io::ErrorKind::InvalidInput`]. Panics if a key is not in `dict`.
///
/// Peak memory, besides `dict` and the caller's batch: the block heads (16 B
/// per 128 rows), a copy of the current batch plus under 128 carried rows
/// (8 B per row), and the encoded words of at most 2^20 rows.
pub fn encode_to<W: Write + Seek>(
    n_rows: u32,
    dict: &[u32],
    mut next: impl FnMut(&mut Vec<u32>, &mut Vec<u32>) -> io::Result<bool>,
    out: &mut W,
) -> io::Result<()> {
    let mut list = ListWriter::new(n_rows, dict, out)?;
    // Rows not yet written, and the batch being filled.
    let (mut pos, mut key) = (Vec::new(), Vec::new());
    let (mut more_pos, mut more_key) = (Vec::new(), Vec::new());
    loop {
        let more = next(&mut more_pos, &mut more_key)?;
        if more_pos.len() != more_key.len() {
            return Err(invalid("pos/key length mismatch"));
        }
        if pos.is_empty() {
            std::mem::swap(&mut pos, &mut more_pos);
            std::mem::swap(&mut key, &mut more_key);
        } else {
            pos.append(&mut more_pos);
            key.append(&mut more_key);
        }
        let n = if more {
            pos.len() / ROWS_PER_BLOCK * ROWS_PER_BLOCK
        } else {
            pos.len()
        };
        list.push(&pos[..n], &key[..n])?;
        pos.drain(..n);
        key.drain(..n);
        if !more {
            return list.finish();
        }
    }
}

/// Serialize one class's site list. `pos` / `key` are parallel and sorted
/// by `(pos, key)`.
pub fn encode(pos: &[u32], key: &[u32]) -> Vec<u8> {
    assert_eq!(pos.len(), key.len(), "pos/key length mismatch");
    let n = u32::try_from(pos.len()).expect("site list exceeds u32 rows");
    let mut dict: Vec<u32> = key.to_vec();
    dict.sort_unstable();
    dict.dedup();
    let mut out = io::Cursor::new(Vec::new());
    ListWriter::new(n, &dict, &mut out)
        .and_then(|mut list| {
            list.push(pos, key)?;
            list.finish()
        })
        // Writes to a `Vec` cannot fail: only the u32 word limit can.
        .expect("site list exceeds u32 words");
    out.into_inner()
}

/// One block's head (`first`, then `imin`, `l`, `iw`, `n_high`, 0, with the
/// `word_off` slot left out) and its bitstream words.
fn encode_block(bp: &[u32], bk: &[u32], dict: &[u32]) -> (Vec<u8>, Vec<u64>) {
    let mut data = BitWriter::default();
    let m = bp.len() as u32;
    let first = bp[0];
    let span = bp[bp.len() - 1] - first;
    let l = if span / m == 0 {
        0
    } else {
        bit_width(span / m) - 1
    };
    let idx: Vec<u32> = bk
        .iter()
        .map(|k| dict.binary_search(k).unwrap() as u32)
        .collect();
    let (imin, imax) = (*idx.iter().min().unwrap(), *idx.iter().max().unwrap());
    let iw = bit_width(imax - imin);
    let lmask = (1u64 << l) - 1;
    for &p in bp {
        data.push((p - first) as u64 & lmask, l as usize);
    }
    pad(&mut data);
    let n_high_bits = (span >> l) as usize + bp.len();
    let mut high = vec![0u64; n_high_bits.div_ceil(64)];
    for (j, &p) in bp.iter().enumerate() {
        let b = ((p - first) >> l) as usize + j;
        high[b >> 6] |= 1 << (b & 63);
    }
    let n_high = u8::try_from(high.len()).expect("high part exceeds 255 words");
    for w in high {
        data.push(w, 64);
    }
    for &i in &idx {
        data.push((i - imin) as u64, iw as usize);
    }
    pad(&mut data);
    let mut head = Vec::with_capacity(HEAD - 4);
    head.extend_from_slice(&first.to_le_bytes());
    head.extend_from_slice(&imin.to_le_bytes());
    head.extend_from_slice(&[l as u8, iw as u8, n_high, 0]);
    (head, data.words)
}

/// Pad the bitstream to a whole word.
fn pad(w: &mut BitWriter) {
    let rem = w.n_bits & 63;
    if rem != 0 {
        w.n_bits += 64 - rem;
    }
}

// --------------------------------------------------------------------- reader

/// Where the parts of a validated `sites.bin` lie. Holds no borrow: pair it
/// with the same bytes it was parsed from ([`Self::view`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct SiteListLayout {
    n_rows: u32,
    n_dict: u32,
    dict: usize,
    heads: usize,
    data: usize,
}

/// One class's site list over its bytes.
#[derive(Debug, Clone, Copy)]
pub struct SiteList<'a> {
    b: &'a [u8],
    l: SiteListLayout,
}

/// A decoded block head.
#[derive(Debug, Clone, Copy)]
struct Head {
    first: u32,
    /// Byte offsets of the low, high and index parts.
    low: usize,
    high: usize,
    idx: usize,
    l: u32,
    iw: u32,
    n_high: usize,
    idx_base: u32,
}

impl SiteListLayout {
    /// Validate `b` as a `sites.bin` (module doc, "Corruption").
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        if b.len() < HEADER || &b[..8] != MAGIC {
            return Err("not an SVAR3 site list (bad magic)".into());
        }
        let version = u16::from_le_bytes([b[8], b[9]]);
        if version != VERSION {
            return Err(format!("site list version {version}, expected {VERSION}"));
        }
        let flags = u16::from_le_bytes([b[10], b[11]]);
        let unknown = flags & REQUIRED_FLAGS_MASK & !KNOWN_REQUIRED_FLAGS;
        if unknown != 0 {
            return Err(format!(
                "site list uses required format flags {unknown:#06x} this genoray does not \
                 support; upgrade genoray"
            ));
        }
        let has_ext = flags & !REQUIRED_FLAGS_MASK != 0;
        let (n_rows, n_dict, n_blocks) = (rd_u32(b, 12), rd_u32(b, 16), rd_u32(b, 20));
        let n_words = u64::from_le_bytes(b[24..32].try_into().unwrap());
        if n_blocks as usize != (n_rows as usize).div_ceil(ROWS_PER_BLOCK)
            || n_dict > n_rows
            || (n_rows > 0) != (n_dict > 0)
        {
            return Err("site list header counts disagree".into());
        }
        let dict = HEADER;
        // u64 arithmetic: `4 * n_dict` can exceed `usize` on 32-bit targets.
        let heads64 = dict as u64 + (4 * n_dict as u64).next_multiple_of(8);
        let data64 = heads64 + HEAD as u64 * n_blocks as u64;
        let want = (n_words as u128) * 8 + data64 as u128;
        let len = b.len() as u128;
        if len != want && !(has_ext && len > want && (len - want).is_multiple_of(8)) {
            return Err(format!("site list is {} bytes, expected {want}", b.len()));
        }
        // `data64 <= b.len()`, so both fit `usize`.
        let (heads, data) = (heads64 as usize, data64 as usize);
        let l = SiteListLayout {
            n_rows,
            n_dict,
            dict,
            heads,
            data,
        };
        let v = l.view(b);
        for i in 1..n_dict as usize {
            if rd_u32(b, dict + 4 * (i - 1)) >= rd_u32(b, dict + 4 * i) {
                return Err("site list key dictionary is not strictly ascending".into());
            }
        }
        let mut next = 0u64;
        let mut last_first = 0u32;
        for blk in 0..n_blocks as usize {
            let h = heads + HEAD * blk;
            let (first, off, base) = (rd_u32(b, h), rd_u32(b, h + 4), rd_u32(b, h + 8));
            let (lw, iw, n_high, z) = (b[h + 12], b[h + 13], b[h + 14], b[h + 15]);
            let m = v.block_rows(blk) as u64;
            if off as u64 != next
                || lw > 31
                || iw > 32
                || z != 0
                || (n_high as u64) * 64 < m
                || base >= n_dict
                || first < last_first
            {
                return Err(format!("site list block {blk} head is corrupt"));
            }
            last_first = first;
            next += (m * lw as u64).div_ceil(64) + n_high as u64 + (m * iw as u64).div_ceil(64);
        }
        if next != n_words {
            return Err("site list block data size disagrees with its heads".into());
        }
        Ok(l)
    }

    /// The list over `b`, the bytes this layout was parsed from.
    pub fn view<'a>(&self, b: &'a [u8]) -> SiteList<'a> {
        SiteList { b, l: *self }
    }

    pub fn n_rows(&self) -> usize {
        self.n_rows as usize
    }
}

impl<'a> SiteList<'a> {
    pub fn n_rows(&self) -> usize {
        self.l.n_rows as usize
    }

    /// The distinct keys, ascending.
    pub fn dict(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.l.n_dict as usize).map(|i| rd_u32(self.b, self.l.dict + 4 * i))
    }

    /// Index of `key` in the dictionary, if present.
    fn dict_index(&self, key: u32) -> Option<u32> {
        let (mut lo, mut hi) = (0u32, self.l.n_dict);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if rd_u32(self.b, self.l.dict + 4 * mid as usize) < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        (lo < self.l.n_dict && rd_u32(self.b, self.l.dict + 4 * lo as usize) == key).then_some(lo)
    }

    fn block_rows(&self, blk: usize) -> usize {
        (self.l.n_rows as usize - blk * ROWS_PER_BLOCK).min(ROWS_PER_BLOCK)
    }

    #[inline]
    fn first(&self, blk: usize) -> u32 {
        rd_u32(self.b, self.l.heads + HEAD * blk)
    }

    #[inline]
    fn head(&self, blk: usize) -> Head {
        let h = self.l.heads + HEAD * blk;
        let b = self.b;
        let m = self.block_rows(blk);
        let (l, iw, n_high) = (b[h + 12] as u32, b[h + 13] as u32, b[h + 14] as usize);
        let low = self.l.data + 8 * rd_u32(b, h + 4) as usize;
        let high = low + 8 * (m * l as usize).div_ceil(64);
        let idx = high + 8 * n_high;
        Head {
            first: rd_u32(b, h),
            low,
            high,
            idx,
            l,
            iw,
            n_high,
            idx_base: rd_u32(b, h + 8),
        }
    }

    /// Position of row `j` of the block with head `h`.
    #[inline]
    fn pos_in(&self, h: &Head, j: usize) -> u32 {
        let low = bits(self.b.get(h.low..).unwrap_or(&[]), j * h.l as usize, h.l);
        // The j-th set bit of the high part: its index minus j is rel >> l.
        let hb = self.b.get(h.high..h.high + 8 * h.n_high).unwrap_or(&[]);
        let mut k = j as u32;
        let mut hi = 0u32;
        for w in 0..h.n_high {
            let x = word(hb, w);
            let c = x.count_ones();
            if k < c {
                hi = (w as u32 * 64 + select_in_word(x, k)).saturating_sub(j as u32);
                break;
            }
            k -= c;
        }
        h.first.wrapping_add(hi.checked_shl(h.l).unwrap_or(0) | low)
    }

    #[inline]
    fn idx_in(&self, h: &Head, j: usize) -> u32 {
        let v = bits(self.b.get(h.idx..).unwrap_or(&[]), j * h.iw as usize, h.iw);
        h.idx_base.wrapping_add(v)
    }

    /// Position of row `i` (`i < n_rows`).
    pub fn pos_at(&self, i: usize) -> u32 {
        let h = self.head(i / ROWS_PER_BLOCK);
        self.pos_in(&h, i % ROWS_PER_BLOCK)
    }

    /// Key of row `i` (`i < n_rows`).
    pub fn key_at(&self, i: usize) -> u32 {
        let h = self.head(i / ROWS_PER_BLOCK);
        let idx = self.idx_in(&h, i % ROWS_PER_BLOCK);
        if idx < self.l.n_dict {
            rd_u32(self.b, self.l.dict + 4 * idx as usize)
        } else {
            0
        }
    }

    /// First row in `rows` (clamped to the list) for which `ge(pos, idx)`
    /// holds, `ge` being monotone over the sorted rows; `rows.end` if none.
    /// Bisects the block heads (by their first row), then one block's rows.
    fn search(&self, rows: Range<usize>, ge: impl Fn(u32, &dyn Fn() -> u32) -> bool) -> usize {
        let (lo, hi) = (rows.start, rows.end.min(self.n_rows()));
        if lo >= hi {
            return hi.max(lo.min(hi));
        }
        // Block starts strictly inside (lo, hi): blocks [a, b).
        let (mut a, mut b) = (lo / ROWS_PER_BLOCK + 1, hi.div_ceil(ROWS_PER_BLOCK));
        while a < b {
            let mid = a + (b - a) / 2;
            let h = self.head(mid);
            if ge(h.first, &|| self.idx_in(&h, 0)) {
                b = mid;
            } else {
                a = mid + 1;
            }
        }
        // The answer is in [max(lo, (a - 1) * 128), min(hi, a * 128)].
        let blk = a - 1;
        let h = self.head(blk);
        let base = blk * ROWS_PER_BLOCK;
        let (mut x, mut y) = (lo.max(base) - base, hi.min(base + ROWS_PER_BLOCK) - base);
        while x < y {
            let mid = x + (y - x) / 2;
            if ge(self.pos_in(&h, mid), &|| self.idx_in(&h, mid)) {
                y = mid;
            } else {
                x = mid + 1;
            }
        }
        base + x
    }

    /// First row in `[from, n_rows)` whose position is `>= pos`.
    pub fn lower_bound(&self, from: usize, pos: u32) -> usize {
        self.search(from..self.n_rows(), |p, _| p >= pos)
    }

    /// First row in `rows` (clamped to the list) whose position is `>=
    /// pos`; `rows.end` if none.
    pub fn lower_bound_in(&self, rows: Range<usize>, pos: u32) -> usize {
        self.search(rows, |p, _| p >= pos)
    }

    /// Row of the `dup`-th site with `(pos, key)`, searching only `rows`
    /// (which must hold every row at `pos`), if listed.
    pub fn row_of_in(&self, rows: Range<usize>, pos: u32, key: u32, dup: u32) -> Option<usize> {
        let k = self.dict_index(key)?;
        let r = self.search(rows.clone(), |p, idx| p > pos || (p == pos && idx() >= k));
        let r = r.checked_add(dup as usize)?;
        (r < rows.end.min(self.n_rows()) && self.pos_at(r) == pos && self.key_at(r) == key)
            .then_some(r)
    }

    /// [`Self::row_of_in`] over the whole list.
    pub fn row_of(&self, pos: u32, key: u32, dup: u32) -> Option<usize> {
        self.row_of_in(0..self.n_rows(), pos, key, dup)
    }

    /// Every row's `(pos, key)`, in order, as pairs (one pass, no columns).
    pub fn decode_pairs(&self) -> Vec<(u32, u32)> {
        let mut out = Vec::with_capacity(self.n_rows());
        self.for_each_row(|pos, key| out.push((pos, key)));
        out
    }

    /// `(pos, key)` of rows `rows` (clamped to the list), in order: decodes
    /// from the first row's block head, so it costs the window plus under
    /// one block.
    pub fn decode_pairs_in(&self, rows: Range<usize>) -> Vec<(u32, u32)> {
        let end = rows.end.min(self.n_rows());
        let mut out = Vec::with_capacity(end.saturating_sub(rows.start));
        self.for_each_row_in(rows.start..end, |pos, key| out.push((pos, key)));
        out
    }

    /// Every row's `(pos, key)`, in order.
    pub fn decode_all(&self) -> (Vec<u32>, Vec<u32>) {
        self.decode_pairs().into_iter().unzip()
    }

    /// `f(pos, key)` for every row, in order. Same values as
    /// [`Self::pos_at`] / [`Self::key_at`] (also on corrupt lists), but the
    /// high parts are walked bit by bit instead of selected per row, so a
    /// row costs O(1) instead of a scan over the block's high words.
    fn for_each_row(&self, f: impl FnMut(u32, u32)) {
        self.for_each_row_in(0..self.n_rows(), f)
    }

    /// [`Self::for_each_row`] over rows `rows` (`end <= n_rows`) only.
    fn for_each_row_in(&self, rows: Range<usize>, mut f: impl FnMut(u32, u32)) {
        if rows.start >= rows.end {
            return;
        }
        let blks = rows.start / ROWS_PER_BLOCK..rows.end.div_ceil(ROWS_PER_BLOCK);
        for blk in blks {
            let h = self.head(blk);
            let low = self.b.get(h.low..).unwrap_or(&[]);
            let hb = self.b.get(h.high..h.high + 8 * h.n_high).unwrap_or(&[]);
            let (mut w, mut x) = (0usize, word(hb, 0));
            for j in 0..self.block_rows(blk) {
                // The j-th set bit of the high part (none left: 0, as
                // `pos_in`).
                while x == 0 && w + 1 < h.n_high {
                    w += 1;
                    x = word(hb, w);
                }
                let hi = if x == 0 || h.n_high == 0 {
                    0
                } else {
                    let at = w as u32 * 64 + x.trailing_zeros();
                    x &= x - 1;
                    at.saturating_sub(j as u32)
                };
                let pos = h.first.wrapping_add(
                    hi.checked_shl(h.l).unwrap_or(0) | bits(low, j * h.l as usize, h.l),
                );
                let row = blk * ROWS_PER_BLOCK + j;
                if row < rows.start {
                    continue;
                }
                if row >= rows.end {
                    return;
                }
                let idx = self.idx_in(&h, j);
                let key = if idx < self.l.n_dict {
                    rd_u32(self.b, self.l.dict + 4 * idx as usize)
                } else {
                    0
                };
                f(pos, key);
            }
        }
    }

    /// First position of block `blk` (for callers bounding a scan).
    pub fn block_first(&self, blk: usize) -> u32 {
        self.first(blk)
    }

    /// A [`RowCursor`] at row `row` (past the end: exhausted).
    pub fn cursor(&self, row: usize) -> RowCursor<'a> {
        let mut c = RowCursor {
            list: *self,
            row,
            j: 0,
            m: 0,
            h: Head {
                first: 0,
                low: 0,
                high: 0,
                idx: 0,
                l: 0,
                iw: 0,
                n_high: 0,
                idx_base: 0,
            },
            w: 0,
            x: 0,
            pos: 0,
            key: 0,
        };
        c.seek(row);
        c
    }

    /// Rows of block `blk` whose high part (`(pos - first) >> l`) is below
    /// that of `p`: every row before them has a position `< p`, and the
    /// first row with position `>= p` is at most a high bucket after. In
    /// `0..=block_rows`.
    fn block_successor(&self, blk: usize, p: u32) -> usize {
        let h = self.head(blk);
        let m = self.block_rows(blk);
        if p <= h.first {
            return 0;
        }
        let hb = ((p - h.first) as u64 >> h.l) as usize;
        if hb == 0 {
            return 0;
        }
        // Row j's high bit is at `high_j + j`, after `high_j` zeros; rows
        // with high < hb are the ones before zero number `hb - 1` (0-based).
        let words = self.b.get(h.high..h.high + 8 * h.n_high).unwrap_or(&[]);
        let mut need = hb - 1;
        for w in 0..h.n_high {
            let z = !word(words, w);
            let c = z.count_ones() as usize;
            if need < c {
                let at = w * 64 + select_in_word(z, need as u32) as usize;
                return (at - (hb - 1)).min(m);
            }
            need -= c;
        }
        m
    }

    #[inline]
    fn key_of_idx(&self, idx: u32) -> u32 {
        if idx < self.l.n_dict {
            rd_u32(self.b, self.l.dict + 4 * idx as usize)
        } else {
            0
        }
    }
}

/// Rows of a [`SiteList`] read in order: each [`Self::advance`] decodes the
/// next row's `(pos, key)` from the high-part bits where the last stopped,
/// with no per-row select or block-head decode (merge sweeps over a list).
/// Gives the same values as [`SiteList::pos_at`] / [`SiteList::key_at`] on
/// a valid list (on a corrupt one, wrong values, never a panic).
#[derive(Debug, Clone)]
pub struct RowCursor<'a> {
    list: SiteList<'a>,
    row: usize,
    /// Row within its block, and the block's row count.
    j: usize,
    m: usize,
    h: Head,
    /// High-part word index and its set bits not yet consumed.
    w: usize,
    x: u64,
    pos: u32,
    key: u32,
}

impl<'a> RowCursor<'a> {
    /// Current row (`>= n_rows` when exhausted).
    #[inline]
    pub fn row(&self) -> usize {
        self.row
    }

    /// `(pos, key)` of the current row; meaningless when exhausted.
    #[inline]
    pub fn pos(&self) -> u32 {
        self.pos
    }

    #[inline]
    pub fn key(&self) -> u32 {
        self.key
    }

    /// Move to row `row` (O(1): one block head and one select).
    pub fn seek(&mut self, row: usize) {
        self.row = row;
        if row >= self.list.n_rows() {
            return;
        }
        let blk = row / ROWS_PER_BLOCK;
        self.h = self.list.head(blk);
        self.m = self.list.block_rows(blk);
        self.j = row % ROWS_PER_BLOCK;
        // The j-th set bit of the high part.
        let hb = self.high_bytes();
        let mut k = self.j as u32;
        self.w = self.h.n_high;
        self.x = 0;
        for w in 0..self.h.n_high {
            let x = word(hb, w);
            let c = x.count_ones();
            if k < c {
                let bit = select_in_word(x, k);
                self.w = w;
                // Bits above `bit` are still to be read.
                self.x = if bit >= 63 {
                    0
                } else {
                    x & (!0u64 << (bit + 1))
                };
                self.set(w as u32 * 64 + bit);
                return;
            }
            k -= c;
        }
        // Corrupt high part: as `pos_in`, high bits 0.
        self.set(self.j as u32);
    }

    /// Move forward to the first row in `self.row()..end` with position
    /// `>= p` (a row `>= end` if none; `end <= n_rows`). Never moves back.
    /// Skips whole blocks by their heads (galloping), then finds the row in
    /// its block from the Elias-Fano high bits (a select over at most 6
    /// words) and a step or two: O(log gap), no per-row bisection.
    pub fn seek_ge(&mut self, p: u32, end: usize) {
        if self.row >= end || self.pos >= p {
            return;
        }
        let list = self.list;
        let last_blk = (end - 1) / ROWS_PER_BLOCK;
        let mut blk = self.row / ROWS_PER_BLOCK;
        // Last block in blk..=last_blk whose first position is < p: the
        // answer is in it or is the first row after it.
        if blk < last_blk && list.first(blk + 1) < p {
            let mut lo = blk + 1;
            let mut step = 1;
            while lo + step <= last_blk && list.first(lo + step) < p {
                lo += step;
                step *= 2;
            }
            let mut hi = (lo + step).min(last_blk + 1);
            // first(lo) < p; first(hi) >= p or hi = last_blk + 1.
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if list.first(mid) < p {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            blk = lo;
        }
        let base = blk * ROWS_PER_BLOCK;
        let j = list.block_successor(blk, p);
        let row = (base + j).max(self.row);
        if row >= list.n_rows() {
            self.row = row;
            return;
        }
        if row != self.row {
            self.seek(row);
        }
        // Rows in the same high bucket: compare the low bits by stepping.
        while self.row < end && self.pos < p {
            self.advance();
        }
    }

    /// Move to the next row.
    #[inline]
    pub fn advance(&mut self) {
        self.row += 1;
        if self.row >= self.list.n_rows() {
            return;
        }
        self.j += 1;
        if self.j >= self.m {
            self.seek(self.row);
            return;
        }
        while self.x == 0 {
            self.w += 1;
            if self.w >= self.h.n_high {
                // Corrupt high part: as `pos_in`, high bits 0.
                self.set(self.j as u32);
                return;
            }
            self.x = word(self.high_bytes(), self.w);
        }
        let bit = self.x.trailing_zeros();
        self.x &= self.x - 1;
        self.set(self.w as u32 * 64 + bit);
    }

    #[inline]
    fn high_bytes(&self) -> &'a [u8] {
        let (b, h) = (self.list.b, &self.h);
        b.get(h.high..h.high + 8 * h.n_high).unwrap_or(&[])
    }

    /// Decode the current row, its high-part bit being `bit`.
    #[inline]
    fn set(&mut self, bit: u32) {
        let (h, j) = (&self.h, self.j);
        let hi = bit.saturating_sub(j as u32);
        let low = bits(
            self.list.b.get(h.low..).unwrap_or(&[]),
            j * h.l as usize,
            h.l,
        );
        self.pos = h.first.wrapping_add(hi.checked_shl(h.l).unwrap_or(0) | low);
        let idx = self.list.idx_in(h, j);
        self.key = self.list.key_of_idx(idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn sorted_rows() -> impl Strategy<Value = Vec<(u32, u32)>> {
        let gap = prop_oneof![0u32..3, 0u32..200, 0u32..100_000, Just(u32::MAX / 4)];
        let key = prop_oneof![0u32..4, any::<u32>(), (0u32..8).prop_map(|x| u32::MAX - x)];
        proptest::collection::vec((gap, key), 0..700).prop_map(|v| {
            let mut p = 0u32;
            let mut out: Vec<(u32, u32)> = v
                .into_iter()
                .map(|(g, k)| {
                    p = p.saturating_add(g);
                    (p, k)
                })
                .collect();
            out.sort_unstable();
            out
        })
    }

    proptest! {
        #[test]
        fn roundtrip_and_lookups(rows in sorted_rows(), probe in any::<u32>()) {
            let (pos, key): (Vec<u32>, Vec<u32>) = rows.iter().copied().unzip();
            let bytes = encode(&pos, &key);
            let l = SiteListLayout::parse(&bytes).unwrap();
            let v = l.view(&bytes);
            prop_assert_eq!(v.n_rows(), pos.len());
            prop_assert_eq!(v.decode_all(), (pos.clone(), key.clone()));
            for i in 0..pos.len() {
                prop_assert_eq!((v.pos_at(i), v.key_at(i)), (pos[i], key[i]));
            }
            // lower_bound from several starts, at listed and unlisted positions.
            let n = pos.len();
            let mut targets: Vec<u32> = pos.iter().step_by(7).copied().collect();
            targets.extend([0, probe, u32::MAX]);
            targets.extend(pos.iter().step_by(11).map(|p| p.wrapping_add(1)));
            for &t in &targets {
                for from in [0, n / 3, n / 2, n] {
                    let want = from + pos[from..].partition_point(|&p| p < t);
                    prop_assert_eq!(v.lower_bound(from, t), want, "t {} from {}", t, from);
                }
            }
            // row_of: every row, by its ordinal among equal (pos, key).
            for i in 0..n {
                let first = rows.partition_point(|r| *r < rows[i]);
                let dup = (i - first) as u32;
                prop_assert_eq!(v.row_of(pos[i], key[i], dup), Some(i));
                prop_assert_eq!(v.row_of(pos[i], key[i], dup + 1).is_some(), i + 1 < n && rows[i + 1] == rows[i]);
                // Narrowed to the rows at pos[i] (a tile range would hold them).
                let (a, b) = (pos.partition_point(|&p| p < pos[i]), pos.partition_point(|&p| p <= pos[i]));
                prop_assert_eq!(v.row_of_in(a..b, pos[i], key[i], dup), Some(i));
            }
            prop_assert_eq!(v.row_of(probe, probe ^ 1, 0), rows.iter().position(|r| *r == (probe, probe ^ 1)));
            // A cursor from several starts (and re-seeked) reads every row.
            for from in [0, n / 3, n / 2, n.saturating_sub(1), n] {
                let mut c = v.cursor(from);
                for i in from..n {
                    prop_assert_eq!(c.row(), i);
                    prop_assert_eq!((c.pos(), c.key()), (pos[i], key[i]), "row {} from {}", i, from);
                    c.advance();
                }
                prop_assert!(c.row() >= n);
                if n > 0 {
                    let to = (from + 7) % n;
                    c.seek(to);
                    prop_assert_eq!((c.pos(), c.key()), (pos[to], key[to]));
                }
            }
            // seek_ge: from several starts, to listed and unlisted
            // positions, bounded by several ends; then forward again.
            for &t in &targets {
                for from in [0, n / 3, n / 2] {
                    for end in [n, (n * 3) / 4, from + 1] {
                        let end = end.min(n);
                        if from >= end {
                            continue;
                        }
                        let mut c = v.cursor(from);
                        c.seek_ge(t, end);
                        let want = from + pos[from..end].partition_point(|&p| p < t);
                        if want < end {
                            prop_assert_eq!(c.row(), want, "t {} from {} end {}", t, from, end);
                            prop_assert_eq!((c.pos(), c.key()), (pos[want], key[want]));
                        } else {
                            prop_assert!(c.row() >= end, "t {} from {} end {}", t, from, end);
                        }
                        if c.row() < end {
                            let t2 = t.saturating_add(1000);
                            let r0 = c.row();
                            c.seek_ge(t2, end);
                            let want = r0 + pos[r0..end].partition_point(|&p| p < t2);
                            if want < end {
                                prop_assert_eq!(c.row(), want);
                            } else {
                                prop_assert!(c.row() >= end);
                            }
                        }
                    }
                }
            }
        }

        /// A row window decodes like the same slice of the whole list.
        #[test]
        fn decode_pairs_in_matches_slice(rows in sorted_rows(), a in 0usize..2000, b in 0usize..2000) {
            let (pos, key): (Vec<u32>, Vec<u32>) = rows.iter().copied().unzip();
            let bytes = encode(&pos, &key);
            let v = SiteListLayout::parse(&bytes).unwrap().view(&bytes);
            let all = v.decode_pairs();
            let (lo, hi) = (a.min(all.len()), b.min(all.len()));
            let want = if lo < hi { all[lo..hi].to_vec() } else { vec![] };
            prop_assert_eq!(v.decode_pairs_in(lo..hi), want);
            prop_assert_eq!(v.decode_pairs_in(0..usize::MAX), all);
        }

        /// Arbitrary bytes after a valid header never panic.
        #[test]
        fn corrupt_never_panics(rows in sorted_rows(), flips in proptest::collection::vec((any::<usize>(), any::<u8>()), 1..8)) {
            let (pos, key): (Vec<u32>, Vec<u32>) = rows.iter().copied().unzip();
            let mut bytes = encode(&pos, &key);
            for (at, x) in flips {
                let i = at % bytes.len();
                bytes[i] ^= x;
            }
            if let Ok(l) = SiteListLayout::parse(&bytes) {
                let v = l.view(&bytes);
                for i in 0..v.n_rows() {
                    let _ = (v.pos_at(i), v.key_at(i));
                }
                let rows: Vec<(u32, u32)> =
                    (0..v.n_rows()).map(|i| (v.pos_at(i), v.key_at(i))).collect();
                prop_assert_eq!(v.decode_pairs(), rows);
                let _ = v.lower_bound(0, 12345);
                let _ = v.row_of(5, 1, 3);
                let mut c = v.cursor(0);
                while c.row() < v.n_rows() {
                    let _ = (c.pos(), c.key());
                    c.advance();
                }
                let n = v.n_rows();
                for blk in 0..n.div_ceil(ROWS_PER_BLOCK) {
                    for p in [0, 1, 5, 12345, 1 << 20, u32::MAX] {
                        let _ = v.block_successor(blk, p);
                    }
                }
                for from in [0, n / 3, n / 2] {
                    for end in [n, n / 2 + 1, from + 1] {
                        let end = end.min(n);
                        if from >= end {
                            continue;
                        }
                        let mut c = v.cursor(from);
                        for p in [0, 5, 12345, 1 << 20, u32::MAX] {
                            c.seek_ge(p, end);
                            if c.row() < v.n_rows() {
                                let _ = (c.pos(), c.key());
                            }
                        }
                    }
                }
            }
        }
    }

    /// `encode_to` of `rows`, fed `batch` rows a call.
    fn stream(rows: &[(u32, u32)], batch: usize, lead: usize) -> Vec<u8> {
        let mut dict: Vec<u32> = rows.iter().map(|r| r.1).collect();
        dict.sort_unstable();
        dict.dedup();
        let mut out = std::io::Cursor::new(vec![0xEE; lead]);
        out.set_position(lead as u64);
        let mut parts = rows.chunks(batch);
        encode_to(
            rows.len() as u32,
            &dict,
            |p, k| {
                assert!(p.is_empty() && k.is_empty());
                let Some(part) = parts.next() else {
                    return Ok(false);
                };
                p.extend(part.iter().map(|r| r.0));
                k.extend(part.iter().map(|r| r.1));
                Ok(true)
            },
            &mut out,
        )
        .unwrap();
        assert_eq!(out.position(), out.get_ref().len() as u64);
        out.into_inner().split_off(lead)
    }

    #[test]
    fn encode_to_equals_encode() {
        for n in [0usize, 1, 127, 128, 129, (1 << 20) + 1] {
            let rows: Vec<(u32, u32)> = (0..n as u32)
                .map(|i| {
                    (
                        i * 3 + i / 1000 * 70_000,
                        (i.wrapping_mul(2654435761) >> 20) % 700,
                    )
                })
                .map(|(p, k)| (p / 4, k))
                .collect();
            let mut rows = rows;
            rows.sort_unstable();
            let (pos, key): (Vec<u32>, Vec<u32>) = rows.iter().copied().unzip();
            let want = encode(&pos, &key);
            assert_eq!(SiteListLayout::parse(&want).unwrap().n_rows(), n);
            for batch in [1usize, 100, 128, 300, 65_537, usize::MAX] {
                if n > 1000 && batch < 100 {
                    continue;
                }
                assert!(stream(&rows, batch, 0) == want, "n {n} batch {batch}");
            }
            assert!(
                stream(&rows, 77.max(n / 50), 24) == want,
                "n {n} at an offset"
            );
        }
    }

    #[test]
    fn encode_to_rejects_a_wrong_row_count() {
        for (claimed, given) in [(5u32, 4u32), (4, 5), (0, 1), (200, 128)] {
            let mut done = false;
            let err = encode_to(
                claimed,
                if claimed == 0 { &[] } else { &[0] },
                |p, k| {
                    if done {
                        return Ok(false);
                    }
                    done = true;
                    p.extend(0..given);
                    k.resize(given as usize, 0);
                    Ok(true)
                },
                &mut std::io::Cursor::new(Vec::new()),
            )
            .unwrap_err();
            assert_eq!(
                err.kind(),
                std::io::ErrorKind::InvalidInput,
                "{claimed} {given}"
            );
        }
    }

    /// Peak resident set of this process, in MiB.
    fn peak_rss_mib() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .unwrap()
            .lines()
            .find_map(|l| l.strip_prefix("VmHWM:"))
            .map(|v| v.split_whitespace().next().unwrap().parse::<u64>().unwrap() / 1024)
            .unwrap()
    }

    const BENCH_ROWS: u32 = 100_000_000;

    /// SNP-like rows: a gap of 0..5 bases and a 2-bit key.
    fn bench_row(i: u32, pos: &mut u32) -> (u32, u32) {
        let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        *pos += (h % 5) as u32;
        (*pos, (h >> 16) as u32 & 3)
    }

    /// Run alone: `cargo test --release -- --ignored --exact <name> --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn bench_encode_100m() {
        let mut p = 0;
        let (mut pos, mut key): (Vec<u32>, Vec<u32>) =
            (0..BENCH_ROWS).map(|i| bench_row(i, &mut p)).unzip();
        // `(pos, key)` order within a position.
        let mut a = 0;
        while a < pos.len() {
            let b = a + pos[a..].iter().take_while(|&&x| x == pos[a]).count();
            key[a..b].sort_unstable();
            a = b;
        }
        pos.shrink_to_fit();
        let t = std::time::Instant::now();
        let out = encode(&pos, &key);
        let enc = t.elapsed();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("sites.bin"), &out).unwrap();
        eprintln!(
            "encode: {enc:?}, with write {:?}, {} bytes, peak RSS {} MiB",
            t.elapsed(),
            out.len(),
            peak_rss_mib()
        );
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_encode_to_100m() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let file = std::fs::File::create(dir.path().join("sites.bin")).unwrap();
        let mut out = std::io::BufWriter::with_capacity(1 << 20, file);
        let (mut i, mut p, mut group) = (0u32, 0u32, Vec::<(u32, u32)>::new());
        let mut source = std::time::Duration::ZERO;
        let t = std::time::Instant::now();
        encode_to(
            BENCH_ROWS,
            &[0, 1, 2, 3],
            |pos, key| {
                let t = std::time::Instant::now();
                // About 1M rows, whole positions, keys sorted within each.
                while i < BENCH_ROWS && pos.len() < 1 << 20 {
                    let row = bench_row(i, &mut p);
                    i += 1;
                    if group.first().is_some_and(|g| g.0 != row.0) {
                        group.sort_unstable();
                        for &(q, k) in &group {
                            pos.push(q);
                            key.push(k);
                        }
                        group.clear();
                    }
                    group.push(row);
                }
                if i == BENCH_ROWS {
                    group.sort_unstable();
                    for (q, k) in group.drain(..) {
                        pos.push(q);
                        key.push(k);
                    }
                }
                source += t.elapsed();
                Ok(i < BENCH_ROWS)
            },
            &mut out,
        )
        .unwrap();
        out.flush().unwrap();
        let total = t.elapsed();
        eprintln!(
            "encode_to: {total:?} total, {source:?} making rows, {:?} encode+write, \
             peak RSS {} MiB",
            total - source,
            peak_rss_mib()
        );
    }

    #[test]
    fn empty_and_bad_headers() {
        let bytes = encode(&[], &[]);
        let l = SiteListLayout::parse(&bytes).unwrap();
        assert_eq!(l.view(&bytes).n_rows(), 0);
        assert_eq!(l.view(&bytes).lower_bound(0, 5), 0);
        assert_eq!(l.view(&bytes).row_of(5, 0, 0), None);
        assert!(SiteListLayout::parse(&[0u8; 8]).is_err());
        let mut b = encode(&[1, 2, 3], &[0, 0, 1]);
        b.pop();
        assert!(SiteListLayout::parse(&b).is_err());
    }

    #[test]
    fn flags_gate_site_lists() {
        let (pos, key) = (vec![1u32, 2, 3, 300], vec![0u32, 0, 1, 7]);
        let bytes = encode(&pos, &key);
        assert_eq!(&bytes[8..12], &[1, 0, 0, 0]);
        let read = |b: &[u8]| {
            let l = SiteListLayout::parse(b)?;
            Ok::<_, String>(l.view(b).decode_all())
        };
        let want = read(&bytes).unwrap();
        // Unknown required bit: refused, naming the flags.
        let mut b = bytes.clone();
        b[10] = 0x02;
        assert!(read(&b).unwrap_err().contains("required format flags"));
        // Unknown optional bit plus a trailing extension: read as before.
        let mut b = bytes.clone();
        b[11] = 0x80;
        b.extend_from_slice(&[0xCD; 16]);
        assert_eq!(read(&b).unwrap(), want);
        // Without an optional bit, trailing bytes are corruption.
        let mut b = bytes.clone();
        b.extend_from_slice(&[0; 8]);
        assert!(read(&b).is_err());
    }

    #[test]
    fn select_in_word_matches_naive() {
        for x in [
            1u64,
            0x8000_0000_0000_0001,
            0xF0F0_F0F0_F0F0_F0F0,
            !0,
            0x0102_0408_1020_4080,
        ] {
            let set: Vec<u32> = (0..64).filter(|b| x >> b & 1 == 1).collect();
            for (k, &b) in set.iter().enumerate() {
                assert_eq!(select_in_word(x, k as u32), b, "x {x:#x} k {k}");
            }
        }
    }
}
