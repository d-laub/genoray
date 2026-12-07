//! Contig-stable site ids (GenVarLoader batch query,
//! [`super::reader::ContigReader3::query_batch_ids`]).
//!
//! # Id definition
//!
//! A contig's sites are the union, over every callset, of the callset site
//! lists (`callsets/{i}/{snp,indel}/sites.bin`), a site being identified by
//! `(pos, class, key, dup)`: `class` 0 SNP / 1 indel, `dup` the row's ordinal
//! among its class's rows with the same `(pos, key)` in its callset (so
//! duplicate atoms are distinct sites, and a site two callsets list at the
//! same ordinal is one site). The **site id** is the site's rank in that
//! union sorted by `(pos, class, key, dup)`: ids are dense `0..n_ids`,
//! sorted by position (SNP before indel at a shared position, then key),
//! which is also the order the reader returns a hap's calls in. A deletion
//! read from a continuation row has its original row's id.
//!
//! - Single-callset store: no file. The id of class row `r` at `pos` is `r`
//!   plus the other class's rows ordered before it (indel rows with POS
//!   `< pos` for a SNP; SNP rows with POS `<= pos` for an indel): one lower
//!   bound in the other class's list.
//! - Multi-callset store (written by `append`): ids come from the map below,
//!   `{contig}/site_ids/{n_callsets}.bin`, written at append time for the
//!   store's new callset count, mmapped by the reader (nothing is merged at
//!   open). A later append writes a new file (`n + 1`) rather than
//!   rewriting this one; ids are stable for a committed store, not across
//!   appends (a new callset's sites renumber the union).
//!
//! # `site_ids/{n}.bin` layout (little-endian, fixed width)
//!
//! | off | type          | field                                                   |
//! |-----|---------------|---------------------------------------------------------|
//! | 0   | [u8; 8]       | magic `b"SV3SIDS\0"`                                    |
//! | 8   | u32           | version = 1                                             |
//! | 12  | u32           | `n_callsets`                                            |
//! | 16  | u64           | `n_ids` (<= 2^32)                                       |
//! | 24  | u64 × 2n      | rows per (callset, class): `[c0 SNP, c0 indel, c1 SNP, ...]` |
//! |     | u32 × Σ rows  | forward map: per (callset, class, row), in that order, the row's site id; zero padding to 8 bytes |
//! |     | u64 × `n_ids` | source of each id: `row \| class << 32 \| callset << 33`, the first callset listing it |
//!
//! The forward map is strictly increasing within one (callset, class).
//! [`SiteIdLayout::parse`] checks the header, the row counts against the
//! site lists and the exact size; each lookup range-checks what it reads,
//! so corrupt values give `None` (the reader's `ReadError::Corrupt`), never
//! a panic. A forward entry that is in range but wrong is caught by the
//! reader, which checks that the id's source names the same site.
//!
//! [`encode_to`] streams the map (one heap merge, a small buffer per
//! section), so writing it never holds the map or the site lists in memory.
//!
//! Only the committed callset count's map is kept: an append deletes the
//! older maps after committing (and recovery deletes every other map). A
//! reader that still has an older map mmapped keeps reading it (on POSIX an
//! unlinked file lives until its last mapping is gone); a reader opened on
//! an older `meta.json` after the deletion finds no map, and its id queries
//! return `Err` (its other queries are unaffected).

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};

use super::chunk::Class;
use super::sitelist::SiteList;

const MAGIC: &[u8; 8] = b"SV3SIDS\0";
const VERSION: u32 = 1;
const HEADER: usize = 24;

/// Sort key of a site: `(pos, class, key, dup)`.
pub type SiteKey = (u32, u8, u32, u32);

#[inline]
fn rd_u32(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
}

#[inline]
fn rd_u64(b: &[u8], at: usize) -> Option<u64> {
    b.get(at..at + 8)
        .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
}

/// One callset's rows in id order: its SNP and indel lists merged by
/// [`SiteKey`]. Each row is decoded once.
pub struct MergedRows<'a> {
    lists: [SiteList<'a>; 2],
    next: [usize; 2],
    /// Per class: key of the next row (`None` past the end).
    heads: [Option<SiteKey>; 2],
}

impl<'a> MergedRows<'a> {
    pub fn new(snp: SiteList<'a>, indel: SiteList<'a>) -> Self {
        let mut m = MergedRows {
            lists: [snp, indel],
            next: [0, 0],
            heads: [None, None],
        };
        m.heads = [m.decode(0, None), m.decode(1, None)];
        m
    }

    /// Key of class `c`'s row `self.next[c]`, given the previous row's key.
    fn decode(&self, c: usize, prev: Option<SiteKey>) -> Option<SiteKey> {
        let r = self.next[c];
        let l = &self.lists[c];
        if r >= l.n_rows() {
            return None;
        }
        let (pos, key) = (l.pos_at(r), l.key_at(r));
        let dup = match prev {
            Some((p, _, k, d)) if p == pos && k == key => d + 1,
            _ => 0,
        };
        Some((pos, c as u8, key, dup))
    }
}

impl Iterator for MergedRows<'_> {
    /// (key, class, class row).
    type Item = (SiteKey, Class, usize);

    fn next(&mut self) -> Option<Self::Item> {
        let c = match self.heads {
            [None, None] => return None,
            [Some(_), None] => 0,
            [None, Some(_)] => 1,
            [Some(a), Some(b)] => usize::from(b < a),
        };
        let k = self.heads[c].expect("checked above");
        let row = self.next[c];
        self.next[c] += 1;
        self.heads[c] = self.decode(c, Some(k));
        let class = if c == 0 { Class::Snp } else { Class::Indel };
        Some((k, class, row))
    }
}

/// Destination of an encoded map: bytes written at absolute offsets.
pub trait PosWrite {
    fn write_at(&mut self, at: u64, bytes: &[u8]) -> io::Result<()>;
}

impl PosWrite for Vec<u8> {
    fn write_at(&mut self, at: u64, bytes: &[u8]) -> io::Result<()> {
        let at = at as usize;
        if self.len() < at + bytes.len() {
            self.resize(at + bytes.len(), 0);
        }
        self[at..at + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
}

impl PosWrite for File {
    fn write_at(&mut self, at: u64, bytes: &[u8]) -> io::Result<()> {
        self.seek(SeekFrom::Start(at))?;
        self.write_all(bytes)
    }
}

/// A sequential section of the output at a fixed start, buffered.
struct Section {
    at: u64,
    buf: Vec<u8>,
}

const SECTION_BUF: usize = 1 << 16;

impl Section {
    fn new(at: u64) -> Self {
        Section {
            at,
            buf: Vec::with_capacity(SECTION_BUF),
        }
    }

    fn push(&mut self, w: &mut impl PosWrite, bytes: &[u8]) -> io::Result<()> {
        self.buf.extend_from_slice(bytes);
        if self.buf.len() >= SECTION_BUF {
            self.flush(w)?;
        }
        Ok(())
    }

    fn flush(&mut self, w: &mut impl PosWrite) -> io::Result<()> {
        w.write_at(self.at, &self.buf)?;
        self.at += self.buf.len() as u64;
        self.buf.clear();
        Ok(())
    }
}

/// Write the site-id map of `lists` (per callset, its `[SNP, indel]` lists)
/// to `w` in one k-way merge (a heap over the callsets' merged rows),
/// holding O(callsets) state and one small buffer per section: never the
/// map. Every section's start is known from the row counts; the header is
/// written last (with `n_ids`). Returns the map's size in bytes. `Err` if
/// the union has more than 2^32 sites.
pub fn encode_to(lists: &[[SiteList<'_>; 2]], w: &mut impl PosWrite) -> io::Result<u64> {
    let n = lists.len();
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidInput, m.to_string());
    let n_u32 = u32::try_from(n).map_err(|_| bad("too many callsets"))?;
    let mut fwd: Vec<[Section; 2]> = Vec::with_capacity(n);
    let mut at = (HEADER + 16 * n) as u64;
    for l in lists {
        let s = Section::new(at);
        at += 4 * l[0].n_rows() as u64;
        let i = Section::new(at);
        at += 4 * l[1].n_rows() as u64;
        fwd.push([s, i]);
    }
    let src_at = at.next_multiple_of(8);
    // Padding between the forward map and the sources.
    w.write_at(at, &vec![0u8; (src_at - at) as usize])?;
    let mut src = Section::new(src_at);
    let mut iters: Vec<MergedRows> = lists.iter().map(|l| MergedRows::new(l[0], l[1])).collect();
    // Min-heap of (key, callset, class, row); a callset holds one entry.
    let mut heap: BinaryHeap<Reverse<(SiteKey, usize, u8, usize)>> = BinaryHeap::with_capacity(n);
    for (c, it) in iters.iter_mut().enumerate() {
        if let Some((k, class, row)) = it.next() {
            heap.push(Reverse((k, c, class as u8, row)));
        }
    }
    let mut n_ids: u64 = 0;
    while let Some(Reverse((min, c0, class0, row0))) = heap.pop() {
        let id = u32::try_from(n_ids).map_err(|_| bad("more than 2^32 sites on a contig"))?;
        // Callsets with the same key pop in callset order: c0 is the first.
        let mut take = |c: usize, class: u8, heap: &mut BinaryHeap<_>| -> io::Result<()> {
            fwd[c][class as usize].push(w, &id.to_le_bytes())?;
            if let Some((k, cl, r)) = iters[c].next() {
                heap.push(Reverse((k, c, cl as u8, r)));
            }
            Ok(())
        };
        take(c0, class0, &mut heap)?;
        while let Some(&Reverse((k, c, class, _))) = heap.peek()
            && k == min
        {
            heap.pop();
            take(c, class, &mut heap)?;
        }
        src.push(
            w,
            &(row0 as u64 | (class0 as u64) << 32 | (c0 as u64) << 33).to_le_bytes(),
        )?;
        n_ids += 1;
    }
    for f in &mut fwd {
        for s in f {
            s.flush(w)?;
        }
    }
    src.flush(w)?;
    let mut head = Vec::with_capacity(HEADER + 16 * n);
    head.extend_from_slice(MAGIC);
    head.extend_from_slice(&VERSION.to_le_bytes());
    head.extend_from_slice(&n_u32.to_le_bytes());
    head.extend_from_slice(&n_ids.to_le_bytes());
    for l in lists {
        for c in l {
            head.extend_from_slice(&(c.n_rows() as u64).to_le_bytes());
        }
    }
    w.write_at(0, &head)?;
    Ok(src_at + 8 * n_ids)
}

/// [`encode_to`] into memory (tests and small maps).
pub fn encode(lists: &[[SiteList<'_>; 2]]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let size = encode_to(lists, &mut out).map_err(|e| e.to_string())?;
    out.resize(size as usize, 0);
    Ok(out)
}

/// Where the parts of a validated `site_ids/{n}.bin` lie. Holds no borrow:
/// pass it the bytes it was parsed from.
#[derive(Debug, Clone)]
pub struct SiteIdLayout {
    n_ids: u64,
    /// Per (callset, class): its row count and the byte offset of its
    /// forward-map entries.
    rows: Vec<[(usize, usize); 2]>,
    src: usize,
}

impl SiteIdLayout {
    /// Validate `b` against the callsets' site-list row counts `want`
    /// (`[SNP, indel]` per callset).
    pub fn parse(b: &[u8], want: &[[usize; 2]]) -> Result<Self, String> {
        if b.len() < HEADER || &b[..8] != MAGIC {
            return Err("not an SVAR3 site-id map (bad magic)".into());
        }
        let version = rd_u32(b, 8).unwrap();
        if version != VERSION {
            return Err(format!("site-id map version {version}, expected {VERSION}"));
        }
        let n = rd_u32(b, 12).unwrap() as usize;
        if n != want.len() {
            return Err(format!(
                "site-id map covers {n} callsets, the store has {}",
                want.len()
            ));
        }
        let n_ids = rd_u64(b, 16).unwrap();
        let mut rows = Vec::with_capacity(n);
        let mut at = HEADER + 16 * n;
        let mut total = 0u128;
        for (c, w) in want.iter().enumerate() {
            let mut r = [(0, 0); 2];
            for k in 0..2 {
                let have =
                    rd_u64(b, HEADER + 16 * c + 8 * k).ok_or("site-id map header is truncated")?;
                if have != w[k] as u64 {
                    return Err(format!(
                        "site-id map has {have} rows for callset {c} class {k}, the site \
                         list has {}",
                        w[k]
                    ));
                }
                r[k] = (w[k], at);
                at += 4 * w[k];
                total += w[k] as u128;
            }
            rows.push(r);
        }
        let max_rows = want.iter().flatten().copied().max().unwrap_or(0) as u64;
        let max_class = want.iter().map(|w| w[0] + w[1]).max().unwrap_or(0) as u64;
        if n_ids > 1 << 32 || n_ids as u128 > total || n_ids < max_rows.max(max_class) {
            return Err(format!("site-id map n_ids {n_ids} is inconsistent"));
        }
        let src = at.next_multiple_of(8);
        let size = src as u128 + 8 * n_ids as u128;
        if b.len() as u128 != size {
            return Err(format!("site-id map is {} bytes, expected {size}", b.len()));
        }
        Ok(SiteIdLayout { n_ids, rows, src })
    }

    pub fn n_ids(&self) -> u64 {
        self.n_ids
    }

    /// Rows of `class` in `callset`.
    pub fn n_rows(&self, callset: usize, class: Class) -> usize {
        self.rows[callset][class as usize].0
    }

    /// Site id of `callset`'s `class` row `row`; `None` if out of range or
    /// corrupt.
    #[inline]
    pub fn id_of(&self, b: &[u8], callset: usize, class: Class, row: usize) -> Option<u32> {
        let (n, off) = *self.rows.get(callset)?.get(class as usize)?;
        if row >= n {
            return None;
        }
        rd_u32(b, off + 4 * row).filter(|&id| (id as u64) < self.n_ids)
    }

    /// `(callset, class, row)` of id `id`'s source row; `None` if out of
    /// range or corrupt (including a source row whose forward entry is not
    /// `id`).
    #[inline]
    pub fn source(&self, b: &[u8], id: u32) -> Option<(usize, Class, usize)> {
        if id as u64 >= self.n_ids {
            return None;
        }
        let s = rd_u64(b, self.src + 8 * id as usize)?;
        let (row, class, cs) = (
            (s & 0xFFFF_FFFF) as usize,
            (s >> 32) & 1,
            (s >> 33) as usize,
        );
        let class = if class == 0 { Class::Snp } else { Class::Indel };
        (self.id_of(b, cs, class, row) == Some(id)).then_some((cs, class, row))
    }

    /// `callset`'s `class` row with id `id`, if it lists that site
    /// (binary search: the forward map increases with the row).
    pub fn row_with_id(&self, b: &[u8], callset: usize, class: Class, id: u32) -> Option<usize> {
        let (n, _) = *self.rows.get(callset)?.get(class as usize)?;
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            // A corrupt entry reads as past every id, so the search ends.
            if self.id_of(b, callset, class, mid).unwrap_or(u32::MAX) < id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        (lo < n && self.id_of(b, callset, class, lo) == Some(id)).then_some(lo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::svar3::sitelist::{SiteListLayout, encode as encode_list};

    fn lists(rows: &[(u32, u32)]) -> Vec<u8> {
        let (p, k): (Vec<u32>, Vec<u32>) = rows.iter().copied().unzip();
        encode_list(&p, &k)
    }

    /// Sites at the top of the u32 position range get the union order and
    /// round-trip through the map (streamed into a Vec and parsed back).
    #[test]
    fn ids_near_u32_max() {
        let m = u32::MAX;
        let b = [
            [lists(&[(m - 1, 1), (m, 2)]), lists(&[(m, 40)])],
            [
                lists(&[(m, 2), (m, 3)]),
                lists(&[(m - 1, 7), (m, 40), (m, 40)]),
            ],
        ];
        let layouts: Vec<[SiteListLayout; 2]> = b
            .iter()
            .map(|c| {
                [
                    SiteListLayout::parse(&c[0]).unwrap(),
                    SiteListLayout::parse(&c[1]).unwrap(),
                ]
            })
            .collect();
        let views: Vec<[SiteList; 2]> = layouts
            .iter()
            .zip(&b)
            .map(|(l, c)| [l[0].view(&c[0]), l[1].view(&c[1])])
            .collect();
        assert_eq!(views[1][1].pos_at(2), m);
        let bytes = encode(&views).unwrap();
        let l = SiteIdLayout::parse(&bytes, &[[2, 1], [2, 3]]).unwrap();
        // Union: (m-1,S,1) (m-1,I,7) (m,S,2) (m,S,3) (m,I,40,0) (m,I,40,1).
        assert_eq!(l.n_ids(), 6);
        let ids = |c: usize, class: Class, n: usize| -> Vec<u32> {
            (0..n)
                .map(|r| l.id_of(&bytes, c, class, r).unwrap())
                .collect()
        };
        assert_eq!(ids(0, Class::Snp, 2), [0, 2]);
        assert_eq!(ids(0, Class::Indel, 1), [4]);
        assert_eq!(ids(1, Class::Snp, 2), [2, 3]);
        assert_eq!(ids(1, Class::Indel, 3), [1, 4, 5]);
        for (id, src) in [
            (0, (0, Class::Snp, 0)),
            (1, (1, Class::Indel, 0)),
            (2, (0, Class::Snp, 1)),
            (3, (1, Class::Snp, 1)),
            (4, (0, Class::Indel, 0)),
            (5, (1, Class::Indel, 2)),
        ] {
            assert_eq!(l.source(&bytes, id), Some(src), "id {id}");
        }
    }

    #[test]
    fn union_ids_and_lookups() {
        // Callset 0: SNPs at 5 (key 1) and 9; indel at 5 (twice: dup atoms).
        // Callset 1: SNP at 5 (key 1), indel at 5 once, SNP at 7.
        let b = [
            [lists(&[(5, 1), (9, 2)]), lists(&[(5, 40), (5, 40)])],
            [lists(&[(5, 1), (7, 0)]), lists(&[(5, 40)])],
        ];
        let layouts: Vec<[SiteListLayout; 2]> = b
            .iter()
            .map(|c| {
                [
                    SiteListLayout::parse(&c[0]).unwrap(),
                    SiteListLayout::parse(&c[1]).unwrap(),
                ]
            })
            .collect();
        let views: Vec<[SiteList; 2]> = layouts
            .iter()
            .zip(&b)
            .map(|(l, c)| [l[0].view(&c[0]), l[1].view(&c[1])])
            .collect();
        let bytes = encode(&views).unwrap();
        let want = [[2, 2], [2, 1]];
        let l = SiteIdLayout::parse(&bytes, &want).unwrap();
        // Union order: (5,S,1,0) (5,I,40,0) (5,I,40,1) (7,S,0,0) (9,S,2,0).
        assert_eq!(l.n_ids(), 5);
        assert_eq!(l.id_of(&bytes, 0, Class::Snp, 0), Some(0));
        assert_eq!(l.id_of(&bytes, 0, Class::Indel, 0), Some(1));
        assert_eq!(l.id_of(&bytes, 0, Class::Indel, 1), Some(2));
        assert_eq!(l.id_of(&bytes, 0, Class::Snp, 1), Some(4));
        assert_eq!(l.id_of(&bytes, 1, Class::Snp, 0), Some(0));
        assert_eq!(l.id_of(&bytes, 1, Class::Indel, 0), Some(1));
        assert_eq!(l.id_of(&bytes, 1, Class::Snp, 1), Some(3));
        assert_eq!(l.id_of(&bytes, 1, Class::Snp, 2), None);
        assert_eq!(l.source(&bytes, 3), Some((1, Class::Snp, 1)));
        assert_eq!(l.source(&bytes, 2), Some((0, Class::Indel, 1)));
        assert_eq!(l.source(&bytes, 5), None);
        assert_eq!(l.row_with_id(&bytes, 1, Class::Snp, 3), Some(1));
        assert_eq!(l.row_with_id(&bytes, 1, Class::Indel, 2), None);
        // Corruption: wrong row counts, truncation, and bad values never panic.
        assert!(SiteIdLayout::parse(&bytes, &[[2, 2], [2, 2]]).is_err());
        assert!(SiteIdLayout::parse(&bytes[..bytes.len() - 1], &want).is_err());
        assert!(SiteIdLayout::parse(&bytes, &want[..1]).is_err());
        for i in 0..bytes.len() {
            let mut c = bytes.clone();
            c[i] ^= 0xA5;
            if let Ok(l) = SiteIdLayout::parse(&c, &want) {
                for id in 0..8 {
                    let _ = l.source(&c, id);
                    let _ = l.row_with_id(&c, 0, Class::Indel, id);
                }
                let _ = l.id_of(&c, 1, Class::Snp, 1);
            }
        }
    }
}
