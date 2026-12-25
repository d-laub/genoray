//! Resolve a band: within-position order, duplicate ordinals, LUT rows, sites.
//!
//! The old converter merges one stream per haplotype column and class, plus one
//! per dense table, with a heap of `(pos, class, key, stream)`, and each pop
//! run of one `(pos, class, key)` is a record. Where every stream's keys ascend
//! strictly at a `(pos, class)` (a *regular* position), popped keys never go
//! back and all copies of a key are at the heads together, so records there are
//! the distinct keys in ascending order. Only the other (*special*) positions
//! need the heap, replayed one position at a time.
//!
//! Dense rows no selected hap carries make no record, but they are still in the
//! dense stream: they count towards whether a position is special, and they
//! take part in the replay, where they can hold back the rows behind them.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;
use svar2_codec::{DecodedKey, MAX_INLINE_ALT_LEN};

use super::types::{
    Band, BandAtoms, BlockCalls, Class, DenseSite, DirectSrc, Rec, Schedule, TileAtoms,
};
use crate::query::sidecar::{DenseView, as_bytes, as_u32};
use crate::svar2_record_source::in_regions;

/// Bit 31 of a [`Prov`](super::types::Prov): the rest is a dense row.
const DENSE: u32 = 1 << 31;

const SNP: usize = Class::Snp as usize;
const INDEL: usize = Class::Indel as usize;
const CLASSES: [Class; 2] = [Class::Snp, Class::Indel];

/// Long-allele rows of the output contig, filled band by band.
#[derive(Debug, Default)]
pub(crate) struct LutState {
    pub next_row: u32,
    /// Bytes of the current band's new rows; the driver drains them.
    pub bytes: Vec<u8>,
    /// End offset of each of those rows.
    pub ends: Vec<u64>,
    /// End offset of the last row written.
    pub end: u64,
}

impl LutState {
    /// Append `allele` as a new row and return its key.
    fn push(&mut self, allele: &[u8]) -> u32 {
        assert!(self.next_row < 1 << 31, "long-allele bank is full");
        let row = self.next_row;
        self.next_row += 1;
        self.bytes.extend_from_slice(allele);
        self.end += allele.len() as u64;
        self.ends.push(self.end);
        svar2_codec::encode_lookup(row)
    }
}

/// Multiply-fold hash for the `u64` indel atoms, which are hashed once per
/// indel call: far cheaper than the default SipHash, and the keys are not
/// adversarial.
#[derive(Default)]
struct AtomHasher(u64);

impl Hasher for AtomHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 atoms are hashed")
    }

    fn write_u64(&mut self, v: u64) {
        let m = u128::from(v ^ 0x243f_6a88_85a3_08d3) * u128::from(0x9e37_79b9_7f4a_7c15_u64);
        self.0 = m as u64 ^ (m >> 64) as u64;
    }
}

type AtomHash = BuildHasherDefault<AtomHasher>;

/// A var_key call at a special position.
#[derive(Clone, Copy, Default)]
struct SpecialCall {
    /// Index of the position among its class's special positions.
    at: u32,
    hap: u32,
    key2: u32,
    prov: u32,
}

/// A dense row as the heap sees it.
#[derive(Clone, Copy)]
struct DenseRow {
    row: u32,
    pos: u32,
    key2: u32,
    /// First output hap carrying it; `None` for a dead row.
    first: Option<u32>,
}

/// The old heap at one `(class, pos)`. `calls` is grouped by hap, ascending,
/// each hap's in column order. Also returns, per record, the lowest
/// `hap << 32 | prov` of its carriers.
fn replay_position(calls: &[SpecialCall], dense: &[DenseRow]) -> (Schedule, Vec<u64>) {
    let mut bounds = vec![0];
    bounds.extend((1..calls.len()).filter(|&i| calls[i].hap != calls[i - 1].hap));
    bounds.push(calls.len());
    let n_vk = if calls.is_empty() {
        0
    } else {
        bounds.len() - 1
    };
    // Stream ids: the haps in order, then the dense table.
    let mut next: Vec<usize> = bounds[..n_vk].to_vec();
    let mut next_dense = 0;
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = (0..n_vk)
        .map(|s| Reverse((calls[next[s]].key2, s)))
        .collect();
    if let Some(r) = dense.first() {
        heap.push(Reverse((r.key2, n_vk)));
    }

    let mut schedule = Schedule {
        recs: Vec::new(),
        vk: vec![(0, 0, 0); calls.len()],
        dense: Vec::new(),
    };
    let mut firsts = Vec::new();
    let mut dups: HashMap<u32, u32> = HashMap::new();
    while let Some(&Reverse((key, _))) = heap.peek() {
        let rec = schedule.recs.len() as u32;
        let mut first = u64::MAX;
        while heap.peek().is_some_and(|&Reverse((k, _))| k == key) {
            let Reverse((_, stream)) = heap.pop().expect("peeked");
            if stream < n_vk {
                let i = next[stream];
                let c = calls[i];
                schedule.vk[i] = (c.hap, (i - bounds[stream]) as u32, rec);
                first = first.min(u64::from(c.hap) << 32 | u64::from(c.prov));
                next[stream] += 1;
                if next[stream] < bounds[stream + 1] {
                    heap.push(Reverse((calls[next[stream]].key2, stream)));
                }
            } else {
                let r = dense[next_dense];
                if let Some(hap) = r.first {
                    schedule.dense.push((r.row, rec));
                    first = first.min(u64::from(hap) << 32 | u64::from(DENSE | r.row));
                }
                next_dense += 1;
                if let Some(r) = dense.get(next_dense) {
                    heap.push(Reverse((r.key2, stream)));
                }
            }
        }
        // Only dead rows: no record, and nothing above refers to `rec`.
        if first == u64::MAX {
            continue;
        }
        let dup = dups.entry(key).or_insert(0);
        schedule.recs.push(Rec {
            key2: key,
            key3: key,
            dup: *dup,
        });
        *dup += 1;
        firsts.push(first);
    }
    // Rows were popped in row order: a stream is never reordered.
    (schedule, firsts)
}

/// Replay the old heap at one `(class, pos)`; `key3 == key2` until LUT rows are
/// assigned. `dense` must list every row of the class's table at `pos`,
/// including rows no selected hap carries.
pub(crate) fn replay(
    src: &DirectSrc,
    class: Class,
    pos: u32,
    runs: &[(u32, Vec<u32>)], // (output hap, key2 in column order), by hap
    dense: &[(u32, u32)],     // (row, key2) in row order
) -> Schedule {
    let calls: Vec<SpecialCall> = runs
        .iter()
        .flat_map(|(hap, keys)| {
            keys.iter().map(|&key2| SpecialCall {
                at: 0,
                hap: *hap,
                key2,
                prov: 0,
            })
        })
        .collect();
    let dense: Vec<DenseRow> = dense
        .iter()
        .map(|&(row, key2)| DenseRow {
            row,
            pos,
            key2,
            first: src.first_carrier(class, row as usize),
        })
        .collect();
    replay_position(&calls, &dense).0
}

fn dense_key(table: &DenseView, class: usize, row: usize) -> u32 {
    if class == SNP {
        u32::from(svar2_codec::unpack_snp_key_at(as_bytes(&table.keys), row))
    } else {
        as_u32(&table.keys)[row]
    }
}

/// The in-region dense rows of one class in `[start, end)`, in row order.
///
/// Finding a row's first carrier walks the selected haps until one has the bit,
/// each probe a stride of `n_rows` bits into the hap-major matrix. A common row
/// stops after a few probes; a row no selected hap carries reads one bit per
/// selected hap (about one cache line each, so millions of misses per such row
/// in a large cohort). Rows are probed in parallel.
fn dense_rows(src: &DirectSrc, class: usize, start: u64, end: u64) -> Vec<DenseRow> {
    let table = match CLASSES[class] {
        Class::Snp => src.reader.dense_snp.as_ref(),
        Class::Indel => src.reader.dense_indel.as_ref(),
    };
    let Some(table) = table else {
        return Vec::new();
    };
    let positions = table.positions();
    let lo = positions.partition_point(|&p| u64::from(p) < start);
    let hi = positions.partition_point(|&p| u64::from(p) < end);
    (lo..hi)
        .into_par_iter()
        .filter(|&row| in_regions(&src.regions, positions[row]))
        .map(|row| DenseRow {
            row: row as u32,
            pos: positions[row],
            key2: dense_key(table, class, row),
            first: src.first_carrier(CLASSES[class], row),
        })
        .collect()
}

/// Union of two sorted, duplicate-free lists.
fn union_sorted(a: Vec<u64>, b: Vec<u64>) -> Vec<u64> {
    if a.is_empty() {
        return b;
    }
    if b.is_empty() {
        return a;
    }
    let mut out = Vec::with_capacity(a.len().max(b.len()));
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        out.push(a[i].min(b[j]));
        let (x, y) = (a[i], b[j]);
        i += usize::from(x <= y);
        j += usize::from(y <= x);
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// First index `>= from` of sorted `v` whose value is `>= x`, in time
/// logarithmic in the distance moved.
fn gallop(v: &[u32], from: usize, x: u32) -> usize {
    let mut step = 1;
    let mut lo = from;
    while lo + step <= v.len() && v[lo + step - 1] < x {
        lo += step;
        step *= 2;
    }
    let hi = v.len().min(lo + step);
    lo + v[lo..hi].partition_point(|&y| y < x)
}

/// Call `f(index in targets, range in calls)` for each target equal to some
/// `calls[i] >> shift`. Both are sorted, `calls` with repeats.
fn for_each_match(
    calls: &[u32],
    shift: u32,
    targets: &[u32],
    mut f: impl FnMut(usize, std::ops::Range<usize>),
) {
    let (mut i, mut t) = (0, 0);
    while i < calls.len() && t < targets.len() {
        let value = calls[i] >> shift;
        if value < targets[t] {
            i = gallop(calls, i, targets[t] << shift);
        } else if value > targets[t] {
            t = gallop(targets, t, value);
        } else {
            let mut j = i + 1;
            while j < calls.len() && calls[j] >> shift == value {
                j += 1;
            }
            f(t, i..j);
            i = j;
            t += 1;
        }
    }
}

/// Every call of `blocks` at a special position, grouped by position and,
/// within one, by hap and column order.
fn special_calls(
    blocks: &[BlockCalls],
    class: usize,
    start: u32,
    special: &[u32],
) -> Vec<SpecialCall> {
    if special.is_empty() {
        return Vec::new();
    }
    // SNP calls carry `pos - start` above their 2-bit code.
    let (targets, shift): (Vec<u32>, u32) = if class == SNP {
        (special.iter().map(|&p| p - start).collect(), 2)
    } else {
        (special.to_vec(), 0)
    };
    let per_block: Vec<Vec<SpecialCall>> = blocks
        .par_iter()
        .map(|b| {
            let (bounds, calls, idx) = if class == SNP {
                (&b.snp_start, &b.snp, &b.snp_idx)
            } else {
                (&b.indel_start, &b.indel_pos, &b.indel_idx)
            };
            let mut out = Vec::new();
            for (i, hap) in (b.lo..b.hi).enumerate() {
                let (from, to) = (bounds[i] as usize, bounds[i + 1] as usize);
                for_each_match(&calls[from..to], shift, &targets, |at, run| {
                    out.extend(run.map(|k| SpecialCall {
                        at: at as u32,
                        hap,
                        key2: if class == SNP {
                            calls[from + k] & 3
                        } else {
                            b.indel_key2[from + k]
                        },
                        prov: idx.get(from + k).copied().unwrap_or(0),
                    }));
                });
            }
            out
        })
        .collect();
    let mut all = per_block.concat();
    // Stable: hap and column order survive within a position.
    all.par_sort_by_key(|c| c.at);
    all
}

/// The special records of one class, per position.
fn replay_class(
    blocks: &[BlockCalls],
    class: usize,
    start: u32,
    special: &[u32],
    dense: &[DenseRow],
) -> Vec<(Schedule, Vec<u64>)> {
    let calls = special_calls(blocks, class, start, special);
    special
        .par_iter()
        .enumerate()
        .map(|(at, &pos)| {
            let from = calls.partition_point(|c| (c.at as usize) < at);
            let to = calls.partition_point(|c| (c.at as usize) <= at);
            let first = dense.partition_point(|r| r.pos < pos);
            let last = dense.partition_point(|r| r.pos <= pos);
            replay_position(&calls[from..to], &dense[first..last])
        })
        .collect()
}

/// The long alleles named by the Lookup keys among `keys`.
fn long_alleles(src: &DirectSrc, keys: impl Iterator<Item = u32>) -> HashMap<u32, Vec<u8>> {
    let wanted: HashSet<u32> = keys.filter(|k| k & 1 == 1).collect();
    wanted
        .into_par_iter()
        .map(|key| {
            let DecodedKey::Lookup { row } = svar2_codec::decode_key(key) else {
                unreachable!("bit 0 marks a lookup key")
            };
            let lut = src.reader.lut.as_ref().expect("lookup key without a LUT");
            let allele = lut.get_allele(row);
            assert!(allele.len() > 1, "a SNP cannot be a long-allele lookup");
            (key, allele)
        })
        .collect()
}

/// Set positions of the SNP bitmap, with ranks.
struct SnpBits {
    words: Vec<u64>,
    /// Set bits before each word.
    ranks: Vec<u32>,
}

impl SnpBits {
    fn new(words: Vec<u64>) -> Self {
        let mut n = 0;
        let ranks = words
            .iter()
            .map(|w| {
                let before = n;
                n += w.count_ones();
                before
            })
            .collect();
        Self { words, ranks }
    }

    fn contains(&self, v: u32) -> bool {
        self.words[v as usize / 64] >> (v % 64) & 1 == 1
    }

    /// Set bits below `v`, which must be within the bitmap.
    fn rank(&self, v: u64) -> u32 {
        let word = (v / 64) as usize;
        self.ranks[word] + (self.words[word] & ((1 << (v % 64)) - 1)).count_ones()
    }

    /// Set bits of `[from, to)`, ascending.
    fn for_each_in(&self, from: u64, to: u64, mut f: impl FnMut(u32)) {
        let mut v = from;
        while v < to {
            let base = v - v % 64;
            let mut word = self.words[(base / 64) as usize] & (!0 << (v % 64));
            if to < base + 64 {
                word &= (1 << (to - base)) - 1;
            }
            while word != 0 {
                f((base + u64::from(word.trailing_zeros())) as u32);
                word &= word - 1;
            }
            v = base + 64;
        }
    }
}

/// `fetch_min` that only writes when it would change the value, so that the
/// many carriers of a common site do not contend for its cache line.
fn lower(a: &AtomicU64, v: u64) {
    if a.load(Ordering::Relaxed) > v {
        a.fetch_min(v, Ordering::Relaxed);
    }
}

/// Resolve the records of one band from all of its blocks. `blocks` must be in
/// hap order. `carried` holds the regular dense deletions of earlier bands that
/// reach this one, and is left holding those that reach past it. Fills
/// `info_first` completely when `want_info`.
pub(crate) fn resolve_band(
    src: &DirectSrc,
    band: Band,
    blocks: &[BlockCalls],
    carried: &mut Vec<DenseSite>,
    lut: &mut LutState,
    want_info: bool,
) -> BandAtoms {
    debug_assert!(blocks.is_sorted_by_key(|b| b.lo));
    let tile_size = u64::from(band.tile_size);
    let n_tiles = band.n_tiles as usize;
    let start = u64::from(band.first_tile) * tile_size;
    let end = start + u64::from(band.n_tiles) * tile_size;
    // SNP calls are `(pos - start) << 2 | code` in a u32.
    let width = end - start;
    assert!(width <= 1 << 30, "band of {width} bases is too wide");
    let start32 = u32::try_from(start).expect("band starts past the coordinate range");

    let dense: [Vec<DenseRow>; 2] = [SNP, INDEL].map(|c| dense_rows(src, c, start, end));

    // Pass 1: which SNP sites and indel atoms any var_key call has.
    let n_words = (4 * width).div_ceil(64) as usize;
    let bitmap: Vec<AtomicU64> = (0..n_words).map(|_| AtomicU64::new(0)).collect();
    let vk_indels: Vec<u64> = blocks
        .par_iter()
        .map(|b| {
            for &v in &b.snp {
                let word = &bitmap[v as usize / 64];
                let bit = 1 << (v % 64);
                if word.load(Ordering::Relaxed) & bit == 0 {
                    word.fetch_or(bit, Ordering::Relaxed);
                }
            }
            let distinct: HashSet<u64, AtomHash> = b
                .indel_pos
                .iter()
                .zip(&b.indel_key2)
                .map(|(&pos, &key)| u64::from(pos) << 32 | u64::from(key))
                .collect();
            let mut distinct: Vec<u64> = distinct.into_iter().collect();
            distinct.sort_unstable();
            distinct
        })
        .reduce(Vec::new, union_sorted);
    let mut words: Vec<u64> = bitmap.into_iter().map(AtomicU64::into_inner).collect();

    let live_keys = dense[INDEL]
        .iter()
        .filter(|r| r.first.is_some())
        .map(|r| r.key2);
    let alleles = long_alleles(src, vk_indels.iter().map(|&a| a as u32).chain(live_keys));

    // Special positions: a column or a dense table that does not ascend
    // strictly. A short allele stored as a lookup also makes one, because it is
    // rewritten to an inline key that another record may already have.
    let mut special: [Vec<u32>; 2] = Default::default();
    for &(class, pos) in blocks.iter().flat_map(|b| &b.special) {
        special[class as usize].push(pos);
    }
    for c in [SNP, INDEL] {
        special[c].extend(
            dense[c]
                .windows(2)
                .filter(|w| w[0].pos == w[1].pos && w[1].key2 <= w[0].key2)
                .map(|w| w[0].pos),
        );
    }
    let is_short = |key: u32| {
        alleles
            .get(&key)
            .is_some_and(|a| a.len() <= MAX_INLINE_ALT_LEN)
    };
    if alleles.values().any(|a| a.len() <= MAX_INLINE_ALT_LEN) {
        let dense_atoms = dense[INDEL]
            .iter()
            .filter(|r| r.first.is_some())
            .map(|r| u64::from(r.pos) << 32 | u64::from(r.key2));
        special[INDEL].extend(
            vk_indels
                .iter()
                .copied()
                .chain(dense_atoms)
                .filter(|&a| is_short(a as u32))
                .map(|a| (a >> 32) as u32),
        );
    }
    for positions in &mut special {
        positions.par_sort_unstable();
        positions.dedup();
    }
    let is_special = |c: usize, pos: u32| special[c].binary_search(&pos).is_ok();

    // Pass 2: replay the special positions.
    let mut replayed: [Vec<(Schedule, Vec<u64>)>; 2] =
        [SNP, INDEL].map(|c| replay_class(blocks, c, start32, &special[c], &dense[c]));

    // Regular atoms. Live regular dense rows, per class, in row order:
    let regular: [Vec<DenseRow>; 2] = [SNP, INDEL].map(|c| {
        dense[c]
            .iter()
            .filter(|r| r.first.is_some() && !is_special(c, r.pos))
            .copied()
            .collect()
    });
    for r in &regular[SNP] {
        let v = (r.pos - start32) << 2 | r.key2;
        words[v as usize / 64] |= 1 << (v % 64);
    }
    for &pos in &special[SNP] {
        let v = (pos - start32) << 2;
        words[v as usize / 64] &= !(0xF << (v % 64));
    }
    let snp_bits = SnpBits::new(words);
    let mut atoms: Vec<u64> = vk_indels
        .iter()
        .copied()
        .filter(|&a| !is_special(INDEL, (a >> 32) as u32))
        .chain(
            regular[INDEL]
                .iter()
                .map(|r| u64::from(r.pos) << 32 | u64::from(r.key2)),
        )
        .collect();
    atoms.par_sort_unstable();
    atoms.dedup();

    // LUT rows, in record order: regular lookups by `(pos, key2)`, merged by
    // position with the special records.
    let mut lut_map: HashMap<(u32, u32), u32> = HashMap::new();
    let mut lookups = atoms
        .iter()
        .map(|&a| ((a >> 32) as u32, a as u32))
        .filter(|&(_, key2)| key2 & 1 == 1)
        .peekable();
    let mut assign = |lut: &mut LutState, (pos, key2): (u32, u32)| {
        lut_map.insert((pos, key2), lut.push(&alleles[&key2]));
    };
    for (&pos, (schedule, _)) in special[INDEL].iter().zip(&mut replayed[INDEL]) {
        while let Some(atom) = lookups.next_if(|&(p, _)| p < pos) {
            assign(lut, atom);
        }
        let mut dups: HashMap<u32, u32> = HashMap::new();
        for rec in &mut schedule.recs {
            if rec.key2 & 1 == 1 {
                let allele = &alleles[&rec.key2];
                rec.key3 = if allele.len() > MAX_INLINE_ALT_LEN {
                    lut.push(allele)
                } else {
                    svar2_codec::encode_alt_inline(allele, allele.len() as u32 - 1)
                };
            }
            let dup = dups.entry(rec.key3).or_insert(0);
            rec.dup = *dup;
            *dup += 1;
        }
    }
    for atom in lookups {
        assign(lut, atom);
    }
    let key3_of = |pos: u32, key2: u32| {
        if key2 & 1 == 1 {
            lut_map[&(pos, key2)]
        } else {
            key2
        }
    };

    // Per-tile site lists.
    let tile_of = |pos: u32| ((u64::from(pos) - start) / tile_size) as usize;
    let first_in = |positions: &[u32], t: usize| {
        positions.partition_point(|&p| u64::from(p) < start + t as u64 * tile_size)
    };
    let dense_pos: [Vec<u32>; 2] = [SNP, INDEL].map(|c| regular[c].iter().map(|r| r.pos).collect());

    // Dense deletions reaching each tile. `carried` first: it starts earlier.
    let sites = |c: usize, rows: &[DenseRow]| -> Vec<DenseSite> {
        rows.iter()
            .map(|r| DenseSite {
                row: r.row,
                pos: r.pos,
                key3: if c == INDEL {
                    key3_of(r.pos, r.key2)
                } else {
                    r.key2
                },
            })
            .collect()
    };
    let last_tile = |d: &DenseSite| {
        (u64::from(d.pos) + u64::from(svar2_codec::deletion_len(d.key3))) / tile_size
    };
    let band_tiles = u64::from(band.first_tile)..end / tile_size;
    let mut conts: Vec<Vec<DenseSite>> = vec![Vec::new(); n_tiles];
    let mut onward = Vec::new();
    let new_dels = sites(INDEL, &regular[INDEL])
        .into_iter()
        .filter(|d| svar2_codec::deletion_len(d.key3) > 0);
    for d in std::mem::take(carried).into_iter().chain(new_dels) {
        let first = (u64::from(d.pos) / tile_size + 1).max(band_tiles.start);
        for t in first..band_tiles.end.min(last_tile(&d) + 1) {
            conts[(t - band_tiles.start) as usize].push(d);
        }
        if last_tile(&d) >= band_tiles.end {
            onward.push(d);
        }
    }
    *carried = onward;

    // Special records by tile: SNP values relative to the band, indel entries.
    let tile_specials = |c: usize, t: usize| {
        let (from, to) = (first_in(&special[c], t), first_in(&special[c], t + 1));
        special[c][from..to].iter().zip(&replayed[c][from..to])
    };
    let tiles: Vec<(TileAtoms, Vec<u32>)> = conts
        .into_par_iter()
        .enumerate()
        .map(|(t, dense_cont)| {
            let tile_start = start + t as u64 * tile_size;
            let pos_off = |pos: u32| (u64::from(pos) - tile_start) as u32;

            // Values of the special records, relative to the tile.
            let mut extras: Vec<u32> = tile_specials(SNP, t)
                .flat_map(|(&pos, (s, _))| s.recs.iter().map(move |r| pos_off(pos) << 2 | r.key2))
                .collect();
            extras.sort_unstable();
            let mut snp = Vec::new();
            let base = 4 * (tile_start - start);
            snp_bits.for_each_in(base, base + 4 * tile_size, |v| {
                snp.push(v - base as u32);
            });
            if !extras.is_empty() {
                snp.extend_from_slice(&extras);
                snp.sort_unstable();
            }

            let atom_from = |p: u64| atoms.partition_point(|&a| a >> 32 < p);
            let mut indel: Vec<(u32, u32, u32)> =
                atoms[atom_from(tile_start)..atom_from(tile_start + tile_size)]
                    .iter()
                    .map(|&a| {
                        let pos = (a >> 32) as u32;
                        (pos, key3_of(pos, a as u32), 0)
                    })
                    .chain(tile_specials(INDEL, t).flat_map(|(&pos, (s, _))| {
                        s.recs.iter().map(move |r| (pos, r.key3, r.dup))
                    }))
                    .collect();
            indel.sort_unstable();

            let rows = |c: usize| {
                let (from, to) = (first_in(&dense_pos[c], t), first_in(&dense_pos[c], t + 1));
                sites(c, &regular[c][from..to])
            };
            let n_info = if want_info {
                snp.len() + indel.len()
            } else {
                0
            };
            let tile = TileAtoms {
                snp,
                indel,
                dense_snp: rows(SNP),
                dense_indel: rows(INDEL),
                dense_cont,
                info_first: (0..n_info).map(|_| AtomicU64::new(u64::MAX)).collect(),
            };
            (tile, extras)
        })
        .collect();
    let (tiles, extras): (Vec<TileAtoms>, Vec<Vec<u32>>) = tiles.into_iter().unzip();

    if want_info {
        fill_info(
            blocks, band, start32, &tiles, &extras, &snp_bits, &atoms, &regular, &special,
            &replayed, &key3_of,
        );
    }

    let mut schedules = HashMap::new();
    for (c, positions) in special.iter().enumerate() {
        for (&pos, (schedule, _)) in positions.iter().zip(std::mem::take(&mut replayed[c])) {
            // A position whose only rows are dead has no records.
            if !schedule.recs.is_empty() {
                schedules.insert((CLASSES[c], pos), schedule);
            }
        }
    }
    debug_assert!(atoms.iter().all(|&a| tile_of((a >> 32) as u32) < n_tiles));
    BandAtoms {
        band,
        tiles,
        schedules,
        lut: lut_map,
    }
}

/// Lower every site's `info_first` to the `hap << 32 | prov` of its first
/// carrier. Within a hap a var_key call beats a dense row, and lower calls and
/// rows beat higher ones.
#[allow(clippy::too_many_arguments)]
fn fill_info(
    blocks: &[BlockCalls],
    band: Band,
    start: u32,
    tiles: &[TileAtoms],
    extras: &[Vec<u32>],
    snp_bits: &SnpBits,
    atoms: &[u64],
    regular: &[Vec<DenseRow>; 2],
    special: &[Vec<u32>; 2],
    replayed: &[Vec<(Schedule, Vec<u64>)>; 2],
    key3_of: &(impl Fn(u32, u32) -> u32 + Sync),
) {
    let tile_size = u64::from(band.tile_size);
    let tile_of = |pos: u32| (u64::from(pos - start) / tile_size) as usize;
    let bases: Vec<u32> = (0..tiles.len())
        .map(|t| snp_bits.rank(4 * t as u64 * tile_size))
        .collect();
    // Slot of a regular SNP value: its rank among the tile's regular values,
    // plus the special records at earlier positions.
    let snp_slot = |v: u32| {
        let t = (u64::from(v >> 2) / tile_size) as usize;
        let local = v - 4 * (t as u64 * tile_size) as u32;
        let before = extras[t].partition_point(|&e| e >> 2 < local >> 2);
        (
            t,
            (snp_bits.rank(u64::from(v)) - bases[t]) as usize + before,
        )
    };
    // Slot of an indel record, after the tile's SNP sites.
    let indel_slot = |pos: u32, key3: u32, dup: u32| {
        let tile = &tiles[tile_of(pos)];
        let i = tile
            .indel
            .binary_search(&(pos, key3, dup))
            .expect("record is in its tile's site list");
        &tile.info_first[tile.snp.len() + i]
    };
    // Regular atom -> slot.
    let indel_slots: HashMap<u64, &AtomicU64, AtomHash> = atoms
        .par_iter()
        .map(|&a| {
            let pos = (a >> 32) as u32;
            (a, indel_slot(pos, key3_of(pos, a as u32), 0))
        })
        .collect();

    // Calls at special positions are in neither table, and are skipped.
    blocks.par_iter().for_each(|b| {
        for (i, hap) in (b.lo..b.hi).enumerate() {
            let carrier = |idx: &[u32], k: usize| u64::from(hap) << 32 | u64::from(idx[k]);
            for k in b.snp_start[i] as usize..b.snp_start[i + 1] as usize {
                let v = b.snp[k];
                if snp_bits.contains(v) {
                    let (t, slot) = snp_slot(v);
                    lower(&tiles[t].info_first[slot], carrier(&b.snp_idx, k));
                }
            }
            for k in b.indel_start[i] as usize..b.indel_start[i + 1] as usize {
                let atom = u64::from(b.indel_pos[k]) << 32 | u64::from(b.indel_key2[k]);
                if let Some(a) = indel_slots.get(&atom) {
                    lower(a, carrier(&b.indel_idx, k));
                }
            }
        }
    });

    for c in [SNP, INDEL] {
        regular[c].par_iter().for_each(|r| {
            let hap = r.first.expect("regular rows are live");
            let v = u64::from(hap) << 32 | u64::from(DENSE | r.row);
            if c == SNP {
                let (t, slot) = snp_slot((r.pos - start) << 2 | r.key2);
                lower(&tiles[t].info_first[slot], v);
            } else {
                let atom = u64::from(r.pos) << 32 | u64::from(r.key2);
                lower(indel_slots[&atom], v);
            }
        });
    }

    for (&pos, (schedule, firsts)) in special[SNP].iter().zip(&replayed[SNP]) {
        let t = tile_of(pos);
        let pos_off = (u64::from(pos - start) - t as u64 * tile_size) as u32;
        // Records of one value are its `dup`s, in the order of the site list.
        for (rec, &first) in schedule.recs.iter().zip(firsts) {
            let slot = tiles[t]
                .snp
                .partition_point(|&s| s < pos_off << 2 | rec.key2);
            lower(&tiles[t].info_first[slot + rec.dup as usize], first);
        }
    }
    for (&pos, (schedule, firsts)) in special[INDEL].iter().zip(&replayed[INDEL]) {
        for (rec, &first) in schedule.recs.iter().zip(firsts) {
            lower(indel_slot(pos, rec.key3, rec.dup), first);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet, HashMap};

    use proptest::prelude::*;
    use proptest::test_runner::{Config, TestCaseError, TestRunner};

    use super::*;
    use crate::chunk_assembler::ChunkAssembler;
    use crate::field::{FieldCategory, FieldSpec, HtslibType, StorageDtype};
    use crate::layout::{self, ContigPaths, FieldSub};
    use crate::nrvk::LongAlleleTableWriter;
    use crate::record_source::{Calls, RecordSource};
    use crate::svar2_record_source::{Svar2RecordSource, in_regions};
    use crate::svar3::tile::Tiler;

    /// Marks a dense row in the test INFO values; var_key values are
    /// absolute call indices.
    const DENSE_VAL: i32 = 1 << 30;

    /// The long-allele bank of every test contig. Rows 3..6 are short enough
    /// to inline (row 3 equals an inline key of the pool); rows 2 and 5
    /// repeat the bytes of rows 0 and 4.
    const BANK: [&[u8]; 6] = [
        b"ACGTACGTACGTAC",
        b"TTTTTTTTTTTTTTTTT",
        b"ACGTACGTACGTAC",
        b"AC",
        b"GTGTG",
        b"GTGTG",
    ];

    fn indel_pool() -> Vec<u32> {
        let mut pool = vec![
            svar2_codec::encode_alt_inline(b"AC", 1),
            svar2_codec::encode_alt_inline(b"GG", 1),
            svar2_codec::encode_alt_inline(b"ACGTT", 4),
            svar2_codec::encode_pure_del(-1),
            svar2_codec::encode_pure_del(-3),
            svar2_codec::encode_pure_del(-8),
        ];
        pool.extend((0..BANK.len() as u32).map(svar2_codec::encode_lookup));
        pool
    }

    /// One SVAR2 contig, a selection, and how to cut it.
    #[derive(Debug, Clone)]
    struct Case {
        n_samples: usize,
        ploidy: usize,
        /// `[class][original hap]` -> `(pos, key)` in column order.
        vk: [Vec<Vec<(u32, u32)>>; 2],
        /// `[class]` -> `(pos, key, carrier bits over original haps)` rows.
        dense: [Vec<(u32, u32, u64)>; 2],
        sample_idx: Vec<usize>,
        regions: Vec<(u32, u32)>,
        tile_size: u32,
        /// Tiles per band, cycled.
        band_lens: Vec<u32>,
        /// Samples per block, cycled.
        block_lens: Vec<usize>,
    }

    impl Case {
        fn n_haps_out(&self) -> usize {
            self.sample_idx.len() * self.ploidy
        }

        fn max_pos(&self) -> u32 {
            let vk = self.vk.iter().flatten().flatten().map(|&(p, _)| p);
            let dense = self.dense.iter().flatten().map(|&(p, _, _)| p);
            vk.chain(dense).max().unwrap_or(0)
        }

        fn col_start(&self, class: usize, orig_hap: usize) -> usize {
            self.vk[class][..orig_hap].iter().map(Vec::len).sum()
        }

        fn write(&self, dir: &std::path::Path) {
            let paths = ContigPaths::new(dir.to_str().unwrap(), "chr1");
            let n_haps = self.n_samples * self.ploidy;
            let vk_dirs = [paths.var_key_snp_dir(), paths.var_key_indel_dir()];
            let dense_dirs = [paths.dense_snp_dir(), paths.dense_indel_dir()];
            let keys_file = |class: usize, keys: Vec<u32>| -> Vec<u8> {
                if class == SNP {
                    let codes: Vec<u8> = keys.iter().map(|&k| k as u8).collect();
                    svar2_codec::pack_snp_keys(&codes)
                } else {
                    bytemuck::cast_slice(&keys).to_vec()
                }
            };
            for class in [SNP, INDEL] {
                let calls: Vec<(u32, u32)> = self.vk[class].concat();
                let pos: Vec<u32> = calls.iter().map(|c| c.0).collect();
                let keys = calls.iter().map(|c| c.1).collect();
                let dir = &vk_dirs[class];
                std::fs::create_dir_all(dir).unwrap();
                std::fs::write(layout::positions(dir), bytemuck::cast_slice(&pos)).unwrap();
                std::fs::write(layout::alleles(dir), keys_file(class, keys)).unwrap();
                let mut offsets = vec![0u64];
                for col in &self.vk[class] {
                    offsets.push(offsets.last().unwrap() + col.len() as u64);
                }
                ndarray_npy::write_npy(layout::offsets(dir), &ndarray::Array1::from_vec(offsets))
                    .unwrap();

                let rows = &self.dense[class];
                let dir = &dense_dirs[class];
                std::fs::create_dir_all(dir).unwrap();
                let pos: Vec<u32> = rows.iter().map(|r| r.0).collect();
                let keys = rows.iter().map(|r| r.1).collect();
                std::fs::write(layout::positions(dir), bytemuck::cast_slice(&pos)).unwrap();
                std::fs::write(layout::alleles(dir), keys_file(class, keys)).unwrap();
                let mut genos = vec![0u8; (n_haps * rows.len()).div_ceil(8)];
                for (row, &(_, _, bits)) in rows.iter().enumerate() {
                    for hap in 0..n_haps {
                        if bits >> hap & 1 == 1 {
                            crate::bits::set_bit(&mut genos, hap * rows.len() + row);
                        }
                    }
                }
                std::fs::write(layout::genotypes(dir), genos).unwrap();
            }
            std::fs::create_dir_all(paths.shared_indel_dir()).unwrap();
            std::fs::write(paths.long_alleles_bin(), BANK.concat()).unwrap();
            let mut offsets = vec![0u64];
            for a in BANK {
                offsets.push(offsets.last().unwrap() + a.len() as u64);
            }
            ndarray_npy::write_npy(
                paths.long_allele_offsets(),
                &ndarray::Array1::from_vec(offsets),
            )
            .unwrap();
            // One INFO field whose value names the call it came from.
            for (sub, class, is_dense) in [
                (FieldSub::VkSnp, SNP, false),
                (FieldSub::VkIndel, INDEL, false),
                (FieldSub::DenseSnp, SNP, true),
                (FieldSub::DenseIndel, INDEL, true),
            ] {
                let path = paths.field_values("info", "P", sub);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                let values: Vec<i32> = if is_dense {
                    (0..self.dense[class].len() as i32)
                        .map(|r| DENSE_VAL | r)
                        .collect()
                } else {
                    (0..self.vk[class].concat().len() as i32).collect()
                };
                std::fs::write(path, bytemuck::cast_slice(&values)).unwrap();
            }
        }

        fn fields() -> Vec<FieldSpec> {
            vec![FieldSpec {
                name: "P".to_string(),
                category: FieldCategory::Info,
                htype: HtslibType::Int,
                dtype: StorageDtype::I32,
                default: None,
            }]
        }

        fn src(&self, dir: &std::path::Path) -> DirectSrc {
            DirectSrc::open(
                dir.to_str().unwrap(),
                "chr1",
                self.n_samples,
                self.ploidy,
                &self.sample_idx,
                &Self::fields(),
                self.regions.clone(),
            )
            .unwrap()
        }

        fn old_source(&self, dir: &std::path::Path) -> Svar2RecordSource {
            Svar2RecordSource::new(
                dir.to_str().unwrap(),
                "chr1",
                self.n_samples,
                self.ploidy,
                &self.sample_idx,
                &Self::fields(),
                self.regions.clone(),
            )
            .unwrap()
        }

        /// The naive gather: the documented fields of `BlockCalls`, one call
        /// at a time.
        fn gather(&self, src: &DirectSrc, band: Band, lo: u32, hi: u32) -> BlockCalls {
            let start = u64::from(band.first_tile) * u64::from(band.tile_size);
            let end = start + u64::from(band.n_tiles) * u64::from(band.tile_size);
            let mut b = BlockCalls {
                lo,
                hi,
                snp_start: vec![0],
                indel_start: vec![0],
                ..Default::default()
            };
            let mut special = BTreeSet::new();
            for j in lo..hi {
                let h = src.orig_haps[j as usize] as usize;
                for class in [SNP, INDEL] {
                    let mut last: Option<(u32, u32)> = None;
                    for (i, &(pos, key)) in self.vk[class][h].iter().enumerate() {
                        let p = u64::from(pos);
                        if p < start || p >= end || !in_regions(&src.regions, pos) {
                            continue;
                        }
                        if last.is_some_and(|(lp, lk)| lp == pos && key <= lk) {
                            special.insert((CLASSES[class], pos));
                        }
                        last = Some((pos, key));
                        if class == SNP {
                            b.snp.push((pos - start as u32) << 2 | key);
                            b.snp_idx.push(i as u32);
                        } else {
                            b.indel_pos.push(pos);
                            b.indel_key2.push(key);
                            b.indel_idx.push(i as u32);
                        }
                    }
                }
                b.snp_start.push(b.snp.len() as u32);
                b.indel_start.push(b.indel_pos.len() as u32);
            }
            b.special = special.into_iter().collect();
            b
        }

        fn blocks(&self, src: &DirectSrc, band: Band) -> Vec<BlockCalls> {
            let mut out = Vec::new();
            let (mut s, mut i) = (0, 0);
            while s < self.sample_idx.len() {
                let n = self.block_lens[i % self.block_lens.len()];
                let e = (s + n).min(self.sample_idx.len());
                out.push(self.gather(
                    src,
                    band,
                    (s * self.ploidy) as u32,
                    (e * self.ploidy) as u32,
                ));
                s = e;
                i += 1;
            }
            out
        }

        /// Bands covering every position and every tile a deletion reaches.
        fn bands(&self, lens: &[u32]) -> Vec<Band> {
            let last = (self.max_pos() + 8) / self.tile_size;
            let mut out = Vec::new();
            let (mut t, mut i) = (0, 0);
            while t <= last {
                let n_tiles = lens[i % lens.len()].min(last + 1 - t);
                out.push(Band {
                    first_tile: t,
                    n_tiles,
                    tile_size: self.tile_size,
                });
                t += n_tiles;
                i += 1;
            }
            out
        }
    }

    /// One record, as either path sees it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Record {
        pos: u32,
        class: Class,
        ilen: i32,
        alt: Vec<u8>,
        carriers: Vec<u32>,
        /// The test INFO value of the first provenance.
        first: i32,
    }

    /// `(class, ilen, alt)` of a `key2`; `alt` is empty for a pure deletion.
    fn decode(class: Class, key: u32) -> (Class, i32, Vec<u8>) {
        if class == Class::Snp {
            return (Class::Snp, 0, vec![svar2_codec::decode_snp_2bit(key as u8)]);
        }
        let alt = match svar2_codec::decode_key(key) {
            svar2_codec::DecodedKey::Inline { alt } => alt,
            svar2_codec::DecodedKey::PureDel { ilen } => return (Class::Indel, ilen, Vec::new()),
            svar2_codec::DecodedKey::Lookup { row } => BANK[row as usize].to_vec(),
        };
        (Class::Indel, alt.len() as i32 - 1, alt)
    }

    fn old_records(case: &Case, dir: &std::path::Path) -> Vec<Record> {
        let mut source = case.old_source(dir);
        let mut out = Vec::new();
        while let Some(rec) = source.next_record().unwrap() {
            let alt = rec.alts[0].clone();
            let ilen = alt.len() as i32 - rec.reference.len() as i32;
            let class = if ilen == 0 { Class::Snp } else { Class::Indel };
            assert!(matches!(rec.calls, Calls::Sparse(_)));
            out.push(Record {
                pos: rec.pos,
                class,
                ilen,
                alt: if ilen < 0 { Vec::new() } else { alt },
                carriers: rec.calls.iter_non_ref().map(|(h, _)| h).collect(),
                first: rec.info_raw[0].as_ref().unwrap()[0] as i32,
            });
        }
        out
    }

    /// A row of the new path, keyed the way its records order:
    /// `(pos, class, record order)`.
    struct NewRec {
        key2: u32,
        key3: u32,
        dup: u32,
        special: bool,
        /// hap -> lowest provenance.
        carriers: BTreeMap<u32, u32>,
        var_key: bool,
    }

    /// What `BandAtoms` plus the gathered calls say the records are (the job
    /// of the assembler, done naively).
    fn new_records(
        case: &Case,
        src: &DirectSrc,
        atoms: &BandAtoms,
        blocks: &[BlockCalls],
    ) -> BTreeMap<(u32, Class, u32), NewRec> {
        let start = atoms.band.first_tile * atoms.band.tile_size;
        let dense_carriers = |class: usize, row: u32| -> Vec<u32> {
            src.orig_haps
                .iter()
                .enumerate()
                .filter(|&(_, &h)| case.dense[class][row as usize].2 >> h & 1 == 1)
                .map(|(j, _)| j as u32)
                .collect()
        };
        // (hap, class, pos) -> the hap's run there: (key2, call index).
        let mut runs: BTreeMap<(u32, Class, u32), Vec<(u32, u32)>> = BTreeMap::new();
        for b in blocks {
            for (i, j) in (b.lo..b.hi).enumerate() {
                for k in b.snp_start[i] as usize..b.snp_start[i + 1] as usize {
                    runs.entry((j, Class::Snp, start + (b.snp[k] >> 2)))
                        .or_default()
                        .push((b.snp[k] & 3, b.snp_idx[k]));
                }
                for k in b.indel_start[i] as usize..b.indel_start[i + 1] as usize {
                    runs.entry((j, Class::Indel, b.indel_pos[k]))
                        .or_default()
                        .push((b.indel_key2[k], b.indel_idx[k]));
                }
            }
        }
        // Regular rows are keyed by key2 (their record order), special ones by
        // their index in the schedule.
        let mut out: BTreeMap<(u32, Class, u32), NewRec> = BTreeMap::new();
        for (&(class, pos), s) in &atoms.schedules {
            for (r, rec) in s.recs.iter().enumerate() {
                out.insert(
                    (pos, class, r as u32),
                    NewRec {
                        key2: rec.key2,
                        key3: rec.key3,
                        dup: rec.dup,
                        special: true,
                        carriers: BTreeMap::new(),
                        var_key: false,
                    },
                );
            }
        }
        let regular = |key2: u32, key3: u32| NewRec {
            key2,
            key3,
            dup: 0,
            special: false,
            carriers: BTreeMap::new(),
            var_key: false,
        };
        let key3_of = |class: Class, pos: u32, key2: u32| {
            if class == Class::Indel && key2 & 1 == 1 {
                atoms.lut[&(pos, key2)]
            } else {
                key2
            }
        };
        let mut n_scheduled = 0;
        for (&(hap, class, pos), run) in &runs {
            for (i, &(key2, idx)) in run.iter().enumerate() {
                let slot = match atoms.schedules.get(&(class, pos)) {
                    Some(s) => {
                        let at =
                            s.vk.binary_search_by_key(&(hap, i as u32), |&(h, i, _)| (h, i))
                                .expect("special call missing from the schedule");
                        n_scheduled += 1;
                        s.vk[at].2
                    }
                    None => key2,
                };
                let rec = out
                    .entry((pos, class, slot))
                    .or_insert_with(|| regular(key2, key3_of(class, pos, key2)));
                assert_eq!(rec.key2, key2);
                rec.var_key = true;
                let p = rec.carriers.entry(hap).or_insert(idx);
                *p = (*p).min(idx);
            }
        }
        let n_vk: usize = atoms.schedules.values().map(|s| s.vk.len()).sum();
        assert_eq!(n_vk, n_scheduled, "schedule lists calls that do not exist");
        for tile in &atoms.tiles {
            for (class, sites) in [(SNP, &tile.dense_snp), (INDEL, &tile.dense_indel)] {
                for site in sites {
                    assert!(!atoms.schedules.contains_key(&(CLASSES[class], site.pos)));
                    let key2 = case.dense[class][site.row as usize].1;
                    let rec = out
                        .entry((site.pos, CLASSES[class], key2))
                        .or_insert_with(|| regular(key2, site.key3));
                    assert_eq!(rec.key3, site.key3);
                    let haps = dense_carriers(class, site.row);
                    assert!(!haps.is_empty(), "dead row listed");
                    for h in haps {
                        rec.carriers.entry(h).or_insert(DENSE | site.row);
                    }
                }
            }
        }
        for (&(class, pos), s) in &atoms.schedules {
            assert!(s.dense.is_sorted());
            for &(row, r) in &s.dense {
                let haps = dense_carriers(class as usize, row);
                assert!(!haps.is_empty(), "dead row scheduled");
                let rec = out.get_mut(&(pos, class, r)).unwrap();
                for h in haps {
                    let p = rec.carriers.entry(h).or_insert(DENSE | row);
                    *p = (*p).min(DENSE | row);
                }
            }
        }
        out
    }

    /// The test INFO value of `hap`'s provenance.
    fn value(case: &Case, src: &DirectSrc, class: Class, hap: u32, prov: u32) -> i32 {
        if prov & DENSE != 0 {
            DENSE_VAL | (prov & !DENSE) as i32
        } else {
            let h = src.orig_haps[hap as usize] as usize;
            (case.col_start(class as usize, h) + prov as usize) as i32
        }
    }

    /// `(class, pos, key, dup, cont_start)`.
    type Row = (Class, u32, u32, u32, Option<i32>);

    /// Everything a conversion derives from a contig.
    #[derive(Debug, Default, PartialEq)]
    struct Output {
        /// Non-empty tiles only.
        tiles: BTreeMap<u32, Vec<Row>>,
        snp: Vec<(u32, u32)>,
        indel: Vec<(u32, u32)>,
        snp_info: Vec<i32>,
        indel_info: Vec<i32>,
        lut_bytes: Vec<u8>,
        lut_offsets: Vec<u64>,
    }

    fn old_output(case: &Case, dir: &std::path::Path) -> Output {
        let (tx, rx) = crossbeam_channel::unbounded();
        let bank = LongAlleleTableWriter::new(tx, 1 << 16);
        let mut tiler = Tiler::new(case.tile_size, case.n_haps_out() as u32, bank)
            .with_fields(1, 0)
            .with_missing_unknown();
        let mut assembler = ChunkAssembler::new(
            Box::new(case.old_source(dir)),
            case.sample_idx.len(),
            case.ploidy,
            None,
            "chr1",
            false,
            crate::normalize::CheckRef::Error,
            &Case::fields(),
            false,
        )
        .unwrap();
        let mut tiles = Vec::new();
        let mut id = 0;
        while let Some(chunk) = assembler.read_next_chunk(3, id, None).unwrap() {
            tiles.extend(tiler.push(&chunk));
            id += 1;
        }
        let (rest, sites, lut_offsets) = tiler.finish();
        tiles.extend(rest);
        Output {
            tiles: tiles
                .iter()
                .map(|t| {
                    let rows = t
                        .sites
                        .iter()
                        .map(|s| (s.class, s.pos, s.key, s.dup, s.cont_start))
                        .collect();
                    (t.index, rows)
                })
                .collect(),
            snp: sites.snp_pos.into_iter().zip(sites.snp_key).collect(),
            indel: sites.indel_pos.into_iter().zip(sites.indel_key).collect(),
            snp_info: sites.snp_info[0].iter().map(|&v| v as i32).collect(),
            indel_info: sites.indel_info[0].iter().map(|&v| v as i32).collect(),
            lut_bytes: rx.try_iter().flatten().collect(),
            lut_offsets,
        }
    }

    #[derive(Default, Debug)]
    struct Coverage {
        cases: usize,
        records: usize,
        regular_multi_key: usize,
        special: usize,
        dup: usize,
        /// Special positions with a row no selected hap carries.
        dead_at_special: usize,
        long_lut: usize,
        short_lut: usize,
        continuations: usize,
        carried_across_bands: usize,
        regions: usize,
        subsets: usize,
    }

    /// Run the new path over `bands`, checking records against the old source
    /// on the way.
    fn new_output(
        case: &Case,
        dir: &std::path::Path,
        bands: &[Band],
        cov: &mut Coverage,
    ) -> (Vec<Record>, Output) {
        let src = case.src(dir);
        let mut lut = LutState::default();
        let mut carried = Vec::new();
        let mut records = Vec::new();
        let mut out = Output {
            lut_offsets: vec![0],
            ..Default::default()
        };
        // Deletions the assembler carries: `(pos, key3, dup)`.
        let mut dels: BTreeSet<(u32, u32, u32)> = BTreeSet::new();
        for &band in bands {
            cov.carried_across_bands += carried.len();
            let blocks = case.blocks(&src, band);
            let atoms = resolve_band(&src, band, &blocks, &mut carried, &mut lut, true);
            assert_eq!(atoms.tiles.len(), band.n_tiles as usize);
            out.lut_bytes.append(&mut lut.bytes);
            out.lut_offsets.append(&mut lut.ends);
            assert_eq!(*out.lut_offsets.last().unwrap(), lut.end);
            assert_eq!(out.lut_offsets.len() - 1, lut.next_row as usize);

            let recs = new_records(case, &src, &atoms, &blocks);
            let mut multi: HashMap<(u32, Class), usize> = HashMap::new();
            for (&(pos, class, _), r) in &recs {
                let (class2, ilen, alt) = decode(class, r.key2);
                let (&hap, &prov) = r
                    .carriers
                    .first_key_value()
                    .expect("record with no carrier");
                records.push(Record {
                    pos,
                    class: class2,
                    ilen,
                    alt,
                    carriers: r.carriers.keys().copied().collect(),
                    first: value(case, &src, class, hap, prov),
                });
                let (class, dl) = (class, svar2_codec::deletion_len(r.key3));
                if class == Class::Indel && dl > 0 && (r.var_key || r.special) {
                    dels.insert((pos, r.key3, r.dup));
                }
                cov.records += 1;
                cov.dup += usize::from(r.dup > 0);
                cov.long_lut += usize::from(class == Class::Indel && r.key3 & 1 == 1);
                cov.short_lut +=
                    usize::from(class == Class::Indel && r.key2 & 1 == 1 && r.key3 & 1 == 0);
                if !r.special {
                    *multi.entry((pos, class)).or_default() += 1;
                }
            }
            cov.regular_multi_key += multi.values().filter(|&&n| n > 1).count();
            cov.special += atoms.schedules.len();
            cov.dead_at_special += atoms
                .schedules
                .keys()
                .filter(|&&(class, pos)| {
                    case.dense[class as usize].iter().any(|&(p, _, bits)| {
                        p == pos && src.orig_haps.iter().all(|&h| bits >> h & 1 == 0)
                    })
                })
                .count();

            for (t, tile) in atoms.tiles.iter().enumerate() {
                let index = band.first_tile + t as u32;
                let tile_start = index * band.tile_size;
                let mut conts: BTreeSet<(u32, u32, u32)> =
                    tile.dense_cont.iter().map(|d| (d.key3, d.pos, 0)).collect();
                assert_eq!(conts.len(), tile.dense_cont.len(), "repeated dense_cont");
                for &(pos, key3, dup) in &dels {
                    let dl = svar2_codec::deletion_len(key3);
                    if pos < tile_start && (pos + dl) / band.tile_size >= index {
                        conts.insert((key3, pos, dup));
                    }
                }
                cov.continuations += conts.len();

                let mut rows: Vec<Row> = Vec::new();
                let mut ordinal: HashMap<u32, u32> = HashMap::new();
                assert!(tile.snp.is_sorted() && tile.indel.is_sorted());
                for &s in &tile.snp {
                    let n = ordinal.entry(s).or_default();
                    rows.push((Class::Snp, tile_start + (s >> 2), s & 3, *n, None));
                    *n += 1;
                }
                rows.extend(conts.iter().map(|&(key3, pos, dup)| {
                    let off = pos as i64 - i64::from(tile_start);
                    (Class::Indel, tile_start, key3, dup, Some(off as i32))
                }));
                rows.extend(
                    tile.indel
                        .iter()
                        .map(|&(pos, key3, dup)| (Class::Indel, pos, key3, dup, None)),
                );
                if !rows.is_empty() {
                    out.tiles.insert(index, rows);
                }

                assert_eq!(tile.info_first.len(), tile.snp.len() + tile.indel.len());
                let info: Vec<u64> = tile
                    .info_first
                    .iter()
                    .map(|a| a.load(std::sync::atomic::Ordering::Relaxed))
                    .collect();
                let decode_first = |class: Class, v: u64| {
                    assert_ne!(v, u64::MAX, "site with no INFO provenance");
                    value(case, &src, class, (v >> 32) as u32, v as u32)
                };
                out.snp
                    .extend(tile.snp.iter().map(|&s| (tile_start + (s >> 2), s & 3)));
                out.indel
                    .extend(tile.indel.iter().map(|&(pos, key3, _)| (pos, key3)));
                out.snp_info.extend(
                    info[..tile.snp.len()]
                        .iter()
                        .map(|&v| decode_first(Class::Snp, v)),
                );
                out.indel_info.extend(
                    info[tile.snp.len()..]
                        .iter()
                        .map(|&v| decode_first(Class::Indel, v)),
                );
            }
        }
        assert!(carried.is_empty(), "a deletion outlived the last tile");
        (records, out)
    }

    fn check(case: &Case, cov: &mut Coverage) -> Result<(), TestCaseError> {
        let dir = tempfile::tempdir().unwrap();
        case.write(dir.path());
        let bands = case.bands(&case.band_lens);
        let (records, new) = new_output(case, dir.path(), &bands, cov);
        prop_assert_eq!(records, old_records(case, dir.path()), "records");
        prop_assert_eq!(new, old_output(case, dir.path()), "tiler output");
        cov.cases += 1;
        cov.regions += usize::from(!case.regions.is_empty());
        cov.subsets += usize::from(case.sample_idx.iter().enumerate().any(|(i, &s)| i != s));
        Ok(())
    }

    /// A column or table: `(pos, key index, carrier bits)`, plus whether it is
    /// put in strictly ascending key order (the common case in real stores).
    fn calls(
        n_keys: usize,
        max_len: usize,
    ) -> impl Strategy<Value = (Vec<(u32, usize, u64)>, bool)> {
        (
            prop::collection::vec(
                (
                    0u32..=4,
                    0..n_keys,
                    prop_oneof![1 => Just(0u64), 3 => any::<u64>(), 1 => (0..6u32).prop_map(|h| 1 << h)],
                ),
                0..=max_len,
            ),
            prop::bool::weighted(0.5),
        )
    }

    fn arrange(
        (mut v, tidy): (Vec<(u32, usize, u64)>, bool),
        keys: &[u32],
    ) -> Vec<(u32, u32, u64)> {
        v.sort_by_key(|c| c.0);
        let mut out: Vec<(u32, u32, u64)> = v.iter().map(|&(p, k, b)| (p, keys[k], b)).collect();
        if tidy {
            out.sort_by_key(|c| (c.0, c.1));
            out.dedup_by_key(|c| (c.0, c.1));
        }
        out
    }

    fn case() -> impl Strategy<Value = Case> {
        (1usize..=3, 1usize..=2)
            .prop_flat_map(|(n_samples, ploidy)| {
                let n_haps = n_samples * ploidy;
                (
                    Just((n_samples, ploidy)),
                    prop::collection::vec(calls(4, 6), n_haps),
                    prop::collection::vec(calls(indel_pool().len(), 6), n_haps),
                    calls(4, 7),
                    calls(indel_pool().len(), 7),
                    Just((0..n_samples).collect::<Vec<_>>()).prop_shuffle(),
                    (1..=n_samples, any::<bool>()),
                    prop_oneof![
                        2 => Just(Vec::new()),
                        1 => (0u32..5, 1u32..4, 0u32..3, 1u32..3)
                            .prop_map(|(a, n, gap, m)| vec![(a, a + n), (a + n + gap, a + n + gap + m)]),
                    ],
                    (
                        prop::sample::select(vec![1u32, 2, 3, 5, 64]),
                        // Stretches positions across bitmap words.
                        prop_oneof![3 => Just(1u32), 1 => Just(21u32)],
                        prop::collection::vec(1u32..=4, 1..=3),
                        prop::collection::vec(1usize..=3, 1..=2),
                    ),
                )
            })
            .prop_map(
                |(
                    (n_samples, ploidy),
                    vk_snp,
                    vk_indel,
                    d_snp,
                    d_indel,
                    mut sample_idx,
                    (k, whole),
                    mut regions,
                    (tile_size, stride, band_lens, block_lens),
                )| {
                    let snp_keys = [0, 1, 2, 3];
                    let indel_keys = indel_pool();
                    let column = |c, keys: &[u32]| {
                        arrange(c, keys)
                            .into_iter()
                            .map(|(p, k, _)| (p * stride, k))
                            .collect::<Vec<_>>()
                    };
                    let table = |c, keys: &[u32]| {
                        arrange(c, keys)
                            .into_iter()
                            .map(|(p, k, b)| (p * stride, k, b))
                            .collect::<Vec<_>>()
                    };
                    if whole {
                        sample_idx.sort_unstable();
                    } else {
                        sample_idx.truncate(k);
                    }
                    for r in &mut regions {
                        *r = (r.0 * stride, r.1 * stride);
                    }
                    Case {
                        n_samples,
                        ploidy,
                        vk: [
                            vk_snp.into_iter().map(|c| column(c, &snp_keys)).collect(),
                            vk_indel
                                .into_iter()
                                .map(|c| column(c, &indel_keys))
                                .collect(),
                        ],
                        dense: [table(d_snp, &snp_keys), table(d_indel, &indel_keys)],
                        sample_idx,
                        regions,
                        tile_size,
                        band_lens,
                        block_lens,
                    }
                },
            )
    }

    /// Cases of the committed run; `PROPTEST_CASES` overrides.
    fn config() -> Config {
        let cases = std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(384);
        Config {
            cases,
            source_file: Some(file!()),
            ..Config::default()
        }
    }

    /// The main proof: records, per-tile rows, site lists, INFO provenance and
    /// long-allele rows equal the old path's.
    #[test]
    fn matches_record_source_and_tiler() {
        let cov = RefCell::new(Coverage::default());
        let result = TestRunner::new(config()).run(&case(), |c| check(&c, &mut cov.borrow_mut()));
        if let Err(e) = result {
            panic!("{e}");
        }
        let cov = cov.into_inner();
        eprintln!("{cov:?}");
        for (name, n) in [
            ("regular_multi_key", cov.regular_multi_key),
            ("special", cov.special),
            ("dup", cov.dup),
            ("dead_at_special", cov.dead_at_special),
            ("long_lut", cov.long_lut),
            ("short_lut", cov.short_lut),
            ("continuations", cov.continuations),
            ("carried_across_bands", cov.carried_across_bands),
        ] {
            assert!(n > 0, "the generator never produced {name}");
        }
    }

    /// Splitting a contig into bands does not change the result.
    #[test]
    fn band_split_does_not_change_the_result() {
        let result = TestRunner::new(config()).run(&case(), |c| {
            let dir = tempfile::tempdir().unwrap();
            c.write(dir.path());
            let run =
                |lens: &[u32]| new_output(&c, dir.path(), &c.bands(lens), &mut Coverage::default());
            let whole = run(&[u32::MAX]);
            prop_assert_eq!(&whole, &run(&[1]));
            prop_assert_eq!(&whole, &run(&c.band_lens));
            Ok(())
        });
        if let Err(e) = result {
            panic!("{e}");
        }
    }

    /// A contig of one sample, two haps.
    fn tiny() -> Case {
        Case {
            n_samples: 1,
            ploidy: 2,
            vk: [vec![Vec::new(); 2], vec![Vec::new(); 2]],
            dense: [Vec::new(), Vec::new()],
            sample_idx: vec![0],
            regions: Vec::new(),
            tile_size: 64,
            band_lens: vec![1],
            block_lens: vec![1],
        }
    }

    fn run_tiny(c: &Case) -> (Vec<Record>, Output) {
        let dir = tempfile::tempdir().unwrap();
        c.write(dir.path());
        let got = new_output(
            c,
            dir.path(),
            &c.bands(&c.band_lens),
            &mut Coverage::default(),
        );
        assert_eq!(got.0, old_records(c, dir.path()));
        assert_eq!(got.1, old_output(c, dir.path()));
        got
    }

    /// A dead dense row is still in the old heap's dense stream: ahead of a
    /// live row with a lower key it splits that key into two records.
    #[test]
    fn dead_dense_row_blocks_the_rows_behind_it() {
        let mut c = tiny();
        c.vk[SNP][0] = vec![(5, 1)];
        c.dense[SNP] = vec![(5, 3, 0), (5, 1, 0b10)];
        let (records, out) = run_tiny(&c);
        assert_eq!(records.len(), 2);
        assert_eq!(out.snp, [(5, 1), (5, 1)]);
    }

    /// A dead dense row takes no record, no `dup` step and no long-allele row.
    #[test]
    fn dead_dense_row_takes_nothing() {
        let long = svar2_codec::encode_lookup(1);
        let mut c = tiny();
        c.vk[INDEL][0] = vec![(5, svar2_codec::encode_lookup(0))];
        c.dense[INDEL] = vec![(5, long, 0), (9, long, 0), (9, long, 0b01)];
        let (records, out) = run_tiny(&c);
        assert_eq!(records.len(), 2);
        assert_eq!(out.indel.len(), 2);
        assert_eq!(out.lut_bytes, [BANK[0], BANK[1]].concat());
        assert_eq!(out.lut_offsets, [0, 14, 31]);
    }

    /// Long-allele rows follow record order across positions, regular and
    /// special, and are never shared between records.
    #[test]
    fn lut_rows_follow_record_order() {
        let k = svar2_codec::encode_lookup;
        let mut c = tiny();
        c.tile_size = 4;
        c.band_lens = vec![2];
        // Position 9 is special (descending); 2 and 30 are regular.
        c.vk[INDEL][0] = vec![(2, k(1)), (9, k(2)), (9, k(0))];
        c.vk[INDEL][1] = vec![(9, k(0)), (30, k(1))];
        c.dense[INDEL] = vec![(2, k(0), 0b11), (30, k(1), 0b01)];
        let (_, out) = run_tiny(&c);
        let lens: Vec<u64> = out.lut_offsets.windows(2).map(|w| w[1] - w[0]).collect();
        assert_eq!(out.indel.len(), lens.len());
        assert!(lens.len() >= 5, "{lens:?}");
    }

    /// Two haps with the same descending pair give one record per hap and key.
    #[test]
    fn shared_descending_run_gives_a_record_per_hap() {
        let mut c = tiny();
        c.vk[SNP] = vec![vec![(5, 3), (5, 1)], vec![(5, 3), (5, 1)]];
        let (records, out) = run_tiny(&c);
        assert_eq!(records.len(), 4);
        assert_eq!(out.snp, [(5, 1), (5, 1), (5, 3), (5, 3)]);
    }
}
