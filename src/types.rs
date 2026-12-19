use crate::record_source::{Carriers, FormatVals};
use crate::streams::StreamMap;
use std::sync::Arc;

// Key-layout constants now live in the `svar2-codec` crate (single source of
// layout truth). Re-exported so existing `crate::types::{MIN_I31,
// MAX_INLINE_ALT_LEN}` call sites keep resolving.
pub use svar2_codec::{MAX_INLINE_ALT_LEN, MIN_I31};

// 3-D bit grid laid out row-major (V, S, P), packed 64 bits per u64 word.
// Equivalent to an Array3<bool> with default C-order layout: bit (v, s, p)
// lives at flat index `v * S * P + s * P + p`, in word `idx >> 6`, bit
// position `idx & 63`. 8x smaller than `Vec<bool>` (1 byte/entry → 1 bit/entry),
// keeping the inner transpose loop's stride-by-(S*P) pattern intact at 1/8
// the cache footprint.
#[derive(Clone)]
pub struct BitGrid3 {
    pub words: Vec<u64>,
    pub shape: (usize, usize, usize), // (V, S, P)
}

impl BitGrid3 {
    pub fn zeros(v: usize, s: usize, p: usize) -> Self {
        let total_bits = v
            .checked_mul(s)
            .and_then(|x| x.checked_mul(p))
            .expect("BitGrid3 shape overflow");
        let n_words = total_bits.div_ceil(64);
        Self {
            words: vec![0u64; n_words],
            shape: (v, s, p),
        }
    }

    /// OR-set the bit at `flat_idx`. Branchless: writes `(value as u64) << bit`,
    /// which is a no-op when `value == false`. Bits start at zero and are never
    /// cleared by callers, so this is the only mutator the writer needs.
    #[inline(always)]
    pub fn or_bit(&mut self, flat_idx: usize, value: bool) {
        let w = flat_idx >> 6;
        let b = flat_idx & 63;
        self.words[w] |= (value as u64) << b;
    }

    /// Read the bit at `flat_idx`. `#[inline(always)]` so it folds into the
    /// hot transpose loop in `dense2sparse_vk`.
    #[inline(always)]
    pub fn get_bit(&self, flat_idx: usize) -> bool {
        let w = flat_idx >> 6;
        let b = flat_idx & 63;
        (self.words[w] >> b) & 1 != 0
    }

    /// Shrink the V axis after early EOF. Bits beyond the new range (including
    /// any partially-used trailing word) stayed zero because callers only ever
    /// OR-set, so no masking is required.
    pub fn truncate_v(&mut self, new_v: usize) {
        debug_assert!(new_v <= self.shape.0);
        let (_, ns, np) = self.shape;
        self.shape = (new_v, ns, np);
        let n_words = (new_v * ns * np).div_ceil(64);
        self.words.truncate(n_words);
    }

    /// Number of set bits in variant `v`'s (S, P) plane — its allele count `x`.
    /// The plane is the contiguous bit range `[v*S*P, (v+1)*S*P)`; counted
    /// word-wise (masked head/tail) so it is O(plane_bits / 64), not per-bit.
    pub fn popcount_plane(&self, v: usize) -> usize {
        let (_, s, p) = self.shape;
        let plane = s * p;
        let start = v * plane;
        let end = start + plane;
        debug_assert!(end <= self.shape.0 * plane);

        let mut count = 0u32;
        let mut bit = start;
        while bit < end {
            let word_idx = bit >> 6;
            let bit_in_word = bit & 63;
            // bits available in this word from `bit_in_word` to end of word (64)
            let word_end_bit = (word_idx + 1) << 6;
            let span_end = end.min(word_end_bit);
            let take = span_end - bit; // 1..=64 bits from this word
            let word = self.words[word_idx];
            // mask the [bit_in_word, bit_in_word+take) window
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit_in_word
            };
            count += (word & mask).count_ones();
            bit = span_end;
        }
        count as usize
    }

    /// Heap bytes held by the packed grid.
    pub fn approx_bytes(&self) -> u64 {
        (self.words.len() * std::mem::size_of::<u64>()) as u64
    }
}

/// A set of haplotype ids over the callset's haplotypes
/// (`hap = sample * ploidy + p`, the `DenseChunk` column order), held as
/// whichever representation is smaller (decision 7): `List` costs `4 * count`
/// bytes, `Bits` costs `ceil(n_haps / 64) * 8`. Ties go to `List`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HapSet {
    /// Strictly ascending hap ids.
    List(Vec<u32>),
    /// LSB-first bitset over `n_haps` haps; bits past `n_haps` are zero.
    Bits(Vec<u64>),
}

/// Read `len` (1..=64) bits starting at bit `start` of `words`, LSB-first.
#[inline]
fn read_bits(words: &[u64], start: usize, len: usize) -> u64 {
    debug_assert!((1..=64).contains(&len));
    let w = start >> 6;
    let b = start & 63;
    let mut x = words[w] >> b;
    if b != 0 && b + len > 64 {
        x |= words[w + 1] << (64 - b);
    }
    if len == 64 {
        x
    } else {
        x & ((1u64 << len) - 1)
    }
}

impl HapSet {
    /// The set of haps whose bit is set in variant `v`'s `(S, P)` plane.
    pub fn from_bits(row: &BitGrid3, v: usize) -> Self {
        let (_, s, p) = row.shape;
        let n = s * p;
        let start = v * n;
        let n_words = n.div_ceil(64);
        let mut words = Vec::with_capacity(n_words);
        let mut count = 0usize;
        for i in 0..n_words {
            let len = (n - i * 64).min(64);
            let w = read_bits(&row.words, start + i * 64, len);
            count += w.count_ones() as usize;
            words.push(w);
        }
        if 4 * count <= n_words * 8 {
            let mut ids = Vec::with_capacity(count);
            for (i, &w) in words.iter().enumerate() {
                let mut x = w;
                while x != 0 {
                    ids.push((i * 64) as u32 + x.trailing_zeros());
                    x &= x - 1;
                }
            }
            HapSet::List(ids)
        } else {
            HapSet::Bits(words)
        }
    }

    /// The set whose members are the set bits of `words` (LSB-first, bits at
    /// or past `n_haps` zero), in the smaller representation -- the same rule
    /// and result as [`Self::from_bits`] and [`Self::from_sorted`].
    pub fn from_words(words: &[u64], n_haps: usize) -> Self {
        let n_words = n_haps.div_ceil(64);
        debug_assert_eq!(words.len(), n_words);
        let count: usize = words.iter().map(|w| w.count_ones() as usize).sum();
        if 4 * count <= n_words * 8 {
            let mut ids = Vec::with_capacity(count);
            for (i, &w) in words.iter().enumerate() {
                let mut x = w;
                while x != 0 {
                    ids.push((i * 64) as u32 + x.trailing_zeros());
                    x &= x - 1;
                }
            }
            HapSet::List(ids)
        } else {
            HapSet::Bits(words.to_vec())
        }
    }

    /// Heap bytes held, plus the enum itself.
    pub fn approx_bytes(&self) -> u64 {
        let heap = match self {
            HapSet::List(ids) => ids.len() * 4,
            HapSet::Bits(words) => words.len() * 8,
        };
        (heap + std::mem::size_of::<Self>()) as u64
    }

    /// The ids in `[lo, hi)`, ascending, rebased so `lo` becomes 0.
    pub fn slice(&self, lo: u32, hi: u32) -> Vec<u32> {
        if hi <= lo {
            return Vec::new();
        }
        match self {
            HapSet::List(ids) => {
                let a = ids.partition_point(|&h| h < lo);
                let b = ids.partition_point(|&h| h < hi);
                ids[a..b].iter().map(|&h| h - lo).collect()
            }
            HapSet::Bits(words) => {
                let mut out = Vec::new();
                let first = (lo >> 6) as usize;
                let end = words.len().min(((hi - 1) >> 6) as usize + 1);
                for (wi, &w) in words.iter().enumerate().take(end).skip(first) {
                    let base = (wi as u32) << 6;
                    let mut x = w;
                    if base < lo {
                        x &= u64::MAX << (lo - base);
                    }
                    if hi - base < 64 {
                        x &= (1u64 << (hi - base)) - 1;
                    }
                    while x != 0 {
                        out.push(base + x.trailing_zeros() - lo);
                        x &= x - 1;
                    }
                }
                out
            }
        }
    }

    /// The set of strictly ascending `ids` over `n_haps` haps, in the
    /// smaller representation (as [`Self::from_bits`]).
    pub fn from_sorted(mut ids: Vec<u32>, n_haps: u32) -> Self {
        debug_assert!(ids.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(ids.last().is_none_or(|&h| h < n_haps));
        let n_words = (n_haps as usize).div_ceil(64);
        if 4 * ids.len() <= n_words * 8 {
            // `approx_bytes` counts `len`; collected lists may carry up to 2x
            // spare capacity.
            ids.shrink_to_fit();
            return HapSet::List(ids);
        }
        let mut words = vec![0u64; n_words];
        for h in ids {
            words[(h >> 6) as usize] |= 1 << (h & 63);
        }
        HapSet::Bits(words)
    }

    pub fn is_empty(&self) -> bool {
        match self {
            HapSet::List(ids) => ids.is_empty(),
            HapSet::Bits(words) => words.iter().all(|&w| w == 0),
        }
    }
}

// A single staged INFO/FORMAT field column, monomorphic per column so the hot
// reader path never boxes/dyn-dispatches per value. `Int` also carries Flag
// columns (staged as 0/1). Values are always produced from `f64` (the common
// currency `FieldSpec` resolution works in) and narrowed on push.
#[derive(Debug, Clone, PartialEq)]
pub enum StagedColumn {
    Int(Vec<i32>),
    Float(Vec<f32>),
}

impl StagedColumn {
    pub fn with_capacity(is_float: bool, n: usize) -> Self {
        if is_float {
            StagedColumn::Float(Vec::with_capacity(n))
        } else {
            StagedColumn::Int(Vec::with_capacity(n))
        }
    }

    pub fn push_f64(&mut self, v: f64) {
        match self {
            StagedColumn::Int(x) => x.push(v as i32),
            StagedColumn::Float(x) => x.push(v as f32),
        }
    }

    /// The inner `Vec`'s capacity -- reservation tests only, not a hot path.
    pub fn capacity(&self) -> usize {
        match self {
            StagedColumn::Int(x) => x.capacity(),
            StagedColumn::Float(x) => x.capacity(),
        }
    }

    /// Heap bytes held by this staged column.
    pub fn approx_bytes(&self) -> u64 {
        match self {
            StagedColumn::Int(v) => (v.len() * std::mem::size_of::<i32>()) as u64,
            StagedColumn::Float(v) => (v.len() * std::mem::size_of::<f32>()) as u64,
        }
    }
}

/// How a `DenseChunk` carries per-atom genotype presence. SVAR2 conversion
/// uses `Grid`; the SVAR3 writer uses `Sparse`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Presence {
    /// Bit-packed `(V, S, P)` grids in `DenseChunk::genos` / `missing`.
    #[default]
    Grid,
    /// Per-atom [`HapSet`]s in `DenseChunk::sparse`; `genos` / `missing` hold
    /// no bits (their `(S, P)` shape is kept), so no `O(V * S * P)` allocation
    /// is made and the consumer never scans empty words.
    Sparse,
}

/// Per-atom presence sets of a `Presence::Sparse` chunk, one entry per variant
/// in chunk order. Each set is in the smaller of its two representations
/// (identical to what `HapSet::from_bits` would cut from the equivalent grid).
#[derive(Clone, Debug)]
pub struct SparsePresence {
    /// Haps carrying the atom's own ALT.
    pub carriers: Vec<Arc<HapSet>>,
    /// Haps with a no-call (shared by every atom of one record). Empty when
    /// the assembler does not track missingness, else `carriers.len()` long.
    pub missing: Vec<Arc<HapSet>>,
}

/// Fixed bytes one `Arc<HapSet>` costs beyond its list/bitset payload: the
/// `Arc` pointer in the owning `Vec` (8), the `Arc` counts plus allocator
/// slack (32), and the `HapSet` enum itself (32). Kept in one place so
/// `approx_bytes` and the SVAR3 RAM law (`per_variant_bytes`) agree.
pub const HAPSET_FIXED_BYTES: u64 = 8 + 32 + std::mem::size_of::<HapSet>() as u64;

/// Heap bytes of `sets`, counting a run of one shared allocation (atoms of a
/// record share their missing set) once.
pub fn arcs_approx_bytes(sets: &[Arc<HapSet>]) -> u64 {
    let mut prev: *const HapSet = std::ptr::null();
    let mut total = 0u64;
    for s in sets {
        total += std::mem::size_of::<Arc<HapSet>>() as u64;
        if !std::ptr::eq(prev, Arc::as_ptr(s)) {
            total += s.approx_bytes() + 32;
            prev = Arc::as_ptr(s);
        }
    }
    total
}

impl SparsePresence {
    pub fn approx_bytes(&self) -> u64 {
        arcs_approx_bytes(&self.carriers) + arcs_approx_bytes(&self.missing)
    }
}

// Defines DenseChunk and SparseChunk structs. All other files import from here.

// The struct produced by the VCF Reader and consumed by the Compute Thread (variant key)
#[derive(Clone)]
pub struct DenseChunk {
    pub chunk_id: usize,

    // Variant Metadata
    pub pos: Vec<u32>,
    pub global_idx: Vec<i32>,
    // pub refe: Vec<u8>,
    // pub ref_offsets: Vec<I>,
    pub ilens: Vec<i32>, // Pre-calculated (ALT len - REF len)
    pub alt: Vec<u8>,
    pub alt_offsets: Vec<u32>, // Taking u32 as chunk should not exceed this range

    // Dense Genotype Tensor - Shape (Variants, Samples, Ploidy), bit-packed
    pub genos: BitGrid3, // (V, S, P)

    // Per-record missing (no-call) bits, same (V, S, P) shape and flat index as
    // `genos`. `BitGrid3::zeros(0, 0, 0)` unless the assembler tracks missingness
    // (SVAR3 only). Every atom of a multi-allelic record shares the same row.
    pub missing: BitGrid3,

    /// `Some` iff the chunk was assembled under `Presence::Sparse`: then
    /// `genos`/`missing` are empty grids of shape `(0, S, P)` and this holds
    /// the presence. `pos.len()` is the variant count.
    pub sparse: Option<SparsePresence>,

    // Staged INFO/FORMAT field columns, one per requested `FieldSpec`, in the
    // same relative order as they appear (filtered by category) in the
    // `fields` slice passed to `VcfChunkReader::new`. Empty when no fields
    // were requested. `info_staged[i].len() == v`;
    // `format_staged[j].len() == v * num_samples`, laid out variant-major
    // then sample-minor: index `variant * num_samples + sample`.
    pub info_staged: Vec<StagedColumn>,
    pub format_staged: Vec<StagedColumn>,

    /// Per-variant carrier lists, one entry per variant in chunk order. `Some`
    /// only when the record source produced carriers (the k-way merge over
    /// single-sample VCFs); `None` for natively dense sources (a multi-sample
    /// VCF, PGEN), whose carriers `rvk` recovers from `genos` instead. Each
    /// `Carriers` holds exactly the columns whose allele equals that variant's
    /// own atom's `source_alt_index` -- i.e. exactly the bits `pack_row` set
    /// for it, so it and `genos` are two encodings of the same presence data.
    pub carriers: Option<Vec<Carriers>>,

    /// Per-variant FORMAT values, carrier-sparse, one entry per variant in
    /// chunk order. `Some` iff `carriers.is_some()` (the k-way merge over
    /// single-sample VCFs); `None` for natively dense sources (multi-sample
    /// VCF, PGEN), which keep `format_staged`. `carriers` and this are two
    /// carrier-sparse encodings of the same chunk, keyed differently:
    /// `carriers` by haplotype column (genotype presence), this by sample
    /// (FORMAT is per-sample, not per-haplotype). When `Some`, `format_staged`
    /// is left empty (see chunk_assembler.rs) and `rvk` resolves FORMAT from
    /// here instead.
    pub format_by_carrier: Option<Vec<Arc<FormatVals>>>,
}

/// Bytes every `DenseChunk` pays per variant regardless of cohort width:
/// `pos` + `global_idx` + `ilens` + `alt_offsets`, 4 bytes each, from
/// `approx_bytes` below. `alt_offsets` counts because it is a CSR offset
/// array of length `variants + 1` (see `rvk.rs`), so it costs one `u32` per
/// variant plus a single sentinel; the sentinel is a per-chunk constant, not
/// a per-variant cost, so it is not carried here. `alt` is deliberately
/// EXCLUDED -- it is variable-length ALT byte content, not a fixed cost.
/// NOT a tuning knob and NOT a fitted value -- it is a floor read directly
/// off this struct's own layout. `lib.rs` clamps `per_variant_bytes` to it so
/// a narrow cohort cannot round a chunk's cost to zero: `samples * ploidy / 8`
/// integer-divides to 0 below 4 haplotypes, which zeroed `pending_budget_bytes`
/// and serialized `shard_exec`'s frontier back to its head. Inert in
/// production -- at 535,662 diploid samples the genotype term alone is
/// 133,915 bytes per variant, four orders of magnitude above this floor.
///
/// Only consumed by `run_conversion_pipeline` (`lib.rs`), which is itself
/// gated behind `conversion` -- gate the constant the same way so the
/// no-conversion query-core build (`cargo check --no-default-features`,
/// what GenVarLoader links) doesn't warn on dead code.
#[cfg(feature = "conversion")]
pub(crate) const DENSE_CHUNK_META_BYTES_PER_VARIANT: u64 = 16;

/// Bytes one requested FORMAT field costs per sample per variant, as charged by
/// `per_variant_bytes` in `lib.rs`. Two live copies of the same value:
///
/// - 8 B raw. `AtomMeta.format_vals` retains the record's `DenseField` for as
///   long as the chunk's `metas` are live (`chunk_assembler.rs`), which is one
///   f64 per sample for a Number=1 field.
/// - 4 B staged. The `DenseChunk` FORMAT column the RAM law was shaped around.
///
/// This used to charge the staged 4 B alone, under-counting the retention by
/// ~14x when the raw side was a separately heap-allocated `Vec<f64>` per
/// (field, sample) -- issue #156, which both flattened that buffer and brought
/// what is left onto the plan. A Number=A field of width w costs `8 * w + 4`
/// rather than 12; the plan does not model w, so it under-charges those.
#[cfg(feature = "conversion")]
pub(crate) const FORMAT_BYTES_PER_SAMPLE_PER_VARIANT: usize = 12;

impl DenseChunk {
    /// Approximate heap bytes held by this chunk.
    ///
    /// Counts the dominant allocations (the packed grids, the variant
    /// metadata vectors, and staged field columns) and ignores per-Vec
    /// overhead. `missing` is an empty grid (0 bytes) unless the assembler
    /// ran with `track_missing`, in which case it costs as much as `genos`.
    pub fn approx_bytes(&self) -> u64 {
        let meta = (self.pos.len() * 4
            + self.global_idx.len() * 4
            + self.ilens.len() * 4
            + self.alt.len()
            + self.alt_offsets.len() * 4) as u64;
        let staged: u64 = self
            .info_staged
            .iter()
            .chain(self.format_staged.iter())
            .map(|c| c.approx_bytes())
            .sum();
        let sparse = self.sparse.as_ref().map_or(0, |s| s.approx_bytes());
        meta + self.genos.approx_bytes() + self.missing.approx_bytes() + sparse + staged
    }
}

// One position-sorted sub-stream of calls with byte-erased keys (`key_bytes`
// wide, little-endian). Type erasure lets streams of differing widths live in
// a single `StreamMap`.
#[derive(Debug, PartialEq)]
pub struct SparseSubStream {
    // Per-call data, sample-major (sample, ploid, ~variant).
    pub call_positions: Vec<u32>,
    pub call_keys: Vec<u8>, // key_bytes per call
    // Calls per (sample, ploid) in THIS sub-stream. Length == samples * ploidy.
    pub sample_lengths: Vec<u32>,
    pub key_bytes: usize,
    // Genotype-aligned (Option A) per-call field values: one `StagedColumn`
    // per field in FLAT `fields` order (INFO and FORMAT interleaved as they
    // appear in the `fields` slice passed to `dense2sparse_vk`), each pushed
    // in lockstep with `push_call` — `field_calls[i].len() ==
    // call_positions.len()`. Empty when no fields were requested.
    pub field_calls: Vec<StagedColumn>,
}

impl SparseSubStream {
    pub fn with_capacity(key_bytes: usize, nnz: usize, columns: usize) -> Self {
        Self {
            call_positions: Vec::with_capacity(nnz),
            call_keys: Vec::with_capacity(nnz * key_bytes),
            sample_lengths: Vec::with_capacity(columns),
            key_bytes,
            field_calls: Vec::new(),
        }
    }
    #[inline(always)]
    pub fn push_call(&mut self, pos: u32, key_le: &[u8]) {
        debug_assert_eq!(key_le.len(), self.key_bytes);
        self.call_positions.push(pos);
        self.call_keys.extend_from_slice(key_le);
    }
}

// Per-class dense payload for one chunk: the hap-major 1-bit genotype block
// plus the per-variant table (positions + keys). Built by `dense2sparse_vk`,
// consumed by the writer, transposed/concatenated by dense_merge.
#[derive(Debug, PartialEq)]
pub struct DenseSubChunk {
    pub key_bytes: usize,
    pub n_dense_variants: usize,
    pub positions: Vec<u32>, // len == n_dense_variants
    pub keys: Vec<u8>,       // key_bytes * n_dense_variants
    // Hap-major bit block, shape (S, P, n_dense_variants), variant fastest.
    // Bit (hap h, dense col d) at flat index h*n_dense_variants + d.
    pub geno_bits: Vec<u8>,
    // Genotype-aligned (Option A) dense field columns. `field_info[i]` is one
    // per INFO field, `len() == n_dense_variants`. `field_format[j]` is one
    // per FORMAT field, a FULL per-sample column: `len() == n_dense_variants
    // * num_samples`; carrier samples get the read value, non-carrier
    // samples get the field's default/sentinel. Both empty when no fields
    // were requested.
    pub field_info: Vec<StagedColumn>,
    pub field_format: Vec<StagedColumn>,
}

impl DenseSubChunk {
    pub fn empty(key_bytes: usize) -> Self {
        Self {
            key_bytes,
            n_dense_variants: 0,
            positions: Vec::new(),
            keys: Vec::new(),
            geno_bits: Vec::new(),
            field_info: Vec::new(),
            field_format: Vec::new(),
        }
    }
}

// The transposed, sparse packet produced by the Compute Thread and consumed by
// the Writer Thread — one `SparseSubStream` per active `StreamTag` (see
// data-model.md#on-disk-layout).
#[derive(Debug, PartialEq)]
pub struct SparseChunk {
    pub chunk_id: usize,
    pub streams: StreamMap<SparseSubStream>,
    pub dense: crate::dense::DenseMap<DenseSubChunk>,
}

#[cfg(test)]
mod tests {
    // Flat-index loops below deliberately index by `idx` to validate BitGrid3's
    // internal (v, s, p) → flat math against a parallel Vec<bool>.
    #![allow(clippy::needless_range_loop)]
    use super::*;
    use proptest::prelude::*;

    // The 12 is not a tuning knob: 8 of it is the raw `DenseField` element the
    // reader retains for the chunk's lifetime, 4 is the staged column. If that
    // element type ever changes, the constant is silently wrong and every
    // dosage conversion re-acquires issue #156's under-count -- which is
    // exactly what a stale literal did before, charging the staged 4 alone.
    #[cfg(feature = "conversion")]
    #[test]
    fn format_charge_matches_the_representation_it_charges_for() {
        const STAGED: usize = 4;
        assert_eq!(
            super::FORMAT_BYTES_PER_SAMPLE_PER_VARIANT,
            std::mem::size_of::<f64>() + STAGED
        );
    }

    fn dense_chunk(n_variants: usize, missing: BitGrid3) -> DenseChunk {
        DenseChunk {
            chunk_id: 0,
            pos: vec![0; n_variants],
            global_idx: vec![0; n_variants],
            ilens: vec![0; n_variants],
            alt: Vec::new(),
            alt_offsets: vec![0; n_variants + 1],
            genos: BitGrid3::zeros(n_variants, 100, 2),
            missing,
            sparse: None,
            info_staged: Vec::new(),
            format_staged: Vec::new(),
            carriers: None,
            format_by_carrier: None,
        }
    }

    #[test]
    fn approx_bytes_counts_tracked_missing_grid() {
        let untracked = dense_chunk(64, BitGrid3::zeros(0, 0, 0));
        let tracked = dense_chunk(64, BitGrid3::zeros(64, 100, 2));
        assert_eq!(
            tracked.approx_bytes() - untracked.approx_bytes(),
            tracked.genos.approx_bytes()
        );
        assert!(tracked.missing.approx_bytes() > 0);
    }

    // Manual flat-index helper to validate against BitGrid3's internal math.
    fn flat(v: usize, s: usize, p: usize, ns: usize, np: usize) -> usize {
        v * ns * np + s * np + p
    }

    #[test]
    fn test_zeros_all_unset() {
        let g = BitGrid3::zeros(4, 3, 2);
        assert_eq!(g.shape, (4, 3, 2));
        for v in 0..4 {
            for s in 0..3 {
                for p in 0..2 {
                    assert!(!g.get_bit(flat(v, s, p, 3, 2)));
                }
            }
        }
    }

    #[test]
    fn test_or_bit_no_op_for_false() {
        let mut g = BitGrid3::zeros(2, 2, 2);
        g.or_bit(0, false);
        g.or_bit(3, false);
        assert!(g.words.iter().all(|&w| w == 0));
    }

    #[test]
    fn test_or_bit_idempotent() {
        // OR-set the same bit twice — must remain set (no toggle).
        let mut g = BitGrid3::zeros(1, 1, 64);
        g.or_bit(13, true);
        g.or_bit(13, true);
        assert!(g.get_bit(13));
        // exactly one bit set
        let popcount: u32 = g.words.iter().map(|w| w.count_ones()).sum();
        assert_eq!(popcount, 1);
    }

    #[test]
    fn test_truncate_v_drops_trailing_words() {
        // shape (10, 4, 2) = 80 bits → 2 u64 words
        let mut g = BitGrid3::zeros(10, 4, 2);
        // set a bit in the to-be-truncated tail
        g.or_bit(70, true);
        assert!(g.get_bit(70));
        g.truncate_v(5); // 5 * 4 * 2 = 40 bits → 1 word
        assert_eq!(g.shape, (5, 4, 2));
        assert_eq!(g.words.len(), 1);
        // the bit at flat=70 was in the dropped word — it's gone
        // (within the new shape the indexable range is 0..40)
    }

    #[test]
    #[should_panic(expected = "BitGrid3 shape overflow")]
    fn test_zeros_overflow_panics() {
        // V * S * P overflows usize on a 64-bit machine
        let _ = BitGrid3::zeros(usize::MAX, usize::MAX, 2);
    }

    #[test]
    fn test_popcount_plane_counts_set_bits_in_variant() {
        // shape (3, 2, 2): plane size = S*P = 4 bits per variant.
        let mut g = BitGrid3::zeros(3, 2, 2);
        // variant 0: set 2 bits (flat 0..4)
        g.or_bit(0, true);
        g.or_bit(3, true);
        // variant 1: set 4 bits (flat 4..8)
        for i in 4..8 {
            g.or_bit(i, true);
        }
        // variant 2: set 0 bits (flat 8..12)
        assert_eq!(g.popcount_plane(0), 2);
        assert_eq!(g.popcount_plane(1), 4);
        assert_eq!(g.popcount_plane(2), 0);
    }

    #[test]
    fn test_popcount_plane_word_aligned_boundaries() {
        // Exercise popcount_plane's `take == 64` branch (the dominant
        // real-world case: plane = S*P is usually >= 64 bits, and this
        // hand-written special case exists solely to avoid `1u64 << 64` UB)
        // together with the boundary shapes around it: sub-word (63),
        // exactly one word (64), one word + 1 bit (65, straddles a word
        // boundary), and exactly two words (128, two consecutive take==64
        // iterations).
        for &plane in &[63usize, 64, 65, 128] {
            let variants = 4;
            // shape (variants, plane, 1) so S*P == plane exactly, one plane
            // per variant.
            let mut g = BitGrid3::zeros(variants, plane, 1);

            // Deterministic, non-trivial pattern: bit `i` of variant `vi` is
            // set iff `(i * (vi + 1)) % 5 < 2`. Not all-zero/all-one, and it
            // hits bit 0, the last bit of the plane, and (for plane >= 64)
            // bits on both sides of every word boundary.
            for vi in 0..variants {
                for i in 0..plane {
                    let set = (i * (vi + 1)) % 5 < 2;
                    g.or_bit(vi * plane + i, set);
                }
            }

            for vi in 0..variants {
                // Ground truth: an independent naive per-bit count via
                // get_bit, not the masked-word logic under test.
                let expected = (0..plane).filter(|&i| g.get_bit(vi * plane + i)).count();
                assert_eq!(
                    g.popcount_plane(vi),
                    expected,
                    "plane={} bits, variant={}",
                    plane,
                    vi
                );
            }
        }
    }

    proptest! {
        // popcount_plane equals a naive per-bit count for arbitrary shapes/patterns.
        #[test]
        fn test_popcount_plane_matches_naive(
            v in 1usize..12,
            s in 1usize..8,
            p in 1usize..3,
            seed in any::<u64>(),
        ) {
            let mut bg = BitGrid3::zeros(v, s, p);
            let plane = s * p;
            let mut expected = vec![0usize; v];
            let mut state = seed | 1;
            for idx in 0..(v * plane) {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                let val = state & 1 != 0;
                bg.or_bit(idx, val);
                if val { expected[idx / plane] += 1; }
            }
            for vi in 0..v {
                prop_assert_eq!(bg.popcount_plane(vi), expected[vi], "variant {}", vi);
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2000))]

        // BitGrid3 stores bits losslessly: every set→get round-trip returns the
        // exact bool that was OR-set, regardless of layout, for arbitrary shapes.
        #[test]
        fn test_set_get_roundtrip(
            v in 1usize..16,
            s in 1usize..16,
            p in 1usize..4,
        ) {
            let mut bg = BitGrid3::zeros(v, s, p);
            // Use a deterministic checker pattern keyed off the flat index.
            let mut expected = vec![false; v * s * p];
            for vi in 0..v {
                for si in 0..s {
                    for pi in 0..p {
                        let idx = flat(vi, si, pi, s, p);
                        // arbitrary bit pattern
                        let val = (idx * 2654435761) & 1 != 0;
                        bg.or_bit(idx, val);
                        expected[idx] = val;
                    }
                }
            }
            for idx in 0..(v * s * p) {
                prop_assert_eq!(bg.get_bit(idx), expected[idx], "mismatch at flat idx {}", idx);
            }
        }

        // BitGrid3 must reproduce any access pattern that `Vec<bool>` would
        // produce for the same writes — this is the contract dense2sparse_vk relies on.
        #[test]
        fn test_matches_vec_bool(
            v in 1usize..12,
            s in 1usize..8,
            p in 1usize..3,
            seed in any::<u64>(),
        ) {
            let mut bg = BitGrid3::zeros(v, s, p);
            let mut vb = vec![false; v * s * p];

            // xorshift64 — deterministic per seed
            let mut state = seed | 1;
            for idx in 0..(v * s * p) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let val = state & 1 != 0;
                bg.or_bit(idx, val);
                vb[idx] = val;
            }
            for idx in 0..(v * s * p) {
                prop_assert_eq!(bg.get_bit(idx), vb[idx]);
            }
        }
    }
}
