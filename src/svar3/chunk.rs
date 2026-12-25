//! SVAR3 chunk codec: one (genomic tile × haplotype block) unit of I/O.
//!
//! A chunk is a self-contained little-endian byte blob. [`encode_chunk`] writes
//! it; [`ChunkView`] reads it zero-copy from any `&[u8]` (no alignment of the
//! slice is required, ruling R7). Every section starts 8-byte aligned relative
//! to the chunk start and every section length is a multiple of 8.
//!
//! # Site-index space
//!
//! SNP sites are `0..n_snp`, indel sites are `n_snp..n_snp + n_indel`
//! (decision 5). Each class is sorted by `pos_off` (then key, by the caller).
//! Continuation rows (spec §5.6) have `pos_off == 0` and must come first in
//! their (indel) class, ahead of original rows at the tile start.
//!
//! # Header (80 bytes)
//!
//! | off | type    | field                                                     |
//! |-----|---------|-----------------------------------------------------------|
//! | 0   | [u8; 4] | magic `b"SV3C"`                                           |
//! | 4   | u16     | codec version = 1 (major; readers refuse others)          |
//! | 6   | u16     | `flags`: bits 0-7 required, bits 8-15 optional (all 0 now)|
//! | 8   | u32     | `n_haps` (haplotypes in the block)                        |
//! | 12  | u32     | `n_snp`                                                   |
//! | 16  | u32     | `n_indel`                                                 |
//! | 20  | u32     | `max_del`: largest `del_len` over non-continuation indel  |
//! |     |         | rows (SNP rows always have `del_len` 0)                   |
//! | 24  | u32     | `cont_reach`: max tile-relative end (exclusive) of any    |
//! |     |         | continuation (indel) row, `cont_start + 1 + del_len`, or 0|
//! | 28  | u32     | `n_subblocks`: sub-index entries (`SUBBLOCK_BP` bp each)  |
//! | 32  | u32     | `n_dense_c`: carrier-dense sites (`HAP_DICT`: `(log2_s - 3) << 28`) |
//! | 36  | u32     | `n_dense_m`: missing-dense sites (`HAP_DICT`: data length in bytes) |
//! | 40  | u32×2   | `site_subidx` offset, length                              |
//! | 48  | u32×2   | `site_table` offset, length                               |
//! | 56  | u32×2   | `hap_index` offset, length                                |
//! | 64  | u32×2   | `hap_runs` offset, length                                 |
//! | 72  | u32×2   | `fields` offset, length (empty without FORMAT fields)     |
//!
//! Offsets are from the chunk start. Sections are contiguous, in this order,
//! starting at byte 80; the last one ends at the end of the chunk (unless an
//! optional flag adds a trailing extension, below). The bit width of a site
//! index is `b_idx = max(1, ceil(log2(n_snp + n_indel)))`.
//!
//! # Format evolution (spec §6.1)
//!
//! The codec version is the chunk's major version: a change to the layout
//! above is a new version, which readers refuse ([`ChunkError::BadVersion`]).
//! Additions within version 1 are named by `flags` bits. A *required* bit
//! (0-7) changes how the sections above are read: a reader refuses a chunk
//! with a required bit it does not know ([`ChunkError::UnknownFlags`]). An
//! *optional* bit (8-15) only adds data after the `fields` section, a
//! trailing extension of whole u64 words that a reader which does not know
//! the bit skips (the chunk's length comes from the index). A chunk with no
//! optional bit set must end exactly at the end of `fields`, as before. This
//! build knows no flag bit, so every chunk it writes has `flags` 0. A store
//! that writes a flag bit also lists a matching `meta.json` feature (spec
//! §6.1), so a reader learns of it before reading any chunk.
//!
//! The order puts everything a region lookup needs besides its site
//! records (the sub-index entries and the dense flags) right after the
//! header, so on a cold read they usually share the header's 4 KB page,
//! and a region's records are one contiguous byte range per class
//! (ruling R8).
//!
//! # Sections
//!
//! Packed columns are [`super::pack`] serialized columns (16-byte header +
//! words). Bitsets are raw LSB-first u64 words, `ceil(n_bits / 64)` of them.
//!
//! - `site_subidx`: per class (SNP then indel), the packed `first` column
//!   and then, for each flag kind present (`rank_c` iff `n_dense_c > 0`,
//!   `rank_m` iff `n_dense_m > 0`), its packed rank column; each has
//!   `n_subblocks + 1` entries. `first[sb]` is the global index of the first
//!   site of the class with `pos_off >> 14 >= sb` (entry 0 is the class
//!   start, the last entry the class end); `rank_c` / `rank_m` count the
//!   carrier- / missing-dense sites before `first`. `n_subblocks` is
//!   minimal: some class has a site in sub-block `n_subblocks - 1` (0 for
//!   an empty chunk). Then the `dense_c` / `dense_m` flags (is the site's
//!   carrier / missing set routed dense) over all `n = n_snp + n_indel`
//!   sites, for the present kinds only: with both, one word-interleaved
//!   bitset of `2 * ceil(n / 64)` u64 words (word `2w` holds the `dense_c`
//!   flags of sites `64w..64w + 64`, LSB first, and word `2w + 1` their
//!   `dense_m` flags, so one region's flags of both kinds are one
//!   contiguous byte range); with one, that kind's `ceil(n / 64)` words;
//!   with neither, nothing. An absent kind's flags and ranks read as 0.
//!   Bits past site `n` are zero. Dense rank of site `i` = entry rank +
//!   popcount of the flags from `first` to `i`.
//! - `site_table`: row-major (ruling R8). For SNP then indel, a class
//!   sub-table: a 32-byte head, the records, then the continuation column.
//!
//!   | bytes | content                                                      |
//!   |-------|--------------------------------------------------------------|
//!   | 5     | field widths u8 (<= 32), in record order: `pos`, `key`,      |
//!   |       | `del_len`, `n_carrier`, `n_missing`                          |
//!   | 1     | `cw` u8 (<= 32): width of the continuation column            |
//!   | 1     | width u8 (<= 32) of the sixth record field, `dup` (no base)  |
//!   | 1     | zero                                                         |
//!   | 4     | `n_cont` u32: leading continuation rows (0 for SNPs)         |
//!   | 20    | FOR bases u32 of the 5 fields, in record order               |
//!   | words | `n_class` records of `stride` = sum of the 6 widths bits,    |
//!   |       | LSB-first u64 words, no padding between records: record `i`  |
//!   |       | is each field minus its base, at its width, in record order, |
//!   |       | starting at bit `i * stride`; bits past the last are zero    |
//!   | words | `n_cont` entries of `cw` bits: `-cont_start` of continuation |
//!   |       | row `i` (no base), LSB-first u64 words                       |
//!
//!   Each width is the bit length of the class's (max - base) of the field
//!   (base = min, so 0 bits when constant; except `dup`, whose base is 0, so it is 0 bits only when every value is 0), so a record is O(1)-addressable
//!   and decodable without entropy coding. Fields: `pos` is
//!   `pos_off & (SUBBLOCK_BP - 1)`, relative to the site's sub-block, which
//!   the sub-index gives (the last `sb < n_subblocks` with
//!   `first[sb] <= i`; the field is
//!   at most 14 bits, its base below `SUBBLOCK_BP`, and a reader keeps the
//!   low 14 bits of base + value); `key` (SNP: 2-bit code; indel:
//!   svar2 u32 key); `del_len` (always 0 bits, base 0, for SNPs);
//!   `n_carrier` / `n_missing` (calls of the site in this block; 0 on
//!   continuation rows); `dup`, the site's ordinal among its class's
//!   callset-list rows with the same `(pos, key)` (0 bits unless the
//!   callset holds duplicate atoms; continuation rows keep the original's).
//!   Continuation rows (`pos_off` 0) are the first `n_cont` records of the
//!   indel class. No record names the site's row in the callset site list:
//!   INFO lookups take the first row with the site's `(pos, key)` in the
//!   class's sorted list, plus `dup`. A region's rows of a class are the records
//!   `[a, b)`: one contiguous byte range.
//! - `hap_index`: three prefix-sum columns of `n_haps + 1` entries, stored
//!   row-major (one record per hap) so that one hap's entries share a page:
//!   `sc_start` / `sm_start`, the prefix sums of the haps' sparse carrier /
//!   sparse missing list lengths, and `dv_start`, of the haps' dense carrier
//!   call counts (set bits of each hap's dense carrier row; all 0 without
//!   FORMAT fields). Entry 0 is 0 and entry `n_haps` is the column's total.
//!   Hap `h` has `n_sparse_c = sc_start[h + 1] - sc_start[h]` (likewise
//!   `n_sparse_m`, and its dense value count from `dv_start`).
//!
//!   | bytes | content                                                      |
//!   |-------|--------------------------------------------------------------|
//!   | 12    | `sc_tot`, `sm_tot`, `dv_tot` u32: the totals (entry `n_haps`)|
//!   | 3     | `w_sc`, `w_sm`, `w_dv` u8 (<= 32): bits of each total        |
//!   | 1     | zero                                                         |
//!   | words | `n_haps` records of `w_sc + w_sm + w_dv` bits, LSB-first u64 |
//!   |       | words, no padding between records: record `h` is             |
//!   |       | `sc_start[h]`, `sm_start[h]`, `dv_start[h]` (in that order,  |
//!   |       | each at its width, no frame-of-reference base); bits past    |
//!   |       | the last record are zero                                     |
//!
//!   A column with total 0 is 0 bits wide, so a chunk with no sparse calls
//!   and no FORMAT fields stores the 16-byte head only.
//! - `hap_runs`: one LSB-first bitstream (u64 words) of every hap's run, in
//!   hap order, with no padding between runs or parts: the four parts of
//!   spec §5.4, sparse carrier site indices (`n_sparse_c` × `b_idx` bits),
//!   dense carrier row (`n_dense_c` bits, bit `r` = call at the `r`-th
//!   carrier-dense site), sparse missing site indices, dense missing row
//!   (`n_dense_m` bits). Hap `h`'s run starts at bit
//!   `(sc_start[h] + sm_start[h]) * b_idx + h * (n_dense_c + n_dense_m)`.
//!   Bits past the last run (word padding) are zero.
//! - `fields`: FORMAT values (spec §5.7). Length 0 when the store has no
//!   FORMAT field (so chunks without fields are unchanged). Otherwise:
//!
//!   | bytes | content                                                      |
//!   |-------|--------------------------------------------------------------|
//!   | 4     | `n_fields` u32 (>= 1): FORMAT fields, in `meta.json` order   |
//!   | 4     | `ploidy` u32 (>= 1, divides `n_haps`; informational)        |
//!   | then, per field:                                                     |
//!   | 1     | `kind` u8: 0 int (staged i32), 1 float (staged f32 bits)     |
//!   | 1     | `has_missing` u8 (int only; 0 or 1)                          |
//!   | 2     | zero                                                         |
//!   | 4     | `min` i32 (int only): smallest non-missing value             |
//!   | col   | `sparse`: packed, one code per sparse carrier call, hap-major|
//!   |       | in each hap's sparse-list order: hap `h`'s are entries       |
//!   |       | `sc_start[h]..sc_start[h+1]` (`hap_index`)                   |
//!   | col   | `dense`: packed, one code per dense carrier call (no value   |
//!   |       | for non-carriers), hap-major in dense-rank order: hap `h`'s  |
//!   |       | are entries `dv_start[h]..dv_start[h+1]` (`hap_index`)       |
//!
//!   Every field's `sparse` column has `sc_tot` entries and every `dense`
//!   column `dv_tot`. Values are staged (SVAR2's write domain: i32
//!   with `i32::MIN` = missing for Integer/Flag, f32 with NaN = missing for
//!   Float; a configured `default` was already substituted). Float codes
//!   are the f32 bits. Int codes are `0` for missing when `has_missing`,
//!   else `v - min + has_missing`. Columns are FOR-packed per chunk
//!   ([`super::pack`]: frame of reference and minimal bit width), so the
//!   stored width follows the chunk's values, not the field's dtype. The
//!   reader turns staged values into the field's resolved `meta.json`
//!   dtype. Missing calls carry no values. Both haps of a homozygous
//!   carrier sample store their (equal) value.
//!
//! # Validation: what is checked lazily, and what cannot be
//!
//! [`ChunkView::parse`] is O(sites / 64) plus O(1) per column; it never
//! reads a site record, a `hap_index` record or a hap's run bits. It checks
//! each site-table class head (widths in range, `n_cont <= n_class`, a
//! relative `pos` of at most 14 bits, no continuation rows or
//! `del_len` field for SNPs) and the exact record and continuation-column
//! sizes; that `n_subblocks` is 0 iff the chunk is empty, at most what a
//! u32 `pos_off` needs, and minimal, and that each class's `first` column
//! starts and ends at the class bounds (O(1)); that the dense flags count
//! `n_dense_c` / `n_dense_m` set bits and that every sub-index entry agrees
//! with them (`first` nondecreasing within the class, each rank exactly the
//! flags set before it; these O(sites / 64) checks are skipped by
//! [`ChunkView::parse_prevalidated`]). Site records are otherwise not
//! validated: a corrupt record reads as a wrong row (or makes a region
//! lookup miss rows when it breaks the `pos_off` order),
//! never a panic. It checks the `hap_index` head
//! and exact size, and cross-checks the totals in the head (O(1)): `sc_tot`
//! and `sm_tot` against the exact size of `hap_runs`, and `sc_tot` /
//! `dv_tot` against every FORMAT `sparse` / `dense` column length. Each hap
//! is validated when it is read ([`ChunkView::hap_run`],
//! [`FormatCols::check_run`]): its `sc_start` / `sm_start` entries must be
//! ordered, at most the totals, and give at most `n_sites` sparse calls; its
//! run must lie inside `hap_runs`; and its `dv_start` entries must agree
//! with the popcount of its dense carrier row. Failure is an `Err`, never a
//! panic.
//!
//! Reading a run's sparse list ([`ChunkView::run_calls_at`],
//! [`ChunkView::run_calls`]) also validates the part it reads, in the merge
//! loop itself (no extra pass): entries must be strictly ascending, below
//! `n_sites`, and name sites routed sparse for that kind. A read over a
//! sub-range validates only the entries in that sub-range.
//! [`ChunkView::run_has`] (point probes, for the dense slab) validates the
//! same way every entry it walks past, and [`ChunkView::run_has_finish`]
//! the rest of the list, so a probed hap's sparse lists are validated in
//! full: a non-ascending list is an `Err`, never a skipped call.
//!
//! There is no checksum and no scan over all haps, so the records' global
//! invariant (each column is a monotone prefix sum from 0 to its total, so
//! hap runs tile `hap_runs` exactly) is not verified. What the per-hap
//! checks make of a *monotone* shift of an interior entry `h`, which moves
//! the boundary between the runs of haps `h - 1` and `h` (no other hap is
//! affected):
//!
//! - The hap whose sparse list grows reads its neighbour's first entry, or
//!   dense-row bits, as a site index. That entry is usually out of order or
//!   names a dense-routed site, so the read is an `Err`; it is silent only
//!   when the extra index happens to fit.
//! - The hap whose list shrinks is silently truncated, with two exact cases
//!   that no per-hap check can see: raising `sc_start[h]` drops hap `h`'s
//!   first sparse carrier call (and its FORMAT value; the rest of the hap
//!   reads correctly, as `sc_start_raise_truncates_exactly` pins), and
//!   lowering `sm_start[h]` drops hap `h - 1`'s last sparse missing call
//!   and misaligns its dense missing row, whose bits are never checked.
//!   The other shrinks (lowering `sc_start[h]`, raising `sm_start[h]`) also
//!   move the shrinking hap's dense rows or the other list, which is caught
//!   most of the time, not always.
//!
//! Corrupt bits inside a valid run stay undetectable when the result is
//! still a legal run: any dense-row bit, and any sparse entry that keeps
//! the list ascending and sparse-routed.

use std::fmt;
use std::ops::Range;

use super::hapdict::{
    Calls, DICT_LOG2_S, DictHead, DictPlanner, DictView, FLAG_HAP_DICT, MAX_LOG2_S, MIN_LOG2_S,
};
use super::pack::{BitWriter, PackedView, pack_for, write_packed};
use super::route::{route_dense, site_index_width};
use super::site_table::{
    Cursor, Flags, SbCursor, SiteTable, bit_at, low_mask, n_subblocks, popcount_range, push_words,
    rd_u32, word_at, write_site_table, write_subidx,
};

pub const MAGIC: [u8; 4] = *b"SV3C";
pub const VERSION: u16 = 1;
/// Required `flags` bits (header offset 6) this build reads: the hap
/// dictionary.
pub const KNOWN_REQUIRED_FLAGS: u16 = FLAG_HAP_DICT;
/// The required half of `flags`; the high byte is optional bits.
pub const REQUIRED_FLAGS_MASK: u16 = 0x00ff;
pub const HEADER_LEN: usize = 80;
/// Sub-index granularity in bp (decision 6): the sub-block of `pos_off` is
/// `pos_off >> SUBBLOCK_SHIFT`.
pub const SUBBLOCK_SHIFT: u32 = 14;
pub const SUBBLOCK_BP: u32 = 1 << SUBBLOCK_SHIFT;

/// Sections, by header slot (= physical order).
const SECTION_NAMES: [&str; 5] = [
    "site_subidx",
    "site_table",
    "hap_index",
    "hap_runs",
    "fields",
];
const SEC_SUB: usize = 0;
const SEC_ST: usize = 1;
const SEC_HI: usize = 2;
const SEC_HR: usize = 3;
const SEC_FIELDS: usize = 4;

/// SNP before indel: the record order within a position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    Snp,
    Indel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallKind {
    Carrier,
    Missing,
}

/// One row of a chunk's site table, as given to [`encode_chunk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiteIn {
    /// Position minus tile start; 0 for continuation rows.
    pub pos_off: u32,
    /// SNP: 2-bit code; indel: svar2 u32 key.
    pub key: u32,
    /// `Some(negative offset of the original site's `pos` (its anchor base)
    /// from the tile start)` iff
    /// this is a continuation row (spec §5.6).
    pub cont_start: Option<i32>,
    pub del_len: u32,
    /// Local hap ids in `[0, n_haps)`, strictly ascending.
    pub carriers: Vec<u32>,
    /// Local hap ids in `[0, n_haps)`, strictly ascending, disjoint from
    /// `carriers`.
    pub missing: Vec<u32>,
    /// Ordinal of the site among its class's callset-list rows with the
    /// same `(pos, key)` (duplicate atoms; 0 otherwise). Continuation rows
    /// keep their original's.
    pub dup: u32,
}

/// One FORMAT field's values in a chunk, as given to [`encode_chunk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatIn {
    /// Staged f32 (bits) if true, else staged i32 (bit-cast to u32).
    pub is_float: bool,
    /// Per site (SNP rows then indel rows): one staged value per carrier,
    /// parallel to [`SiteIn::carriers`].
    pub values: Vec<Vec<u32>>,
}

/// Input to [`encode_chunk`]. Each class must be sorted by `pos_off`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkIn {
    pub n_haps: u32,
    /// Haplotypes per sample (must divide `n_haps` when `format` is
    /// non-empty). Only stored, informationally, with FORMAT fields.
    pub ploidy: u32,
    pub snp: Vec<SiteIn>,
    pub indel: Vec<SiteIn>,
    /// FORMAT fields, in `meta.json` order (ruling R1).
    pub format: Vec<FormatIn>,
}

/// Where a hap's call sits in its run: the `k`-th entry of its sparse list,
/// or the `k`-th set bit of its dense row (its `k`-th dense call of that
/// kind). Locates the call's FORMAT value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallLoc {
    Sparse(u32),
    Dense(u32),
}

/// One decoded site-table row. `n_carrier`/`n_missing` are 0 on
/// continuation rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiteOut {
    pub pos_off: u32,
    pub key: u32,
    pub cont_start: Option<i32>,
    pub del_len: u32,
    pub class: Class,
    pub n_carrier: u32,
    pub n_missing: u32,
    /// See [`SiteIn::dup`].
    pub dup: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkError {
    /// Shorter than the fixed header.
    TooShort,
    BadMagic,
    BadVersion(u16),
    /// `flags` has required bits this build does not know.
    UnknownFlags(u16),
    /// A section's offset or length is misaligned, out of order, or runs
    /// past the end of the bytes (e.g. truncation).
    Section(&'static str),
    /// Section content is inconsistent with the header counts.
    Corrupt(&'static str),
}

impl fmt::Display for ChunkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChunkError::TooShort => write!(f, "SVAR3 chunk shorter than its header"),
            ChunkError::BadMagic => write!(f, "not an SVAR3 chunk (bad magic)"),
            ChunkError::BadVersion(v) => write!(f, "unsupported SVAR3 chunk version {v}"),
            ChunkError::UnknownFlags(b) => write!(
                f,
                "SVAR3 chunk uses required format flags {b:#06x} this genoray does not \
                 support; upgrade genoray"
            ),
            ChunkError::Section(s) => write!(f, "SVAR3 chunk section {s} is out of bounds"),
            ChunkError::Corrupt(s) => write!(f, "SVAR3 chunk section {s} is corrupt"),
        }
    }
}

impl std::error::Error for ChunkError {}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

// -------------------------------------------------------------------- encoder

fn validate_class(sites: &[SiteIn], n_haps: u32, what: &str) {
    for (i, s) in sites.iter().enumerate() {
        if i > 0 {
            assert!(
                sites[i - 1].pos_off <= s.pos_off,
                "{what} site {i}: site table must be sorted by pos_off"
            );
        }
        if let Some(cs) = s.cont_start {
            assert!(cs < 0, "{what} site {i}: cont_start must be negative");
            assert!(
                i == 0 || sites[i - 1].cont_start.is_some(),
                "{what} site {i}: continuation rows must lead their class"
            );
            assert_eq!(
                s.pos_off, 0,
                "{what} site {i}: continuation row needs pos_off 0"
            );
        }
        for set in [&s.carriers, &s.missing] {
            assert!(
                set.windows(2).all(|w| w[0] < w[1]),
                "{what} site {i}: calls must be strictly ascending"
            );
            assert!(
                set.last().is_none_or(|&h| h < n_haps),
                "{what} site {i}: hap id out of range"
            );
        }
        let (mut a, mut b) = (0, 0);
        while a < s.carriers.len() && b < s.missing.len() {
            let (x, y) = (s.carriers[a], s.missing[b]);
            assert!(
                x != y,
                "{what} site {i}: hap {x} is both carrier and missing"
            );
            if x < y {
                a += 1;
            } else {
                b += 1;
            }
        }
    }
}

/// Encode one chunk. Panics if the input breaks an invariant of [`SiteIn`] /
/// [`ChunkIn`] (unsorted, out-of-range or overlapping carrier/missing calls).
///
/// Validates, transposes the per-site calls to hap-major, then hands off to
/// [`encode_calls`] (`reference_encode_chunk` in the tests pins the legacy
/// bytes). The haplotype coding is [`choose_coding`]'s pick: the smallest
/// exact bit cost.
pub fn encode_chunk(c: &ChunkIn) -> Vec<u8> {
    encode_site_major(c, None)
}

/// Pick the haplotype coding of `c` by exact bit cost: the cheapest of the
/// legacy layout and each dictionary window size, a dictionary only when it
/// beats legacy by [`DICT_MARGIN_PERMILLE`](super::hapdict::DICT_MARGIN_PERMILLE).
/// Ties go to legacy, then to the smaller window. A chunk with FORMAT fields
/// is always legacy, and so is one whose dictionary would not fit the 32-bit
/// offsets.
pub fn choose_coding(c: &ChunkIn) -> HapCoding {
    if !c.format.is_empty() {
        return HapCoding::Legacy;
    }
    let calls = Calls::Sites {
        snp: &c.snp,
        indel: &c.indel,
    };
    let n = c.snp.len() + c.indel.len();
    // Only calls that are both carrier and missing fail, which no encoder
    // accepts.
    DictPlanner::default()
        .choose(calls, n, c.n_haps as usize, legacy_cost_bits(c))
        .ok()
        .flatten()
        .map_or(HapCoding::Legacy, |l| HapCoding::Dict {
            log2_s: DICT_LOG2_S[l],
        })
}

/// Exact bits of the legacy coding's haplotype-dependent sections:
/// `hap_index`, `hap_runs`, and the dense flag and rank columns of
/// `site_subidx`. Ignores FORMAT fields (which only legacy chunks carry).
pub fn legacy_cost_bits(c: &ChunkIn) -> u64 {
    let counts: Vec<[u32; 2]> = c
        .snp
        .iter()
        .chain(&c.indel)
        .map(|s| [s.carriers.len() as u32, s.missing.len() as u32])
        .collect();
    legacy_cost(&c.snp, &c.indel, c.n_haps, &counts)
}

/// [`legacy_cost_bits`] from the sites' call counts.
fn legacy_cost(snp: &[SiteIn], indel: &[SiteIn], n_haps: u32, counts: &[[u32; 2]]) -> u64 {
    let n = counts.len();
    let b = site_index_width(n as u32) as u64;
    let mut flags = [vec![0u64; n.div_ceil(64)], vec![0u64; n.div_ceil(64)]];
    let mut n_dense = [0u32; 2];
    let mut sparse = [0u64; 2];
    for (i, cnt) in counts.iter().enumerate() {
        for (k, &x) in cnt.iter().enumerate() {
            if route_dense(x, n as u32, n_haps) {
                flags[k][i >> 6] |= 1 << (i & 63);
                n_dense[k] += 1;
            } else {
                sparse[k] += x as u64;
            }
        }
    }
    let words = |bits: u64| bits.div_ceil(64) * 64;
    let width = sparse.map(|t| 64 - t.leading_zeros() as u64);
    let n_haps = n_haps as u64;
    let hap_index = 8 * 16 + words(n_haps * (width[0] + width[1]));
    let runs = words((sparse[0] + sparse[1]) * b + n_haps * (n_dense[0] + n_dense[1]) as u64);
    let n_sb = n_subblocks(snp, indel);
    let (mut with, mut without) = (Vec::new(), Vec::new());
    write_subidx(&mut with, snp, indel, &flags, n_dense, n_sb);
    let none = [Vec::new(), Vec::new()];
    write_subidx(&mut without, snp, indel, &none, [0, 0], n_sb);
    hap_index + runs + 8 * (with.len() - without.len()) as u64
}

/// `true` iff the encoded chunk `bytes` stores its haplotypes as a
/// dictionary (header flag bit 0). Does not validate `bytes`.
pub fn chunk_uses_hap_dict(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && u16::from_le_bytes([bytes[6], bytes[7]]) & FLAG_HAP_DICT != 0
}

/// How a chunk stores its haplotypes' calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HapCoding {
    /// Per-hap sparse lists and dense rows (`hap_index` / `hap_runs`).
    #[default]
    Legacy,
    /// Per-window shared pattern dictionary with windows of `1 << log2_s`
    /// sites (one of [`DICT_LOG2_S`]). Carries no FORMAT fields.
    Dict { log2_s: u8 },
}

/// [`encode_chunk`] with an explicit haplotype coding. Panics, as
/// [`encode_chunk`] does, on invalid input, and if `coding` is
/// [`HapCoding::Dict`] and `c` has FORMAT fields.
pub fn encode_chunk_with(c: &ChunkIn, coding: HapCoding) -> Vec<u8> {
    encode_site_major(c, Some(coding))
}

/// [`encode_chunk_with`], or [`encode_chunk`] for `coding: None`.
fn encode_site_major(c: &ChunkIn, coding: Option<HapCoding>) -> Vec<u8> {
    let dict = matches!(coding, Some(HapCoding::Dict { .. }));
    assert!(
        !dict || c.format.is_empty(),
        "dictionary chunks carry no FORMAT fields"
    );
    validate_class(&c.snp, c.n_haps, "snp");
    validate_class(&c.indel, c.n_haps, "indel");
    assert!(
        c.snp
            .iter()
            .all(|s| s.del_len == 0 && s.cont_start.is_none()),
        "SNP rows must have del_len 0 and no continuation"
    );
    let n_haps = c.n_haps as usize;
    let ploidy = c.ploidy as usize;
    if !c.format.is_empty() {
        assert!(
            ploidy > 0 && n_haps.is_multiple_of(ploidy),
            "ploidy {ploidy} must divide n_haps {n_haps}"
        );
    }
    if let Some(HapCoding::Dict { log2_s }) = coding {
        assert!(
            (MIN_LOG2_S..=MAX_LOG2_S).contains(&log2_s),
            "unsupported window size"
        );
    }
    let sites = || c.snp.iter().chain(&c.indel);

    for (f, fi) in c.format.iter().enumerate() {
        assert_eq!(
            fi.values.len(),
            c.snp.len() + c.indel.len(),
            "format field {f}: values must have one row per site"
        );
        for (i, (vals, s)) in fi.values.iter().zip(sites()).enumerate() {
            assert_eq!(
                vals.len(),
                s.carriers.len(),
                "format field {f} site {i}: values must be parallel to carriers"
            );
        }
    }

    let counts: Vec<[u32; 2]> = sites()
        .map(|s| [s.carriers.len() as u32, s.missing.len() as u32])
        .collect();
    // A dictionary is planned and encoded from the site rows as they are;
    // only the legacy layout needs them hap-major.
    let calls = Calls::Sites {
        snp: &c.snp,
        indel: &c.indel,
    };
    let dict_parts = plan_dict(
        &c.snp,
        &c.indel,
        calls,
        c.n_haps,
        &counts,
        !c.format.is_empty(),
        coding,
        &mut EncodeScratch::default(),
    )
    .unwrap_or_else(|e| match dict {
        true => panic!("encode_chunk: dictionary overflow: {e:?}"),
        false => panic!("encode_chunk: validated input rejected: {e:?}"),
    });
    if let Some((head, table, data)) = dict_parts {
        return seal_dict(&c.snp, &c.indel, c.n_haps, &counts, head, &table, &data);
    }
    // Carrier values follow their call.
    let car = HapCalls::transpose(n_haps, sites().map(|s| s.carriers.as_slice()));
    let mis = HapCalls::transpose(n_haps, sites().map(|s| s.missing.as_slice()));
    let mut values = vec![vec![0u32; car.site.len()]; c.format.len()];
    if !c.format.is_empty() {
        let mut fill = car.start.clone();
        for (i, s) in sites().enumerate() {
            for (j, &h) in s.carriers.iter().enumerate() {
                let at = &mut fill[h as usize];
                for (f, fi) in c.format.iter().enumerate() {
                    values[f][*at as usize] = fi.values[i][j];
                }
                *at += 1;
            }
        }
    }
    let fields: Vec<(bool, &[u32])> = c
        .format
        .iter()
        .zip(&values)
        .map(|(fi, v)| (fi.is_float, v.as_slice()))
        .collect();
    encode_csr(
        &c.snp, &c.indel, c.n_haps, c.ploidy, &car, &mis, &fields, &counts,
    )
    .unwrap_or_else(|e| panic!("encode_chunk: validated input rejected: {e:?}"))
}

/// A dictionary's scalars, offset table and data.
type DictParts = (DictHead, Vec<u8>, Vec<u8>);

/// The dictionary sections of a chunk under `coding` (`None`: whichever
/// layout wins), or `None` for the legacy layout.
#[allow(clippy::too_many_arguments)]
fn plan_dict(
    snp: &[SiteIn],
    indel: &[SiteIn],
    calls: Calls<'_>,
    n_haps: u32,
    counts: &[[u32; 2]],
    has_format: bool,
    coding: Option<HapCoding>,
    s: &mut EncodeScratch,
) -> Result<Option<DictParts>, ChunkError> {
    let (n, nh) = (counts.len(), n_haps as usize);
    match coding {
        Some(HapCoding::Legacy) => Ok(None),
        Some(HapCoding::Dict { log2_s }) => {
            if has_format {
                return Err(ChunkError::Corrupt(
                    "dictionary chunks carry no FORMAT fields",
                ));
            }
            if !(MIN_LOG2_S..=MAX_LOG2_S).contains(&log2_s) {
                return Err(ChunkError::Corrupt("unsupported window size"));
            }
            let cap = 8 * super::cold::MAX_HOT;
            s.dict.encode_forced(calls, n, nh, log2_s, cap).map(Some)
        }
        None if has_format => Ok(None),
        None => {
            let legacy = legacy_cost(snp, indel, n_haps, counts);
            s.dict
                .choose(calls, n, nh, legacy)?
                .map(|l| s.dict.encode_chosen(l))
                .transpose()
        }
    }
}

/// Buffers [`encode_calls`] reuses from chunk to chunk.
#[derive(Default)]
pub(crate) struct EncodeScratch {
    dict: DictPlanner,
}

/// Encode one chunk given hap-major, picking the haplotype coding as
/// [`choose_coding`] does when `coding` is `None`. `snp` / `indel` give the
/// site metadata (their `carriers` / `missing` are not read), `car` / `mis`
/// the calls, `fields[f].1` field `f`'s staged value per carrier call in
/// `car.site` order, and `counts[i]` the (carrier, missing) calls of site `i`
/// (SNPs, then indels), continuation rows included. Returns the bytes and
/// whether they use the hap dictionary.
///
/// The caller guarantees what [`encode_hap_major`] checks: sites sorted by
/// `pos_off` with continuation rows leading, each hap's calls strictly
/// ascending and below the site count, and `counts` matching them. Lengths,
/// and carrier/missing overlap, are checked here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_calls(
    snp: &[SiteIn],
    indel: &[SiteIn],
    n_haps: u32,
    ploidy: u32,
    car: &HapCalls,
    mis: &HapCalls,
    fields: &[(bool, &[u32])],
    counts: &[[u32; 2]],
    coding: Option<HapCoding>,
    s: &mut EncodeScratch,
) -> Result<(Vec<u8>, bool), ChunkError> {
    let bad = ChunkError::Corrupt;
    let n = counts.len();
    let nh = n_haps as usize;
    if n != snp.len() + indel.len() || u32::try_from(n).is_err() {
        return Err(bad("hap-major calls: wrong site count"));
    }
    for hc in [car, mis] {
        if hc.start.len() != nh + 1 || hc.start[nh] as usize != hc.site.len() {
            return Err(bad("hap-major calls: bad CSR starts"));
        }
    }
    if fields.iter().any(|&(_, v)| v.len() != car.site.len()) {
        return Err(bad("hap-major calls: field length != carrier calls"));
    }
    let calls = Calls::Hap { car, mis };
    let dict = plan_dict(
        snp,
        indel,
        calls,
        n_haps,
        counts,
        !fields.is_empty(),
        coding,
        s,
    )?;
    match dict {
        Some((head, table, data)) => Ok((
            seal_dict(snp, indel, n_haps, counts, head, &table, &data),
            true,
        )),
        None => encode_csr(snp, indel, n_haps, ploidy, car, mis, fields, counts)
            .map(|bytes| (bytes, false)),
    }
}

/// A hap-dictionary chunk around an encoded dictionary.
fn seal_dict(
    snp: &[SiteIn],
    indel: &[SiteIn],
    n_haps: u32,
    counts: &[[u32; 2]],
    head: DictHead,
    table: &[u8],
    data: &[u8],
) -> Vec<u8> {
    let mut buf = vec![0u8; HEADER_LEN];
    let mut sec = [(0usize, 0usize); 5];
    let n_sb = n_subblocks(snp, indel);
    let mut section = |i: usize, write: &dyn Fn(&mut Vec<u8>)| {
        let off = buf.len();
        write(&mut buf);
        sec[i] = (off, buf.len() - off);
    };
    let no_flags = [Vec::new(), Vec::new()];
    section(SEC_SUB, &|b| {
        write_subidx(b, snp, indel, &no_flags, [0, 0], n_sb)
    });
    section(SEC_ST, &|b| write_site_table(b, snp, indel, Some(counts)));
    section(SEC_HI, &|b| b.extend_from_slice(table));
    section(SEC_HR, &|b| b.extend_from_slice(data));
    section(SEC_FIELDS, &|_| {});
    seal(
        buf,
        sec,
        n_haps,
        snp,
        indel,
        FLAG_HAP_DICT,
        n_sb,
        [head.c, head.m],
    )
}

/// Fill in the header of a chunk whose sections are in `buf`.
#[allow(clippy::too_many_arguments)]
fn seal(
    mut buf: Vec<u8>,
    sec: [(usize, usize); 5],
    n_haps: u32,
    snp: &[SiteIn],
    indel: &[SiteIn],
    flags: u16,
    n_sb: u32,
    n_dense: [u32; 2],
) -> Vec<u8> {
    let (n_snp, n_indel) = (snp.len() as u32, indel.len() as u32);
    // Indel-only: SNP rows have del_len 0 and are never continuation rows.
    let max_del = indel
        .iter()
        .filter(|s| s.cont_start.is_none())
        .map(|s| s.del_len)
        .max()
        .unwrap_or(0);
    let cont_reach = indel
        .iter()
        .filter_map(|s| s.cont_start.map(|x| x as i64 + 1 + s.del_len as i64))
        .max()
        .unwrap_or(0)
        .clamp(0, u32::MAX as i64) as u32;

    assert!(buf.len() <= u32::MAX as usize, "chunk exceeds 4 GiB");
    let mut h = Vec::with_capacity(HEADER_LEN);
    h.extend_from_slice(&MAGIC);
    h.extend_from_slice(&VERSION.to_le_bytes());
    h.extend_from_slice(&flags.to_le_bytes());
    for v in [
        n_haps, n_snp, n_indel, max_del, cont_reach, n_sb, n_dense[0], n_dense[1],
    ] {
        push_u32(&mut h, v);
    }
    for (o, l) in sec {
        push_u32(&mut h, o as u32);
        push_u32(&mut h, l as u32);
    }
    debug_assert_eq!(h.len(), HEADER_LEN);
    buf[..HEADER_LEN].copy_from_slice(&h);
    buf
}

/// Calls of one kind in hap-major (CSR) form: hap `h`'s sites (strictly
/// ascending chunk site indices) are `site[start[h]..start[h + 1]]`.
#[derive(Debug, Default)]
pub(crate) struct HapCalls {
    pub start: Vec<u32>,
    pub site: Vec<u32>,
}

impl HapCalls {
    /// Hap-major form of per-site hap lists (count, prefix-sum, fill in site
    /// order, so each hap's sites come out ascending).
    pub(super) fn transpose<'a>(
        n_haps: usize,
        sites: impl Iterator<Item = &'a [u32]> + Clone,
    ) -> Self {
        let mut start = vec![0u32; n_haps + 1];
        for set in sites.clone() {
            for &h in set {
                start[h as usize + 1] += 1;
            }
        }
        for h in 0..n_haps {
            start[h + 1] = start[h].checked_add(start[h + 1]).expect("too many calls");
        }
        let mut site = vec![0; start[n_haps] as usize];
        let mut at = start.clone();
        for (i, set) in sites.enumerate() {
            for &h in set {
                site[at[h as usize] as usize] = i as u32;
                at[h as usize] += 1;
            }
        }
        HapCalls { start, site }
    }

    #[inline]
    fn of(&self, h: usize) -> &[u32] {
        &self.site[self.start[h] as usize..self.start[h + 1] as usize]
    }
}

/// [`encode_chunk`] for a chunk given hap-major: `snp` / `indel` carry only
/// the site metadata (their `carriers` / `missing` are empty), `car` / `mis`
/// are the calls, and `values[f]` is field `f`'s staged value per carrier call
/// in `car.site` order. [`encode_chunk`] validates and transposes into this.
/// Checked here (Err, never a panic): CSR shape (`start` monotone, ending at
/// `site.len()`), each hap's sites strictly ascending and below the site
/// count, field lengths, and carrier/missing overlap. `coding` is the
/// haplotype coding of the chunk; a dictionary chunk carries no FORMAT
/// fields.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_hap_major(
    snp: &[SiteIn],
    indel: &[SiteIn],
    n_haps: u32,
    ploidy: u32,
    car: &HapCalls,
    mis: &HapCalls,
    fields: &[(bool, &[u32])],
    coding: HapCoding,
) -> Result<Vec<u8>, ChunkError> {
    let bad = ChunkError::Corrupt;
    let n_snp = u32::try_from(snp.len()).map_err(|_| bad("too many SNP sites"))?;
    let n = n_snp
        .checked_add(u32::try_from(indel.len()).map_err(|_| bad("too many indel sites"))?)
        .ok_or(bad("too many sites"))? as usize;
    let nh = n_haps as usize;
    for class in [snp, indel] {
        for (i, s) in class.iter().enumerate() {
            if i > 0 && class[i - 1].pos_off > s.pos_off {
                return Err(bad("site table must be sorted by pos_off"));
            }
            if let Some(cs) = s.cont_start
                && (cs >= 0 || s.pos_off != 0 || (i > 0 && class[i - 1].cont_start.is_none()))
            {
                return Err(bad("bad continuation row"));
            }
        }
    }
    if snp.iter().any(|s| s.del_len != 0 || s.cont_start.is_some()) {
        return Err(bad("SNP rows must have del_len 0 and no continuation"));
    }
    for hc in [car, mis] {
        if hc.start.len() != nh + 1 {
            return Err(bad("hap-major calls: wrong hap count"));
        }
        if hc.start.first() != Some(&0)
            || hc.start[nh] as usize != hc.site.len()
            || hc.start.windows(2).any(|w| w[0] > w[1])
        {
            return Err(bad("hap-major calls: bad CSR starts"));
        }
    }
    if fields.iter().any(|&(_, v)| v.len() != car.site.len()) {
        return Err(bad("hap-major calls: field length != carrier calls"));
    }
    // Per-site call counts, checking each hap's sites ascend below `n`.
    let mut counts = vec![[0u32; 2]; n];
    for (k, hc) in [car, mis].into_iter().enumerate() {
        for h in 0..nh {
            let mut next = 0u32; // lowest site the next call may name
            for &i in hc.of(h) {
                if i < next || i as usize >= n {
                    return Err(bad(
                        "hap-major calls: sites must ascend per hap, below the site count",
                    ));
                }
                counts[i as usize][k] += 1;
                next = i + 1;
            }
        }
    }
    encode_calls(
        snp,
        indel,
        n_haps,
        ploidy,
        car,
        mis,
        fields,
        &counts,
        Some(coding),
        &mut EncodeScratch::default(),
    )
    .map(|(bytes, _)| bytes)
}

/// The legacy layout behind [`encode_calls`], for checked input; `counts[i]` is site `i`'s (carrier, missing) call
/// count. Still returns Err (never panics) on overlapping calls or a call
/// total past `u32`.
#[allow(clippy::too_many_arguments)]
fn encode_csr(
    snp: &[SiteIn],
    indel: &[SiteIn],
    n_haps: u32,
    ploidy: u32,
    car: &HapCalls,
    mis: &HapCalls,
    fields: &[(bool, &[u32])],
    counts: &[[u32; 2]],
) -> Result<Vec<u8>, ChunkError> {
    let bad = ChunkError::Corrupt;
    let n = counts.len();
    let nh = n_haps as usize;
    let b = site_index_width(n as u32) as usize;
    // Routing and dense ranks.
    let mut flags = [vec![0u64; n.div_ceil(64)], vec![0u64; n.div_ceil(64)]];
    let mut n_dense = [0u32; 2];
    // Dense rank of each site (valid where its flag is set), per kind.
    let mut rank = [vec![0u32; n], vec![0u32; n]];
    for (i, cnt) in counts.iter().enumerate() {
        for k in 0..2 {
            if route_dense(cnt[k], n as u32, n_haps) {
                flags[k][i >> 6] |= 1 << (i & 63);
                rank[k][i] = n_dense[k];
                n_dense[k] += 1;
            }
        }
    }
    let dense_at = |k: usize, i: usize| (flags[k][i >> 6] >> (i & 63)) & 1 == 1;
    let row_words = n_dense.map(|d| d.div_ceil(64) as usize);

    let mut buf = vec![0u8; HEADER_LEN];
    let mut sec = [(0usize, 0usize); 5];
    let off = buf.len();
    let n_sb = n_subblocks(snp, indel);
    write_subidx(&mut buf, snp, indel, &flags, n_dense, n_sb);
    sec[SEC_SUB] = (off, buf.len() - off);
    let off = buf.len();
    write_site_table(&mut buf, snp, indel, Some(counts));
    sec[SEC_ST] = (off, buf.len() - off);

    // hap_index + hap_runs, hap by hap; FORMAT values split like the calls.
    let is_float: Vec<bool> = fields.iter().map(|&(f, _)| f).collect();
    if !fields.is_empty() && (ploidy == 0 || !nh.is_multiple_of(ploidy as usize)) {
        return Err(bad("ploidy must divide n_haps"));
    }
    // Carrier values arrive hap-major, so the sparse and dense value
    // columns are the order-preserving split of `fields[f].1` by route.
    let mut sparse_v: Vec<Vec<u32>> = vec![Vec::new(); fields.len()];
    let mut dense_v: Vec<Vec<u32>> = vec![Vec::new(); fields.len()];
    let mut starts = [
        Vec::with_capacity(nh),
        Vec::with_capacity(nh),
        Vec::with_capacity(nh),
    ];
    let mut total = [0u32; 3];
    let mut runs = BitWriter::default();
    let mut row = [vec![0u64; row_words[0]], vec![0u64; row_words[1]]];
    for h in 0..nh {
        let (c, m) = (car.of(h), mis.of(h));
        // A hap is never both carrier and missing at a site.
        let (mut x, mut y) = (0, 0);
        while x < c.len() && y < m.len() {
            match c[x].cmp(&m[y]) {
                std::cmp::Ordering::Equal => {
                    return Err(bad("h: carrier and missing call coincide"));
                }
                std::cmp::Ordering::Less => x += 1,
                std::cmp::Ordering::Greater => y += 1,
            }
        }
        for (k, list) in [c, m].into_iter().enumerate() {
            starts[k].push(total[k]);
            row[k].fill(0);
            let mut n_sparse = 0u32;
            for &i in list {
                let i = i as usize;
                if dense_at(k, i) {
                    let r = rank[k][i] as usize;
                    row[k][r >> 6] |= 1 << (r & 63);
                } else {
                    n_sparse += 1;
                    runs.push(i as u64, b);
                }
            }
            total[k] = total[k]
                .checked_add(n_sparse)
                .ok_or(bad("too many sparse calls"))?;
            runs.push_bits(&row[k], n_dense[k] as usize);
        }
        starts[2].push(total[2]);
        if !fields.is_empty() {
            let base = car.start[h] as usize;
            let mut n_dv = 0u32;
            for (j, &i) in c.iter().enumerate() {
                let dense = dense_at(0, i as usize);
                n_dv += dense as u32;
                for (f, &(_, vals)) in fields.iter().enumerate() {
                    let dst = if dense {
                        &mut dense_v[f]
                    } else {
                        &mut sparse_v[f]
                    };
                    dst.push(vals[base + j]);
                }
            }
            total[2] = total[2]
                .checked_add(n_dv)
                .ok_or(bad("too many dense calls"))?;
        }
    }
    let off = buf.len();
    write_hap_index(&mut buf, &starts, total);
    sec[SEC_HI] = (off, buf.len() - off);
    let off = buf.len();
    push_words(&mut buf, &runs.words);
    sec[SEC_HR] = (off, buf.len() - off);
    let off = buf.len();
    write_fields(&mut buf, ploidy, &is_float, &sparse_v, &dense_v);
    sec[SEC_FIELDS] = (off, buf.len() - off);
    Ok(seal(buf, sec, n_haps, snp, indel, 0, n_sb, n_dense))
}

/// Write `hap_index`: the totals and widths, then one record of
/// `starts[0][h], starts[1][h], starts[2][h]` per hap (see the module doc).
/// A column is as wide as its total, so an all-ones entry is never below it.
fn write_hap_index(buf: &mut Vec<u8>, starts: &[Vec<u32>; 3], total: [u32; 3]) {
    let width = total.map(|t| (32 - t.leading_zeros()) as u8);
    for t in total {
        push_u32(buf, t);
    }
    buf.extend_from_slice(&width);
    buf.push(0);
    let mut w = BitWriter::default();
    for h in 0..starts[0].len() {
        for (col, &wk) in starts.iter().zip(&width) {
            w.push(col[h] as u64, wk as usize);
        }
    }
    push_words(buf, &w.words);
}

/// Write the `fields` section from each field's sparse and dense carrier
/// values, already in hap-major order.
fn write_fields(
    buf: &mut Vec<u8>,
    ploidy: u32,
    is_float: &[bool],
    sparse: &[Vec<u32>],
    dense: &[Vec<u32>],
) {
    if is_float.is_empty() {
        return;
    }
    push_u32(buf, is_float.len() as u32);
    push_u32(buf, ploidy);
    for ((&is_float, sparse), dense) in is_float.iter().zip(sparse).zip(dense) {
        let ints = || sparse.iter().chain(dense.iter()).map(|&v| v as i32);
        let (has_missing, min) = if is_float {
            (false, 0i32)
        } else {
            let miss = ints().any(|v| v == i32::MIN);
            (miss, ints().filter(|&v| v != i32::MIN).min().unwrap_or(0))
        };
        let code = |v: u32| -> u32 {
            if is_float {
                v
            } else if has_missing && v as i32 == i32::MIN {
                0
            } else {
                (v as i32 as i64 - min as i64) as u32 + has_missing as u32
            }
        };
        buf.push(is_float as u8);
        buf.push(has_missing as u8);
        buf.extend_from_slice(&[0; 2]);
        buf.extend_from_slice(&min.to_le_bytes());
        let sc: Vec<u32> = sparse.iter().map(|&v| code(v)).collect();
        let dc: Vec<u32> = dense.iter().map(|&v| code(v)).collect();
        write_packed(buf, &pack_for(&sc));
        write_packed(buf, &pack_for(&dc));
    }
}

// --------------------------------------------------------------------- reader

/// Zero-copy view over one encoded chunk.
#[derive(Debug, Clone, Copy)]
pub struct ChunkView<'a> {
    bytes: &'a [u8],
    sections: [(u32, u32); 5],
    n_haps: u32,
    n_snp: u32,
    n_indel: u32,
    max_del: u32,
    cont_reach: u32,
    n_dense: [u32; 2],
    b_idx: u8,
    st: SiteTable<'a>,
    hap_idx: HapIndex<'a>,
    /// The hap dictionary, for chunks that set [`FLAG_HAP_DICT`] (whose
    /// `hap_index` / `hap_runs` sections hold it; `hap_idx` is unused).
    dict: Option<DictView<'a>>,
    /// FORMAT fields stored in the `fields` section (0 if it is empty).
    n_fmt: u32,
}

/// `sc_start`, `sm_start`, `dv_start`: the three prefix-sum columns of
/// `hap_index`, by index.
const SC: usize = 0;
const SM: usize = 1;
const DV: usize = 2;

/// Zero-copy view of the `hap_index` section: one record per hap holding
/// its entry of each prefix-sum column; entry `n_haps` (the total) comes
/// from the section head. Parse checked the record bits fit the section.
#[derive(Debug, Clone, Copy)]
struct HapIndex<'a> {
    words: &'a [u8],
    n_haps: u32,
    tot: [u32; 3],
    width: [u8; 3],
    /// Bit offset of each column's entry in a record.
    at: [u8; 3],
    /// Record width in bits.
    stride: usize,
}

impl HapIndex<'_> {
    /// Entry `h` (`<= n_haps`) of column `k`. Never panics: bits past the
    /// section (impossible after parse) read as 0.
    #[inline]
    fn get(&self, k: usize, h: u32) -> u32 {
        if h >= self.n_haps {
            return self.tot[k];
        }
        let width = self.width[k] as usize;
        if width == 0 {
            return 0;
        }
        let bit = h as usize * self.stride + self.at[k] as usize;
        let (w, off) = (bit >> 6, bit & 63);
        let mut v = word_at(self.words, w) >> off;
        if off + width > 64 {
            v |= word_at(self.words, w + 1) << (64 - off);
        }
        (v & low_mask(width)) as u32
    }

    /// Hap `h`'s entries `h` and `h + 1` of column `k`.
    #[inline]
    fn span(&self, k: usize, h: u32) -> (u32, u32) {
        (self.get(k, h), self.get(k, h + 1))
    }
}

/// One FORMAT field's columns in a chunk.
#[derive(Debug, Clone, Copy)]
struct FieldCol<'a> {
    is_float: bool,
    has_missing: bool,
    min: i32,
    sparse: PackedView<'a>,
    dense: PackedView<'a>,
}

/// Parsed `fields` section of one chunk: locates every carrier call's
/// FORMAT values. Build once per chunk with [`ChunkView::format_cols`].
#[derive(Debug, Clone)]
pub struct FormatCols<'a> {
    /// `hap_index`: `sc_start` / `dv_start` locate hap `h`'s sparse / dense
    /// values.
    idx: HapIndex<'a>,
    /// Length of every field's `dense` column (all equal).
    n_dense: u32,
    cols: Vec<FieldCol<'a>>,
}

/// `len` bits starting at bit `bit0` of an LSB-first bitstream; bits past
/// `len` read as unset.
#[derive(Debug, Clone, Copy)]
struct BitRow<'a> {
    bits: &'a [u8],
    bit0: usize,
    len: usize,
}

impl BitRow<'_> {
    #[inline]
    fn get(&self, r: usize) -> bool {
        r < self.len && bit_at(self.bits, self.bit0 + r)
    }

    /// Set bits in `[0, r)`.
    fn count_below(&self, r: usize) -> u32 {
        popcount_range(self.bits, self.bit0, self.bit0 + r.min(self.len))
    }
}

/// One haplotype's run in a chunk, validated by [`ChunkView::hap_run`]:
/// its sparse site-index lists and dense rows, per [`CallKind`].
#[derive(Debug, Clone, Copy)]
pub struct HapRun<'a> {
    hap: u32,
    body: RunBody<'a>,
}

#[derive(Debug, Clone, Copy)]
enum RunBody<'a> {
    Legacy {
        /// Sparse carrier / missing site indices (`len` = `n_sparse_c` /
        /// `n_sparse_m`).
        sparse: [PackedView<'a>; 2],
        rows: [BitRow<'a>; 2],
    },
    /// The hap's pattern ids are read from the dictionary on demand.
    Dict(DictView<'a>),
}

/// A legacy hap run's sparse lists and dense rows, for probing.
#[derive(Clone, Copy)]
pub struct LegacyProbe<'a> {
    sparse: [PackedView<'a>; 2],
    rows: [BitRow<'a>; 2],
}

impl LegacyProbe<'_> {
    /// [`ChunkView::run_has_trusted`] on a run whose sparse lists were
    /// validated in full: a dense row bit, or a galloping search from
    /// `cursor`.
    #[inline]
    pub fn has_trusted(
        &self,
        kind: CallKind,
        idx: u32,
        slot: Option<u32>,
        cursor: &mut u32,
    ) -> bool {
        let k = kind as usize;
        if let Some(r) = slot {
            return self.rows[k].get(r as usize);
        }
        let sp = self.sparse[k];
        let n = sp.len;
        let mut lo = (*cursor).min(n);
        // Gallop: grow `hi` until `sp[hi] >= idx` (or the end), keeping every
        // entry before `lo` below `idx`.
        let mut step = 1u32;
        let mut hi = lo;
        while hi < n && sp.get(hi) < idx {
            lo = hi + 1;
            hi = lo.saturating_add(step);
            step = step.saturating_mul(2);
        }
        let mut hi = hi.min(n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if sp.get(mid) < idx {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        *cursor = lo;
        lo < n && sp.get(lo) == idx
    }
}

impl HapRun<'_> {
    /// Block-local hap this run belongs to.
    pub fn hap(&self) -> u32 {
        self.hap
    }

    /// The legacy run's sparse lists (tests only; panics on a dictionary run).
    #[cfg(test)]
    fn sparse(&self) -> [PackedView<'_>; 2] {
        match &self.body {
            RunBody::Legacy { sparse, .. } => *sparse,
            RunBody::Dict(_) => panic!("dictionary run"),
        }
    }

    /// The legacy run's dense rows (tests only; panics on a dictionary run).
    #[cfg(test)]
    fn rows(&self) -> [BitRow<'_>; 2] {
        match &self.body {
            RunBody::Legacy { rows, .. } => *rows,
            RunBody::Dict(_) => panic!("dictionary run"),
        }
    }
}

impl FormatCols<'_> {
    pub fn n_fields(&self) -> u32 {
        self.cols.len() as u32
    }

    /// Whether field `f` holds staged f32 (else staged i32).
    pub fn is_float(&self, f: u32) -> bool {
        self.cols[f as usize].is_float
    }

    /// Check `run`'s dense value slice (lazy, per hap: [`ChunkView::parse`]
    /// never reads `dv_start` entries): `dv_start[h + 1] - dv_start[h]`
    /// must be the number of set bits of its dense carrier row, inside the
    /// `dense` columns. Reads the hap's dense row (O(`n_dense_c` / 64)
    /// words). Its sparse values `sc_start[h]..sc_start[h + 1]` are inside
    /// the `sparse` columns already ([`ChunkView::hap_run`] bounds them by
    /// the `sc_start` total, which parse matched to the column length).
    /// After this, every [`CallLoc`] the run yields addresses a stored value.
    pub fn check_run(&self, run: &HapRun) -> Result<(), ChunkError> {
        let h = run.hap;
        // Dictionary chunks have no FORMAT fields, hence no `FormatCols`.
        let RunBody::Legacy { rows, .. } = &run.body else {
            return Err(ChunkError::Corrupt("fields"));
        };
        let ok = h < self.idx.n_haps && {
            let (d0, d1) = self.idx.span(DV, h);
            let n_dense = rows[0].count_below(rows[0].len);
            d0.checked_add(n_dense) == Some(d1) && d1 <= self.n_dense
        };
        ok.then_some(()).ok_or(ChunkError::Corrupt("fields"))
    }

    /// Staged value of field `f` for the call of `hap` at `loc` (from
    /// [`ChunkView::run_calls_at`] with [`CallKind::Carrier`]): f32 as f64,
    /// or i32 as f64 (`i32::MIN` = missing). `None` if `f`, `hap` or `loc`
    /// is out of range (never for a `loc` of a run that passed
    /// [`FormatCols::check_run`]).
    pub fn value(&self, f: u32, hap: u32, loc: CallLoc) -> Option<f64> {
        let c = self.cols.get(f as usize)?;
        let (kc, col, k) = match loc {
            CallLoc::Sparse(k) => (SC, &c.sparse, k),
            CallLoc::Dense(k) => (DV, &c.dense, k),
        };
        if hap >= self.idx.n_haps {
            return None;
        }
        let (s0, s1) = self.idx.span(kc, hap);
        let i = s0.checked_add(k)?;
        let code = (i < s1 && i < col.len).then(|| col.get(i))?;
        Some(if c.is_float {
            f32::from_bits(code) as f64
        } else if c.has_missing && code == 0 {
            i32::MIN as f64
        } else {
            (code.wrapping_sub(c.has_missing as u32) as i32).wrapping_add(c.min) as f64
        })
    }
}

impl<'a> ChunkView<'a> {
    /// Address of the viewed bytes (identity check in reader tests).
    #[cfg(test)]
    pub(crate) fn bytes_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }
}

impl<'a> ChunkView<'a> {
    /// Parse and structurally validate a chunk. Corrupt or truncated bytes
    /// give `Err`, never a panic.
    ///
    /// Validation here is O(1) or O(sites), never O(haps): the header, every
    /// section's bounds, the site table and sub-index, the `hap_index` head
    /// (its totals, which must match the exact `hap_runs` size and the
    /// FORMAT column lengths) and size, and the `fields` column headers.
    /// Hap runs and `hap_index` records are **not** read: each hap is
    /// validated when it is read
    /// ([`ChunkView::hap_run`], [`FormatCols::check_run`]), so reading one
    /// hap faults in O(1) pages of hap data. A corrupt run of hap `h` is
    /// therefore reported (as `Err`) only by reads of `h` (or a neighbour
    /// sharing a bad index entry); reads of other haps of the chunk still
    /// succeed.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ChunkError> {
        Self::parse_impl(bytes, true)
    }

    /// [`Self::parse`] without its O(sites) checks (dense flag counts and
    /// sub-index ranks), which dominate its cost; every O(1) check stays.
    /// Only for bytes that already passed [`Self::parse`] and cannot have
    /// changed since (the reader's committed, append-only mmap). On other
    /// bytes a read may give wrong calls or a bounds-check panic, never
    /// undefined behaviour.
    pub fn parse_prevalidated(bytes: &'a [u8]) -> Result<Self, ChunkError> {
        Self::parse_impl(bytes, false)
    }

    fn parse_impl(bytes: &'a [u8], check_ranks: bool) -> Result<Self, ChunkError> {
        if bytes.len() < HEADER_LEN {
            return Err(ChunkError::TooShort);
        }
        if bytes[0..4] != MAGIC {
            return Err(ChunkError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != VERSION {
            return Err(ChunkError::BadVersion(version));
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let unknown = flags & REQUIRED_FLAGS_MASK & !KNOWN_REQUIRED_FLAGS;
        if unknown != 0 {
            return Err(ChunkError::UnknownFlags(unknown));
        }
        // Trailing extension bytes are allowed only under an optional flag.
        let has_ext = flags & !REQUIRED_FLAGS_MASK != 0;
        let [
            n_haps,
            n_snp,
            n_indel,
            max_del,
            cont_reach,
            n_sb,
            n_dc,
            n_dm,
        ] = std::array::from_fn(|i| rd_u32(bytes, 8 + 4 * i));

        let mut sections = [(0u32, 0u32); 5];
        let mut at = HEADER_LEN;
        for (i, s) in sections.iter_mut().enumerate() {
            let (off, len) = (rd_u32(bytes, 40 + 8 * i), rd_u32(bytes, 44 + 8 * i));
            let err = ChunkError::Section(SECTION_NAMES[i]);
            if off as usize != at || len % 8 != 0 {
                return Err(err);
            }
            at = at.checked_add(len as usize).ok_or(err.clone())?;
            if at > bytes.len() {
                return Err(err);
            }
            *s = (off, len);
        }
        if at != bytes.len() && !(has_ext && (bytes.len() - at).is_multiple_of(8)) {
            return Err(ChunkError::Section("fields"));
        }
        // Parse only the sections this build knows.
        let bytes = &bytes[..at];
        let range = |i: usize| {
            let (off, len) = (sections[i].0 as usize, sections[i].1 as usize);
            off..off + len
        };

        let n = n_snp
            .checked_add(n_indel)
            .ok_or(ChunkError::Corrupt("header"))?;
        let b_idx = site_index_width(n) as u8;
        let is_dict = flags & FLAG_HAP_DICT != 0;
        // A dictionary chunk has no FORMAT fields.
        if is_dict && sections[SEC_FIELDS].1 != 0 {
            return Err(ChunkError::Corrupt("header"));
        }
        // In a dictionary chunk the two words hold the dictionary's scalars.
        let head = DictHead { c: n_dc, m: n_dm };
        let n_dense = if is_dict { [0, 0] } else { [n_dc, n_dm] };
        let st = SiteTable::parse(
            bytes,
            range(SEC_ST),
            range(SEC_SUB),
            n_snp,
            n_indel,
            n_sb,
            n_dense,
            check_ranks,
        )?;

        if is_dict {
            let dict = DictView::parse(
                head,
                &bytes[range(SEC_HI)],
                &bytes[range(SEC_HR)],
                n,
                n_haps,
            )?;
            return Ok(ChunkView {
                bytes,
                sections,
                n_haps,
                n_snp,
                n_indel,
                max_del,
                cont_reach,
                n_dense,
                b_idx,
                st,
                hap_idx: HapIndex {
                    words: &[],
                    n_haps,
                    tot: [0; 3],
                    width: [0; 3],
                    at: [0; 3],
                    stride: 0,
                },
                dict: Some(dict),
                n_fmt: 0,
            });
        }

        // hap_index: head (totals, widths) and exact size here; entries
        // are checked per hap.
        let err = ChunkError::Corrupt("hap_index");
        let idx = &bytes[range(SEC_HI)];
        if idx.len() < 16 {
            return Err(err);
        }
        let tot = [rd_u32(idx, 0), rd_u32(idx, 4), rd_u32(idx, 8)];
        let width = [idx[12], idx[13], idx[14]];
        if idx[15] != 0 || width.iter().any(|&w| w > 32) {
            return Err(err);
        }
        let stride = width.iter().map(|&w| w as usize).sum::<usize>();
        if (16 + (n_haps as usize * stride).div_ceil(64) * 8) != idx.len() {
            return Err(err);
        }
        let hap_idx = HapIndex {
            words: &idx[16..],
            n_haps,
            tot,
            width,
            at: [0, width[0], width[0] + width[1]],
            stride,
        };
        // hap_runs holds exactly every hap's run: O(1) against the totals.
        let run_bits = (tot[SC] as u128 + tot[SM] as u128) * b_idx as u128
            + n_haps as u128 * (n_dc as u128 + n_dm as u128);
        if run_bits.div_ceil(64) * 8 != sections[SEC_HR].1 as u128 {
            return Err(ChunkError::Corrupt("hap_runs"));
        }

        let mut v = ChunkView {
            bytes,
            sections,
            n_haps,
            n_snp,
            n_indel,
            max_del,
            cont_reach,
            n_dense,
            b_idx,
            st,
            hap_idx,
            dict: None,
            n_fmt: 0,
        };
        match v.parse_fields()? {
            Some(cols) => v.n_fmt = cols.n_fields(),
            // `dv_start` is all zeros without FORMAT fields.
            None if tot[DV] != 0 || width[DV] != 0 => return Err(err),
            None => {}
        }
        Ok(v)
    }

    /// Validate and index the `fields` section (`None` if empty): the
    /// section head and every column header, whose lengths must match the
    /// `sc_start` / `dv_start` totals. O(n_fields); `dv_start` entries are
    /// checked per hap by [`FormatCols::check_run`].
    fn parse_fields(&self) -> Result<Option<FormatCols<'a>>, ChunkError> {
        let (off, len) = (
            self.sections[SEC_FIELDS].0 as usize,
            self.sections[SEC_FIELDS].1 as usize,
        );
        if len == 0 {
            return Ok(None);
        }
        let what = "fields";
        let err = ChunkError::Corrupt(what);
        let mut cur = Cursor {
            bytes: &self.bytes[..off + len],
            at: off,
            what,
        };
        let head = cur.words(1)?;
        let (n_fields, ploidy) = (rd_u32(head, 0), rd_u32(head, 4));
        if n_fields == 0 || ploidy == 0 || !self.n_haps.is_multiple_of(ploidy) {
            return Err(err);
        }
        // Each field takes at least 8 + 2 * 16 bytes: bounds n_fields before
        // allocating.
        if n_fields as usize > len / 40 {
            return Err(err);
        }
        let mut cols = Vec::with_capacity(n_fields as usize);
        // Every field has one value per sparse / dense carrier call.
        let (n_sparse, n_dense) = (self.hap_idx.tot[SC], self.hap_idx.tot[DV]);
        for _ in 0..n_fields {
            let h = cur.words(1)?;
            let (kind, has_missing) = (h[0], h[1]);
            if kind > 1 || has_missing > 1 || h[2..4] != [0, 0] || (kind == 1 && has_missing == 1) {
                return Err(err);
            }
            let min = i32::from_le_bytes(h[4..8].try_into().unwrap());
            let sparse = cur.packed(Some(n_sparse))?;
            let dense = cur.packed(Some(n_dense))?;
            cols.push(FieldCol {
                is_float: kind == 1,
                has_missing: has_missing == 1,
                min,
                sparse,
                dense,
            });
        }
        cur.finish()?;
        Ok(Some(FormatCols {
            idx: self.hap_idx,
            n_dense,
            cols,
        }))
    }

    /// How this chunk stores its haplotypes' calls.
    pub fn hap_coding(&self) -> HapCoding {
        self.dict.map_or(HapCoding::Legacy, |d| HapCoding::Dict {
            log2_s: d.log2_s(),
        })
    }

    /// Number of FORMAT fields stored in this chunk.
    pub fn n_format_fields(&self) -> u32 {
        self.n_fmt
    }

    /// The chunk's FORMAT columns (`None` if it stores none). Re-reads the
    /// column headers: hot paths should hold one [`FormatCols`]. Before
    /// reading a hap's values, check its run with [`FormatCols::check_run`].
    pub fn format_cols(&self) -> Result<Option<FormatCols<'a>>, ChunkError> {
        self.parse_fields()
    }

    /// Staged value of FORMAT field `f` for `hap`'s carrier call at `loc`;
    /// see [`FormatCols::value`]. Re-indexes the section on every call:
    /// hot paths should hold one [`FormatCols`]. `None` if the chunk has
    /// no FORMAT fields or the address is out of range (does not check
    /// the run's `dv_start` entries; see [`FormatCols::check_run`]).
    pub fn format_value(&self, f: u32, hap: u32, loc: CallLoc) -> Option<f64> {
        self.format_cols().ok()??.value(f, hap, loc)
    }

    pub fn n_haps(&self) -> u32 {
        self.n_haps
    }

    /// Whether the haplotypes' calls are stored as a window pattern
    /// dictionary ([`FLAG_HAP_DICT`]) instead of per-hap runs.
    pub fn is_hap_dict(&self) -> bool {
        self.dict.is_some()
    }

    pub fn n_sites(&self, c: Class) -> u32 {
        match c {
            Class::Snp => self.n_snp,
            Class::Indel => self.n_indel,
        }
    }

    fn n_total(&self) -> u32 {
        self.n_snp + self.n_indel
    }

    /// Largest `del_len` among non-continuation rows.
    pub fn max_del(&self) -> u32 {
        self.max_del
    }

    /// Global site-index range of class `c`.
    pub fn class_range(&self, c: Class) -> Range<u32> {
        self.st.class_range(c)
    }

    /// Site-index range (in the chunk's global site space, decision 5) whose
    /// rows may overlap `[qs_off, qe_off)`: every site with
    /// `[pos, pos + 1 + del_len)` overlapping the query is inside it,
    /// including continuation rows (whose `pos` is `cont_start`). The range
    /// may also hold non-overlapping rows; exact filtering is the caller's
    /// job (decision 9). Uses the sub-index; indels add a `max_del`
    /// lookback (SNP rows have `del_len` 0 and no continuation rows, so a
    /// SNP range starts at the first site with `pos_off >= qs_off`).
    pub fn candidate_range(&self, c: Class, qs_off: u32, qe_off: u32) -> Range<u32> {
        self.candidate_range_cur(c, qs_off, qe_off, &mut SbCursor::default())
    }

    /// [`Self::candidate_range`], also pointing `cur` at the sub-block of
    /// the range's first row when that is known for free, so decoding the
    /// range in order (or [`Self::run_calls_seeded`] from a copy of `cur`)
    /// starts without a sub-block lookup.
    pub fn candidate_range_cur(
        &self,
        c: Class,
        qs_off: u32,
        qe_off: u32,
        cur: &mut SbCursor,
    ) -> Range<u32> {
        let cr = self.class_range(c);
        if qe_off <= qs_off {
            return cr.start..cr.start;
        }
        let lo = match c {
            Class::Snp => self.st.first_ge_cur(c, qs_off, cur),
            // Continuation rows (pos_off 0) may reach the query.
            Class::Indel if qs_off < self.cont_reach => cr.start,
            Class::Indel => self
                .st
                .first_ge_cur(c, qs_off.saturating_sub(self.max_del), cur),
        };
        let hi = self.st.first_ge(c, qe_off).max(lo);
        lo..hi
    }

    /// Site-table row `idx` (global site index). Panics if out of range.
    pub fn site(&self, idx: u32) -> SiteOut {
        assert!(idx < self.n_total(), "site {idx} out of range");
        self.st.row(idx)
    }

    /// [`Self::site`] through a sub-block cursor: decoding rows in
    /// ascending order with one `cur` skips most sub-block lookups. Any
    /// `cur` gives the same answer, only slower if it is from elsewhere.
    #[inline]
    pub fn site_at(&self, idx: u32, cur: &mut SbCursor) -> SiteOut {
        assert!(idx < self.n_total(), "site {idx} out of range");
        self.st.row_at(idx, cur)
    }

    /// Chunk-relative byte ranges a read of `hap` over `[qs_off, qe_off)`
    /// (tile offsets, as [`Self::candidate_range`]) touches before it knows
    /// the exact sites, pushed to `out`: the sub-index, the class heads and
    /// the records of the sub-blocks the region covers, and `hap`'s
    /// `hap_index` entries (a dictionary chunk: its offset table and the
    /// blocks of the windows covering those sites). Reads only sections
    /// that a parse already touched plus the dictionary table. For prefetch
    /// planning; see [`Self::run_span`] for the hap's run.
    pub fn prefetch_spans(&self, hap: u32, qs_off: u32, qe_off: u32, out: &mut Vec<Range<usize>>) {
        let base = self.bytes.as_ptr() as usize;
        let sec = |i: usize| {
            self.sections[i].0 as usize..(self.sections[i].0 + self.sections[i].1) as usize
        };
        out.push(sec(SEC_SUB));
        let mut sites: Option<(u32, u32)> = None;
        let mut recs = Vec::new();
        for c in [Class::Snp, Class::Indel] {
            let lo_off = match c {
                Class::Snp => qs_off,
                Class::Indel if qs_off < self.cont_reach => 0,
                Class::Indel => qs_off.saturating_sub(self.max_del),
            };
            let r = self.st.coarse_range(c, lo_off, qe_off);
            self.st.record_spans(c, r.clone(), &mut recs);
            if !r.is_empty() {
                sites =
                    Some(sites.map_or((r.start, r.end), |(a, z)| (a.min(r.start), z.max(r.end))));
            }
        }
        out.extend(recs.into_iter().map(|r| r.start - base..r.end - base));
        if let Some(d) = &self.dict {
            let hi = sec(SEC_HI);
            out.push(hi);
            if let Some((lo, hi_end)) = sites {
                let (a, b) = (lo >> d.log2_s(), (hi_end - 1) >> d.log2_s());
                if let Some(w) = d.win_span(a, b) {
                    let o = sec(SEC_HR).start;
                    out.push(o + w.start..o + w.end);
                }
            }
        } else {
            // Head (totals, widths) and `hap`'s record and the next one.
            let o = sec(SEC_HI).start;
            let st = self.hap_idx.stride;
            out.push(o..o + 16);
            out.push(
                o + 16 + hap as usize * st / 8..o + 16 + ((hap as usize + 2) * st).div_ceil(8) + 8,
            );
        }
    }

    /// Chunk-relative byte range of `hap`'s run in `hap_runs` (legacy
    /// chunks; `None` for a dictionary chunk or a bad index entry). Reads
    /// `hap`'s `hap_index` record.
    pub fn run_span(&self, hap: u32) -> Option<Range<usize>> {
        if self.dict.is_some() || hap >= self.n_haps {
            return None;
        }
        let (mut first, mut n_sparse) = ([0u32; 2], [0u32; 2]);
        for k in [SC, SM] {
            let (s0, s1) = self.hap_idx.span(k, hap);
            if s1 < s0 {
                return None;
            }
            (first[k], n_sparse[k]) = (s0, s1 - s0);
        }
        let (b, [dc, dm]) = (self.b_idx as u128, self.n_dense.map(|d| d as u128));
        let start = (first[0] as u128 + first[1] as u128) * b + hap as u128 * (dc + dm);
        let end = start + (n_sparse[0] as u128 + n_sparse[1] as u128) * b + dc + dm;
        let o = self.sections[SEC_HR].0 as u128;
        let len = self.sections[SEC_HR].1 as u128;
        let (a, z) = (o + start / 8, (o + end.div_ceil(8)).min(o + len));
        Some(a as usize..z as usize)
    }

    /// The dictionary of a hap-dictionary chunk, `None` for a legacy chunk.
    pub fn dict_view(&self) -> Option<&DictView<'a>> {
        self.dict.as_ref()
    }

    /// Validate and locate `hap`'s run: its `hap_index` entries are in
    /// order and at most the totals, its sparse counts are at most
    /// `n_sites`, and the run lies inside `hap_runs`. Reads O(1) bytes (its
    /// `hap_index` record and the next one, adjacent); a dense row is
    /// exactly `n_dense` bits, so a set bit always names a real dense site.
    /// `Err` for any inconsistency, and for `hap >= n_haps`.
    pub fn hap_run(&self, hap: u32) -> Result<HapRun<'a>, ChunkError> {
        let err = ChunkError::Corrupt("hap_runs");
        if hap >= self.n_haps {
            return Err(err);
        }
        if let Some(d) = self.dict {
            return Ok(HapRun {
                hap,
                body: RunBody::Dict(d),
            });
        }
        let n = self.n_total();
        // In bounds: parse checked the hap_index holds n_haps records (span of
        // the last hap ends at the stored total).
        let mut first = [0u32; 2];
        let mut n_sparse = [0u32; 2];
        for k in [SC, SM] {
            let (s0, s1) = self.hap_idx.span(k, hap);
            if s1 < s0 || s1 > self.hap_idx.tot[k] || s1 - s0 > n {
                return Err(err);
            }
            (first[k], n_sparse[k]) = (s0, s1 - s0);
        }
        let (b, [dc, dm]) = (self.b_idx as u128, self.n_dense.map(|d| d as u128));
        let start = (first[0] as u128 + first[1] as u128) * b + hap as u128 * (dc + dm);
        let end = start + (n_sparse[0] as u128 + n_sparse[1] as u128) * b + dc + dm;
        let (off, len) = (
            self.sections[SEC_HR].0 as usize,
            self.sections[SEC_HR].1 as usize,
        );
        if end > len as u128 * 8 {
            return Err(err);
        }
        let words = &self.bytes[off..off + len];
        let mut at = start as usize;
        let mut sparse = [None, None];
        let mut rows = [BitRow {
            bits: words,
            bit0: 0,
            len: 0,
        }; 2];
        for k in 0..2 {
            sparse[k] = PackedView::from_bits(0, self.b_idx, n_sparse[k], words, at);
            at += n_sparse[k] as usize * self.b_idx as usize;
            rows[k] = BitRow {
                bits: words,
                bit0: at,
                len: self.n_dense[k] as usize,
            };
            at += self.n_dense[k] as usize;
        }
        let [Some(sc), Some(sm)] = sparse else {
            return Err(err);
        };
        Ok(HapRun {
            hap,
            body: RunBody::Legacy {
                sparse: [sc, sm],
                rows,
            },
        })
    }

    /// Call `f` with every global site index in `range` at which `hap` has a
    /// `kind` call, in ascending order. Validates the hap's run first
    /// ([`ChunkView::hap_run`]).
    pub fn hap_calls(
        &self,
        hap: u32,
        range: Range<u32>,
        kind: CallKind,
        f: impl FnMut(u32),
    ) -> Result<(), ChunkError> {
        let run = self.hap_run(hap)?;
        self.run_calls(&run, range, kind, f)
    }

    /// [`ChunkView::hap_calls`], also giving each call's [`CallLoc`] (the
    /// position of its FORMAT values).
    pub fn hap_calls_at(
        &self,
        hap: u32,
        range: Range<u32>,
        kind: CallKind,
        f: impl FnMut(u32, CallLoc),
    ) -> Result<(), ChunkError> {
        let run = self.hap_run(hap)?;
        self.run_calls_at(&run, range, kind, f)
    }

    /// Call `f` with every global site index in `range` at which `run`'s hap
    /// has a `kind` call, in ascending order, with its [`CallLoc`]: binary
    /// search of the hap's sparse list merged with a slice of its dense row.
    /// `run` must come from this chunk's [`ChunkView::hap_run`].
    ///
    /// Validates the part of the sparse list it reads (lazily, per hap, at
    /// no extra pass): every entry in the slice must be strictly ascending,
    /// inside `range`, and name a site routed sparse for `kind`. `Err` (after
    /// `f` has seen the calls before the bad entry) if not.
    pub fn run_calls_at(
        &self,
        run: &HapRun<'a>,
        range: Range<u32>,
        kind: CallKind,
        f: impl FnMut(u32, CallLoc),
    ) -> Result<(), ChunkError> {
        self.run_calls_impl::<true>(run, range, kind, SbCursor::default(), f)
    }

    /// [`Self::run_calls_at`] (`LOC = true`) or [`Self::run_calls`]
    /// (`LOC = false`, every dense call's loc is `CallLoc::Dense(0)`),
    /// starting its dense-rank lookup from `seed` (a copy of the cursor
    /// [`Self::candidate_range_cur`] set). Any seed gives the same calls.
    pub fn run_calls_seeded<const LOC: bool>(
        &self,
        run: &HapRun<'a>,
        range: Range<u32>,
        kind: CallKind,
        seed: SbCursor,
        f: impl FnMut(u32, CallLoc),
    ) -> Result<(), ChunkError> {
        self.run_calls_impl::<LOC>(run, range, kind, seed, f)
    }

    /// [`ChunkView::run_calls_at`] without the [`CallLoc`]: skips the
    /// popcount that locates the hap's first dense call in its row, which
    /// only FORMAT reads need.
    pub fn run_calls(
        &self,
        run: &HapRun<'a>,
        range: Range<u32>,
        kind: CallKind,
        mut f: impl FnMut(u32),
    ) -> Result<(), ChunkError> {
        self.run_calls_impl::<false>(run, range, kind, SbCursor::default(), |i, _| f(i))
    }

    /// Where site `idx`'s `kind` calls are stored: `Some(rank)`, the bit of
    /// every hap's dense row, if the site is dense-routed for `kind`; `None`
    /// if they are in the haps' sparse lists. Hap-independent, so a caller
    /// probing many haps at one site computes it once ([`Self::run_has`]).
    /// Panics if `idx` is out of range.
    pub fn dense_slot(&self, kind: CallKind, idx: u32) -> Option<u32> {
        self.dense_slot_at(kind, idx, &mut SbCursor::default())
    }

    /// [`Self::dense_slot`] through a sub-block cursor (see
    /// [`Self::site_at`]).
    #[inline]
    pub fn dense_slot_at(&self, kind: CallKind, idx: u32, cur: &mut SbCursor) -> Option<u32> {
        assert!(idx < self.n_total(), "site {idx} out of range");
        let k = kind as usize;
        // A dictionary chunk routes nothing dense (no flags are stored).
        if self.dict.is_some() {
            return None;
        }
        self.st
            .flags
            .get(k, idx as usize)
            .then(|| self.st.dense_rank_at(k, idx, cur))
    }

    /// Does `run`'s hap have a `kind` call at site `idx`? `slot` is
    /// [`Self::dense_slot`]`(kind, idx)`. `cursor` is the hap's position in
    /// its `kind` sparse list: start it at 0 and probe sites in ascending
    /// order, so the list is walked forward once, linearly.
    ///
    /// Validates every sparse entry it passes or lands on, as
    /// [`Self::run_calls`] does (strictly ascending, below `n_sites`,
    /// sparse-routed): `Err` if one is not. A probe can land on an entry
    /// above `idx` whose successor is corrupt; finish a hap with
    /// [`Self::run_has_finish`] to validate the rest of the list. A dense
    /// probe reads one bit of the run's row (in range by construction).
    #[inline]
    pub fn run_has(
        &self,
        run: &HapRun<'a>,
        kind: CallKind,
        idx: u32,
        slot: Option<u32>,
        cursor: &mut u32,
    ) -> Result<bool, ChunkError> {
        let k = kind as usize;
        let (sparse, rows) = match &run.body {
            RunBody::Legacy { sparse, rows } => (sparse, rows),
            RunBody::Dict(d) => return self.dict_has(d, run.hap, kind, idx, cursor),
        };
        if let Some(r) = slot {
            return Ok(rows[k].get(r as usize));
        }
        let sp = sparse[k];
        let (n, n_sites, flags) = (sp.len, self.n_total(), self.st.flags);
        let mut lo = (*cursor).min(n);
        // Walk forward, validating every entry passed or landed on (the
        // checks of `run_calls_impl`): strictly ascending, below `n_sites`,
        // sparse-routed. Entries before `cursor` were validated by earlier
        // probes, so `sp[lo - 1]` is a trusted lower bound.
        let mut prev = if lo > 0 { Some(sp.get(lo - 1)) } else { None };
        while lo < n {
            let v = sp.get(lo);
            if v >= n_sites || prev.is_some_and(|p| p >= v) || flags.get(k, v as usize) {
                *cursor = lo;
                return Err(ChunkError::Corrupt("hap_runs"));
            }
            if v >= idx {
                *cursor = lo;
                return Ok(v == idx);
            }
            prev = Some(v);
            lo += 1;
        }
        *cursor = lo;
        Ok(false)
    }

    /// Validate `run`'s `kind` sparse entries from `cursor` to the end of
    /// the list, as [`Self::run_has`] validates the entries it passes. Call
    /// after the last probe of a hap so a corrupt entry past the last
    /// landing point (which a probe may have skipped over) is an `Err`, not
    /// a silent miss.
    pub fn run_has_finish(
        &self,
        run: &HapRun<'a>,
        kind: CallKind,
        cursor: u32,
    ) -> Result<(), ChunkError> {
        if let RunBody::Dict(d) = &run.body {
            // The cursor is the number of windows validated so far.
            return (cursor..d.n_win()).try_for_each(|w| d.for_each_hap(w, run.hap, kind, |_| {}));
        }
        let mut cur = cursor;
        self.run_has(run, kind, u32::MAX, None, &mut cur)
            .map(|_| ())
    }

    /// [`Self::run_has`] on a dictionary run: validates and scans the one
    /// window holding `idx`; `cursor` becomes the number of windows passed.
    fn dict_has(
        &self,
        d: &DictView<'a>,
        hap: u32,
        kind: CallKind,
        idx: u32,
        cursor: &mut u32,
    ) -> Result<bool, ChunkError> {
        if idx >= self.n_total() {
            return Ok(false);
        }
        let (win, local) = (idx >> d.log2_s(), idx & ((1 << d.log2_s()) - 1));
        let mut found = false;
        d.for_each_hap(win, hap, kind, |i| found |= i == local)?;
        // Only a contiguous run of probed windows counts as validated.
        if win <= *cursor {
            *cursor = (*cursor).max(win + 1);
        }
        Ok(found)
    }

    /// [`Self::run_has`] for a run whose `kind` sparse list was already
    /// validated in full ([`Self::run_has_finish`] from cursor 0): a
    /// galloping search from `cursor`, no checks. Same cursor contract.
    #[inline]
    pub fn run_has_trusted(
        &self,
        run: &HapRun<'a>,
        kind: CallKind,
        idx: u32,
        slot: Option<u32>,
        cursor: &mut u32,
    ) -> bool {
        match &run.body {
            RunBody::Legacy { sparse, rows } => LegacyProbe {
                sparse: *sparse,
                rows: *rows,
            }
            .has_trusted(kind, idx, slot, cursor),
            // Validated in full by `run_has_finish`: errors cannot occur.
            RunBody::Dict(d) => self
                .dict_has(d, run.hap, kind, idx, cursor)
                .unwrap_or(false),
        }
    }

    /// The legacy run's lists as a small copyable probe, for a hot loop that
    /// would otherwise match on the run's coding at every probe. `None` for
    /// a dictionary run.
    #[inline]
    pub fn legacy_probe(run: &HapRun<'a>) -> Option<LegacyProbe<'a>> {
        match &run.body {
            RunBody::Legacy { sparse, rows } => Some(LegacyProbe {
                sparse: *sparse,
                rows: *rows,
            }),
            RunBody::Dict(_) => None,
        }
    }

    /// `LOC = false` passes `CallLoc::Dense(0)` for every dense call.
    #[inline]
    fn run_calls_impl<const LOC: bool>(
        &self,
        run: &HapRun<'a>,
        range: Range<u32>,
        kind: CallKind,
        mut seed: SbCursor,
        mut f: impl FnMut(u32, CallLoc),
    ) -> Result<(), ChunkError> {
        let n = self.n_total();
        let (a, b) = (range.start.min(n), range.end.min(n));
        if a >= b {
            return Ok(());
        }
        let k = kind as usize;
        let (sparse, row) = match &run.body {
            RunBody::Legacy { sparse, rows } => (sparse[k], rows[k]),
            RunBody::Dict(d) => {
                let s = d.log2_s();
                for win in (a >> s)..=((b - 1) >> s) {
                    let base = win << s;
                    d.for_each_hap(win, run.hap, kind, |i| {
                        let g = base + i;
                        if (a..b).contains(&g) {
                            f(g, CallLoc::Sparse(0));
                        }
                    })?;
                }
                return Ok(());
            }
        };
        let (mut si, se) = (sparse.lower_bound(a), sparse.lower_bound(b));
        let rank = self.st.dense_rank_at(k, a, &mut seed);
        let mut dense = DenseIter::<LOC>::new(self.st.flags, k, row, a as usize, b as usize, rank);
        let mut d = dense.next();
        // Lowest site index the next sparse entry may hold.
        let mut lo = a;
        loop {
            let s = (si < se).then(|| sparse.get(si));
            match (s, d) {
                (None, None) => return Ok(()),
                (Some(x), Some((y, r))) if y < x => {
                    f(y, CallLoc::Dense(r));
                    d = dense.next();
                }
                (Some(x), _) => {
                    // A well-formed list is strictly ascending, so the
                    // lower_bound slice lies in [a, b), and it names only
                    // sites routed sparse for `kind`.
                    if x < lo || x >= b || self.st.flags.get(k, x as usize) {
                        return Err(ChunkError::Corrupt("hap_runs"));
                    }
                    lo = x + 1;
                    f(x, CallLoc::Sparse(si));
                    si += 1;
                }
                (None, Some((y, r))) => {
                    f(y, CallLoc::Dense(r));
                    d = dense.next();
                }
            }
        }
    }
}

/// Iterates the dense-flagged sites in `[a, end)` whose bit is set in a
/// haplotype's dense row, tracking dense rank as it goes. With `LOC`, also
/// the index of each call among the row's set bits; without, that index is
/// always 0 (and the popcount that finds the first one is skipped).
struct DenseIter<'a, const LOC: bool> {
    flags: Flags<'a>,
    /// Call kind of `flags` (0 = carrier, 1 = missing).
    kind: usize,
    row: BitRow<'a>,
    w: usize,
    cur: u64,
    end: usize,
    rank: usize,
    /// Set bits of `row` before `rank`, once the first call is found
    /// (counted then, so a range with no call never pays for it).
    nth: Option<u32>,
}

impl<'a, const LOC: bool> DenseIter<'a, LOC> {
    fn new(
        flags: Flags<'a>,
        kind: usize,
        row: BitRow<'a>,
        a: usize,
        end: usize,
        rank: u32,
    ) -> Self {
        let mut it = DenseIter {
            flags,
            kind,
            row,
            w: a >> 6,
            cur: 0,
            end,
            rank: rank as usize,
            nth: None,
        };
        it.cur = it.load(it.w) & (!0u64 << (a & 63));
        it
    }

    #[inline]
    fn load(&self, w: usize) -> u64 {
        if w * 64 >= self.end {
            return 0;
        }
        self.flags.word(self.kind, w) & low_mask(self.end - w * 64)
    }
}

impl<const LOC: bool> Iterator for DenseIter<'_, LOC> {
    /// (site index, index of the call among the row's set bits)
    type Item = (u32, u32);

    fn next(&mut self) -> Option<(u32, u32)> {
        loop {
            while self.cur == 0 {
                self.w += 1;
                if self.w * 64 >= self.end {
                    return None;
                }
                self.cur = self.load(self.w);
            }
            let t = self.cur.trailing_zeros() as usize;
            self.cur &= self.cur - 1;
            let r = self.rank;
            self.rank += 1;
            if self.row.get(r) {
                if !LOC {
                    return Some(((self.w * 64 + t) as u32, 0));
                }
                let k = self.nth.unwrap_or_else(|| self.row.count_below(r));
                self.nth = Some(k + 1);
                return Some(((self.w * 64 + t) as u32, k));
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use proptest::prelude::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            // splitmix64
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn site(pos_off: u32, del_len: u32, carriers: Vec<u32>, missing: Vec<u32>) -> SiteIn {
        SiteIn {
            pos_off,
            key: 1,
            cont_start: None,
            del_len,
            carriers,
            missing,
            dup: 0,
        }
    }

    /// FORMAT values of one chunk being encoded by `reference_encode_chunk`,
    /// split like the carriers.
    struct FormatAcc<'c> {
        fields: &'c [FormatIn],
        /// Per field, per hap: sparse carrier values in sparse-list order.
        sparse: Vec<Vec<Vec<u32>>>,
        /// Per field, per hap: dense carrier values in dense-rank order.
        dense: Vec<Vec<Vec<u32>>>,
    }

    impl<'c> FormatAcc<'c> {
        fn new(c: &'c ChunkIn, n_sites: usize) -> Self {
            let n_haps = c.n_haps as usize;
            let ploidy = c.ploidy as usize;
            if !c.format.is_empty() {
                assert!(
                    ploidy > 0 && n_haps.is_multiple_of(ploidy),
                    "ploidy {ploidy} must divide n_haps {n_haps}"
                );
            }
            for (f, fi) in c.format.iter().enumerate() {
                assert_eq!(
                    fi.values.len(),
                    n_sites,
                    "format field {f}: values must have one row per site"
                );
            }
            FormatAcc {
                fields: &c.format,
                sparse: c.format.iter().map(|_| vec![Vec::new(); n_haps]).collect(),
                dense: c.format.iter().map(|_| vec![Vec::new(); n_haps]).collect(),
            }
        }

        /// Hap `h`'s dense carrier values (calls), per field; 0 without fields.
        fn n_dense_values(&self, h: usize) -> u32 {
            self.dense.first().map_or(0, |d| d[h].len() as u32)
        }

        /// Site `i`'s carrier values; `dense` iff the site is carrier-dense.
        fn push_site(&mut self, i: usize, carriers: &[u32], dense: bool) {
            for (f, fi) in self.fields.iter().enumerate() {
                let vals = &fi.values[i];
                assert_eq!(
                    vals.len(),
                    carriers.len(),
                    "format field {f} site {i}: values must be parallel to carriers"
                );
                let dst = if dense {
                    &mut self.dense[f]
                } else {
                    &mut self.sparse[f]
                };
                for (&h, &v) in carriers.iter().zip(vals) {
                    dst[h as usize].push(v);
                }
            }
        }

        fn write(self, buf: &mut Vec<u8>, ploidy: u32) {
            let flat = |v: &Vec<Vec<Vec<u32>>>| -> Vec<Vec<u32>> {
                v.iter()
                    .map(|f| f.iter().flatten().copied().collect())
                    .collect()
            };
            write_fields(
                buf,
                ploidy,
                &self.fields.iter().map(|f| f.is_float).collect::<Vec<_>>(),
                &flat(&self.sparse),
                &flat(&self.dense),
            );
        }
    }

    /// The pre-round-2 `encode_chunk` (one `Vec` per hap), kept as the
    /// reference the production encoders must match byte for byte.
    #[allow(clippy::needless_range_loop)]
    fn reference_encode_chunk(c: &ChunkIn) -> Vec<u8> {
        let n_snp = u32::try_from(c.snp.len()).expect("too many SNP sites");
        let n_indel = u32::try_from(c.indel.len()).expect("too many indel sites");
        let n = n_snp.checked_add(n_indel).expect("too many sites") as usize;
        let n_haps = c.n_haps as usize;
        let b = site_index_width(n as u32) as u8;
        validate_class(&c.snp, c.n_haps, "snp");
        validate_class(&c.indel, c.n_haps, "indel");
        assert!(
            c.snp
                .iter()
                .all(|s| s.del_len == 0 && s.cont_start.is_none()),
            "SNP rows must have del_len 0 and no continuation"
        );
        let sites = || c.snp.iter().chain(&c.indel);

        // Route every (site, kind) and build the dense flag bitsets.
        let mut flags = [vec![0u64; n.div_ceil(64)], vec![0u64; n.div_ceil(64)]];
        let mut n_dense = [0u32; 2];
        for (i, s) in sites().enumerate() {
            for (k, x) in [s.carriers.len(), s.missing.len()].into_iter().enumerate() {
                if route_dense(x as u32, n as u32, c.n_haps) {
                    flags[k][i >> 6] |= 1 << (i & 63);
                    n_dense[k] += 1;
                }
            }
        }

        // Distribute calls into per-hap sparse lists and dense rows (the
        // original, one Vec per hap).
        let row_words = n_dense.map(|d| d.div_ceil(64) as usize);
        let mut sparse: [Vec<Vec<u32>>; 2] = [vec![Vec::new(); n_haps], vec![Vec::new(); n_haps]];
        let mut rows = [
            vec![0u64; n_haps * row_words[0]],
            vec![0u64; n_haps * row_words[1]],
        ];
        let mut rank = [0usize; 2];
        let mut fmt = FormatAcc::new(c, n);
        for (i, s) in sites().enumerate() {
            for (k, set) in [&s.carriers, &s.missing].into_iter().enumerate() {
                let dense = (flags[k][i >> 6] >> (i & 63)) & 1 == 1;
                if dense {
                    let r = rank[k];
                    for &h in set {
                        rows[k][h as usize * row_words[k] + (r >> 6)] |= 1 << (r & 63);
                    }
                    rank[k] += 1;
                } else {
                    for &h in set {
                        sparse[k][h as usize].push(i as u32);
                    }
                }
                if k == 0 {
                    fmt.push_site(i, set, dense);
                }
            }
        }

        let mut buf = vec![0u8; HEADER_LEN];
        let mut sec = [(0usize, 0usize); 5];

        // site_subidx (sub-index columns, then the dense flags)
        let off = buf.len();
        let n_sb = n_subblocks(&c.snp, &c.indel);
        write_subidx(&mut buf, &c.snp, &c.indel, &flags, n_dense, n_sb);
        sec[SEC_SUB] = (off, buf.len() - off);

        // site_table
        let off = buf.len();
        write_site_table(&mut buf, &c.snp, &c.indel, None);
        sec[SEC_ST] = (off, buf.len() - off);

        // hap_index + hap_runs
        let mut starts = [
            Vec::with_capacity(n_haps),
            Vec::with_capacity(n_haps),
            Vec::with_capacity(n_haps),
        ];
        let mut total = [0u32; 3];
        let mut runs = BitWriter::default();
        for h in 0..n_haps {
            for k in 0..2 {
                starts[k].push(total[k]);
                total[k] = total[k]
                    .checked_add(sparse[k][h].len() as u32)
                    .expect("too many sparse calls");
                for &i in &sparse[k][h] {
                    runs.push(i as u64, b as usize);
                }
                runs.push_bits(
                    &rows[k][h * row_words[k]..(h + 1) * row_words[k]],
                    n_dense[k] as usize,
                );
            }
            starts[2].push(total[2]);
            total[2] = total[2]
                .checked_add(fmt.n_dense_values(h))
                .expect("too many dense calls");
        }
        let off = buf.len();
        write_hap_index(&mut buf, &starts, total);
        sec[SEC_HI] = (off, buf.len() - off);
        let off = buf.len();
        push_words(&mut buf, &runs.words);
        sec[SEC_HR] = (off, buf.len() - off);

        // fields
        let off = buf.len();
        fmt.write(&mut buf, c.ploidy);
        sec[SEC_FIELDS] = (off, buf.len() - off);

        seal(buf, sec, c.n_haps, &c.snp, &c.indel, 0, n_sb, n_dense)
    }

    /// `c` hap-major: site metadata only, CSR calls, per-field carrier values.
    fn hap_major(c: &ChunkIn) -> (Vec<SiteIn>, Vec<SiteIn>, HapCalls, HapCalls, Vec<Vec<u32>>) {
        let n_haps = c.n_haps as usize;
        let sites: Vec<&SiteIn> = c.snp.iter().chain(&c.indel).collect();
        let mut car = HapCalls::default();
        let mut mis = HapCalls::default();
        let mut vals = vec![Vec::new(); c.format.len()];
        for h in 0..n_haps {
            car.start.push(car.site.len() as u32);
            mis.start.push(mis.site.len() as u32);
            for (i, s) in sites.iter().enumerate() {
                if let Ok(j) = s.carriers.binary_search(&(h as u32)) {
                    car.site.push(i as u32);
                    for (f, fi) in c.format.iter().enumerate() {
                        vals[f].push(fi.values[i][j]);
                    }
                }
                if s.missing.binary_search(&(h as u32)).is_ok() {
                    mis.site.push(i as u32);
                }
            }
        }
        car.start.push(car.site.len() as u32);
        mis.start.push(mis.site.len() as u32);
        let bare = |v: &[SiteIn]| -> Vec<SiteIn> {
            v.iter()
                .map(|s| SiteIn {
                    carriers: vec![],
                    missing: vec![],
                    ..s.clone()
                })
                .collect()
        };
        (bare(&c.snp), bare(&c.indel), car, mis, vals)
    }

    fn assert_hap_major_identical(c: &ChunkIn) {
        let (snp, indel, car, mis, vals) = hap_major(c);
        let fields: Vec<(bool, &[u32])> = c
            .format
            .iter()
            .zip(&vals)
            .map(|(f, v)| (f.is_float, v.as_slice()))
            .collect();
        let got = encode_hap_major(
            &snp,
            &indel,
            c.n_haps,
            c.ploidy,
            &car,
            &mis,
            &fields,
            HapCoding::Legacy,
        )
        .unwrap();
        assert_eq!(got, encode_chunk_with(c, HapCoding::Legacy));
        assert_eq!(got, reference_encode_chunk(c));
    }

    proptest::proptest! {
        /// The hap-major encoder is byte-identical to `encode_chunk`, with and
        /// without FORMAT fields (sparse and dense routes, missing calls,
        /// continuation rows, empty haps).
        #[test]
        fn hap_major_matches_encode_chunk(
            seed in proptest::prelude::any::<u64>(),
            n_haps in 1u32..400,
            n_snp in 0usize..60,
            n_indel in 0usize..60,
            fields in proptest::prelude::any::<bool>(),
        ) {
            assert_hap_major_identical(&if fields {
                gen_chunk_with_fields(seed, n_haps, n_snp, n_indel)
            } else {
                gen_chunk(seed, n_haps, n_snp, n_indel)
            });
        }
    }

    /// Golden pin of the hot chunk bytes, independent of the `write_*`
    /// helpers that `reference_encode_chunk` shares with production: a CRC32
    /// over the legacy `encode_chunk_with` of fixed generator seeds, with and without FORMAT
    /// fields. A change here is a hot format change.
    #[test]
    fn encode_chunk_golden_crc() {
        let mut h = crc32fast::Hasher::new();
        for seed in 0..12u64 {
            let (n_haps, n_snp, n_indel) =
                (1 + 37 * seed as u32, 5 * seed as usize, 3 * seed as usize);
            for c in [
                gen_chunk(seed, n_haps, n_snp, n_indel),
                gen_chunk_with_fields(seed, n_haps, n_snp, n_indel),
            ] {
                let b = encode_chunk_with(&c, HapCoding::Legacy);
                h.update(&(b.len() as u64).to_le_bytes());
                h.update(&b);
            }
        }
        assert_eq!(h.finalize(), 261377473, "hot chunk bytes changed");
    }

    #[test]
    fn hap_major_edge_shapes() {
        for (n_haps, n_snp, n_indel) in [
            (0, 0, 0),
            (0, 3, 2),
            (1, 0, 0),
            (2, 0, 5),
            (2, 5, 0),
            (64, 40, 40),
        ] {
            assert_hap_major_identical(&gen_chunk(3, n_haps, n_snp, n_indel));
            assert_hap_major_identical(&gen_chunk_with_fields(3, n_haps, n_snp, n_indel));
        }
    }

    #[test]
    fn hap_major_rejects_overlapping_calls() {
        let c = gen_chunk(1, 4, 3, 0);
        let (snp, indel, mut car, mut mis, _) = hap_major(&c);
        // Hap 0 carries and misses site 0.
        car.site.insert(0, 0);
        for st in car.start.iter_mut().skip(1) {
            *st += 1;
        }
        mis.site.insert(0, 0);
        for st in mis.start.iter_mut().skip(1) {
            *st += 1;
        }
        assert!(
            encode_hap_major(
                &snp,
                &indel,
                4,
                c.ploidy,
                &car,
                &mis,
                &[],
                HapCoding::Legacy
            )
            .is_err()
        );
    }

    /// Malformed CSR input is an Err, never a panic (cold H decode feeds this
    /// from stored bytes).
    #[test]
    fn hap_major_rejects_bad_csr() {
        let c = gen_chunk_with_fields(5, 4, 6, 3);
        let (snp, indel, car, mis, vals) = hap_major(&c);
        let fields: Vec<(bool, &[u32])> = c
            .format
            .iter()
            .zip(&vals)
            .map(|(f, v)| (f.is_float, v.as_slice()))
            .collect();
        let enc = |car: &HapCalls, fields: &[(bool, &[u32])]| {
            encode_hap_major(
                &snp,
                &indel,
                4,
                c.ploidy,
                car,
                &mis,
                fields,
                HapCoding::Legacy,
            )
        };
        assert!(enc(&car, &fields).is_ok());
        assert!(!car.site.is_empty(), "generator gave no carriers");
        let mut v = car.start.clone();
        v[4] += 1; // past site.len()
        assert!(
            enc(
                &HapCalls {
                    start: v,
                    site: car.site.clone()
                },
                &fields
            )
            .is_err()
        );
        let mut v = car.start.clone();
        v[0] = 1; // not starting at 0
        assert!(
            enc(
                &HapCalls {
                    start: v,
                    site: car.site.clone()
                },
                &fields
            )
            .is_err()
        );
        let mut s = car.site.clone();
        s[0] = 9; // n = 9 sites, so out of range
        assert!(
            enc(
                &HapCalls {
                    start: car.start.clone(),
                    site: s
                },
                &fields
            )
            .is_err()
        );
        let h = (0..4)
            .find(|&h| car.of(h).len() >= 2)
            .expect("generator gave no hap with 2 carriers");
        let mut s = car.site.clone();
        s.swap(car.start[h] as usize, car.start[h] as usize + 1); // descending
        let unsorted = HapCalls {
            start: car.start.clone(),
            site: s,
        };
        assert!(enc(&unsorted, &fields).is_err());
        let short: Vec<(bool, &[u32])> = fields.iter().map(|&(f, v)| (f, &v[1..])).collect();
        assert!(enc(&car, &short).is_err());
    }

    /// [`gen_chunk`] with all three FORMAT fields (int, float, wide int).
    pub(crate) fn gen_chunk_with_fields(
        seed: u64,
        n_haps: u32,
        n_snp: usize,
        n_indel: usize,
    ) -> ChunkIn {
        let mut c = gen_chunk(seed, n_haps, n_snp, n_indel);
        c.format = gen_format(&mut Rng(seed), &c.snp, &c.indel, c.ploidy, 3);
        c
    }

    /// Random chunk: disjoint carrier/missing sets at a mix of densities so
    /// both routes occur; indel class starts with continuation rows.
    pub(crate) fn gen_chunk(seed: u64, n_haps: u32, n_snp: usize, n_indel: usize) -> ChunkIn {
        let ploidy = if n_haps.is_multiple_of(2) { 2 } else { 1 };
        gen_chunk_ploidy(seed, n_haps, ploidy, n_snp, n_indel)
    }

    /// [`gen_chunk`] with `ploidy` haps per sample (must divide `n_haps`).
    fn gen_chunk_ploidy(
        seed: u64,
        n_haps: u32,
        ploidy: u32,
        n_snp: usize,
        n_indel: usize,
    ) -> ChunkIn {
        let mut r = Rng(seed);
        let class = |n: usize, indel: bool, r: &mut Rng| -> Vec<SiteIn> {
            let n_cont = if indel { r.below(3) as usize } else { 0 };
            let mut pos = 0u32;
            (0..n)
                .map(|i| {
                    let cont = i < n_cont;
                    let (cont_start, del_len) = if cont {
                        let cs = 1 + r.below(5000) as i32;
                        (Some(-cs), cs as u32 + r.below(100_000) as u32)
                    } else if indel && r.below(3) == 0 {
                        (None, r.below(60_000) as u32)
                    } else {
                        (None, 0)
                    };
                    if !cont && r.below(8) != 0 {
                        pos += r.below(6000) as u32;
                    }
                    let [pc, pm] =
                        [[0, 0], [5, 2], [50, 10], [95, 3], [0, 40]][r.below(5) as usize];
                    let (mut carriers, mut missing) = (vec![], vec![]);
                    for h in 0..n_haps {
                        let x = r.below(100);
                        if x < pc {
                            carriers.push(h);
                        } else if x < pc + pm {
                            missing.push(h);
                        }
                    }
                    SiteIn {
                        pos_off: if cont { 0 } else { pos },
                        key: if indel {
                            r.next() as u32
                        } else {
                            r.below(4) as u32
                        },
                        cont_start,
                        del_len,
                        carriers,
                        missing,
                        dup: r.below(3) as u32 * (r.below(4) == 0) as u32,
                    }
                })
                .collect()
        };
        let snp = class(n_snp, false, &mut r);
        let indel = class(n_indel, true, &mut r);
        let n_fields = r.below(3) as usize;
        let format = gen_format(&mut r, &snp, &indel, ploidy, n_fields);
        ChunkIn {
            n_haps,
            ploidy,
            snp,
            indel,
            format,
        }
    }

    /// Staged value of (field, site, sample): ints with some missing
    /// (`i32::MIN`), floats with some NaN; the same for both haps of a sample.
    fn staged(seed: u64, f: usize, is_float: bool, site: usize, sample: u32) -> u32 {
        let mut r = Rng(seed ^ ((f as u64) << 48) ^ ((site as u64) << 20) ^ sample as u64);
        let x = r.below(1000);
        match (is_float, x) {
            (false, 0..50) => i32::MIN as u32,
            (false, _) => (x as i32 - 300 + if f == 2 { 100_000 } else { 0 }) as u32,
            (true, 0..50) => f32::NAN.to_bits(),
            (true, _) => (x as f32 / 7.0).to_bits(),
        }
    }

    fn gen_format(
        r: &mut Rng,
        snp: &[SiteIn],
        indel: &[SiteIn],
        ploidy: u32,
        n_fields: usize,
    ) -> Vec<FormatIn> {
        let seed = r.next();
        (0..n_fields)
            .map(|f| {
                let is_float = f == 1;
                FormatIn {
                    is_float,
                    values: snp
                        .iter()
                        .chain(indel)
                        .enumerate()
                        .map(|(i, s)| {
                            s.carriers
                                .iter()
                                .map(|&h| staged(seed, f, is_float, i, h / ploidy))
                                .collect()
                        })
                        .collect(),
                }
            })
            .collect()
    }

    fn all_sites(c: &ChunkIn) -> Vec<(&SiteIn, Class)> {
        c.snp
            .iter()
            .map(|s| (s, Class::Snp))
            .chain(c.indel.iter().map(|s| (s, Class::Indel)))
            .collect()
    }

    fn calls(v: &ChunkView, hap: u32, r: Range<u32>, kind: CallKind) -> Vec<u32> {
        let mut out = vec![];
        v.hap_calls(hap, r, kind, |i| out.push(i)).unwrap();
        out
    }

    fn expected_calls(c: &ChunkIn, hap: u32, r: Range<u32>, kind: CallKind) -> Vec<u32> {
        all_sites(c)
            .iter()
            .enumerate()
            .filter(|(i, (s, _))| {
                r.contains(&(*i as u32))
                    && match kind {
                        CallKind::Carrier => &s.carriers,
                        CallKind::Missing => &s.missing,
                    }
                    .contains(&hap)
            })
            .map(|(i, _)| i as u32)
            .collect()
    }

    fn check_roundtrip(c: &ChunkIn, v: &ChunkView, r: &mut Rng) {
        let sites = all_sites(c);
        let n = sites.len() as u32;
        assert_eq!(v.n_sites(Class::Snp), c.snp.len() as u32);
        assert_eq!(v.n_sites(Class::Indel), c.indel.len() as u32);
        let max_del = sites
            .iter()
            .filter(|(s, _)| s.cont_start.is_none())
            .map(|(s, _)| s.del_len)
            .max()
            .unwrap_or(0);
        assert_eq!(v.max_del(), max_del);
        for (i, (s, class)) in sites.iter().enumerate() {
            let cont = s.cont_start.is_some();
            let want = SiteOut {
                pos_off: s.pos_off,
                key: s.key,
                cont_start: s.cont_start,
                del_len: s.del_len,
                class: *class,
                n_carrier: if cont { 0 } else { s.carriers.len() as u32 },
                n_missing: if cont { 0 } else { s.missing.len() as u32 },
                dup: s.dup,
            };
            assert_eq!(v.site(i as u32), want, "site {i}");
        }
        // A shared sub-block cursor gives the same rows and dense slots in
        // ascending, descending and random order.
        let mut cur = SbCursor::default();
        let order: Vec<u32> = (0..n)
            .chain((0..n).rev())
            .chain((0..n).map(|_| r.below(n as u64) as u32))
            .collect();
        for &i in &order {
            assert_eq!(v.site_at(i, &mut cur), v.site(i), "cursor site {i}");
            for kind in [CallKind::Carrier, CallKind::Missing] {
                assert_eq!(
                    v.dense_slot_at(kind, i, &mut cur),
                    v.dense_slot(kind, i),
                    "cursor slot {i}"
                );
            }
        }
        // A cursor seeded by candidate_range_cur decodes its range exactly.
        for _ in 0..8 {
            let p = r.below(1 << 21) as u32;
            let q = p + r.below(1 << 16) as u32 + 1;
            for class in [Class::Snp, Class::Indel] {
                let mut cur = SbCursor::default();
                for i in v.candidate_range_cur(class, p, q, &mut cur) {
                    assert_eq!(v.site_at(i, &mut cur), v.site(i), "seeded site {i}");
                }
            }
        }
        assert_eq!(v.n_format_fields(), c.format.len() as u32);
        for hap in 0..c.n_haps {
            // FORMAT: every carrier call reads back its own value.
            let mut got = vec![];
            v.hap_calls_at(hap, 0..n, CallKind::Carrier, |i, loc| {
                let vals: Vec<u64> = (0..c.format.len() as u32)
                    .map(|f| v.format_value(f, hap, loc).unwrap().to_bits())
                    .collect();
                got.push((i, vals));
            })
            .unwrap();
            let want: Vec<(u32, Vec<u64>)> = sites
                .iter()
                .enumerate()
                .filter_map(|(i, (s, _))| {
                    let j = s.carriers.iter().position(|&h| h == hap)?;
                    let vals = c
                        .format
                        .iter()
                        .map(|fi| staged_f64(fi.is_float, fi.values[i][j]).to_bits())
                        .collect();
                    Some((i as u32, vals))
                })
                .collect();
            assert_eq!(got, want, "hap {hap} format values");
            for kind in [CallKind::Carrier, CallKind::Missing] {
                assert_eq!(
                    calls(v, hap, 0..n, kind),
                    expected_calls(c, hap, 0..n, kind)
                );
                let (a, b) = (r.below(n as u64 + 1) as u32, r.below(n as u64 + 1) as u32);
                let sub = a.min(b)..a.max(b);
                assert_eq!(
                    calls(v, hap, sub.clone(), kind),
                    expected_calls(c, hap, sub, kind)
                );
            }
        }
    }

    fn staged_f64(is_float: bool, bits: u32) -> f64 {
        if is_float {
            f32::from_bits(bits) as f64
        } else {
            bits as i32 as f64
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn chunk_roundtrip(
            seed in any::<u64>(),
            n_haps in 1u32..=64,
            n_snp in 0usize..=200,
            n_indel in 0usize..=200,
        ) {
            let c = gen_chunk(seed, n_haps, n_snp, n_indel);
            let bytes = encode_chunk(&c);
            let v = ChunkView::parse(&bytes).unwrap();
            check_roundtrip(&c, &v, &mut Rng(seed ^ 1));
        }

        /// Wider blocks (65..=300 haps: multi-word dense rows, wider index
        /// records) at ploidy 1 to 4; fewer, smaller cases to bound runtime.
        #[test]
        fn chunk_roundtrip_wide(
            seed in any::<u64>(),
            n_samples in 17u32..=75,
            ploidy in 1u32..=4,
            n_snp in 0usize..=60,
            n_indel in 0usize..=60,
        ) {
            let n_haps = n_samples * ploidy;
            prop_assume!((65..=300).contains(&n_haps));
            let c = gen_chunk_ploidy(seed, n_haps, ploidy, n_snp, n_indel);
            let bytes = encode_chunk(&c);
            let v = ChunkView::parse(&bytes).unwrap();
            check_roundtrip(&c, &v, &mut Rng(seed ^ 1));
        }

        #[test]
        fn candidate_range_covers_overlaps(
            seed in any::<u64>(),
            n_snp in 0usize..=200,
            n_indel in 0usize..=200,
            qs in 0u32..1_300_000,
            qlen in 0u32..200_000,
        ) {
            let c = gen_chunk(seed, 4, n_snp, n_indel);
            let bytes = encode_chunk(&c);
            let v = ChunkView::parse(&bytes).unwrap();
            let qe = qs + qlen;
            for (class, off, sites) in [(Class::Snp, 0, &c.snp), (Class::Indel, c.snp.len(), &c.indel)] {
                let r = v.candidate_range(class, qs, qe);
                let cr = v.class_range(class);
                prop_assert!(cr.start <= r.start && r.end <= cr.end && r.start <= r.end);
                for (j, s) in sites.iter().enumerate() {
                    let start = s.cont_start.map_or(s.pos_off as i64, |x| x as i64);
                    let overlaps = start < qe as i64 && start + 1 + s.del_len as i64 > qs as i64;
                    if overlaps {
                        prop_assert!(r.contains(&((off + j) as u32)), "site {} {:?} not in {:?}", off + j, s.pos_off, r);
                    }
                }
            }
        }

        #[test]
        fn parse_never_panics_on_corruption(
            seed in any::<u64>(),
            flips in proptest::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..4),
        ) {
            let c = gen_chunk(seed, 8, 20, 20);
            let mut bytes = encode_chunk_with(&c, HapCoding::Legacy);
            for (i, b) in flips {
                let i = i.index(bytes.len());
                bytes[i] ^= b | 1;
            }
            // Whatever parses must also be safe to query, and a hap whose run
            // (and FORMAT slice) validates resolves every call's values.
            if let Ok(v) = ChunkView::parse(&bytes) {
                let n = v.n_sites(Class::Snp) + v.n_sites(Class::Indel);
                let cols = v.format_cols();
                for hap in 0..v.n_haps() {
                    let Ok(run) = v.hap_run(hap) else { continue };
                    let checked = match &cols {
                        Ok(Some(c)) => c.check_run(&run).is_ok(),
                        _ => false,
                    };
                    for kind in [CallKind::Carrier, CallKind::Missing] {
                        for r in [0..n, n / 3..n / 2] {
                            let mut out = vec![];
                            let mut unresolved = 0;
                            // `Err` for a corrupt sparse list; the calls
                            // before it must still be in range.
                            let _ = v.run_calls_at(&run, r.clone(), kind, |i, loc| {
                                out.push(i);
                                if let (Ok(Some(c)), CallKind::Carrier) = (&cols, kind) {
                                    for f in 0..c.n_fields() {
                                        unresolved += c.value(f, hap, loc).is_none() as u32;
                                    }
                                }
                            });
                            prop_assert!(!checked || unresolved == 0, "hap {} unresolved {}", hap, unresolved);
                            for i in out {
                                prop_assert!(r.contains(&i), "{} outside {:?}", i, r);
                                let _ = v.site(i);
                            }
                        }
                    }
                }
                for class in [Class::Snp, Class::Indel] {
                    let r = v.candidate_range(class, 1000, 50_000);
                    let cr = v.class_range(class);
                    prop_assert!(cr.start <= r.start && r.end <= cr.end);
                }
            }
        }
    }

    /// `run_calls` (no [`CallLoc`]; skips the dense-rank popcount) yields
    /// exactly the sites `run_calls_at` does.
    #[test]
    fn run_has_matches_membership() {
        // Probing an ascending random subset of sites (both routes, both
        // kinds) with one forward cursor gives exact membership.
        for seed in 0..24u64 {
            let c = gen_chunk(seed, 41, 120, 90);
            let bytes = encode_chunk_with(&c, HapCoding::Legacy);
            let v = ChunkView::parse(&bytes).unwrap();
            let n = v.n_sites(Class::Snp) + v.n_sites(Class::Indel);
            let mut r = Rng(seed ^ 7);
            for hap in 0..c.n_haps {
                let run = v.hap_run(hap).unwrap();
                for kind in [CallKind::Carrier, CallKind::Missing] {
                    let want = expected_calls(&c, hap, 0..n, kind);
                    let keep = 1 + r.below(4);
                    let mut cur = 0u32;
                    for idx in (0..n).filter(|_| r.below(keep) == 0) {
                        let slot = v.dense_slot(kind, idx);
                        let got = v.run_has(&run, kind, idx, slot, &mut cur).unwrap();
                        assert_eq!(got, want.contains(&idx), "seed {seed} hap {hap} site {idx}");
                    }
                }
            }
        }
    }

    /// A sparse list made non-ascending (entry 1 raised past entry 2) is an
    /// `Err` from `run_has` once a probe passes it, as from `run_calls`;
    /// never a silent `Ok(false)` for the skipped entry. Also an entry
    /// naming a dense-routed site, and one past `n_sites`.
    #[test]
    fn run_has_validates_sparse_entries() {
        let mut tried = [0u32; 3];
        for seed in 0..40u64 {
            let c = gen_chunk(seed, 41, 120, 90);
            let good = encode_chunk_with(&c, HapCoding::Legacy);
            let v = ChunkView::parse(&good).unwrap();
            let n = v.n_sites(Class::Snp) + v.n_sites(Class::Indel);
            let (b, nd) = (v.b_idx as usize, (v.n_dense[0] + v.n_dense[1]) as usize);
            for h in 0..c.n_haps as usize {
                let run = v.hap_run(h as u32).unwrap();
                let sp = run.sparse()[0];
                if sp.len < 3 {
                    continue;
                }
                let e2 = sp.get(2);
                let dense = (0..n).find(|&i| v.dense_slot(CallKind::Carrier, i).is_some());
                let width_max = if b >= 32 { u32::MAX } else { (1u32 << b) - 1 };
                // (case, the value written to entry 1)
                let cases = [
                    (0, (e2 + 1 < n).then_some(e2 + 1)),
                    (1, dense.filter(|&d| d > sp.get(0) && d < e2)),
                    (2, (n <= width_max).then_some(n)),
                ];
                for (case, val) in cases {
                    let Some(val) = val else { continue };
                    let mut bad = good.clone();
                    let bit = (entry(&good, 0, h) + entry(&good, 1, h)) as usize * b + h * nd + b;
                    let at = v.sections[SEC_HR].0 as usize;
                    for j in 0..b {
                        let i = bit + j;
                        let m = 1u8 << (i % 8);
                        if (val >> j) & 1 == 1 {
                            bad[at + i / 8] |= m;
                        } else {
                            bad[at + i / 8] &= !m;
                        }
                    }
                    let bv = ChunkView::parse(&bad).unwrap();
                    let run = bv.hap_run(h as u32).unwrap();
                    assert_eq!(run.sparse()[0].get(1), val);
                    let mut cur = 0u32;
                    let res: Result<Vec<bool>, _> = (0..n)
                        .map(|i| {
                            let slot = bv.dense_slot(CallKind::Carrier, i);
                            bv.run_has(&run, CallKind::Carrier, i, slot, &mut cur)
                        })
                        .collect();
                    let res = res
                        .and_then(|r| bv.run_has_finish(&run, CallKind::Carrier, cur).map(|_| r));
                    assert!(res.is_err(), "seed {seed} hap {h} case {case}: {res:?}");
                    tried[case] += 1;
                }
            }
        }
        assert!(tried.iter().all(|&t| t > 0), "{tried:?}");
    }

    #[test]
    fn run_calls_matches_run_calls_at() {
        for seed in 0..16u64 {
            let c = gen_chunk_with_fields(seed, 37, 90, 70);
            let bytes = encode_chunk_with(&c, HapCoding::Legacy);
            let v = ChunkView::parse(&bytes).unwrap();
            let n = v.n_sites(Class::Snp) + v.n_sites(Class::Indel);
            let mut r = Rng(seed);
            for hap in 0..c.n_haps {
                let run = v.hap_run(hap).unwrap();
                for kind in [CallKind::Carrier, CallKind::Missing] {
                    let (a, b) = (r.below(n as u64 + 1) as u32, r.below(n as u64 + 1) as u32);
                    for range in [0..n, a.min(b)..a.max(b)] {
                        let (mut with, mut without) = (vec![], vec![]);
                        v.run_calls_at(&run, range.clone(), kind, |i, _| with.push(i))
                            .unwrap();
                        v.run_calls(&run, range.clone(), kind, |i| without.push(i))
                            .unwrap();
                        assert_eq!(with, without, "seed {seed} hap {hap} {range:?}");
                        // Seeded walks: from candidate_range_cur's cursor
                        // (over a random position window) and from a stale
                        // cursor of another position give the same calls.
                        let all: Vec<(u32, CallLoc)> = {
                            let mut o = vec![];
                            v.run_calls_at(&run, range.clone(), kind, |i, l| o.push((i, l)))
                                .unwrap();
                            o
                        };
                        let mut cur = SbCursor::default();
                        let p = r.below(1 << 20) as u32;
                        let _ = v.candidate_range_cur(Class::Indel, p, p + 1, &mut cur);
                        let _ = v.candidate_range_cur(Class::Snp, p / 2, p / 2 + 1, &mut cur);
                        let mut seeded = vec![];
                        v.run_calls_seeded::<true>(&run, range.clone(), kind, cur, |i, l| {
                            seeded.push((i, l))
                        })
                        .unwrap();
                        assert_eq!(seeded, all, "seeded, seed {seed} hap {hap} {range:?}");
                        assert_eq!(with, expected_calls(&c, hap, range, kind));
                    }
                }
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(96))]

        /// Each corruption class that is now detected is an `Err` for the
        /// haps it names (sibling of `parse_never_panics_on_corruption`,
        /// which only asserts safety): an index entry past its column's
        /// total or below its predecessor, a `dv_start` entry off by one,
        /// and a sparse list that is not strictly ascending. Other haps of
        /// the chunk still read exactly as before.
        #[test]
        fn detected_corruption_is_err(
            seed in any::<u64>(),
            n_haps in 2u32..=80,
            class in 0usize..5,
            pick in any::<prop::sample::Index>(),
        ) {
            let c = gen_chunk_with_fields(seed, n_haps, 50, 50);
            let good = encode_chunk_with(&c, HapCoding::Legacy);
            let v = ChunkView::parse(&good).unwrap();
            let want: Vec<_> = (0..n_haps).map(|h| read_hap(&v, h).unwrap()).collect();
            let (_, w, _, tot) = hap_index_layout(&good);
            // An interior entry h (1..n_haps): bounds haps h - 1 and h.
            let h = 1 + pick.index(n_haps as usize - 1);
            let mut bad = good.clone();
            let hit: Vec<u32> = match class {
                // Past the total (representable: widths are bits(total)).
                0 | 1 => {
                    let k = class;
                    prop_assume!(tot[k] as u64 + 1 < 1u64 << w[k]);
                    put_entry(&mut bad, k, h, tot[k] + 1);
                    vec![h as u32 - 1, h as u32]
                }
                // Below its predecessor: hap h - 1 ends before it starts.
                2 => {
                    let prev = entry(&good, 0, h - 1);
                    prop_assume!(prev > 0);
                    put_entry(&mut bad, 0, h, prev - 1);
                    vec![h as u32 - 1]
                }
                // dv_start off by one: hap h - 1's dense value count
                // disagrees with its dense row.
                3 => {
                    let d = entry(&good, 2, h);
                    prop_assume!((d as u64 + 1) < 1u64 << w[2]);
                    put_entry(&mut bad, 2, h, d + 1);
                    vec![h as u32 - 1]
                }
                // Hap h's second sparse carrier entry repeats its first.
                _ => {
                    let run = v.hap_run(h as u32).unwrap();
                    prop_assume!(run.sparse()[0].len >= 2);
                    let first = run.sparse()[0].get(0);
                    let (b, nd) = (v.b_idx as usize, (v.n_dense[0] + v.n_dense[1]) as usize);
                    let bit = (entry(&good, 0, h) + entry(&good, 1, h)) as usize * b + h * nd + b;
                    let at = v.sections[SEC_HR].0 as usize;
                    for j in 0..b {
                        let i = bit + j;
                        let m = 1u8 << (i % 8);
                        if (first >> j) & 1 == 1 {
                            bad[at + i / 8] |= m;
                        } else {
                            bad[at + i / 8] &= !m;
                        }
                    }
                    vec![h as u32]
                }
            };
            let bv = ChunkView::parse(&bad).unwrap();
            for hap in 0..n_haps {
                let got = read_hap(&bv, hap);
                if hit.contains(&hap) {
                    prop_assert!(got.is_err(), "class {} hap {}", class, hap);
                } else if !(class < 3 && hap + 1 == h as u32 || hap == h as u32) {
                    // (Haps sharing the corrupt entry may or may not read.)
                    prop_assert_eq!(got.unwrap(), want[hap as usize].clone(), "hap {}", hap);
                }
            }
        }
    }

    /// Review finding: the prefix sums are trusted, so a monotone shift of
    /// an interior `sc_start` / `sm_start` entry moves the boundary between
    /// two haps' runs. The hap that now over-reads sees the next hap's first
    /// entry, which breaks strict ascent: `Err`. The hap that now under-reads
    /// is silently truncated, which no per-hap check can see. Here there are
    /// no dense rows or calls of the other kind, so the runs are just the
    /// two sparse lists, back to back.
    #[test]
    fn monotone_index_shift() {
        for kind in [CallKind::Carrier, CallKind::Missing] {
            let k = kind as usize;
            let chunk = |calls: [&[u32]; 2]| {
                let snp = (0..12u32)
                    .map(|i| {
                        let on: Vec<u32> =
                            (0..2).filter(|&h| calls[h as usize].contains(&i)).collect();
                        match kind {
                            CallKind::Carrier => site(i * 10, 0, on, vec![]),
                            CallKind::Missing => site(i * 10, 0, vec![], on),
                        }
                    })
                    .collect();
                // 64 haps: one call is sparse (1 * b_idx < 64).
                encode_chunk_with(
                    &ChunkIn {
                        n_haps: 64,
                        ploidy: 2,
                        snp,
                        indel: vec![],
                        format: vec![],
                    },
                    HapCoding::Legacy,
                )
            };
            // Entry 1 up (2 -> 3): hap 0 over-reads hap 1's first call.
            let good = chunk([&[6, 9], &[2, 7]]);
            assert_eq!(ChunkView::parse(&good).unwrap().n_dense, [0, 0]);
            assert_eq!((entry(&good, k, 1), entry(&good, k, 2)), (2, 4));
            let mut bad = good.clone();
            put_entry(&mut bad, k, 1, 3);
            let bv = ChunkView::parse(&bad).unwrap();
            assert!(calls_r(&bv, 0, kind).is_err(), "{kind:?} up: hap 0");
            assert_eq!(
                calls_r(&bv, 1, kind).unwrap(),
                [7],
                "{kind:?} up: hap 1 truncated"
            );
            // Entry 1 down (3 -> 2): hap 1 over-reads hap 0's last call.
            let good = chunk([&[4, 6, 9], &[2, 7]]);
            assert_eq!((entry(&good, k, 1), entry(&good, k, 2)), (3, 5));
            let mut bad = good.clone();
            put_entry(&mut bad, k, 1, 2);
            let bv = ChunkView::parse(&bad).unwrap();
            assert_eq!(
                calls_r(&bv, 0, kind).unwrap(),
                [4, 6],
                "{kind:?} down: hap 0 truncated"
            );
            assert!(calls_r(&bv, 1, kind).is_err(), "{kind:?} down: hap 1");
            for h in 2..64 {
                assert_eq!(calls_r(&bv, h, kind).unwrap(), Vec::<u32>::new());
            }
        }
    }

    /// The one shift class that is never detected, exactly: raising an
    /// interior `sc_start[h]` by 1 drops hap `h`'s first sparse carrier call
    /// (and its FORMAT values) and reads everything else of hap `h`
    /// correctly. Every hap except `h - 1` and `h` is unaffected.
    #[test]
    fn sc_start_raise_truncates_exactly() {
        let mut n_case = 0;
        for seed in 0..24u64 {
            let c = gen_chunk_with_fields(seed, 24, 80, 80);
            let good = encode_chunk_with(&c, HapCoding::Legacy);
            let v = ChunkView::parse(&good).unwrap();
            let want: Vec<_> = (0..24).map(|h| read_hap(&v, h).unwrap()).collect();
            for h in 1..24usize {
                let cur = entry(&good, 0, h);
                let next = if h + 1 == 24 {
                    v.hap_idx.tot[0]
                } else {
                    entry(&good, 0, h + 1)
                };
                if cur >= next {
                    continue;
                }
                n_case += 1;
                let dropped = v.hap_run(h as u32).unwrap().sparse()[0].get(0);
                let mut bad = good.clone();
                put_entry(&mut bad, 0, h, cur + 1);
                let bv = ChunkView::parse(&bad).unwrap();
                let mut w = want[h].clone();
                let at = w
                    .iter()
                    .position(|(i, kd, _)| *i == dropped && *kd == 0)
                    .unwrap();
                w.remove(at);
                assert_eq!(read_hap(&bv, h as u32).unwrap(), w, "seed {seed} hap {h}");
                for o in (0..24).filter(|&o| o + 1 != h && o != h) {
                    assert_eq!(read_hap(&bv, o as u32).unwrap(), want[o]);
                }
            }
        }
        assert!(n_case > 100, "{n_case}");
    }

    #[test]
    fn chunk_mixed_routing() {
        let c = ChunkIn {
            n_haps: 64,
            ploidy: 2,
            format: vec![],
            snp: vec![
                site(10, 0, (0..60).collect(), vec![61]),
                site(20, 0, vec![7], vec![]),
                site(30, 0, vec![], vec![3]),
            ],
            indel: vec![],
        };
        let bytes = encode_chunk_with(&c, HapCoding::Legacy);
        let v = ChunkView::parse(&bytes).unwrap();
        // n_sites = 3 -> b_idx = 2: 60*2 > 64 dense, 1*2 sparse.
        assert!(v.st.flags.get(0, 0));
        assert!(!v.st.flags.get(0, 1));
        check_roundtrip(&c, &v, &mut Rng(0));
        assert_eq!(calls(&v, 7, 0..3, CallKind::Carrier), [0, 1]);
        assert_eq!(calls(&v, 61, 0..3, CallKind::Missing), [0]);
        assert_eq!(calls(&v, 63, 0..3, CallKind::Carrier), Vec::<u32>::new());
    }

    #[test]
    fn candidate_range_lookback() {
        let c = ChunkIn {
            n_haps: 4,
            ploidy: 2,
            format: vec![],
            snp: vec![
                site(50, 0, vec![0], vec![]),
                site(39_000, 0, vec![1], vec![]),
                site(40_000, 0, vec![1], vec![]),
                site(45_000, 0, vec![2], vec![]),
            ],
            indel: vec![
                site(30, 0, vec![0], vec![]),
                site(100, 50_000, vec![1], vec![]),
                site(30_000, 0, vec![0], vec![]),
                site(41_000, 2, vec![3], vec![]),
            ],
        };
        let bytes = encode_chunk(&c);
        let v = ChunkView::parse(&bytes).unwrap();
        assert_eq!(v.max_del(), 50_000);
        let r = v.candidate_range(Class::Indel, 40_000, 40_001);
        assert!(r.contains(&5), "{r:?}"); // global index of the deletion
        assert!(!r.contains(&7), "{r:?}"); // starts after the query
        // The indel max_del does not widen SNP ranges: no lookback for SNPs.
        let r = v.candidate_range(Class::Snp, 40_000, 40_001);
        assert_ne!(r.start, 0, "{r:?}");
        assert_eq!(r, 2..3);
    }

    #[test]
    #[should_panic(expected = "SNP rows must have del_len 0")]
    fn writer_rejects_snp_del_len() {
        let c = ChunkIn {
            n_haps: 2,
            ploidy: 2,
            format: vec![],
            snp: vec![site(5, 3, vec![0], vec![])],
            indel: vec![],
        };
        encode_chunk(&c);
    }

    #[test]
    #[should_panic(expected = "continuation rows must lead their class")]
    fn writer_rejects_cont_after_original() {
        let mut cont = site(0, 30, vec![1], vec![]);
        cont.cont_start = Some(-10);
        let c = ChunkIn {
            n_haps: 2,
            ploidy: 2,
            format: vec![],
            snp: vec![],
            indel: vec![site(0, 0, vec![0], vec![]), cont],
        };
        encode_chunk(&c);
    }

    /// Flag bitsets and rank columns exist only for kinds with dense sites;
    /// every mix round-trips.
    #[test]
    fn flags_omitted_per_absent_kind() {
        let mut sizes = Vec::new();
        for (dc, dm) in [(false, false), (true, false), (false, true), (true, true)] {
            // 3 sites over 2 haps: a 2-call set routes dense.
            let set = |d: bool, h: u32| if d { vec![0, 1] } else { vec![h] };
            let snp: Vec<SiteIn> = (0..3)
                .map(|i| {
                    if i == 0 {
                        site(i * 10, 0, set(dc, 0), vec![])
                    } else if i == 1 {
                        site(i * 10, 0, vec![], set(dm, 1))
                    } else {
                        site(i * 10, 0, vec![0], vec![])
                    }
                })
                .collect();
            let c = ChunkIn {
                n_haps: 2,
                ploidy: 2,
                format: vec![],
                snp,
                indel: vec![],
            };
            let bytes = encode_chunk_with(&c, HapCoding::Legacy);
            let v = ChunkView::parse(&bytes).unwrap();
            assert_eq!(rd_u32(&bytes, 32), dc as u32);
            assert_eq!(rd_u32(&bytes, 36), dm as u32);
            for h in 0..2 {
                for (kind, k) in [(CallKind::Carrier, 0), (CallKind::Missing, 1)] {
                    let want: Vec<u32> = c
                        .snp
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| [&s.carriers, &s.missing][k].contains(&h))
                        .map(|(i, _)| i as u32)
                        .collect();
                    assert_eq!(calls(&v, h, 0..3, kind), want, "{dc} {dm} hap {h}");
                }
            }
            sizes.push(rd_u32(&bytes, 44));
        }
        // Each present kind adds 2 rank columns (16 B each, width 0 here
        // or not) and one flag word.
        assert!(sizes[0] < sizes[1] && sizes[1] < sizes[3], "{sizes:?}");
        assert_eq!(sizes[1], sizes[2]);
    }

    #[test]
    fn crafted_huge_n_subblocks_is_err() {
        // Empty chunk: site_subidx is 2 width-0 packed `first` columns of
        // len 1 (16 bytes each; no rank columns without dense sites).
        // Rewrite their lens and the header n_sb to 1e9: the bytes stay
        // well-formed, so only the n_sb check can reject it.
        let mut bytes = encode_chunk_with(
            &ChunkIn {
                n_haps: 2,
                ploidy: 2,
                format: vec![],
                snp: vec![],
                indel: vec![],
            },
            HapCoding::Legacy,
        );
        let n_sb = 1_000_000_000u32;
        bytes[28..32].copy_from_slice(&n_sb.to_le_bytes());
        let sub_off = rd_u32(&bytes, 40) as usize;
        assert_eq!(rd_u32(&bytes, 44), 2 * 16);
        for col in 0..2 {
            let at = sub_off + 16 * col + 8;
            bytes[at..at + 4].copy_from_slice(&(n_sb + 1).to_le_bytes());
        }
        assert_eq!(
            ChunkView::parse(&bytes).err(),
            Some(ChunkError::Corrupt("site_subidx"))
        );
    }

    #[test]
    fn continuation_rows_in_candidate_range() {
        let mut cont = site(0, 30_000, vec![1], vec![2]);
        cont.cont_start = Some(-100);
        let c = ChunkIn {
            n_haps: 4,
            ploidy: 2,
            format: vec![],
            snp: vec![],
            indel: vec![cont, site(25_000, 0, vec![0], vec![])],
        };
        let bytes = encode_chunk(&c);
        let v = ChunkView::parse(&bytes).unwrap();
        assert_eq!(v.max_del(), 0);
        // Continuation reaches tile offset -100 + 1 + 30000 = 29901.
        assert!(v.candidate_range(Class::Indel, 29_000, 29_001).contains(&0));
        assert!(!v.candidate_range(Class::Indel, 29_901, 29_902).contains(&0));
        assert_eq!(v.site(0).n_carrier, 0);
        assert_eq!(calls(&v, 1, 0..2, CallKind::Carrier), [0]);
        assert_eq!(calls(&v, 2, 0..2, CallKind::Missing), [0]);
    }

    #[test]
    fn sections_aligned() {
        let c = gen_chunk_with_fields(7, 38, 50, 61);
        let bytes = encode_chunk(&c);
        let v = ChunkView::parse(&bytes).unwrap();
        assert_eq!(v.sections[0].0 as usize, HEADER_LEN);
        for (off, len) in v.sections {
            assert_eq!(off % 8, 0, "{:?}", v.sections);
            assert_eq!(len % 8, 0, "{:?}", v.sections);
        }
        assert_eq!(bytes.len() % 8, 0);
        // The fields section is last; empty without FORMAT fields.
        let (off, len) = v.sections[SEC_FIELDS];
        assert_eq!((off + len) as usize, bytes.len());
        assert_eq!(len == 0, c.format.is_empty());
        let mut plain = c.clone();
        plain.format.clear();
        let pb = encode_chunk_with(&plain, HapCoding::Legacy);
        let pv = ChunkView::parse(&pb).unwrap();
        assert_eq!(pv.sections[SEC_FIELDS], (pb.len() as u32, 0));
        assert_eq!(pv.n_format_fields(), 0);
    }

    /// The chunk of `format_dense_values_carrier_only` (one carrier-dense
    /// SNP, site 0, `n_dense_c = 1`) and the byte offset of the first word
    /// of the SNP class's `rank_c` sub-index column (values `[0, 1]`,
    /// width 1), which a corruption targets.
    fn dense_chunk() -> (ChunkIn, Vec<u8>, usize) {
        let mut s0 = site(10, 0, vec![0, 1, 2, 3, 4, 5], vec![]);
        s0.key = 0;
        let c = ChunkIn {
            n_haps: 8,
            ploidy: 2,
            snp: vec![
                s0,
                site(20, 0, vec![3], vec![6]),
                site(30, 0, vec![7], vec![]),
            ],
            indel: vec![],
            format: vec![FormatIn {
                is_float: false,
                values: vec![vec![1, 1, 2, 2, 3, 3], vec![5], vec![8]],
            }],
        };
        let bytes = encode_chunk_with(&c, HapCoding::Legacy);
        let v = ChunkView::parse(&bytes).unwrap();
        assert_eq!(v.n_dense, [1, 0]);
        let (_, rank_c_at) =
            super::super::pack::try_read_packed(&bytes, v.sections[SEC_SUB].0 as usize)
                .expect("SNP first column");
        let (rank_c, _) = super::super::pack::try_read_packed(&bytes, rank_c_at).unwrap();
        assert_eq!((rank_c.len, rank_c.get(0), rank_c.get(1)), (2, 0, 1));
        assert_eq!(bytes[rank_c_at + 4], 1, "rank_c width");
        (c, bytes, rank_c_at + 16)
    }

    /// Review finding: an inflated sub-block rank (still <= n_dense) used to
    /// let `DenseIter` read a dense-row bit past `n_dense_c` and the FORMAT
    /// read panic. Parse rejects the rank; a dense row is exactly
    /// `n_dense_c` bits, so no bit past it is ever read.
    #[test]
    fn inexact_rank_is_err() {
        let (_, good, rank_word) = dense_chunk();
        let mut rank_only = good.clone();
        rank_only[rank_word] |= 1; // rank_c[0]: 0 -> 1
        assert!(matches!(
            ChunkView::parse(&rank_only),
            Err(ChunkError::Corrupt("site_subidx"))
        ));
        // Even past the (skipped) rank check, reads stay in bounds.
        let pv = ChunkView::parse_prevalidated(&rank_only).unwrap();
        for h in 0..8 {
            let _ = read_hap(&pv, h);
        }

        // Defence in depth: out-of-range addresses are `None`, not a panic.
        let v = ChunkView::parse(&good).unwrap();
        let cols = v.format_cols().unwrap().unwrap();
        assert_eq!(cols.value(0, 0, CallLoc::Dense(1)), None);
        assert_eq!(cols.value(0, 8, CallLoc::Dense(0)), None);
        assert_eq!(cols.value(0, 0, CallLoc::Sparse(0)), None);
        assert_eq!(cols.value(1, 0, CallLoc::Dense(0)), None);
        assert_eq!(cols.value(0, 0, CallLoc::Dense(0)), Some(1.0));
    }

    /// `parse_prevalidated` gives the same view as `parse` and skips only
    /// the O(sites) rank checks; O(1) structure is still checked.
    #[test]
    fn parse_prevalidated_skips_only_rank_checks() {
        let (_, good, rank_word) = dense_chunk();
        let full = ChunkView::parse(&good).unwrap();
        let fast = ChunkView::parse_prevalidated(&good).unwrap();
        assert_eq!(format!("{full:?}"), format!("{fast:?}"));
        let mut rank_only = good.clone();
        rank_only[rank_word] |= 1;
        assert!(ChunkView::parse(&rank_only).is_err());
        assert!(ChunkView::parse_prevalidated(&rank_only).is_ok());
        assert!(ChunkView::parse_prevalidated(&good[..HEADER_LEN - 1]).is_err());
        let mut bad_magic = good.clone();
        bad_magic[0] ^= 0xff;
        assert!(ChunkView::parse_prevalidated(&bad_magic).is_err());
    }

    /// Dense carrier sites store values only for carrier haps (no fill for
    /// non-carriers), hap-major; `CallLoc::Dense(k)` is the hap's `k`-th
    /// dense carrier call.
    #[test]
    fn format_dense_values_carrier_only() {
        let (c, bytes, _) = dense_chunk();
        let v = ChunkView::parse(&bytes).unwrap();
        // b_idx = 2: 6 carriers * 2 > 8 haps -> dense; 1 * 2 -> sparse.
        assert!(v.st.flags.get(0, 0));
        assert!(!v.st.flags.get(0, 1));
        let mut seen = vec![];
        for hap in 0..8 {
            v.hap_calls_at(hap, 0..3, CallKind::Carrier, |i, loc| {
                seen.push((hap, i, loc, v.format_value(0, hap, loc).unwrap()));
            })
            .unwrap();
        }
        assert_eq!(
            seen,
            vec![
                (0, 0, CallLoc::Dense(0), 1.0),
                (1, 0, CallLoc::Dense(0), 1.0),
                (2, 0, CallLoc::Dense(0), 2.0),
                (3, 0, CallLoc::Dense(0), 2.0),
                (3, 1, CallLoc::Sparse(0), 5.0),
                (4, 0, CallLoc::Dense(0), 3.0),
                (5, 0, CallLoc::Dense(0), 3.0),
                (7, 2, CallLoc::Sparse(0), 8.0),
            ]
        );
        // Haps 6 and 7 carry nothing at the dense site: no value stored.
        assert_eq!(v.format_value(0, 6, CallLoc::Dense(0)), None);
        let cols = v.format_cols().unwrap().unwrap();
        assert_eq!(
            cols.cols[0].dense.len, 6,
            "one value per dense carrier call"
        );
        assert_eq!(cols.cols[0].sparse.len, 2);
        check_roundtrip(&c, &v, &mut Rng(5));
    }

    /// Hap runs are one bitstream with no per-hap padding, and the per-hap
    /// index is a 16-byte head plus one record per hap of the three
    /// prefix-sum entries at their minimal widths (0 bits for a column with
    /// no calls: just the head when the chunk has no sparse calls and no
    /// FORMAT fields).
    #[test]
    fn hap_section_is_bit_packed() {
        // 100 SNPs, every one carried by 40 of 64 haps (b_idx = 7: dense).
        let snp: Vec<SiteIn> = (0..100)
            .map(|i| {
                site(
                    i * 10,
                    0,
                    (0..64).filter(|h| (h + i) % 8 < 5).collect(),
                    vec![],
                )
            })
            .collect();
        let c = ChunkIn {
            n_haps: 64,
            ploidy: 2,
            snp,
            indel: vec![],
            format: vec![],
        };
        let bytes = encode_chunk_with(&c, HapCoding::Legacy);
        let v = ChunkView::parse(&bytes).unwrap();
        assert_eq!(v.n_dense, [100, 0]);
        assert_eq!(v.sections[SEC_HI].1, 16, "no sparse calls: head only");
        assert_eq!(
            v.sections[SEC_HR].1 as usize,
            (64 * 100usize).div_ceil(64) * 8
        );
        check_roundtrip(&c, &v, &mut Rng(9));

        // With sparse calls: index entries are FOR-packed prefix sums.
        let mut c = gen_chunk(17, 64, 120, 120);
        c.format.clear();
        let bytes = encode_chunk(&c);
        let v = ChunkView::parse(&bytes).unwrap();
        let n = 240u32;
        let mut tot = [0u64; 2];
        let mut bits = 0u64;
        for s in c.snp.iter().chain(&c.indel) {
            for (k, x) in [s.carriers.len(), s.missing.len()].into_iter().enumerate() {
                if route_dense(x as u32, n, 64) {
                    bits += 64;
                } else {
                    tot[k] += x as u64;
                    bits += x as u64 * v.b_idx as u64;
                }
            }
        }
        assert!(tot[0] > 0 && tot[1] > 0);
        // Each column is as wide as its total; no FORMAT fields here, so
        // dv_start is 0 bits.
        let (_, w, stride, t) = hap_index_layout(&bytes);
        assert_eq!([t[0] as u64, t[1] as u64, t[2] as u64], [tot[0], tot[1], 0]);
        assert_eq!(w[2], 0);
        assert_eq!(w[0], 64 - tot[0].leading_zeros() as usize);
        assert_eq!(
            v.sections[SEC_HI].1 as usize,
            16 + (64 * stride).div_ceil(64) * 8
        );
        let lhs = 16 + (64 * stride).div_ceil(64) * 8;
        assert!(
            lhs < 2 * 16 + 2 * 8 * (65 * 32usize).div_ceil(64),
            "smaller than columns"
        );
        assert_eq!(v.sections[SEC_HR].1 as u64, bits.div_ceil(64) * 8);
    }
    #[test]
    #[should_panic(expected = "parallel to carriers")]
    fn writer_rejects_misaligned_format() {
        let c = ChunkIn {
            n_haps: 2,
            ploidy: 2,
            snp: vec![site(5, 0, vec![0, 1], vec![])],
            indel: vec![],
            format: vec![FormatIn {
                is_float: true,
                values: vec![vec![0]],
            }],
        };
        encode_chunk(&c);
    }

    #[test]
    #[should_panic(expected = "both carrier and missing")]
    fn writer_rejects_overlap() {
        let c = ChunkIn {
            n_haps: 8,
            ploidy: 2,
            format: vec![],
            snp: vec![site(5, 0, vec![1, 3], vec![3, 6])],
            indel: vec![],
        };
        encode_chunk(&c);
    }

    #[test]
    fn empty_chunk_roundtrips() {
        for n_haps in [0, 1, 64] {
            let c = ChunkIn {
                n_haps,
                ploidy: 1,
                snp: vec![],
                indel: vec![],
                format: vec![],
            };
            let bytes = encode_chunk(&c);
            let v = ChunkView::parse(&bytes).unwrap();
            assert_eq!(v.candidate_range(Class::Snp, 0, 100), 0..0);
            check_roundtrip(&c, &v, &mut Rng(1));
        }
    }

    #[test]
    fn truncated_chunk_is_err() {
        let c = gen_chunk_with_fields(3, 10, 12, 12);
        assert!(!c.format.is_empty());
        let bytes = encode_chunk(&c);
        assert!(ChunkView::parse(&bytes).is_ok());
        for n in 0..bytes.len() {
            assert!(ChunkView::parse(&bytes[..n]).is_err(), "prefix {n}");
        }
    }

    #[test]
    fn bad_magic_and_version_are_err() {
        let bytes = encode_chunk(&gen_chunk(3, 9, 12, 12));
        let mut b = bytes.clone();
        b[0] = b'X';
        assert_eq!(ChunkView::parse(&b).err(), Some(ChunkError::BadMagic));
        let mut b = bytes.clone();
        b[4] = 2;
        assert_eq!(ChunkView::parse(&b).err(), Some(ChunkError::BadVersion(2)));
    }

    #[test]
    fn flags_gate_chunks() {
        let c = gen_chunk(3, 9, 12, 12);
        let bytes = encode_chunk_with(&c, HapCoding::Legacy);
        assert_eq!(&bytes[6..8], &[0, 0]);
        let want = read_all(&ChunkView::parse(&bytes).unwrap());

        // Unknown required bit: refused.
        let mut b = bytes.clone();
        b[6] = 0x04;
        assert_eq!(
            ChunkView::parse(&b).err(),
            Some(ChunkError::UnknownFlags(0x04))
        );
        assert!(ChunkView::parse_prevalidated(&b).is_err());

        // Unknown optional bit with a trailing extension: read as before.
        let mut b = bytes.clone();
        b[7] = 0x01;
        b.extend_from_slice(&[0xAB; 24]);
        let v = ChunkView::parse(&b).unwrap();
        assert_eq!(read_all(&v), want);
        assert_eq!(read_all(&ChunkView::parse_prevalidated(&b).unwrap()), want);
        // ... but the extension must be whole words.
        b.push(0);
        assert!(ChunkView::parse(&b).is_err());

        // No optional bit: trailing bytes are corruption.
        let mut b = bytes.clone();
        b.extend_from_slice(&[0; 8]);
        assert_eq!(
            ChunkView::parse(&b).err(),
            Some(ChunkError::Section("fields"))
        );
    }

    /// Every hap's decoded calls (for comparing two views of one chunk).
    fn read_all(v: &ChunkView) -> Vec<Vec<(u32, u8, Vec<u64>)>> {
        (0..v.n_haps()).map(|h| read_hap(v, h).unwrap()).collect()
    }

    /// Everything `hap` reads through a validated run: its calls of both
    /// kinds over all sites, and every carrier call's FORMAT values.
    fn read_hap(v: &ChunkView, hap: u32) -> Result<Vec<(u32, u8, Vec<u64>)>, ChunkError> {
        let run = v.hap_run(hap)?;
        let cols = v.format_cols()?;
        if let Some(c) = &cols {
            c.check_run(&run)?;
        }
        let n = v.n_sites(Class::Snp) + v.n_sites(Class::Indel);
        let mut out = vec![];
        for kind in [CallKind::Carrier, CallKind::Missing] {
            v.run_calls_at(&run, 0..n, kind, |i, loc| {
                let vals = match (&cols, kind) {
                    (Some(c), CallKind::Carrier) => (0..c.n_fields())
                        .map(|f| c.value(f, hap, loc).unwrap().to_bits())
                        .collect(),
                    _ => vec![],
                };
                out.push((i, kind as u8, vals));
            })?;
        }
        Ok(out)
    }

    /// Set bits `[lo, hi)` of the LSB-first bitstream starting at byte `at`.
    fn set_bits(b: &mut [u8], at: usize, lo: usize, hi: usize) {
        for i in lo..hi {
            b[at + i / 8] |= 1 << (i % 8);
        }
    }

    /// `hap_index` layout from the raw bytes (not through the view): byte
    /// offset of the record words, the three widths, the record stride in
    /// bits, and the totals (`sc`, `sm`, `dv`).
    fn hap_index_layout(bytes: &[u8]) -> (usize, [usize; 3], usize, [u32; 3]) {
        let at = rd_u32(bytes, 56) as usize;
        let tot = [
            rd_u32(bytes, at),
            rd_u32(bytes, at + 4),
            rd_u32(bytes, at + 8),
        ];
        let w = [bytes[at + 12], bytes[at + 13], bytes[at + 14]].map(|x| x as usize);
        (at + 16, w, w.iter().sum(), tot)
    }

    /// Byte offset of the record words and bit range of entry `h` (`<
    /// n_haps`) of `hap_index` column `k` (0 `sc_start`, 1 `sm_start`, 2
    /// `dv_start`).
    fn entry_bits(bytes: &[u8], k: usize, h: usize) -> (usize, Range<usize>) {
        let (at, w, stride, _) = hap_index_layout(bytes);
        let lo = h * stride + w[..k].iter().sum::<usize>();
        (at, lo..lo + w[k])
    }

    /// Entry `h` (`< n_haps`) of `hap_index` column `k`, read from bytes.
    fn entry(bytes: &[u8], k: usize, h: usize) -> u32 {
        let (at, r) = entry_bits(bytes, k, h);
        r.clone()
            .map(|i| ((bytes[at + i / 8] >> (i % 8)) & 1) as u32)
            .enumerate()
            .map(|(j, b)| b << j)
            .sum()
    }

    /// Set entry `h` (`< n_haps`) of `hap_index` column `k` to `value`.
    fn put_entry(bytes: &mut [u8], k: usize, h: usize, value: u32) {
        let (at, r) = entry_bits(bytes, k, h);
        assert!(
            (value as u64) < 1u64 << r.len(),
            "{value} needs > {} bits",
            r.len()
        );
        for (j, i) in r.enumerate() {
            let m = 1u8 << (i % 8);
            if (value >> j) & 1 == 1 {
                bytes[at + i / 8] |= m;
            } else {
                bytes[at + i / 8] &= !m;
            }
        }
        assert_eq!(entry(bytes, k, h), value);
    }

    /// `hap`'s `kind` calls over all sites, or the read's error.
    fn calls_r(v: &ChunkView, hap: u32, kind: CallKind) -> Result<Vec<u32>, ChunkError> {
        let n = v.n_sites(Class::Snp) + v.n_sites(Class::Indel);
        let mut out = vec![];
        v.hap_calls(hap, 0..n, kind, |i| out.push(i))?;
        Ok(out)
    }

    /// One hap's three `hap_index` entries are one record: adjacent bits,
    /// so they share a page; the next hap's record follows directly.
    #[test]
    fn hap_index_is_one_record_per_hap() {
        let c = gen_chunk_with_fields(8, 40, 60, 60);
        let bytes = encode_chunk_with(&c, HapCoding::Legacy);
        let (_, w, stride, tot) = hap_index_layout(&bytes);
        assert!(w.iter().all(|&x| x > 0), "{w:?}");
        let v = ChunkView::parse(&bytes).unwrap();
        let cols = v.format_cols().unwrap().unwrap();
        let mut want = [0u32; 3];
        for h in 0..40usize {
            for (k, &want_k) in want.iter().enumerate() {
                assert_eq!(entry(&bytes, k, h), want_k, "hap {h} col {k}");
                let (_, r) = entry_bits(&bytes, k, h);
                assert!(r.end <= (h + 1) * stride);
            }
            let run = v.hap_run(h as u32).unwrap();
            want[0] += run.sparse()[0].len;
            want[1] += run.sparse()[1].len;
            want[2] += run.rows()[0].count_below(run.rows()[0].len);
        }
        assert_eq!(want, tot);
        assert_eq!(cols.cols[0].sparse.len, tot[0]);
        assert_eq!(cols.n_dense, tot[2]);
    }

    /// Parse validates only O(1) / O(site) structure: it never reads a hap
    /// run, or a hap's `hap_index` or `dv_start` entries, so garbage in
    /// every one of them except hap 0's still parses, hap 0 reads exactly
    /// as before, and each garbage hap is an `Err` (never a panic) when it
    /// is read.
    #[test]
    fn parse_does_not_read_other_hap_runs() {
        let c = gen_chunk_with_fields(21, 16, 60, 60);
        let good = encode_chunk_with(&c, HapCoding::Legacy);
        let v = ChunkView::parse(&good).unwrap();
        let want0 = read_hap(&v, 0).unwrap();
        assert!(!want0.is_empty());

        let mut bad = good.clone();
        // Records 2..n_haps of `hap_index` (records 0 and 1 bound hap 0);
        // the totals (in the head) are kept, so parse sees the same totals.
        let (at, w, stride, _) = hap_index_layout(&good);
        assert!(w.iter().all(|&x| x > 0), "test needs non-constant columns");
        set_bits(&mut bad, at, 2 * stride, c.n_haps as usize * stride);
        // Every hap_runs bit after hap 0's run.
        let run0 = v.hap_run(0).unwrap();
        let end0 = (run0.sparse()[0].len + run0.sparse()[1].len) as usize * v.b_idx as usize
            + (v.n_dense[0] + v.n_dense[1]) as usize;
        let (hr, hr_len) = (v.sections[SEC_HR].0 as usize, v.sections[SEC_HR].1 as usize);
        set_bits(&mut bad, hr, end0, hr_len * 8);

        let bv = ChunkView::parse(&bad).expect("parse must not read hap runs");
        assert_eq!(read_hap(&bv, 0).unwrap(), want0);
        for hap in 1..c.n_haps {
            assert!(read_hap(&bv, hap).is_err(), "hap {hap}");
        }
        assert!(bv.hap_run(c.n_haps).is_err(), "hap past n_haps");
    }

    /// Each corruption class of a hap's index entries (`sc_start`,
    /// `sm_start`, `dv_start`) is an `Err` when an affected hap is read; the
    /// other haps of the chunk still read correctly.
    #[test]
    fn corrupt_hap_run_is_lazy_err() {
        // A chunk whose all-ones index entries exceed every column's total
        // (equal when a total is 2^w - 1).
        let all_ones_past_total = |b: &[u8]| {
            let (_, w, _, tot) = hap_index_layout(b);
            (0..3).all(|k| w[k] > 0 && (tot[k] as u64) < (1u64 << w[k]) - 1)
        };
        let good = (5..)
            .map(|seed| {
                encode_chunk_with(&gen_chunk_with_fields(seed, 8, 40, 40), HapCoding::Legacy)
            })
            .find(|b| all_ones_past_total(b))
            .unwrap();
        let v = ChunkView::parse(&good).unwrap();
        let want: Vec<_> = (0..8).map(|h| read_hap(&v, h).unwrap()).collect();
        type Mutate = Box<dyn Fn(&mut [u8])>;
        let ones = |k: usize, h: usize| -> Mutate {
            let (at, r) = entry_bits(&good, k, h);
            Box::new(move |b| set_bits(b, at, r.start, r.end))
        };
        let (dv_at, dv_r) = entry_bits(&good, 2, 4);
        let cases: [(&str, Mutate, &[u32]); 3] = [
            // hap 3's sparse carrier end past the total; hap 4 starts after
            // it ends.
            ("sc_start", ones(0, 4), &[3, 4]),
            ("sm_start", ones(1, 4), &[3, 4]),
            // dv_start inconsistent with hap 3's and hap 4's dense rows.
            (
                "dv_start",
                Box::new(move |b| b[dv_at + dv_r.start / 8] ^= 1 << (dv_r.start % 8)),
                &[3, 4],
            ),
        ];
        for (what, mutate, hit) in cases {
            let mut bad = good.clone();
            mutate(&mut bad);
            assert_ne!(bad, good, "{what}");
            let bv = ChunkView::parse(&bad).unwrap_or_else(|e| panic!("{what}: {e}"));
            for h in 0..8u32 {
                if hit.contains(&h) {
                    assert!(read_hap(&bv, h).is_err(), "{what}: hap {h}");
                } else {
                    assert_eq!(
                        read_hap(&bv, h).unwrap(),
                        want[h as usize],
                        "{what}: hap {h}"
                    );
                }
            }
        }
        // The totals sit in the section head and are cross-checked at parse
        // (O(1), so not lazy): `sc` / `dv` against the FORMAT columns'
        // lengths, `sc` + `sm` against the exact `hap_runs` size.
        let head = rd_u32(&good, 56) as usize;
        // (A +1 on `sm` can stay inside the last word of `hap_runs`: then
        // only the last hap's read sees it.)
        // `hap_runs` is checked first; `sc` + 1 may or may not cross a word.
        let (runs, fields) = ("hap_runs", "fields");
        for (k, delta, what) in [
            (0, 1u32, &[runs, fields][..]),
            (0, 1 << 20, &[runs]),
            (1, 1 << 20, &[runs]),
            (2, 1, &[fields]),
            (2, 1 << 20, &[fields]),
        ] {
            let mut bad = good.clone();
            let t = rd_u32(&bad, head + 4 * k).wrapping_add(delta);
            bad[head + 4 * k..head + 4 * k + 4].copy_from_slice(&t.to_le_bytes());
            let e = ChunkView::parse(&bad).err();
            assert!(
                what.iter().any(|w| e == Some(ChunkError::Corrupt(w))),
                "total {k} + {delta}: {e:?}"
            );
        }
    }

    /// `dv_start` must be all zeros (width 0, total 0) in a chunk without
    /// FORMAT fields, and the head's pad byte zero.
    #[test]
    fn hap_index_head_is_checked() {
        let mut c = gen_chunk(4, 6, 30, 30);
        c.format.clear();
        let good = encode_chunk_with(&c, HapCoding::Legacy);
        assert_eq!(rd_u32(&good, 76), 0, "no fields");
        let head = rd_u32(&good, 56) as usize;
        for (at, x) in [
            (head + 8, 1u8),
            (head + 14, 1),
            (head + 15, 1),
            (head + 12, 33),
        ] {
            let mut bad = good.clone();
            bad[at] = x;
            assert!(ChunkView::parse(&bad).is_err(), "byte {} = {x}", at - head);
        }
    }

    #[test]
    fn parse_at_unaligned_offset() {
        let c = gen_chunk(11, 23, 80, 90);
        let bytes = encode_chunk(&c);
        for shift in 1..8 {
            let mut buf = vec![0u8; shift];
            buf.extend_from_slice(&bytes);
            let v = ChunkView::parse(&buf[shift..]).unwrap();
            check_roundtrip(&c, &v, &mut Rng(shift as u64));
        }
    }

    // ------------------------------------------------------ dictionary chunks

    fn dict_bytes(c: &ChunkIn, log2_s: u8) -> Vec<u8> {
        encode_chunk_with(c, HapCoding::Dict { log2_s })
    }

    /// Every read of `d` (a dictionary chunk) equals the same read of `l`
    /// (the legacy chunk of the same input).
    fn assert_same_reads(l: &ChunkView, d: &ChunkView, r: &mut Rng) {
        assert!(d.is_hap_dict() && !l.is_hap_dict());
        assert_eq!(l.n_haps(), d.n_haps());
        let n = l.n_sites(Class::Snp) + l.n_sites(Class::Indel);
        for i in 0..n {
            assert_eq!(l.site(i), d.site(i));
            assert_eq!(d.dense_slot(CallKind::Carrier, i), None);
            assert_eq!(d.dense_slot(CallKind::Missing, i), None);
        }
        for c in [Class::Snp, Class::Indel] {
            let (qs, qe) = (r.below(40_000) as u32, r.below(80_000) as u32);
            assert_eq!(l.candidate_range(c, qs, qe), d.candidate_range(c, qs, qe));
        }
        assert!(d.format_cols().unwrap().is_none());
        for hap in 0..l.n_haps() {
            for kind in [CallKind::Carrier, CallKind::Missing] {
                let a = r.below(n as u64 + 1) as u32;
                let b = a + r.below(n as u64 + 2) as u32;
                for range in [0..n, a..b, a..a] {
                    assert_eq!(
                        calls(l, hap, range.clone(), kind),
                        calls(d, hap, range, kind),
                        "hap {hap} {kind:?}"
                    );
                }
                let (lr, dr) = (l.hap_run(hap).unwrap(), d.hap_run(hap).unwrap());
                let (mut lc, mut dc, mut dt) = (0, 0, 0);
                for i in 0..n {
                    let want = l
                        .run_has(&lr, kind, i, l.dense_slot(kind, i), &mut lc)
                        .unwrap();
                    assert_eq!(d.run_has(&dr, kind, i, None, &mut dc).unwrap(), want);
                    assert_eq!(d.run_has_trusted(&dr, kind, i, None, &mut dt), want);
                }
                d.run_has_finish(&dr, kind, dc).unwrap();
                d.run_has_finish(&dr, kind, 0).unwrap();
            }
        }
    }

    fn check_dict_equals_legacy(c: &ChunkIn, seed: u64) {
        let lb = encode_chunk_with(c, HapCoding::Legacy);
        let l = ChunkView::parse(&lb).unwrap();
        for log2_s in DICT_LOG2_S {
            let db = dict_bytes(c, log2_s);
            for v in [
                ChunkView::parse(&db).unwrap(),
                ChunkView::parse_prevalidated(&db).unwrap(),
            ] {
                assert_same_reads(&l, &v, &mut Rng(seed ^ log2_s as u64));
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn dict_reads_equal_legacy(
            seed in any::<u64>(),
            n_haps in 1u32..=64,
            n_snp in 0usize..=200,
            n_indel in 0usize..=200,
        ) {
            let mut c = gen_chunk(seed, n_haps, n_snp, n_indel);
            c.format.clear();
            check_dict_equals_legacy(&c, seed);
        }
    }

    #[test]
    fn dict_window_spans_class_boundary() {
        let mut r = Rng(7);
        let mut mk = |n: usize, base: u32| -> Vec<SiteIn> {
            (0..n)
                .map(|i| {
                    let carriers = (0..16).filter(|_| r.below(3) == 0).collect();
                    site(base + i as u32 * 10, 0, carriers, vec![])
                })
                .collect()
        };
        let (snp, indel) = (mk(40, 0), mk(40, 0));
        let c = ChunkIn {
            n_haps: 16,
            ploidy: 2,
            snp,
            indel,
            format: vec![],
        };
        let lb = encode_chunk_with(&c, HapCoding::Legacy);
        let db = dict_bytes(&c, 5);
        let (l, d) = (
            ChunkView::parse(&lb).unwrap(),
            ChunkView::parse(&db).unwrap(),
        );
        for hap in 0..16 {
            for range in [30..50, 39..41, 40..41, 31..71, 0..80, 32..40, 40..64] {
                assert_eq!(
                    calls(&l, hap, range.clone(), CallKind::Carrier),
                    calls(&d, hap, range, CallKind::Carrier)
                );
            }
        }
    }

    #[test]
    fn dict_missing_only_pattern() {
        let n = 20;
        let mut sites: Vec<SiteIn> = (0..n).map(|i| site(i * 5, 0, vec![0, 1], vec![])).collect();
        // Hap 2 has only missing calls in this window.
        sites[3].missing = vec![2];
        sites[9].missing = vec![2, 3];
        let c = ChunkIn {
            n_haps: 4,
            ploidy: 2,
            snp: sites,
            indel: vec![],
            format: vec![],
        };
        check_dict_equals_legacy(&c, 1);
        let db = dict_bytes(&c, 5);
        let d = ChunkView::parse(&db).unwrap();
        assert_eq!(calls(&d, 2, 0..20, CallKind::Missing), vec![3, 9]);
        assert!(calls(&d, 2, 0..20, CallKind::Carrier).is_empty());
    }

    /// Byte offsets of the dictionary sections: (directory, data).
    fn dict_sections(b: &[u8]) -> (usize, usize) {
        (rd_u32(b, 40 + 16) as usize, rd_u32(b, 40 + 24) as usize)
    }

    /// Overwrite `width` bits at bit `at` (LSB-first stream) with `val`.
    fn bits_get(b: &[u8], at: usize, width: usize) -> u64 {
        (0..width).fold(0, |v, k| {
            v | (((b[(at + k) / 8] >> ((at + k) % 8)) & 1) as u64) << k
        })
    }

    /// Overwrite `width` bits at bit `at` (LSB-first stream) with `val`.
    fn put_bits(b: &mut [u8], at: usize, width: usize, val: u64) {
        for k in 0..width {
            let (byte, bit) = ((at + k) / 8, (at + k) % 8);
            b[byte] = (b[byte] & !(1 << bit)) | (((val >> k) & 1) as u8) << bit;
        }
    }

    /// Reads of one hap the way the reader and the call iterators do:
    /// `hap_calls`, then `run_has_finish` from 0, then `run_has` probes at
    /// every site, then `run_has_trusted` (which cannot fail).
    fn dict_read_paths(b: &[u8], hap: u32) -> [Result<(), ChunkError>; 3] {
        let v = match ChunkView::parse(b) {
            Ok(v) => v,
            Err(e) => return [Err(e.clone()), Err(e.clone()), Err(e)],
        };
        let n = v.n_sites(Class::Snp) + v.n_sites(Class::Indel);
        let kinds = [CallKind::Carrier, CallKind::Missing];
        let calls_r = kinds
            .iter()
            .try_for_each(|&k| v.hap_calls(hap, 0..n, k, |_| {}));
        let run = v.hap_run(hap).unwrap();
        let finish = kinds.iter().try_for_each(|&k| v.run_has_finish(&run, k, 0));
        let probes = kinds.iter().try_for_each(|&k| {
            let mut cur = 0;
            (0..n).try_for_each(|i| v.run_has(&run, k, i, None, &mut cur).map(|_| ()))
        });
        // Trusted probes after a clean finish agree with the plain scan.
        if finish.is_ok() {
            for &k in &kinds {
                let (mut cur, mut c2) = (0, 0);
                for i in 0..n {
                    assert_eq!(
                        v.run_has_trusted(&run, k, i, None, &mut cur),
                        v.run_has(&run, k, i, None, &mut c2).unwrap()
                    );
                }
            }
        }
        [calls_r, finish, probes]
    }

    #[test]
    fn dict_corrupt_is_error() {
        // 4 haps, one window of 40 sites (log2_s 6): haps 0 and 1 carry
        // {1, 5, 9, 13} (pattern 1), hap 2 carries {2} (pattern 2),
        // hap 3 none.
        let mut sites: Vec<SiteIn> = (0..40).map(|i| site(i * 5, 0, vec![], vec![])).collect();
        for i in [1, 5, 9, 13] {
            sites[i].carriers = vec![0, 1];
        }
        sites[2].carriers = vec![2];
        let c = ChunkIn {
            n_haps: 4,
            ploidy: 2,
            snp: sites,
            indel: vec![],
            format: vec![],
        };
        let good = dict_bytes(&c, 6);
        let (dir, data) = dict_sections(&good);
        for h in 0..4 {
            for r in dict_read_paths(&good, h) {
                r.unwrap();
            }
        }
        // The data section is one block: w_ix (6 bits), w_k (6), U (w_k), the
        // id column, the pattern index (end offsets), the patterns.
        let blk = data * 8;
        let (w_ix, w_k) = (
            bits_get(&good, blk, 6) as usize,
            bits_get(&good, blk + 6, 6) as usize,
        );
        let u = bits_get(&good, blk + 12, w_k) as usize;
        assert_eq!((u, w_k, rd_u32(&good, dir)), (2, 2, 0));
        assert!(w_ix > 0);
        let ids_at = blk + 12 + w_k;
        let ix_at = ids_at + 4 * w_k;
        // Pattern 1 starts right after the pattern index: flags (2 bits),
        // carrier count, then its sparse local indices.
        let (cw, b) = (site_index_width(41) as usize, site_index_width(40) as usize);
        let p1 = ix_at + u * w_ix;
        let idx = |j: usize| p1 + 2 + cw + j * b;
        assert_eq!(
            (0..4)
                .map(|j| bits_get(&good, idx(j), b))
                .collect::<Vec<_>>(),
            [1, 5, 9, 13],
            "layout guess"
        );

        // `bad` makes the hap-0 and hap-1 reads fail on every path
        // (`affected`); the other haps stay readable.
        let check = |bad: Vec<u8>, affected: &[u32], unaffected: &[u32]| {
            for h in 0..4 {
                for (path, r) in dict_read_paths(&bad, h).into_iter().enumerate() {
                    if affected.contains(&h) {
                        assert!(
                            matches!(r, Err(ChunkError::Corrupt(_))),
                            "hap {h} path {path}: {r:?}"
                        );
                    } else if unaffected.contains(&h) {
                        r.unwrap_or_else(|e| panic!("hap {h} path {path}: {e:?}"));
                    }
                }
            }
        };
        // Pattern id U + 1 (hap 0 only: its id is the column's first entry).
        let mut bad = good.clone();
        put_bits(&mut bad, ids_at, w_k, 3);
        check(bad, &[0], &[1, 2, 3]);
        // The last local index equal to n_k (still ascending).
        let mut bad = good.clone();
        put_bits(&mut bad, idx(3), b, 40);
        check(bad, &[0, 1], &[2, 3]);
        // Local indices out of order.
        let mut bad = good.clone();
        put_bits(&mut bad, idx(0), b, 5);
        put_bits(&mut bad, idx(1), b, 1);
        check(bad, &[0, 1], &[2, 3]);
        // Pattern 1's end past the patterns' total (the last entry): pattern 1
        // is rejected, and so is pattern 2, which then starts after it ends.
        let total = bits_get(&good, ix_at + w_ix, w_ix);
        let mut bad = good.clone();
        put_bits(&mut bad, ix_at, w_ix, total + 1);
        check(bad, &[0, 1, 2], &[3]);
        // The patterns' total no longer matches the block's length: the head
        // is rejected, so every hap of the window fails, even an empty one.
        let mut bad = good.clone();
        put_bits(&mut bad, ix_at + w_ix, w_ix, total - 8);
        check(bad, &[0, 1, 2, 3], &[]);
        // A zero index width.
        let mut bad = good.clone();
        put_bits(&mut bad, blk, 6, 0);
        check(bad, &[0, 1, 2, 3], &[]);
        // A non-empty block with U_k = 0.
        let mut bad = good.clone();
        put_bits(&mut bad, blk + 12, w_k, 0);
        check(bad, &[0, 1, 2, 3], &[]);
    }

    #[test]
    fn unknown_flag_still_refused() {
        let mut c = gen_chunk(3, 9, 12, 12);
        c.format.clear();
        let mut b = dict_bytes(&c, 5);
        assert_eq!(&b[6..8], &[1, 0]);
        b[6] = 0x03;
        assert_eq!(
            ChunkView::parse(&b).err(),
            Some(ChunkError::UnknownFlags(0x02))
        );
    }

    // ---------------------------------------------------------------- routing

    fn snp_row(pos_off: u32, carriers: Vec<u32>) -> SiteIn {
        SiteIn {
            pos_off,
            key: 1,
            cont_start: None,
            del_len: 0,
            carriers,
            missing: vec![],
            dup: 0,
        }
    }

    /// `n_haps` haps each copying one of four founders over `n_sites` SNPs.
    fn founder_chunk(n_haps: u32, n_sites: u32) -> ChunkIn {
        let snp = (0..n_sites)
            .map(|i| {
                let carriers = (0..n_haps)
                    .filter(|h| (i * 7 + (h % 4) * 3) % 5 == 0)
                    .collect();
                snp_row(i * 10, carriers)
            })
            .collect();
        ChunkIn {
            n_haps,
            ploidy: 2,
            snp,
            indel: vec![],
            format: vec![],
        }
    }

    #[test]
    fn choose_legacy_with_format_fields() {
        let mut c = founder_chunk(64, 100);
        c.format = vec![FormatIn {
            is_float: false,
            values: c.snp.iter().map(|s| vec![0; s.carriers.len()]).collect(),
        }];
        assert_eq!(choose_coding(&c), HapCoding::Legacy);
    }

    #[test]
    fn choose_dict_when_shared() {
        let c = founder_chunk(1024, 500);
        assert!(matches!(choose_coding(&c), HapCoding::Dict { .. }));
        let routed = encode_chunk(&c);
        assert!(chunk_uses_hap_dict(&routed));
        assert!(routed.len() < encode_chunk_with(&c, HapCoding::Legacy).len());
    }

    #[test]
    fn choose_legacy_when_private() {
        let n_haps = 256;
        let snp = (0..400u32)
            .map(|i| snp_row(i * 10, vec![(i * 37) % n_haps]))
            .collect();
        let c = ChunkIn {
            n_haps,
            ploidy: 2,
            snp,
            indel: vec![],
            format: vec![],
        };
        assert_eq!(choose_coding(&c), HapCoding::Legacy);
        assert!(!chunk_uses_hap_dict(&encode_chunk(&c)));
    }

    #[test]
    fn choose_ties_prefer_legacy_then_smaller_s() {
        // Under 16 sites there is one window whatever S, so all
        // dictionary costs tie; with shared haplotypes they beat legacy.
        let c = founder_chunk(1024, 10);
        let sites: Vec<&SiteIn> = c.snp.iter().collect();
        let costs = DICT_LOG2_S.map(|s| oracle::dict_cost_bits(&sites, c.n_haps, s));
        assert!(costs.iter().all(|&x| x == costs[0]));
        assert!(dict_wins(costs[0], legacy_cost_bits(&c)));
        assert_eq!(
            choose_coding(&c),
            HapCoding::Dict {
                log2_s: DICT_LOG2_S[0]
            }
        );
        // Equal to legacy: legacy wins. Fixed point of the rule on random
        // chunks: the pick is the first minimum of [legacy, each dictionary S].
        for seed in 0..40 {
            let mut c = gen_chunk(seed, 8 + seed as u32 % 40, 30, 30);
            c.format.clear();
            let sites: Vec<&SiteIn> = c.snp.iter().chain(&c.indel).collect();
            let mut want = (legacy_cost_bits(&c), HapCoding::Legacy);
            for s in DICT_LOG2_S {
                let x = oracle::dict_cost_bits(&sites, c.n_haps, s);
                if x < want.0 && dict_wins(x, legacy_cost_bits(&c)) {
                    want = (x, HapCoding::Dict { log2_s: s });
                }
            }
            assert_eq!(choose_coding(&c), want.1);
        }
    }

    #[test]
    fn legacy_cost_matches_len() {
        for seed in 0..30 {
            let mut c = gen_chunk(seed, 5 + seed as u32 * 7, 40, 25);
            c.format.clear();
            let b = encode_chunk_with(&c, HapCoding::Legacy);
            let sec = |i: usize| {
                let at = 40 + 8 * i;
                u32::from_le_bytes(b[at + 4..at + 8].try_into().unwrap()) as u64
            };
            // Dense part of site_subidx = subidx minus the same section
            // written with no dense kinds.
            let n = c.snp.len() + c.indel.len();
            let none = [vec![0u64; n.div_ceil(64)], vec![0u64; n.div_ceil(64)]];
            let mut z = Vec::new();
            write_subidx(
                &mut z,
                &c.snp,
                &c.indel,
                &none,
                [0, 0],
                n_subblocks(&c.snp, &c.indel),
            );
            let dense_part = sec(SEC_SUB) - z.len() as u64;
            assert_eq!(
                legacy_cost_bits(&c),
                8 * (sec(SEC_HI) + sec(SEC_HR) + dense_part),
                "seed {seed}"
            );
        }
    }

    /// Every byte a region read of `hap` needs before it knows its exact
    /// sites (the records of its candidate rows, the dictionary blocks of
    /// the windows holding them) lies in [`ChunkView::prefetch_spans`]; the
    /// spans stay inside the chunk and `run_span` is the run's extent.
    #[test]
    fn prefetch_spans_cover_what_a_read_touches() {
        for seed in 0..24u64 {
            let mut c = gen_chunk(seed, 8 + seed as u32 * 5, 60, 30);
            c.format.clear();
            let coding = if seed % 2 == 0 {
                HapCoding::Legacy
            } else {
                HapCoding::Dict { log2_s: 6 }
            };
            let b = encode_chunk_with(&c, coding);
            let v = ChunkView::parse(&b).unwrap();
            let base = b.as_ptr() as usize;
            let mut rng = Rng(seed ^ 0xabc);
            for _ in 0..20 {
                let hap = rng.below(c.n_haps as u64) as u32;
                let qs = rng.below(40_000) as u32;
                let qe = qs + 1 + rng.below(30_000) as u32;
                let mut spans = Vec::new();
                v.prefetch_spans(hap, qs, qe, &mut spans);
                spans.extend(v.run_span(hap));
                let mut covered = vec![false; b.len()];
                for r in &spans {
                    assert!(r.start <= r.end && r.end <= b.len(), "span {r:?} in bounds");
                    covered[r.clone()].fill(true);
                }
                for class in [Class::Snp, Class::Indel] {
                    let exact = v.candidate_range(class, qs, qe);
                    for i in exact.clone() {
                        let r = v.st.record_addrs(class, i);
                        assert!(
                            covered[r.start - base..r.end - base].iter().all(|&x| x),
                            "seed {seed} class {class:?} record {i}"
                        );
                    }
                    if let (Some(d), false) = (v.dict_view(), exact.is_empty()) {
                        let s = d.log2_s();
                        let w = d.win_span(exact.start >> s, (exact.end - 1) >> s).unwrap();
                        let o = v.sections[SEC_HR].0 as usize;
                        assert!(
                            covered[o + w.start..o + w.end].iter().all(|&x| x),
                            "seed {seed} window blocks"
                        );
                    }
                }
                assert_eq!(v.run_span(hap).is_some(), v.dict_view().is_none());
            }
        }
    }

    // ------------------------------------------- hap-major planner (T1 tests)

    use super::super::hapdict::{DictPlanner, dict_wins, oracle};

    /// The planning and encoding this module did before the hierarchical
    /// planner: the oracle for [`encode_calls`].
    fn old_choose_coding(c: &ChunkIn) -> HapCoding {
        if !c.format.is_empty() {
            return HapCoding::Legacy;
        }
        let sites: Vec<&SiteIn> = c.snp.iter().chain(&c.indel).collect();
        let legacy = legacy_cost_bits(c);
        let mut best = (legacy, HapCoding::Legacy);
        for log2_s in DICT_LOG2_S {
            let cost = oracle::dict_cost_bits(&sites, c.n_haps, log2_s);
            if cost < best.0 && dict_wins(cost, legacy) && cost <= 8 * super::super::cold::MAX_HOT {
                best = (cost, HapCoding::Dict { log2_s });
            }
        }
        best.1
    }

    fn old_encode_chunk_with(c: &ChunkIn, coding: HapCoding) -> Vec<u8> {
        let HapCoding::Dict { log2_s } = coding else {
            return reference_encode_chunk(c);
        };
        let sites: Vec<&SiteIn> = c.snp.iter().chain(&c.indel).collect();
        let (head, dir, data) = oracle::try_encode_dict(&sites, c.n_haps, log2_s).unwrap();
        let mut buf = vec![0u8; HEADER_LEN];
        let mut sec = [(0usize, 0usize); 5];
        let n_sb = n_subblocks(&c.snp, &c.indel);
        let off = buf.len();
        let no_flags = [Vec::new(), Vec::new()];
        write_subidx(&mut buf, &c.snp, &c.indel, &no_flags, [0, 0], n_sb);
        sec[SEC_SUB] = (off, buf.len() - off);
        let off = buf.len();
        write_site_table(&mut buf, &c.snp, &c.indel, None);
        sec[SEC_ST] = (off, buf.len() - off);
        sec[SEC_HI] = (buf.len(), dir.len());
        buf.extend_from_slice(&dir);
        sec[SEC_HR] = (buf.len(), data.len());
        buf.extend_from_slice(&data);
        sec[SEC_FIELDS] = (buf.len(), 0);
        seal(
            buf,
            sec,
            c.n_haps,
            &c.snp,
            &c.indel,
            FLAG_HAP_DICT,
            n_sb,
            [head.c, head.m],
        )
    }

    /// Shape of a generated chunk's haplotypes.
    #[derive(Debug, Clone, Copy)]
    struct Shape {
        /// 0: unlinked (every call independent); else haps copy founders.
        founders: u64,
        /// A hap changes founder every `block` sites.
        block: usize,
        /// Per (hap, site) chance, in permille, of leaving the founder.
        noise: u64,
        /// Carrier chance per (founder or hap, site), in permille.
        density: u64,
        /// Missing chance, in permille (0: no missing call anywhere).
        missing: u64,
    }

    fn gen_shaped(seed: u64, n_haps: u32, n_snp: usize, n_indel: usize, sh: Shape) -> ChunkIn {
        let mut r = Rng(seed);
        let n = n_snp + n_indel;
        let n_cont = if n_indel > 0 {
            r.below(3.min(n_indel as u64 + 1)) as usize
        } else {
            0
        };
        // Founder of each hap, per recombination block.
        let n_blocks = n.div_ceil(sh.block.max(1));
        let path: Vec<u64> = (0..n_haps as usize * n_blocks)
            .map(|_| {
                if sh.founders == 0 {
                    0
                } else {
                    r.below(sh.founders)
                }
            })
            .collect();
        let draw = |r: &mut Rng| {
            let x = r.below(1000);
            if x < sh.missing {
                2u8
            } else if x < sh.missing + sh.density {
                1
            } else {
                0
            }
        };
        let mut sites = Vec::with_capacity(n);
        let mut pos = 0u32;
        for i in 0..n {
            let founder: Vec<u8> = (0..sh.founders).map(|_| draw(&mut r)).collect();
            let (mut carriers, mut missing) = (vec![], vec![]);
            for h in 0..n_haps {
                let own = sh.founders == 0 || r.below(1000) < sh.noise;
                let state = if own {
                    draw(&mut r)
                } else {
                    founder[path[h as usize * n_blocks + i / sh.block.max(1)] as usize]
                };
                match state {
                    1 => carriers.push(h),
                    2 => missing.push(h),
                    _ => {}
                }
            }
            let indel = i >= n_snp;
            let cont = indel && i - n_snp < n_cont;
            if i == n_snp {
                pos = 0;
            }
            if !cont && r.below(8) != 0 {
                pos += r.below(3000) as u32;
            }
            let (cont_start, del_len) = if cont {
                let cs = 1 + r.below(5000) as i32;
                (Some(-cs), cs as u32 + r.below(1000) as u32)
            } else if indel && r.below(3) == 0 {
                (None, r.below(60_000) as u32)
            } else {
                (None, 0)
            };
            sites.push(SiteIn {
                pos_off: if cont { 0 } else { pos },
                key: if indel {
                    r.next() as u32
                } else {
                    r.below(4) as u32
                },
                cont_start,
                del_len,
                carriers,
                missing,
                dup: r.below(3) as u32 * (r.below(4) == 0) as u32,
            });
        }
        let indel = sites.split_off(n_snp);
        ChunkIn {
            n_haps,
            ploidy: if n_haps.is_multiple_of(2) { 2 } else { 1 },
            snp: sites,
            indel,
            format: vec![],
        }
    }

    fn shapes() -> impl Strategy<Value = Shape> {
        (
            prop_oneof![Just(0u64), 1u64..12],
            prop_oneof![Just(32usize), Just(64), Just(128), Just(256), Just(10_000)],
            prop_oneof![Just(0u64), 0u64..5, 0u64..40, 0u64..300],
            prop_oneof![0u64..20, 0u64..300, 300u64..900],
            prop_oneof![Just(0u64), 1u64..50],
        )
            .prop_map(|(founders, block, noise, density, missing)| Shape {
                founders,
                block,
                noise,
                density,
                missing,
            })
    }

    fn counts_of(c: &ChunkIn) -> Vec<[u32; 2]> {
        c.snp
            .iter()
            .chain(&c.indel)
            .map(|s| [s.carriers.len() as u32, s.missing.len() as u32])
            .collect()
    }

    /// `encode_calls` on `c`'s hap-major form.
    fn run_encode_calls(
        c: &ChunkIn,
        coding: Option<HapCoding>,
        s: &mut EncodeScratch,
    ) -> Result<(Vec<u8>, bool), ChunkError> {
        let (snp, indel, car, mis, vals) = hap_major(c);
        let fields: Vec<(bool, &[u32])> = c
            .format
            .iter()
            .zip(&vals)
            .map(|(f, v)| (f.is_float, v.as_slice()))
            .collect();
        encode_calls(
            &snp,
            &indel,
            c.n_haps,
            c.ploidy,
            &car,
            &mis,
            &fields,
            &counts_of(c),
            coding,
            s,
        )
    }

    /// Every level of the planner, built from `c`.
    fn all_levels(c: &ChunkIn, p: &mut DictPlanner) {
        let (_, _, car, mis, _) = hap_major(c);
        let n = c.snp.len() + c.indel.len();
        let calls = Calls::Hap {
            car: &car,
            mis: &mis,
        };
        p.begin(calls, n, c.n_haps as usize, 6);
        p.fill(calls, 0, n.div_ceil(64)).unwrap();
        p.merge(1);
        p.merge(2);
    }

    /// Test 1: the planner's cost equals the old exact cost at each level.
    fn check_costs(c: &ChunkIn, p: &mut DictPlanner) {
        all_levels(c, p);
        let sites: Vec<&SiteIn> = c.snp.iter().chain(&c.indel).collect();
        for (l, log2_s) in DICT_LOG2_S.into_iter().enumerate() {
            assert_eq!(
                p.cost_bits(l),
                oracle::dict_cost_bits(&sites, c.n_haps, log2_s),
                "log2_s {log2_s}"
            );
        }
    }

    /// Test 2: the lower bound holds, so no skipped level could have won.
    /// Returns (levels built, old pick, best dictionary / legacy in permille).
    fn check_skip(c: &ChunkIn, p: &mut DictPlanner) -> (usize, HapCoding, u64) {
        all_levels(c, p);
        let sites: Vec<&SiteIn> = c.snp.iter().chain(&c.indel).collect();
        let costs = DICT_LOG2_S.map(|s| oracle::dict_cost_bits(&sites, c.n_haps, s));
        for (l, u) in [(0, 1), (0, 2), (1, 2)] {
            let bound = p.bound_bits(l, u);
            assert!(bound <= costs[u], "bound {l}->{u}: {bound} > {}", costs[u]);
        }
        let want = old_choose_coding(c);
        assert_eq!(choose_coding(c), want);
        let (_, _, car, mis, _) = hap_major(c);
        let n = sites.len();
        let legacy = legacy_cost_bits(c);
        let calls = Calls::Hap {
            car: &car,
            mis: &mis,
        };
        let pick = p.choose(calls, n, c.n_haps as usize, legacy).unwrap();
        let got = pick.map_or(HapCoding::Legacy, |l| HapCoding::Dict {
            log2_s: DICT_LOG2_S[l],
        });
        assert_eq!(got, want);
        let best = costs.into_iter().min().unwrap();
        (p.n_levels(), want, best * 1000 / legacy.max(1))
    }

    /// Test 3: `encode_calls` equals the old encoder, picked and forced,
    /// without and with FORMAT.
    fn check_encode(c: &mut ChunkIn, seed: u64, s: &mut EncodeScratch) {
        let coding = old_choose_coding(c);
        let (got, dict) = run_encode_calls(c, None, s).unwrap();
        assert_eq!(got, old_encode_chunk_with(c, coding), "picked {coding:?}");
        assert_eq!(dict, coding != HapCoding::Legacy);
        assert_eq!(encode_chunk(c), got);
        let forced = std::iter::once(HapCoding::Legacy)
            .chain((MIN_LOG2_S..=MAX_LOG2_S).map(|log2_s| HapCoding::Dict { log2_s }));
        for coding in forced {
            let want = old_encode_chunk_with(c, coding);
            let (got, dict) = run_encode_calls(c, Some(coding), s).unwrap();
            assert_eq!(got, want, "forced {coding:?}");
            assert_eq!(dict, coding != HapCoding::Legacy);
            assert_eq!(encode_chunk_with(c, coding), want, "site-major {coding:?}");
        }
        c.format = gen_format(&mut Rng(seed), &c.snp, &c.indel, c.ploidy, 3);
        let want = reference_encode_chunk(c);
        for coding in [None, Some(HapCoding::Legacy)] {
            assert_eq!(
                run_encode_calls(c, coding, s).unwrap(),
                (want.clone(), false)
            );
        }
        assert!(run_encode_calls(c, Some(HapCoding::Dict { log2_s: 6 }), s).is_err());
        assert_eq!(encode_chunk(c), want);
        c.format.clear();
    }

    /// A forced window size is encoded a bounded run of windows at a time;
    /// enough haps and sites make every size take several runs.
    #[test]
    fn forced_windows_across_slabs_equal_old_encoder() {
        let sh = Shape {
            founders: 4,
            block: 256,
            noise: 5,
            density: 40,
            missing: 3,
        };
        // 2048 haps: 64 base windows a slab, against 147 of 64 sites.
        let c = gen_shaped(11, 2048, 9000, 400, sh);
        let mut s = EncodeScratch::default();
        for log2_s in MIN_LOG2_S..=MAX_LOG2_S {
            let coding = HapCoding::Dict { log2_s };
            let want = old_encode_chunk_with(&c, coding);
            assert_eq!(encode_chunk_with(&c, coding), want, "site-major {log2_s}");
            let (got, _) = run_encode_calls(&c, Some(coding), &mut s).unwrap();
            assert_eq!(got, want, "hap-major {log2_s}");
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(192))]

        #[test]
        fn planner_cost_equals_old_cost(
            seed in any::<u64>(),
            n_haps in 2u32..=300,
            n_snp in 0usize..=500,
            n_indel in 0usize..=200,
            sh in shapes(),
        ) {
            let c = gen_shaped(seed, n_haps, n_snp, n_indel, sh);
            check_costs(&c, &mut DictPlanner::default());
        }

        #[test]
        fn skip_rule_never_skips_a_winner(
            seed in any::<u64>(),
            n_haps in 2u32..=300,
            n_snp in 0usize..=500,
            n_indel in 0usize..=200,
            sh in shapes(),
        ) {
            let c = gen_shaped(seed, n_haps, n_snp, n_indel, sh);
            check_skip(&c, &mut DictPlanner::default());
        }

        #[test]
        fn encode_calls_equals_old_encoder(
            seed in any::<u64>(),
            n_haps in 2u32..=300,
            n_snp in 0usize..=500,
            n_indel in 0usize..=200,
            sh in shapes(),
        ) {
            let mut c = gen_shaped(seed, n_haps, n_snp, n_indel, sh);
            check_encode(&mut c, seed, &mut EncodeScratch::default());
        }

        /// Test 4: the window edges of every level.
        #[test]
        fn window_edges_equal_old_encoder(
            seed in any::<u64>(),
            n_haps in 2u32..=300,
            n in prop::sample::select(vec![0usize, 1, 64, 65, 128, 129, 256, 257, 512]),
            indel_share in 0usize..=4,
            sh in shapes(),
        ) {
            let n_indel = n * indel_share / 4;
            let mut c = gen_shaped(seed, n_haps, n - n_indel, n_indel, sh);
            let mut s = EncodeScratch::default();
            check_costs(&c, &mut s.dict);
            check_skip(&c, &mut s.dict);
            check_encode(&mut c, seed, &mut s);
        }
    }

    #[test]
    fn every_window_edge_with_and_without_missing() {
        let mut s = EncodeScratch::default();
        for n in [0usize, 1, 64, 65, 128, 129, 256, 257, 512] {
            for (founders, missing) in [(0, 0), (0, 30), (4, 0), (4, 30)] {
                let sh = Shape {
                    founders,
                    block: 128,
                    noise: 2,
                    density: 200,
                    missing,
                };
                let mut c = gen_shaped(n as u64, 130, n - n / 3, n / 3, sh);
                check_costs(&c, &mut s.dict);
                check_skip(&c, &mut s.dict);
                check_encode(&mut c, n as u64, &mut s);
            }
        }
    }

    /// The skip rule near the margin: a sweep from shared to private
    /// haplotypes must hit skipped levels, coarser winners and best costs
    /// close to 950 permille of legacy.
    #[test]
    fn skip_rule_sweep_near_threshold() {
        let mut p = DictPlanner::default();
        let (mut skipped, mut coarse, mut near, mut won_near) = (0, 0, 0, 0);
        for step in 0..120u64 {
            for (founders, block, n_haps, n) in [
                (2, 10_000, 64, 600),
                (4, 256, 200, 700),
                (8, 64, 120, 300),
                (3, 10_000, 300, 513),
            ] {
                // Noise rises quadratically: fine steps where haplotypes are
                // shared (coarse windows win), coarse ones up to private.
                let sh = Shape {
                    founders,
                    block,
                    noise: step * step / 40,
                    density: 80 + 5 * step,
                    missing: (step % 5 == 4) as u64 * 8,
                };
                let c = gen_shaped(step, n_haps, n, n / 10, sh);
                let (levels, pick, ratio) = check_skip(&c, &mut p);
                skipped += (levels < 3) as u32;
                coarse += matches!(pick, HapCoding::Dict { log2_s: 7 | 8 }) as u32;
                near += (900..=1000).contains(&ratio) as u32;
                won_near += ((900..=950).contains(&ratio) && pick != HapCoding::Legacy) as u32;
            }
        }
        assert!(
            skipped > 20 && coarse > 20 && near > 10 && won_near > 0,
            "skipped {skipped} coarse {coarse} near {near} won_near {won_near}"
        );
    }

    #[test]
    fn encode_calls_rejects_overlap_and_bad_shapes() {
        let c = founder_chunk(64, 100);
        let (snp, indel, car, _, _) = hap_major(&c);
        let counts = counts_of(&c);
        let mut s = EncodeScratch::default();
        for coding in [
            None,
            Some(HapCoding::Legacy),
            Some(HapCoding::Dict { log2_s: 6 }),
        ] {
            // The same calls as carriers and as missing.
            let e = encode_calls(
                &snp,
                &indel,
                64,
                2,
                &car,
                &car,
                &[],
                &counts,
                coding,
                &mut s,
            );
            assert!(e.is_err(), "{coding:?}");
            let e = encode_calls(
                &snp,
                &indel,
                64,
                2,
                &car,
                &car,
                &[],
                &counts[1..],
                coding,
                &mut s,
            );
            assert!(e.is_err(), "{coding:?}");
        }
    }

    // -------------------------------------------------------- planning timing

    /// Chunk `bytes` (no FORMAT) back into encoder input.
    fn rebuild(bytes: &[u8]) -> ChunkIn {
        let v = ChunkView::parse(bytes).unwrap();
        assert_eq!(v.n_format_fields(), 0);
        let n_snp = v.n_sites(Class::Snp);
        let n = n_snp + v.n_sites(Class::Indel);
        let mut sites: Vec<SiteIn> = (0..n)
            .map(|i| {
                let s = v.site(i);
                SiteIn {
                    pos_off: s.pos_off,
                    key: s.key,
                    cont_start: s.cont_start,
                    del_len: s.del_len,
                    carriers: vec![],
                    missing: vec![],
                    dup: s.dup,
                }
            })
            .collect();
        for h in 0..v.n_haps() {
            for i in calls(&v, h, 0..n, CallKind::Carrier) {
                sites[i as usize].carriers.push(h);
            }
            for i in calls(&v, h, 0..n, CallKind::Missing) {
                sites[i as usize].missing.push(h);
            }
        }
        let indel = sites.split_off(n_snp as usize);
        ChunkIn {
            n_haps: v.n_haps(),
            ploidy: 2,
            snp: sites,
            indel,
            format: vec![],
        }
    }

    fn best_of(n: usize, mut f: impl FnMut()) -> f64 {
        (0..n)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .fold(f64::MAX, f64::min)
    }

    /// Old against new planning on one chunk; returns old / new planning.
    fn time_chunk(name: &str, c: &ChunkIn) -> f64 {
        const REPS: usize = 15;
        let (_, _, car, mis, _) = hap_major(c);
        let (n, nh) = (c.snp.len() + c.indel.len(), c.n_haps as usize);
        let counts = counts_of(c);
        let mut s = EncodeScratch::default();
        let want = old_choose_coding(c);
        let old = best_of(REPS, || {
            assert_eq!(std::hint::black_box(old_choose_coding(c)), want);
        });
        // What `encode_calls` does before it encodes.
        let new = best_of(REPS, || {
            let legacy = legacy_cost(&c.snp, &c.indel, c.n_haps, &counts);
            let calls = Calls::Hap {
                car: &car,
                mis: &mis,
            };
            std::hint::black_box(s.dict.choose(calls, n, nh, legacy).unwrap());
        });
        let site_major = best_of(REPS, || {
            std::hint::black_box(choose_coding(c));
        });
        let old_total = best_of(REPS, || {
            std::hint::black_box(old_encode_chunk_with(c, old_choose_coding(c)));
        });
        // What a site-major writer does: `choose_coding`, then
        // `encode_chunk_with`.
        let writer = best_of(REPS, || {
            std::hint::black_box(encode_chunk_with(c, choose_coding(c)));
        });
        let new_total = best_of(REPS, || {
            std::hint::black_box(
                encode_calls(
                    &c.snp,
                    &c.indel,
                    c.n_haps,
                    c.ploidy,
                    &car,
                    &mis,
                    &[],
                    &counts,
                    None,
                    &mut s,
                )
                .unwrap(),
            );
        });
        println!(
            "{name}: {n} sites x {nh} haps, {} calls, {want:?}\n  planning ms: old {old:.2}, new {new:.2} \
             ({:.1}x), new choose_coding (site-major) {site_major:.2}\n  plan+encode ms: old \
             {old_total:.2}, new {new_total:.2} ({:.1}x), site-major writer {writer:.2} ({:.1}x)",
            car.site.len(),
            old / new,
            old_total / new_total,
            old_total / writer,
        );
        old / new
    }

    /// `cargo test --release ... planning_speed -- --ignored --nocapture`.
    /// `SVAR3_TIMING_STORE` names a FORMAT-free SVAR3 store to take chunks from.
    #[test]
    #[ignore = "release-mode timing"]
    fn planning_speed() {
        let dir = std::env::var("SVAR3_TIMING_STORE")
            .unwrap_or_else(|_| "/root/svar3-biobank-data/svar2_out/base_n1M.svar3".into());
        let dir = std::path::Path::new(&dir).join("22");
        let read = |f: &str| std::fs::read(dir.join(f)).unwrap();
        let (off, len, chunks) = (
            read("chunk_offset.bin"),
            read("chunk_len.bin"),
            read("chunks.bin"),
        );
        let n = len.len() / 4;
        let mut worst = f64::MAX;
        for i in [0, n / 2, n - 2] {
            let o = u64::from_le_bytes(off[8 * i..8 * i + 8].try_into().unwrap()) as usize;
            let l = u32::from_le_bytes(len[4 * i..4 * i + 4].try_into().unwrap()) as usize;
            let bytes = &chunks[o..o + l];
            let c = rebuild(bytes);
            assert_eq!(encode_chunk(&c), bytes, "rebuilt chunk {i} re-encodes");
            worst = worst.min(time_chunk(&format!("store chunk {i}"), &c));
        }
        for (name, founders, block, noise) in [
            ("linked, coarse", 8, 10_000, 1),
            ("linked, recombining", 16, 256, 3),
        ] {
            let sh = Shape {
                founders,
                block,
                noise,
                density: 60,
                missing: 0,
            };
            let c = gen_shaped(7, 1024, 20_000, 2_000, sh);
            time_chunk(name, &c);
        }
        assert!(worst >= 4.0, "store chunk planning only {worst:.2}x faster");
    }
}
