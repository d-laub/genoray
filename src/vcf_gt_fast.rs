//! Fast GT decode for the VCF/BCF reader (`vcf_reader`).
//!
//! The htslib route costs ~76 ms/record at 1M samples: `vcf_parse` (~21 ms),
//! then widening `FORMAT/GT` int8 -> int32, a `Vec<&[i32]>` of S slices, a
//! gather loop, and a dense `Vec<i32>` per record. Most records are almost
//! entirely hom-ref, so this module scans the raw GT bytes (text columns or
//! BCF int8) with word-at-a-time compares, skipping all-REF runs, and emits
//! only the non-REF *events*. Events are then mapped through the sample
//! selection into [`Calls`] (sparse carriers, or a dense vector when the row is
//! dense enough that carriers would cost more memory than a presence mask).
//!
//! Anything the scanners do not recognise (multi-digit alleles, ploidy != 2,
//! extra subfields, odd separators) makes them return `false`, and the caller
//! re-reads the record through htslib. The output is identical either way.

use crate::record_source::{Calls, Carriers, PhaseFlags};
use std::sync::atomic::{AtomicBool, Ordering};

/// Which GT decoder a [`crate::vcf_reader::VcfRecordSource`] may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum GtDecode {
    /// Use the fast scanners where applicable, htslib per record otherwise.
    #[default]
    Auto,
    /// Always decode through htslib (differential tests, A/B benches).
    ForceHtslib,
}

static FORCE_HTSLIB: AtomicBool = AtomicBool::new(false);

/// Process-wide default for new sources; flipped only by the private
/// `_debug_force_htslib_gt` test hook so store-level differential tests can
/// build the same store both ways. Not a user-facing knob.
pub fn set_force_htslib(on: bool) {
    FORCE_HTSLIB.store(on, Ordering::Relaxed);
}

/// Private test hook (`genoray._core._debug_force_htslib_gt`): route GT decode
/// through htslib for sources opened afterwards. Output is byte-identical
/// either way; this exists so store-level differential tests can prove it.
#[pyo3::pyfunction]
pub(crate) fn _debug_force_htslib_gt(on: bool) {
    set_force_htslib(on);
}

impl GtDecode {
    pub(crate) fn current() -> Self {
        if FORCE_HTSLIB.load(Ordering::Relaxed) {
            GtDecode::ForceHtslib
        } else {
            GtDecode::Auto
        }
    }
}

/// Allele code for a missing allele inside an [`Ev`].
const MISSING: u8 = 0xFF;

/// One non-hom-ref sample: header-column index plus its two decoded alleles.
#[derive(Debug, Clone, Copy)]
pub struct Ev {
    j: u32,
    /// `a | b << 8 | phased << 16`; allele codes are the allele index or
    /// [`MISSING`]; `phased` is the separator (text) / phase bit (BCF) before
    /// the second allele.
    packed: u32,
}

impl Ev {
    #[inline]
    fn new(j: usize, a: u8, b: u8, phased: bool) -> Self {
        Ev {
            j: j as u32,
            packed: a as u32 | (b as u32) << 8 | (phased as u32) << 16,
        }
    }
    #[inline]
    fn a(self) -> u8 {
        self.packed as u8
    }
    #[inline]
    fn b(self) -> u8 {
        (self.packed >> 8) as u8
    }
    #[inline]
    fn phased(self) -> bool {
        (self.packed >> 16) & 1 == 1
    }
}

#[inline]
fn load_u32(p: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(p[off..off + 4].try_into().unwrap())
}

#[inline]
fn load_u64(p: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(p[off..off + 8].try_into().unwrap())
}

const REF_WORD_PHASED: u32 = u32::from_le_bytes(*b"0|0\t");
const REF_WORD_UNPHASED: u32 = u32::from_le_bytes(*b"0/0\t");

/// Validate one non-reference-word text sample word and record it as an event.
/// `false` = not a plain single-digit diploid call.
#[inline]
fn push_text(evs: &mut Vec<Ev>, j: usize, w: u32) -> bool {
    let [c0, sep, c1, tab] = w.to_le_bytes();
    if (sep != b'|' && sep != b'/') || tab != b'\t' {
        return false;
    }
    let code = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'.' => Some(MISSING),
        _ => None,
    };
    match (code(c0), code(c1)) {
        (Some(a), Some(b)) => {
            evs.push(Ev::new(j, a, b, sep == b'|'));
            true
        }
        _ => false,
    }
}

/// The spelling of hom-ref (`0|0\t` vs `0/0\t`) that dominates the first
/// samples of the record; only a speed heuristic, never affects the result.
fn pick_ref_word(region: &[u8], n: usize) -> u32 {
    let head = (n - 1).min(16);
    let unphased = (0..head)
        .filter(|&j| load_u32(region, 4 * j) == REF_WORD_UNPHASED)
        .count();
    let phased = (0..head)
        .filter(|&j| load_u32(region, 4 * j) == REF_WORD_PHASED)
        .count();
    if unphased > phased {
        REF_WORD_UNPHASED
    } else {
        REF_WORD_PHASED
    }
}

/// Scan `n` diploid GT sample columns of a text VCF line (`region` is the
/// bytes after `FORMAT\t`, with no trailing newline) for samples that are not
/// hom-ref.
///
/// The fast-skipped "reference word" is whichever of `0/0\t` / `0|0\t`
/// dominates the first samples ([`pick_ref_word`]), so unphased files keep the SWAR skip. Samples spelled the
/// other way are merely decoded as (harmless, all-ref) events, so a record
/// mixing both spellings is still decoded exactly.
///
/// Every sample must be exactly `a<sep>b` with single-character alleles; since
/// every checked 4-byte window then ends in a tab and the total length is
/// `4n - 1`, the column boundaries are provably the assumed ones.
pub fn scan_text(region: &[u8], n: usize, evs: &mut Vec<Ev>) -> bool {
    evs.clear();
    if n == 0 || region.len() != 4 * n - 1 {
        return false;
    }
    let full = n - 1;
    let ref_word = pick_ref_word(region, n);
    let ref_word2 = (ref_word as u64) | ((ref_word as u64) << 32);
    let mut j = 0usize;
    while j + 16 <= full {
        let p = &region[4 * j..4 * j + 64];
        let mut acc = 0u64;
        for k in 0..8 {
            acc |= load_u64(p, 8 * k) ^ ref_word2;
        }
        if acc != 0 {
            for k in 0..16 {
                let w = load_u32(p, 4 * k);
                if w != ref_word && !push_text(evs, j + k, w) {
                    return false;
                }
            }
        }
        j += 16;
    }
    while j < full {
        let w = load_u32(region, 4 * j);
        if w != ref_word && !push_text(evs, j, w) {
            return false;
        }
        j += 1;
    }
    // The last sample has no trailing tab; supply it.
    let last = &region[4 * full..];
    let w = u32::from_le_bytes([last[0], last[1], last[2], b'\t']);
    w == ref_word || push_text(evs, full, w)
}

#[inline]
fn bcf_code(e: i8) -> u8 {
    if e >= 2 {
        ((e >> 1) - 1) as u8
    } else {
        MISSING
    }
}

/// Scan `n` diploid BCF int8 GT samples (`bytes.len() == 2n`) for non-REF
/// samples. BCF encodes allele `i` as `(i + 1) << 1 | phased`; anything below 2
/// is missing / vector-end padding, exactly as the htslib-widened route reads
/// it. A sample is hom-ref iff both bytes have `(e & 0xFE) == 2`.
pub(crate) fn scan_bcf_i8(bytes: &[u8], n: usize, evs: &mut Vec<Ev>) -> bool {
    evs.clear();
    if bytes.len() != 2 * n {
        return false;
    }
    const ONES: u64 = 0x0202_0202_0202_0202;
    const MASK: u64 = 0xFEFE_FEFE_FEFE_FEFE;
    let mut j = 0usize;
    while j + 4 <= n {
        let w = load_u64(bytes, 2 * j);
        if w & MASK != ONES {
            for k in 0..4 {
                push_bcf(
                    evs,
                    j + k,
                    bytes[2 * (j + k)] as i8,
                    bytes[2 * (j + k) + 1] as i8,
                );
            }
        }
        j += 4;
    }
    while j < n {
        push_bcf(evs, j, bytes[2 * j] as i8, bytes[2 * j + 1] as i8);
        j += 1;
    }
    true
}

#[inline]
fn push_bcf(evs: &mut Vec<Ev>, j: usize, e0: i8, e1: i8) {
    if (e0 as u8 & 0xFE) == 2 && (e1 as u8 & 0xFE) == 2 {
        return;
    }
    evs.push(Ev::new(j, bcf_code(e0), bcf_code(e1), e1 & 1 == 1));
}

/// Header-column -> selected-sample mapping.
pub(crate) struct SampleMap {
    n_selected: usize,
    /// `None` = identity (`sample_indices == 0..n_header`).
    csr: Option<Csr>,
}

/// For each header column, the selected-sample indices that read it
/// (usually zero or one; duplicates allowed).
struct Csr {
    offsets: Vec<u32>,
    sel: Vec<u32>,
}

impl SampleMap {
    /// `None` if any index is out of the header's range (callers then stay on
    /// the htslib route, which owns that failure mode).
    pub(crate) fn new(sample_indices: &[usize], n_header: usize) -> Option<Self> {
        if sample_indices.iter().any(|&i| i >= n_header) {
            return None;
        }
        let identity = sample_indices.len() == n_header
            && sample_indices.iter().enumerate().all(|(s, &i)| s == i);
        if identity {
            return Some(SampleMap {
                n_selected: n_header,
                csr: None,
            });
        }
        let mut offsets = vec![0u32; n_header + 1];
        for &i in sample_indices {
            offsets[i + 1] += 1;
        }
        for h in 0..n_header {
            offsets[h + 1] += offsets[h];
        }
        let mut cursor = offsets.clone();
        let mut sel = vec![0u32; sample_indices.len()];
        for (s, &i) in sample_indices.iter().enumerate() {
            sel[cursor[i] as usize] = s as u32;
            cursor[i] += 1;
        }
        Some(SampleMap {
            n_selected: sample_indices.len(),
            csr: Some(Csr { offsets, sel }),
        })
    }
}

#[inline]
fn allele_val(code: u8) -> i32 {
    if code == MISSING { -1 } else { code as i32 }
}

/// Het-call phase tally for one event: a fully-called diploid call with two
/// different alleles contributes the phase of its second separator.
#[inline]
fn observe_phase(phase: &mut PhaseFlags, ev: Ev) {
    if !phase.is_saturated() && ev.a() != MISSING && ev.b() != MISSING && ev.a() != ev.b() {
        phase.observe(ev.phased());
    }
}

/// Rows this small never need the dense representation.
const MIN_SPARSE_CUT: usize = 16;

/// Turn scanned events into the record's [`Calls`], updating `phase`.
///
/// Sparse carriers while the event count is at most `columns / 64`; beyond that
/// a sparse list (8 B per carrier, retained until the chunk flushes) would cost
/// more than the dense presence mask (1 bit per column), so a dense vector is
/// returned for the assembler to mask. `scratch` is reused across records.
pub(crate) fn events_to_calls(
    evs: &[Ev],
    map: &SampleMap,
    phase: &mut PhaseFlags,
    scratch: &mut Vec<(u32, i32)>,
) -> Calls {
    let columns = map.n_selected * 2;
    let dense = evs.len() > (columns / 64).max(MIN_SPARSE_CUT);
    match (&map.csr, dense) {
        (None, false) => {
            let mut c = Carriers::new();
            for &ev in evs {
                observe_phase(phase, ev);
                let col = ev.j * 2;
                if ev.a() != 0 {
                    c.push(col, allele_val(ev.a()));
                }
                if ev.b() != 0 {
                    c.push(col + 1, allele_val(ev.b()));
                }
            }
            Calls::Sparse(c)
        }
        (None, true) => {
            let mut gt = vec![0i32; columns];
            for &ev in evs {
                observe_phase(phase, ev);
                let col = ev.j as usize * 2;
                gt[col] = allele_val(ev.a());
                gt[col + 1] = allele_val(ev.b());
            }
            Calls::Dense(gt)
        }
        (Some(csr), dense) => {
            scratch.clear();
            for &ev in evs {
                let (lo, hi) = (csr.offsets[ev.j as usize], csr.offsets[ev.j as usize + 1]);
                for &s in &csr.sel[lo as usize..hi as usize] {
                    observe_phase(phase, ev);
                    let col = s * 2;
                    if ev.a() != 0 {
                        scratch.push((col, allele_val(ev.a())));
                    }
                    if ev.b() != 0 {
                        scratch.push((col + 1, allele_val(ev.b())));
                    }
                }
            }
            if dense {
                let mut gt = vec![0i32; columns];
                for &(col, a) in scratch.iter() {
                    gt[col as usize] = a;
                }
                Calls::Dense(gt)
            } else {
                scratch.sort_unstable_by_key(|&(col, _)| col);
                let mut c = Carriers::new();
                for &(col, a) in scratch.iter() {
                    c.push(col, a);
                }
                Calls::Sparse(c)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Raw-line tabix reader for text VCF.
// ---------------------------------------------------------------------------

use rust_htslib::htslib;
use std::ffi::CString;

/// `bcf_sr_seek` queries `[start, MAX_CSI_COOR)`; match it so both readers walk
/// the same record stream.
const MAX_CSI_COOR: i64 = (1i64 << 44) - 1;

/// `hts_readrec_func` for tabix VCF lines.
///
/// htslib's `tbx_readrec` runs `tbx_parse1` over the *entire* line (a byte loop
/// that never exits early), which at a million samples costs as much as the
/// inflate. Only CHROM, POS, REF and an `END=` tag matter for the interval, all
/// in the first eight columns, so parse just those, with the same semantics as
/// `tbx_parse1` for `TBX_VCF`.
unsafe extern "C" fn readrec(
    fp: *mut htslib::BGZF,
    tbxv: *mut libc::c_void,
    sv: *mut libc::c_void,
    tid: *mut libc::c_int,
    beg: *mut htslib::hts_pos_t,
    end: *mut htslib::hts_pos_t,
) -> libc::c_int {
    // SAFETY: htslib passes the iterator's `tbx_t*` and our `kstring_t*`.
    unsafe {
        let s = sv as *mut htslib::kstring_t;
        let ret = htslib::bgzf_getline(fp, b'\n' as libc::c_int, s);
        if ret < 0 {
            return ret;
        }
        let line = std::slice::from_raw_parts((*s).s as *mut u8, (*s).l);
        let Some(iv) = parse_interval(line) else {
            return -2;
        };
        // `tbx_name2id` wants a NUL-terminated name: terminate in place, as
        // htslib's `get_intv` does, and restore.
        let chrom_end = iv.chrom_end;
        let line_ptr = (*s).s as *mut u8;
        let saved = *line_ptr.add(chrom_end);
        *line_ptr.add(chrom_end) = 0;
        let id = htslib::tbx_name2id(tbxv as *mut htslib::tbx_t, (*s).s);
        *line_ptr.add(chrom_end) = saved;
        if id < 0 {
            return -2;
        }
        *tid = id;
        *beg = iv.beg;
        *end = iv.end;
        ret
    }
}

struct Interval {
    chrom_end: usize,
    beg: i64,
    end: i64,
}

/// CHROM end offset plus 0-based `[beg, end)` of a VCF line, `END=` aware.
fn parse_interval(line: &[u8]) -> Option<Interval> {
    let t0 = tab_at(line, 0)?;
    let t1 = tab_at(line, t0 + 1)?;
    let t2 = tab_at(line, t1 + 1)?;
    let t3 = tab_at(line, t2 + 1)?;
    let t4 = tab_at(line, t3 + 1)?;
    let t5 = tab_at(line, t4 + 1)?;
    let t6 = tab_at(line, t5 + 1)?;
    let t7 = tab_at(line, t6 + 1)?;
    let info_end = tab_at(line, t7 + 1).unwrap_or(line.len());
    let pos = std::str::from_utf8(&line[t0 + 1..t1])
        .ok()?
        .parse::<i64>()
        .ok()?;
    let beg = (pos - 1).max(0);
    let mut end = (beg + (t3 - t2 - 1) as i64).max(1);
    let info = &line[t7 + 1..info_end];
    let tag = if info.starts_with(b"END=") {
        Some(4)
    } else {
        info.windows(5).position(|w| w == b";END=").map(|p| p + 5)
    };
    if let Some(off) = tag {
        let v = &info[off..];
        if v.first() != Some(&b'.') {
            let digits = v.iter().take_while(|b| b.is_ascii_digit()).count();
            if let Some(e) = std::str::from_utf8(&v[..digits])
                .ok()
                .and_then(|d| d.parse::<i64>().ok())
                && e > beg
            {
                end = e;
            }
        }
    }
    Some(Interval {
        chrom_end: t0,
        beg,
        end,
    })
}

/// Tabix-indexed text VCF read line by line, no `vcf_parse`.
///
/// Opened only for bgzipped VCF with a loadable tabix/CSI index; every other
/// input stays on the `bcf::IndexedReader` route.
pub struct TextReader {
    fp: *mut htslib::htsFile,
    tbx: *mut htslib::tbx_t,
    itr: *mut htslib::hts_itr_t,
    buf: htslib::kstring_t,
    tid: i32,
}

// SAFETY: the raw handles are owned exclusively by this struct (like
// rust-htslib's own readers, which are `Send`).
unsafe impl Send for TextReader {}

/// `hts_itr_query` failed.
#[derive(Debug)]
pub struct SeekError;

/// What [`TextReader::next_line`] found.
pub enum Line {
    Eof,
    Err(i32),
    Ok,
}

impl TextReader {
    /// `Some((reader, header))` iff `path` is a tabix-indexed, bgzipped text
    /// VCF that declares `chrom` in both header and index; `None` for anything
    /// else (the caller then uses the htslib route and its error reporting).
    pub fn open(
        path: &str,
        chrom: &str,
        threads: usize,
    ) -> Option<(Self, rust_htslib::bcf::header::HeaderView)> {
        let cpath = CString::new(path).ok()?;
        let cchrom = CString::new(chrom).ok()?;
        // SAFETY: plain htslib C API; every early return closes what was opened.
        unsafe {
            let fp = htslib::hts_open(cpath.as_ptr(), c"r".as_ptr());
            if fp.is_null() {
                return None;
            }
            let fmt = htslib::hts_get_format(fp);
            if (*fmt).format != htslib::htsExactFormat_vcf
                || (*fmt).compression != htslib::htsCompression_bgzf
            {
                htslib::hts_close(fp);
                return None;
            }
            let tbx = htslib::tbx_index_load(cpath.as_ptr());
            if tbx.is_null() {
                htslib::hts_close(fp);
                return None;
            }
            let tid = htslib::tbx_name2id(tbx, cchrom.as_ptr());
            let hdr = htslib::bcf_hdr_read(fp);
            if tid < 0 || hdr.is_null() {
                if !hdr.is_null() {
                    htslib::bcf_hdr_destroy(hdr);
                }
                htslib::tbx_destroy(tbx);
                htslib::hts_close(fp);
                return None;
            }
            if threads > 0 {
                htslib::hts_set_threads(fp, threads as i32);
            }
            let header = rust_htslib::bcf::header::HeaderView::from_ptr(hdr);
            Some((
                TextReader {
                    fp,
                    tbx,
                    itr: std::ptr::null_mut(),
                    buf: htslib::kstring_t {
                        l: 0,
                        m: 0,
                        s: std::ptr::null_mut(),
                    },
                    tid,
                },
                header,
            ))
        }
    }

    /// Position at `start` (0-based) on the opened contig; records are then
    /// read to the end of the contig, matching `bcf_sr_seek`.
    pub fn seek(&mut self, start: u32) -> Result<(), SeekError> {
        // SAFETY: `tbx` is live; the previous iterator (if any) is ours.
        unsafe {
            if !self.itr.is_null() {
                htslib::hts_itr_destroy(self.itr);
                self.itr = std::ptr::null_mut();
            }
            let itr = htslib::hts_itr_query(
                (*self.tbx).idx,
                self.tid,
                start as i64,
                MAX_CSI_COOR,
                Some(readrec),
            );
            if itr.is_null() {
                return Err(SeekError);
            }
            self.itr = itr;
        }
        Ok(())
    }

    /// Read the next line into the internal buffer ([`Self::line`]).
    pub fn next_line(&mut self) -> Line {
        if self.itr.is_null() {
            return Line::Eof;
        }
        // SAFETY: `fp`/`itr`/`tbx` are live and `buf` is a valid kstring.
        let ret = unsafe {
            htslib::hts_itr_next(
                htslib::hts_get_bgzfp(self.fp),
                self.itr,
                &mut self.buf as *mut htslib::kstring_t as *mut libc::c_void,
                self.tbx as *mut libc::c_void,
            )
        };
        match ret {
            r if r >= 0 => Line::Ok,
            -1 => Line::Eof,
            r => Line::Err(r),
        }
    }

    /// The line read by the last successful [`Self::next_line`] (no newline).
    pub fn line(&self) -> &[u8] {
        if self.buf.s.is_null() {
            return &[];
        }
        // SAFETY: htslib guarantees `s[..l]` is initialised.
        unsafe { std::slice::from_raw_parts(self.buf.s as *const u8, self.buf.l) }
    }

    /// Parse the current line with htslib's `vcf_parse` into `rec` (the
    /// per-record fallback). Destroys the line buffer's tabs, so call only
    /// after every raw-line use. Returns the htslib status (0 = ok).
    ///
    /// # Safety
    /// `hdr` and `rec` must be live htslib handles, `rec` from `bcf_init`.
    pub unsafe fn parse_into(
        &mut self,
        hdr: *mut htslib::bcf_hdr_t,
        rec: *mut htslib::bcf1_t,
    ) -> i32 {
        // SAFETY: `hdr`/`rec` are the caller's live header and record.
        unsafe {
            let r = htslib::vcf_parse(&mut self.buf, hdr, rec);
            if r == 0 {
                htslib::bcf_unpack(rec, htslib::BCF_UN_ALL as i32);
            }
            r
        }
    }
}

impl Drop for TextReader {
    fn drop(&mut self) {
        // SAFETY: each handle is owned here and released exactly once.
        unsafe {
            if !self.itr.is_null() {
                htslib::hts_itr_destroy(self.itr);
            }
            htslib::tbx_destroy(self.tbx);
            htslib::hts_close(self.fp);
            libc::free(self.buf.s as *mut libc::c_void);
        }
    }
}

/// Split the fixed VCF columns of a raw line without touching it.
pub(crate) struct Fixed<'a> {
    /// 0-based POS.
    pub pos: u32,
    pub reference: &'a [u8],
    /// Comma-joined ALT column.
    pub alt: &'a [u8],
    /// Offset of the first sample column when `FORMAT == "GT"`, else `None`.
    pub gt_samples: Option<usize>,
}

#[inline]
fn tab_at(line: &[u8], from: usize) -> Option<usize> {
    if from > line.len() {
        return None;
    }
    // SAFETY: `from <= len`, so the range is inside the slice.
    let p = unsafe {
        libc::memchr(
            line.as_ptr().add(from) as *const libc::c_void,
            b'\t' as i32,
            line.len() - from,
        )
    };
    if p.is_null() {
        None
    } else {
        Some(p as usize - line.as_ptr() as usize)
    }
}

/// `None` if the line is not a plain VCF data line this module trusts
/// (the caller then runs it through htslib).
pub(crate) fn parse_fixed(line: &[u8]) -> Option<Fixed<'_>> {
    let t0 = tab_at(line, 0)?;
    let t1 = tab_at(line, t0 + 1)?;
    let t2 = tab_at(line, t1 + 1)?;
    let t3 = tab_at(line, t2 + 1)?;
    let t4 = tab_at(line, t3 + 1)?;
    let t5 = tab_at(line, t4 + 1)?;
    let t6 = tab_at(line, t5 + 1)?;
    let t7 = tab_at(line, t6 + 1)?;
    let t8 = tab_at(line, t7 + 1);
    let pos_s = &line[t0 + 1..t1];
    if pos_s.is_empty() || pos_s.len() > 9 || !pos_s.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let pos1: u32 = std::str::from_utf8(pos_s).ok()?.parse().ok()?;
    if pos1 == 0 {
        return None;
    }
    let reference = &line[t2 + 1..t3];
    let alt = &line[t3 + 1..t4];
    if reference.is_empty() || alt.is_empty() {
        return None;
    }
    let gt_samples = match t8 {
        Some(t8) if &line[t7 + 1..t8] == b"GT" => Some(t8 + 1),
        _ => None,
    };
    Some(Fixed {
        pos: pos1 - 1,
        reference,
        alt,
        gt_samples,
    })
}

/// ALT alleles of a [`Fixed`] line; `None` on an empty allele (`A,,T`).
pub(crate) fn split_alts(alt: &[u8]) -> Option<Vec<&[u8]>> {
    if alt == b"." {
        return Some(Vec::new());
    }
    let v: Vec<&[u8]> = alt.split(|&b| b == b',').collect();
    if v.iter().any(|a| a.is_empty()) {
        None
    } else {
        Some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(samples: &[&str]) -> Vec<u8> {
        samples.join("\t").into_bytes()
    }

    fn calls(samples: &[&str]) -> Option<(Vec<(u32, i32)>, PhaseFlags)> {
        let region = text(samples);
        let mut evs = Vec::new();
        if !scan_text(&region, samples.len(), &mut evs) {
            return None;
        }
        let map = SampleMap::new(&(0..samples.len()).collect::<Vec<_>>(), samples.len()).unwrap();
        let mut phase = PhaseFlags::NONE;
        let c = events_to_calls(&evs, &map, &mut phase, &mut Vec::new());
        Some((c.iter_non_ref().collect(), phase))
    }

    #[test]
    fn text_scan_decodes_calls_and_phase() {
        let (c, p) = calls(&["0|0", "0|1", "1/0", "./.", "2|2", ".|1"]).unwrap();
        assert_eq!(
            c,
            vec![
                (3, 1),
                (4, 1),
                (6, -1),
                (7, -1),
                (8, 2),
                (9, 2),
                (10, -1),
                (11, 1)
            ]
        );
        assert_eq!(
            p,
            PhaseFlags {
                phased: true,
                unphased: true
            }
        );
    }

    #[test]
    fn unphased_ref_rows_stay_sparse() {
        // 128 columns of 0/0 with one het: the SWAR skip must treat 0/0 as ref.
        let mut s = vec!["0/0"; 128];
        s[70] = "0/1";
        let region = text(&s);
        let mut evs = Vec::new();
        assert!(scan_text(&region, 128, &mut evs));
        assert_eq!(evs.len(), 1);
        // Mixed spellings: the other spelling is an (all-ref) event, decoded exactly.
        let mut m = vec!["0/0"; 40];
        m[3] = "0|0";
        m[20] = "1|1";
        m[39] = "0|0";
        let region = text(&m);
        assert!(scan_text(&region, 40, &mut evs));
        let map = SampleMap::new(&(0..40).collect::<Vec<_>>(), 40).unwrap();
        let c = events_to_calls(&evs, &map, &mut PhaseFlags::default(), &mut Vec::new());
        assert_eq!(c.iter_non_ref().collect::<Vec<_>>(), vec![(40, 1), (41, 1)]);
        let mut p = vec!["0|0"; 40];
        p[0] = "0/0";
        p[7] = "0/1";
        assert!(scan_text(&text(&p), 40, &mut evs));
        let c = events_to_calls(&evs, &map, &mut PhaseFlags::default(), &mut Vec::new());
        assert_eq!(c.iter_non_ref().collect::<Vec<_>>(), vec![(15, 1)]);
    }

    #[test]
    fn text_scan_rejects_irregular_input() {
        assert!(calls(&["0|0", "10|0"]).is_none(), "multi-digit allele");
        assert!(calls(&["0|0", "1"]).is_none(), "haploid");
        assert!(calls(&["0|0", "0|1|0"]).is_none(), "triploid");
        assert!(calls(&["0|0", "0:1"]).is_none(), "bad separator");
        assert!(calls(&["0|0", "a|0"]).is_none(), "non-digit");
    }

    #[test]
    fn dense_rows_switch_to_a_dense_vector() {
        let mut s = vec!["0|0"; 128];
        for slot in s.iter_mut().take(20) {
            *slot = "1|0";
        }
        let region = text(&s);
        let mut evs = Vec::new();
        assert!(scan_text(&region, 128, &mut evs));
        let map = SampleMap::new(&(0..128).collect::<Vec<_>>(), 128).unwrap();
        let c = events_to_calls(&evs, &map, &mut PhaseFlags::default(), &mut Vec::new());
        assert!(matches!(c, Calls::Dense(_)));
        assert_eq!(c.n_non_ref(), 20);
    }

    #[test]
    fn bcf_scan_matches_text_scan() {
        // 0|0 0|1 1/0 ./. 2|2 .|1  (phase bit on the 2nd allele, first allele bit ignored)
        let bytes: Vec<u8> = vec![2, 3, 2, 5, 4, 2, 0, 0, 6, 7, 1, 5];
        let mut evs = Vec::new();
        assert!(scan_bcf_i8(&bytes, 6, &mut evs));
        let map = SampleMap::new(&(0..6).collect::<Vec<_>>(), 6).unwrap();
        let mut phase = PhaseFlags::NONE;
        let c = events_to_calls(&evs, &map, &mut phase, &mut Vec::new());
        let got: Vec<_> = c.iter_non_ref().collect();
        assert_eq!(
            got,
            vec![
                (3, 1),
                (4, 1),
                (6, -1),
                (7, -1),
                (8, 2),
                (9, 2),
                (10, -1),
                (11, 1)
            ]
        );
        assert_eq!(
            phase,
            PhaseFlags {
                phased: true,
                unphased: true
            }
        );
    }

    #[test]
    fn subset_and_reorder_sorts_carriers() {
        let region = text(&["0|0", "0|1", "1|1", "0|0"]);
        let mut evs = Vec::new();
        assert!(scan_text(&region, 4, &mut evs));
        // select header cols [2, 1, 1] -> selected samples 0,1,2
        let map = SampleMap::new(&[2, 1, 1], 4).unwrap();
        let mut phase = PhaseFlags::NONE;
        let c = events_to_calls(&evs, &map, &mut phase, &mut Vec::new());
        let got: Vec<_> = c.iter_non_ref().collect();
        assert_eq!(got, vec![(0, 1), (1, 1), (3, 1), (5, 1)]);
        assert!(SampleMap::new(&[9], 4).is_none());
    }
}
