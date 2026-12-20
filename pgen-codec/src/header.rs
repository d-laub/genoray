//! PGEN header and record index (spec §2.1–2.2, record-length limit of §2.3, footer §2.4).
//!
//! [`PgenHeader::parse`] reads only the fixed-size prefix, the block-offset array and the
//! header extensions. Each block's type/length/allele-count/provisional-REF arrays are
//! decoded on demand by the query methods (which therefore validate a block when it is
//! first touched, not at parse time).

use crate::bits::{Cursor, check_zero_tail, get_bits};
use crate::{PgenError, Result};
use std::sync::OnceLock;

/// Variants per header block (spec §2.2.4).
const BLOCK: u64 = 1 << 16;
/// Maximum variant-record length (spec §2.3).
const MAX_REC_LEN: u64 = 4_294_736_160;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageMode {
    Bed,               // 0x01
    Fixed,             // 0x02
    FixedDosage,       // 0x03
    FixedPhasedDosage, // 0x04
    Var,               // 0x10
    VarExt,            // 0x11
    ExtIndex,          // 0x20
    ExtIndexExt,       // 0x21
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordInfo {
    pub rtype: u8,
    pub offset: u64,
    pub len: u32,
}

fn invalid(what: &'static str, detail: impl Into<String>) -> PgenError {
    PgenError::Invalid {
        what,
        detail: detail.into(),
    }
}

fn bytes_for_w(n: u32) -> u64 {
    u64::from(n).div_ceil(4)
}

/// How variant-record types and lengths are stored (low nibble of byte 11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// `tbits` ∈ {4, 8} per type, `lw` ∈ 1..=4 bytes per length.
    Std { tbits: u8, lw: u8 },
    /// Fused entries of `bits` ∈ {1, 2, 4}; `kind` is the spec's format number.
    Fused { kind: u8, bits: u8, n: u32 },
}

impl Layout {
    fn from_fmt(v: u8, n: u32) -> Result<Self> {
        match v {
            0..=3 => Ok(Self::Std {
                tbits: 4,
                lw: v + 1,
            }),
            4..=7 => Ok(Self::Std {
                tbits: 8,
                lw: v - 3,
            }),
            8 | 9 | 10 | 11 | 12 | 14 => {
                if matches!(v, 12 | 14) && n != 1 {
                    return Err(invalid(
                        "header format",
                        format!("fused encoding {v} requires N = 1, got {n}"),
                    ));
                }
                let bits = match v {
                    8 => 1,
                    9 | 10 | 12 => 2,
                    _ => 4,
                };
                Ok(Self::Fused { kind: v, bits, n })
            }
            _ => Err(PgenError::Unsupported {
                what: "header format",
                detail: format!("record type/length encoding {v} is reserved"),
            }),
        }
    }

    fn type_bits(self) -> u8 {
        match self {
            Self::Std { tbits, .. } => tbits,
            Self::Fused { bits, .. } => bits,
        }
    }

    fn len_width(self) -> usize {
        match self {
            Self::Std { lw, .. } => usize::from(lw),
            Self::Fused { .. } => 0,
        }
    }
}

/// Fused-encoding table (spec §2.2.3): entry value → (record type, record length).
fn fused_entry(kind: u8, n: u32, e: u64) -> Result<(u8, u32)> {
    let w = bytes_for_w(n);
    let bad = || {
        invalid(
            "fused header entry",
            format!("value {e} is invalid in encoding {kind}"),
        )
    };
    let (rtype, len) = match (kind, e) {
        (_, 0) => (5u8, 0u64),
        (_, 1) => (0, w),
        (9, 2 | 3) => (0x08, w + e),
        (10, 2) => (0x10, w + 1),
        (10, 3) => (0x10, w + 2),
        (11, 2..=7) => (0x08, w + e),
        (11, 9) => (0x10, w + 1),
        (11, 10..=15) => (0x18, w + e - 7),
        (12, 2) => (0x45, 2),
        (12, 3) => (0x40, 3),
        (14, 3) => (0x10, 2),
        (14, 4) => (0x45, 2),
        (14, 5) => (0x40, 3),
        (14, 12) => (0xc5, 4),
        (14, 13) => (0xc0, 5),
        (14, 15) => (0xe0, 7),
        _ => return Err(bad()),
    };
    let len = u32::try_from(len).map_err(|_| bad())?;
    Ok((rtype, len))
}

/// Byte sizes of a block's four header arrays: (types or fused entries, lengths,
/// allele counts, provisional-REF bitarray) for `n` variants in the block.
fn block_lens(layout: Layout, acw: u8, prov: u8, n: usize) -> [usize; 4] {
    let types = (n * usize::from(layout.type_bits())).div_ceil(8);
    let lens = n * layout.len_width();
    let ac = n * usize::from(acw);
    let pr = if prov == 3 { n.div_ceil(8) } else { 0 };
    [types, lens, ac, pr]
}

/// Total size of all block header arrays for `m` variants.
fn body_len(m: u64, layout: Layout, acw: u8, prov: u8) -> u64 {
    let full = m / BLOCK;
    let rem = (m % BLOCK) as usize;
    let sz = |n: usize| block_lens(layout, acw, prov, n).iter().sum::<usize>() as u64;
    full * sz(BLOCK as usize) + if rem > 0 { sz(rem) } else { 0 }
}

struct Prefix {
    m: u32,
    n: u32,
    fmt: u8,
    /// Block offsets (variable-width modes only).
    offsets: Vec<u64>,
    /// Cursor position just after the offsets array / fixed prefix (byte 12 for fixed modes).
    body_start: usize,
}

/// Reads magic-stripped dimensions (`buf[3..12]`) and, for variable-width storage, the block offsets.
fn parse_prefix(buf: &[u8], n_samples: u32, variable: bool) -> Result<Prefix> {
    let mut c = Cursor::new(buf);
    c.take(3, "magic and storage mode")?;
    let m = c.uint_le(4, "variant count")? as u32;
    let n = c.uint_le(4, "sample count")? as u32;
    let fmt = c.u8("header format byte")?;
    if n != n_samples {
        return Err(invalid(
            "sample count",
            format!("header says {n}, caller supplied {n_samples}"),
        ));
    }
    if n == 0 {
        return Err(invalid("sample count", "zero samples"));
    }
    let n_blocks = u64::from(m).div_ceil(BLOCK) as usize;
    let mut offsets = Vec::new();
    let raw = if n_blocks > 0 && variable {
        Some(
            c.take(
                n_blocks
                    .checked_mul(8)
                    .ok_or_else(|| invalid("block count", "overflow"))?,
                "block offsets",
            )?,
        )
    } else {
        None
    };
    if let Some(raw) = raw {
        offsets = raw
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("chunk of 8")))
            .collect();
    }
    Ok(Prefix {
        m,
        n,
        fmt,
        offsets,
        body_start: c.pos(),
    })
}

enum Body {
    /// Fixed-width record area (modes 0x01–0x04).
    Fixed { start: u64, rtype: u8, len: u32 },
    Var {
        layout: Layout,
        acw: u8,
        /// Block offsets into the `.pgen`.
        offsets: Vec<u64>,
        /// First byte past the last record (footer start, or file end).
        rec_end: u64,
        /// Per-block record index, validated and built on first use (thread-safe).
        cache: Vec<OnceLock<BlockIndex>>,
    },
}

/// Validated record types and offsets of one block (built once; see `PgenHeader::block_index`).
struct BlockIndex {
    rtypes: Vec<u8>,
    last_end: u64,
    /// `offsets[i]..offsets[i + 1]` is record `i`; `n + 1` entries.
    offsets: Vec<u64>,
}

pub struct PgenHeader {
    mode: StorageMode,
    m: u32,
    n: u32,
    prov: u8,
    body: Body,
    /// Fixed modes: the provisional-REF bitarray. Variable modes: all block header arrays.
    hdr: Vec<u8>,
}

/// Parses a flag varint of up to 256 bits; returns which bit positions are set as a bitset.
fn flag_varint(c: &mut Cursor<'_>, what: &'static str) -> Result<[u64; 4]> {
    let mut bits = [0u64; 4];
    for i in 0..37usize {
        let b = c.u8(what)?;
        for j in 0..7usize {
            if b >> j & 1 != 0 {
                let p = i * 7 + j;
                if p >= 256 {
                    return Err(invalid(what, "flag bit past 1 << 255"));
                }
                bits[p / 64] |= 1 << (p % 64);
            }
        }
        if b & 0x80 == 0 {
            return Ok(bits);
        }
    }
    Err(invalid(what, "flag varint too long"))
}

fn bit_positions(bits: [u64; 4]) -> impl Iterator<Item = usize> {
    (0..256usize).filter(move |&p| bits[p / 64] >> (p % 64) & 1 != 0)
}

/// Header/footer extensions of modes 0x11/0x21 (spec §2.2.6). Returns the footer start, if any.
fn skip_extensions(c: &mut Cursor<'_>) -> Result<Option<u64>> {
    let hflags = flag_varint(c, "header extension flags")?;
    let fflags = flag_varint(c, "footer extension flags")?;
    let footer = if fflags.iter().any(|&w| w != 0) {
        Some(c.uint_le(8, "footer offset")?)
    } else {
        None
    };
    let mut lens = Vec::new();
    for p in bit_positions(hflags) {
        lens.push((p, c.varint("header extension length")?));
    }
    for (p, len) in lens {
        let len = usize::try_from(len).map_err(|_| invalid("header extension length", "huge"))?;
        let body = c.take(len, "header extension body")?;
        // Flag 0x4 is padding: every byte must be zero.
        if p == 2 && body.iter().any(|&b| b != 0) {
            return Err(invalid("header padding", "non-zero byte"));
        }
    }
    Ok(footer)
}

impl PgenHeader {
    /// `pgen` = whole file (mmap). `index` = external index file bytes (required for 0x20/0x21, else must be None).
    /// `n_samples` from .psam; must equal the header's N where stored; required for mode 0x01.
    pub fn parse(pgen: &[u8], index: Option<&[u8]>, n_samples: u32) -> Result<Self> {
        if pgen.len() < 3 {
            return Err(PgenError::Truncated {
                what: "magic and storage mode",
                offset: pgen.len() as u64,
            });
        }
        if pgen[..2] != [0x6c, 0x1b] {
            return Err(invalid("magic number", "expected 0x6c 0x1b"));
        }
        let mode_byte = pgen[2];
        let mode = match mode_byte {
            0x01 => StorageMode::Bed,
            0x02 => StorageMode::Fixed,
            0x03 => StorageMode::FixedDosage,
            0x04 => StorageMode::FixedPhasedDosage,
            0x10 => StorageMode::Var,
            0x11 => StorageMode::VarExt,
            0x20 => StorageMode::ExtIndex,
            0x21 => StorageMode::ExtIndexExt,
            b => {
                return Err(PgenError::Unsupported {
                    what: "storage mode",
                    detail: format!("{b:#04x}"),
                });
            }
        };
        let external = matches!(mode, StorageMode::ExtIndex | StorageMode::ExtIndexExt);
        match (external, index) {
            (true, None) => {
                return Err(invalid(
                    "external index",
                    format!("storage mode {mode_byte:#04x} requires an index file"),
                ));
            }
            (false, Some(_)) => {
                return Err(invalid(
                    "external index",
                    format!("storage mode {mode_byte:#04x} takes no index file"),
                ));
            }
            _ => {}
        }
        match mode {
            StorageMode::Bed => Self::parse_bed(pgen, n_samples),
            StorageMode::Fixed | StorageMode::FixedDosage | StorageMode::FixedPhasedDosage => {
                Self::parse_fixed(pgen, mode, n_samples)
            }
            _ => Self::parse_var(pgen, index, mode, n_samples),
        }
    }

    fn parse_bed(pgen: &[u8], n: u32) -> Result<Self> {
        if n == 0 {
            return Err(invalid("sample count", "mode 0x01 needs a non-zero N"));
        }
        let w = bytes_for_w(n);
        let body = pgen.len() as u64 - 3;
        if body % w != 0 {
            return Err(invalid(
                "record area",
                format!("{body} bytes is not a multiple of record width {w}"),
            ));
        }
        let m = u32::try_from(body / w).map_err(|_| invalid("variant count", "exceeds u32"))?;
        Ok(Self {
            mode: StorageMode::Bed,
            m,
            n,
            prov: 0,
            // Record width ≤ 2^30 for u32 N, so this fits.
            body: Body::Fixed {
                start: 3,
                rtype: 0,
                len: w as u32,
            },
            hdr: Vec::new(),
        })
    }

    fn parse_fixed(pgen: &[u8], mode: StorageMode, n_samples: u32) -> Result<Self> {
        let p = parse_prefix(pgen, n_samples, false)?;
        if p.fmt & 0x0f != 0 || (p.fmt >> 4) & 3 != 0 {
            return Err(invalid(
                "header format byte",
                "fixed-width modes require zero type/length and allele-count fields",
            ));
        }
        let prov = p.fmt >> 6;
        let w = bytes_for_w(p.n);
        let n = u64::from(p.n);
        let (rtype, len) = match mode {
            StorageMode::Fixed => (0u8, w),
            StorageMode::FixedDosage => (0x40, w + 2 * n),
            _ => (0xc0, w + 4 * n),
        };
        if len > MAX_REC_LEN {
            return Err(invalid("record length", format!("{len} exceeds maximum")));
        }
        let pr_len = if prov == 3 {
            u64::from(p.m).div_ceil(8)
        } else {
            0
        };
        let start = 12 + pr_len;
        let total = u64::from(p.m)
            .checked_mul(len)
            .and_then(|x| x.checked_add(start))
            .ok_or_else(|| invalid("record area", "size overflow"))?;
        if total != pgen.len() as u64 {
            return Err(invalid(
                "file size",
                format!("expected {total} bytes, file has {}", pgen.len()),
            ));
        }
        let hdr = pgen[12..start as usize].to_vec();
        if prov == 3 {
            check_zero_tail(&hdr, p.m as usize, 1, "provisional-REF bitarray")?;
        }
        Ok(Self {
            mode,
            m: p.m,
            n: p.n,
            prov,
            body: Body::Fixed {
                start,
                rtype,
                len: len as u32,
            },
            hdr,
        })
    }

    fn parse_var(
        pgen: &[u8],
        index: Option<&[u8]>,
        mode: StorageMode,
        n_samples: u32,
    ) -> Result<Self> {
        let ext = matches!(mode, StorageMode::VarExt | StorageMode::ExtIndexExt);
        // The header proper lives in the index file for external-index modes.
        let (h, rec_start): (&[u8], u64) = match index {
            Some(idx) => {
                let want = pgen[2] + 0x10;
                if idx.len() < 3 || idx[..3] != [0x6c, 0x1b, want] {
                    return Err(invalid(
                        "index file",
                        format!("expected magic 0x6c 0x1b {want:#04x}"),
                    ));
                }
                (idx, 3)
            }
            None => (pgen, 0),
        };
        let p = parse_prefix(h, n_samples, true)?;
        let layout = Layout::from_fmt(p.fmt & 0x0f, p.n)?;
        let acw = (p.fmt >> 4) & 3;
        let prov = p.fmt >> 6;
        let blen = body_len(u64::from(p.m), layout, acw, prov);
        let remaining = (h.len() - p.body_start) as u64;
        if blen > remaining {
            return Err(PgenError::Truncated {
                what: "block headers",
                offset: h.len() as u64,
            });
        }
        let body_end = p.body_start + blen as usize;
        let hdr = h[p.body_start..body_end].to_vec();
        let mut c = Cursor::new(&h[body_end..]);
        let footer = if ext { skip_extensions(&mut c)? } else { None };
        let header_end = (body_end + c.pos()) as u64;
        let rec_start = if index.is_some() {
            if header_end != h.len() as u64 {
                return Err(invalid(
                    "index file",
                    "bytes after the end of the index header",
                ));
            }
            rec_start
        } else {
            header_end
        };
        let file_len = pgen.len() as u64;
        let rec_end = match footer {
            Some(f) if f >= rec_start && f <= file_len => f,
            Some(f) => return Err(invalid("footer offset", format!("{f} outside the file"))),
            None => file_len,
        };
        if rec_start > rec_end {
            return Err(PgenError::Truncated {
                what: "variant records",
                offset: file_len,
            });
        }
        if let Some(&first) = p.offsets.first() {
            if first != rec_start {
                return Err(invalid(
                    "block offset",
                    format!("first block at {first}, records start at {rec_start}"),
                ));
            }
        } else if rec_start != rec_end {
            return Err(invalid("record area", "data present but no variants"));
        }
        let mut prev = rec_start;
        for &o in &p.offsets {
            if o < prev || o > rec_end {
                return Err(invalid(
                    "block offset",
                    format!("{o} is not monotone/in-file"),
                ));
            }
            prev = o;
        }
        Ok(Self {
            mode,
            m: p.m,
            n: p.n,
            prov,
            body: Body::Var {
                layout,
                acw,
                cache: (0..p.offsets.len()).map(|_| OnceLock::new()).collect(),
                offsets: p.offsets,
                rec_end,
            },
            hdr,
        })
    }

    pub fn mode(&self) -> StorageMode {
        self.mode
    }
    pub fn n_variants(&self) -> u32 {
        self.m
    }
    pub fn n_samples(&self) -> u32 {
        self.n
    }
    pub fn is_variable_width(&self) -> bool {
        matches!(self.body, Body::Var { .. })
    }

    fn check_range(&self, lo: u32, hi: u32) -> Result<()> {
        if lo > hi || hi > self.m {
            return Err(invalid(
                "variant range",
                format!("[{lo}, {hi}) outside 0..{}", self.m),
            ));
        }
        Ok(())
    }

    /// Variant count of block `b`.
    fn block_n(&self, b: usize) -> usize {
        (u64::from(self.m) - b as u64 * BLOCK).min(BLOCK) as usize
    }

    /// Slices of block `b`'s header arrays, with zero-tail checks applied.
    fn block_view(&self, b: usize) -> Result<BlockView<'_>> {
        let Body::Var { layout, acw, .. } = &self.body else {
            return Err(invalid("block", "fixed-width file has no blocks"));
        };
        let n = self.block_n(b);
        let full: usize = block_lens(*layout, *acw, self.prov, BLOCK as usize)
            .iter()
            .sum();
        let [tl, ll, al, pl] = block_lens(*layout, *acw, self.prov, n);
        let blk = self
            .hdr
            .get(b * full..b * full + tl + ll + al + pl)
            .ok_or_else(|| invalid("block header", "out of range"))?;
        let (types, rest) = blk.split_at(tl);
        let (lens, rest) = rest.split_at(ll);
        let (ac, pr) = rest.split_at(al);
        check_zero_tail(types, n, layout.type_bits(), "record type array")?;
        if self.prov == 3 {
            check_zero_tail(pr, n, 1, "provisional-REF bitarray")?;
        }
        Ok(BlockView {
            n,
            types,
            lens,
            ac,
            pr,
        })
    }

    /// (rtype, len) of entry `i` of a block.
    fn entry(&self, v: &BlockView<'_>, i: usize) -> Result<(u8, u32)> {
        let Body::Var { layout, .. } = &self.body else {
            unreachable!("entry is only called on variable-width files")
        };
        match *layout {
            Layout::Std { tbits, lw } => {
                let rtype = get_bits(v.types, i, tbits) as u8;
                let w = usize::from(lw);
                let len = v.lens[i * w..(i + 1) * w]
                    .iter()
                    .rev()
                    .fold(0u64, |a, &b| (a << 8) | u64::from(b));
                if len > MAX_REC_LEN {
                    return Err(invalid("record length", format!("{len} exceeds maximum")));
                }
                Ok((rtype, len as u32))
            }
            Layout::Fused { kind, bits, n } => fused_entry(kind, n, get_bits(v.types, i, bits)),
        }
    }

    /// Validates block `b` completely and calls `f(variant, record)` for variants in `[lo, hi)`.
    fn walk_block(&self, b: usize, lo: u32, hi: u32, mut f: impl FnMut(RecordInfo)) -> Result<()> {
        let Body::Var {
            offsets, rec_end, ..
        } = &self.body
        else {
            unreachable!("walk_block is only called on variable-width files")
        };
        let view = self.block_view(b)?;
        let first = b as u64 * BLOCK;
        let mut off = offsets[b];
        for i in 0..view.n {
            let (rtype, len) = self.entry(&view, i)?;
            if i == 0 && matches!(rtype & 7, 2 | 3) {
                return Err(invalid(
                    "variant record",
                    format!("record {first} opens a block but is LD-compressed"),
                ));
            }
            let v = first + i as u64;
            if v >= u64::from(lo) && v < u64::from(hi) {
                f(RecordInfo {
                    rtype,
                    offset: off,
                    len,
                });
            }
            off += u64::from(len); // ≤ 2^32 · 2^16 + file offsets: no overflow in u64
        }
        let want = offsets.get(b + 1).copied().unwrap_or(*rec_end);
        if off != want {
            return Err(invalid(
                "block records",
                format!("block {b} records end at {off}, expected {want}"),
            ));
        }
        Ok(())
    }

    /// `true` if some record has the multiallelic bit (bit 3) while the header stores no
    /// allele counts, so a reader would need external counts (e.g. from a `.pvar`).
    ///
    /// Validates and caches every block's record index; call once at open.
    pub fn needs_external_allele_counts(&self) -> Result<bool> {
        let Body::Var { acw, cache, .. } = &self.body else {
            // Fixed-width modes carry one record type for every variant.
            return Ok(match &self.body {
                Body::Fixed { rtype, .. } => self.mode != StorageMode::Bed && rtype & 8 != 0,
                Body::Var { .. } => unreachable!(),
            });
        };
        if *acw > 0 {
            return Ok(false);
        }
        for b in 0..cache.len() {
            if self.block_index(b)?.rtypes.iter().any(|t| t & 8 != 0) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Record index of block `b`: validated once, then shared by every caller and thread.
    fn block_index(&self, b: usize) -> Result<&BlockIndex> {
        let Body::Var { cache, .. } = &self.body else {
            unreachable!("block_index is only called on variable-width files")
        };
        let cell = &cache[b];
        if let Some(c) = cell.get() {
            return Ok(c);
        }
        let n = self.block_n(b);
        let mut idx = BlockIndex {
            rtypes: Vec::with_capacity(n),
            last_end: 0,
            offsets: Vec::with_capacity(n + 1),
        };
        self.walk_block(b, 0, u32::MAX, |r| {
            idx.rtypes.push(r.rtype);
            idx.offsets.push(r.offset);
            idx.last_end = r.offset + u64::from(r.len);
        })?;
        idx.offsets.push(idx.last_end);
        Ok(cell.get_or_init(|| idx))
    }

    /// Touches only blocks overlapping `[lo, hi)`.
    ///
    /// Cost: O(blocks touched × 2^16) the first time a block is touched, O(records returned)
    /// afterwards (the block's index is cached).
    pub fn records(&self, lo: u32, hi: u32, out: &mut Vec<RecordInfo>) -> Result<()> {
        self.check_range(lo, hi)?;
        out.clear();
        match &self.body {
            Body::Fixed { start, rtype, len } => {
                out.extend((lo..hi).map(|v| RecordInfo {
                    rtype: *rtype,
                    offset: start + u64::from(v) * u64::from(*len),
                    len: *len,
                }));
            }
            Body::Var { .. } if lo == hi => {}
            Body::Var { .. } => {
                let (b0, b1) = (u64::from(lo) / BLOCK, u64::from(hi - 1) / BLOCK);
                // Reserve one block at a time (<= 2^16 entries), never `hi - lo` up front: that
                // count is header-controlled, and a file of `m` zero-length records is only
                // `m / 8` bytes, so an up-front reserve over-allocates ~128x. This bounds the
                // allocation by the blocks already validated plus one.
                for b in b0..=b1 {
                    let first = b * BLOCK;
                    let end = u64::from(hi).min(first + BLOCK);
                    out.reserve((end - u64::from(lo).max(first)) as usize);
                    let idx = self.block_index(b as usize)?;
                    let a = (u64::from(lo).max(first) - first) as usize;
                    let z = (end - first) as usize;
                    out.extend((a..z).map(|i| RecordInfo {
                        rtype: idx.rtypes[i],
                        offset: idx.offsets[i],
                        len: (idx.offsets[i + 1] - idx.offsets[i]) as u32,
                    }));
                }
            }
        }
        Ok(())
    }

    /// `false` = not stored (`out` untouched).
    pub fn allele_counts(&self, lo: u32, hi: u32, out: &mut Vec<u32>) -> Result<bool> {
        self.check_range(lo, hi)?;
        let acw = match &self.body {
            Body::Var { acw, .. } if *acw > 0 => usize::from(*acw),
            _ => return Ok(false),
        };
        out.clear();
        if lo == hi {
            return Ok(true);
        }
        for b in u64::from(lo) / BLOCK..=u64::from(hi - 1) / BLOCK {
            let view = self.block_view(b as usize)?;
            let first = b * BLOCK;
            let a = u64::from(lo).saturating_sub(first) as usize;
            let z = ((u64::from(hi) - first) as usize).min(view.n);
            for i in a..z {
                let n = view.ac[i * acw..(i + 1) * acw]
                    .iter()
                    .rev()
                    .fold(0u32, |x, &b| (x << 8) | u32::from(b));
                if n < 2 {
                    return Err(invalid(
                        "allele count",
                        format!("variant {} has allele count {n}", first + i as u64),
                    ));
                }
                out.push(n);
            }
        }
        Ok(true)
    }

    /// Cost: O(2^16) per call in variable-width files (block re-checked each call).
    ///
    /// `Some(true)` = the reference allele is provisional. `None` = not stored in PGEN.
    pub fn provisional_ref(&self, v: u32) -> Result<Option<bool>> {
        self.check_range(v, v.saturating_add(1))?;
        Ok(match self.prov {
            0 => None,
            1 => Some(false),
            2 => Some(true),
            _ => match &self.body {
                // SPEC-AMBIGUITY: §2.2.3 doesn't state the bit polarity of the mixed
                // bitarray; a set bit is read as "provisional".
                Body::Fixed { .. } => Some(self.hdr[v as usize / 8] >> (v % 8) & 1 != 0),
                Body::Var { .. } => {
                    let b = (u64::from(v) / BLOCK) as usize;
                    let i = (u64::from(v) % BLOCK) as usize;
                    let view = self.block_view(b)?;
                    Some(view.pr[i / 8] >> (i % 8) & 1 != 0)
                }
            },
        })
    }

    /// Greatest `u <= v` whose main-track type (`rtype & 7`) is not in {2, 3}.
    ///
    /// Cost: up to O(2^16) per call (block header re-checked each call); batch per block.
    pub fn ld_anchor(&self, v: u32) -> Result<u32> {
        self.check_range(v, v.saturating_add(1))?;
        if !self.is_variable_width() {
            return Ok(v);
        }
        let b = (u64::from(v) / BLOCK) as usize;
        let idx = self.block_index(b)?;
        let first = b as u64 * BLOCK;
        for i in (0..=(u64::from(v) - first) as usize).rev() {
            if !matches!(idx.rtypes[i] & 7, 2 | 3) {
                return Ok((first + i as u64) as u32);
            }
        }
        Err(invalid(
            "variant record",
            format!("block {b} opens with an LD-compressed record"),
        ))
    }

    /// Cost: O(blocks touched) for whole blocks, O(2^16) per partially covered block
    /// (revalidated each call).
    pub fn record_bytes(&self, lo: u32, hi: u32) -> Result<u64> {
        self.check_range(lo, hi)?;
        match &self.body {
            Body::Fixed { len, .. } => Ok(u64::from(hi - lo) * u64::from(*len)),
            Body::Var { .. } if lo == hi => Ok(0),
            Body::Var {
                offsets, rec_end, ..
            } => {
                let mut total = 0u64;
                for b in u64::from(lo) / BLOCK..=u64::from(hi - 1) / BLOCK {
                    let first = b * BLOCK;
                    let n = self.block_n(b as usize) as u64;
                    if u64::from(lo) <= first && u64::from(hi) >= first + n {
                        // Whole block: its extent is fixed by the offsets.
                        let end = offsets.get(b as usize + 1).copied().unwrap_or(*rec_end);
                        total += end - offsets[b as usize];
                    } else {
                        self.walk_block(b as usize, lo, hi, |r| total += u64::from(r.len))?;
                    }
                }
                Ok(total)
            }
        }
    }
}

struct BlockView<'a> {
    n: usize,
    types: &'a [u8],
    lens: &'a [u8],
    ac: &'a [u8],
    pr: &'a [u8],
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PgenError;

    fn le32(v: u32) -> [u8; 4] {
        v.to_le_bytes()
    }

    fn base(mode: u8, m: u32, n: u32, fmt: u8) -> Vec<u8> {
        let mut b = vec![0x6c, 0x1b, mode];
        b.extend(le32(m));
        b.extend(le32(n));
        b.push(fmt);
        b
    }

    fn recs(h: &PgenHeader, lo: u32, hi: u32) -> Result<Vec<RecordInfo>> {
        let mut out = Vec::new();
        h.records(lo, hi, &mut out)?;
        Ok(out)
    }

    fn ri(rtype: u8, offset: u64, len: u32) -> RecordInfo {
        RecordInfo { rtype, offset, len }
    }

    /// 3 variants, N=5 (W=2), 4-bit types, 1-byte lengths.
    fn var3() -> Vec<u8> {
        let mut f = base(0x10, 3, 5, 0x00);
        f.extend(25u64.to_le_bytes()); // block 0 offset = 12 + 8 + 2 + 3
        f.extend([0x10, 0x02]); // types 0,1,2
        f.extend([2, 3, 1]); // lengths
        f.extend(vec![0u8; 6]);
        f
    }

    #[test]
    fn spec_example_geometry() {
        // §2.2.7: N=1092, M=39728178, byte 11 = 0x81.
        let mut f = base(0x10, 39_728_178, 1092, 0x81);
        for b in 0..607u64 {
            f.extend((99_325_313u64 + b).to_le_bytes());
        }
        let p = parse_prefix(&f, 1092, true).unwrap();
        assert_eq!(p.offsets.len(), 607);
        assert_eq!(p.offsets[0], 99_325_313);
        assert_eq!(p.m, 39_728_178);
        let lay = Layout::from_fmt(0x1, 1092).unwrap();
        let body = body_len(39_728_178, lay, 0, 2);
        assert_eq!(12 + 8 * 607 + body, 99_325_313);
        // Block #0 type array is 32768 bytes and length array 131072 bytes.
        assert_eq!(block_lens(lay, 0, 2, 65536), [32768, 131072, 0, 0]);
    }

    #[test]
    fn var_records() {
        let h = PgenHeader::parse(&var3(), None, 5).unwrap();
        assert_eq!(h.mode(), StorageMode::Var);
        assert!(h.is_variable_width());
        assert_eq!((h.n_variants(), h.n_samples()), (3, 5));
        assert_eq!(
            recs(&h, 0, 3).unwrap(),
            [ri(0, 25, 2), ri(1, 27, 3), ri(2, 30, 1)]
        );
        assert_eq!(recs(&h, 1, 2).unwrap(), [ri(1, 27, 3)]);
        assert_eq!(h.record_bytes(0, 3).unwrap(), 6);
        assert_eq!(h.record_bytes(1, 3).unwrap(), 4);
        assert!(recs(&h, 2, 4).is_err());
        let mut ac = vec![9];
        assert!(!h.allele_counts(0, 3, &mut ac).unwrap());
        assert_eq!(ac, [9]);
        assert_eq!(h.provisional_ref(0).unwrap(), None);
    }

    #[test]
    fn wrong_sample_count_and_bad_magic() {
        assert!(PgenHeader::parse(&var3(), None, 4).is_err());
        let mut f = var3();
        f[0] = 0;
        assert!(PgenHeader::parse(&f, None, 5).is_err());
        assert!(PgenHeader::parse(&f[..2], None, 5).is_err());
    }

    #[test]
    fn fixed_modes() {
        // N=5 → W=2.
        let mut f = base(0x02, 3, 5, 0);
        f.extend(vec![0u8; 6]);
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        assert!(!h.is_variable_width());
        assert_eq!(
            recs(&h, 0, 3).unwrap(),
            [ri(0, 12, 2), ri(0, 14, 2), ri(0, 16, 2)]
        );
        assert_eq!(h.ld_anchor(2).unwrap(), 2);
        assert_eq!(h.record_bytes(1, 3).unwrap(), 4);

        let mut f = base(0x03, 2, 5, 0);
        f.extend(vec![0u8; 24]);
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        assert_eq!(
            recs(&h, 0, 2).unwrap(),
            [ri(0x40, 12, 12), ri(0x40, 24, 12)]
        );

        let mut f = base(0x04, 2, 5, 0);
        f.extend(vec![0u8; 44]);
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        assert_eq!(
            recs(&h, 0, 2).unwrap(),
            [ri(0xc0, 12, 22), ri(0xc0, 34, 22)]
        );

        // Wrong total size is rejected.
        let mut f = base(0x02, 3, 5, 0);
        f.extend(vec![0u8; 7]);
        assert!(PgenHeader::parse(&f, None, 5).is_err());
    }

    #[test]
    fn fixed_provisional_ref_bitarray() {
        let mut f = base(0x02, 3, 5, 0xc0);
        f.push(0b101); // variants 0 and 2 provisional
        f.extend(vec![0u8; 6]);
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        assert_eq!(recs(&h, 0, 1).unwrap(), [ri(0, 13, 2)]);
        assert_eq!(h.provisional_ref(0).unwrap(), Some(true));
        assert_eq!(h.provisional_ref(1).unwrap(), Some(false));
        assert_eq!(h.provisional_ref(2).unwrap(), Some(true));
        assert!(h.provisional_ref(3).is_err());
        // Non-zero tail bits are rejected.
        let mut g = f.clone();
        g[12] = 0b1000;
        assert!(PgenHeader::parse(&g, None, 5).is_err());
    }

    #[test]
    fn bed_mode() {
        let mut f = vec![0x6c, 0x1b, 0x01];
        f.extend(vec![0u8; 6]); // N=5 → W=2, 3 variants
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        assert_eq!(h.mode(), StorageMode::Bed);
        assert_eq!(h.n_variants(), 3);
        assert_eq!(recs(&h, 1, 3).unwrap(), [ri(0, 5, 2), ri(0, 7, 2)]);
        f.push(0);
        assert!(PgenHeader::parse(&f, None, 5).is_err());
        assert!(PgenHeader::parse(&f[..9], None, 0).is_err());
    }

    #[test]
    fn fused_mode_9() {
        // N=5 → W=2; entries (2 bits): 0,1,2,3.
        let mut f = base(0x10, 4, 5, 9);
        f.extend(21u64.to_le_bytes());
        f.push(0b11_10_01_00);
        f.extend(vec![0u8; 2 + 4 + 5]);
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        assert_eq!(
            recs(&h, 0, 4).unwrap(),
            [ri(5, 21, 0), ri(0, 21, 2), ri(8, 23, 4), ri(8, 27, 5)]
        );
    }

    #[test]
    fn fused_tables() {
        let t = |k, n, e| fused_entry(k, n, e);
        assert_eq!(t(8, 5, 0).unwrap(), (5, 0));
        assert_eq!(t(8, 5, 1).unwrap(), (0, 2));
        assert_eq!(t(10, 5, 3).unwrap(), (0x10, 4));
        assert_eq!(t(11, 5, 7).unwrap(), (0x08, 9));
        assert!(t(11, 5, 8).is_err());
        assert_eq!(t(11, 5, 9).unwrap(), (0x10, 3));
        assert_eq!(t(11, 5, 15).unwrap(), (0x18, 2 + 8));
        assert_eq!(t(12, 1, 2).unwrap(), (0x45, 2));
        assert_eq!(t(12, 1, 3).unwrap(), (0x40, 3));
        assert_eq!(t(14, 1, 3).unwrap(), (0x10, 2));
        assert_eq!(t(14, 1, 12).unwrap(), (0xc5, 4));
        assert_eq!(t(14, 1, 13).unwrap(), (0xc0, 5));
        assert_eq!(t(14, 1, 15).unwrap(), (0xe0, 7));
        for bad in [2, 6, 7, 8, 9, 10, 11, 14] {
            assert!(t(14, 1, bad).is_err(), "{bad}");
        }
        assert!(matches!(
            Layout::from_fmt(13, 1),
            Err(PgenError::Unsupported { .. })
        ));
        assert!(matches!(
            Layout::from_fmt(15, 1),
            Err(PgenError::Unsupported { .. })
        ));
        assert!(Layout::from_fmt(12, 2).is_err());
        assert!(Layout::from_fmt(14, 2).is_err());
    }

    #[test]
    fn ext_index_requires_index() {
        let f = vec![0x6c, 0x1b, 0x20];
        assert!(matches!(
            PgenHeader::parse(&f, None, 5),
            Err(PgenError::Invalid { .. })
        ));
        // Index supplied for a non-index mode is also invalid.
        assert!(PgenHeader::parse(&var3(), Some(&[0x6c, 0x1b, 0x30]), 5).is_err());
    }

    #[test]
    fn ext_index_mode() {
        let mut idx = vec![0x6c, 0x1b, 0x30];
        idx.extend(le32(3));
        idx.extend(le32(5));
        idx.push(0x00);
        idx.extend(3u64.to_le_bytes());
        idx.extend([0x10, 0x02]);
        idx.extend([2, 3, 1]);
        let mut f = vec![0x6c, 0x1b, 0x20];
        f.extend(vec![0u8; 6]);
        let h = PgenHeader::parse(&f, Some(&idx), 5).unwrap();
        assert_eq!(h.mode(), StorageMode::ExtIndex);
        assert_eq!(
            recs(&h, 0, 3).unwrap(),
            [ri(0, 3, 2), ri(1, 5, 3), ri(2, 8, 1)]
        );
        // Index file must start with 0x30 for 0x20.
        let mut bad = idx.clone();
        bad[2] = 0x31;
        assert!(PgenHeader::parse(&f, Some(&bad), 5).is_err());
        // Trailing junk after the index header.
        let mut bad = idx.clone();
        bad.push(0);
        assert!(PgenHeader::parse(&f, Some(&bad), 5).is_err());
        // Records not ending at the file end.
        f.push(0);
        assert!(PgenHeader::parse(&f, Some(&idx), 5).is_ok());
        assert!(recs(&PgenHeader::parse(&f, Some(&idx), 5).unwrap(), 0, 3).is_err());
    }

    #[test]
    fn ld_record_at_block_start_invalid() {
        let mut f = var3();
        f[20] = 0x12; // record 0 → type 2
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        assert!(matches!(recs(&h, 0, 1), Err(PgenError::Invalid { .. })));
        assert!(h.ld_anchor(0).is_err());
    }

    #[test]
    fn ld_anchor_chain() {
        let mut f = base(0x10, 5, 5, 0x00);
        f.extend(28u64.to_le_bytes());
        f.extend([0x20, 0x12, 0x03]);
        f.extend([2, 2, 2, 2, 2]);
        f.extend(vec![0u8; 10]);
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        let got: Vec<u32> = (0..5).map(|v| h.ld_anchor(v).unwrap()).collect();
        assert_eq!(got, [0, 0, 0, 3, 3]);
        assert!(h.ld_anchor(5).is_err());
    }

    #[test]
    fn allele_counts_and_provref_in_blocks() {
        // 4-bit types, 1-byte lengths, 2-byte allele counts, mixed provisional bitarray.
        let mut f = base(0x10, 3, 5, 0x20 | 0xc0);
        let start = 12 + 8 + 2 + 3 + 6 + 1;
        f.extend((start as u64).to_le_bytes());
        f.extend([0x10, 0x02]);
        f.extend([2, 3, 1]);
        for ac in [2u16, 3, 7] {
            f.extend(ac.to_le_bytes());
        }
        f.push(0b010);
        f.extend(vec![0u8; 6]);
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        let mut ac = Vec::new();
        assert!(h.allele_counts(1, 3, &mut ac).unwrap());
        assert_eq!(ac, [3, 7]);
        assert_eq!(h.provisional_ref(1).unwrap(), Some(true));
        assert_eq!(h.provisional_ref(0).unwrap(), Some(false));
        assert_eq!(recs(&h, 0, 3).unwrap()[0].offset, start as u64);
        // Allele count below 2 is invalid.
        let mut g = f.clone();
        g[12 + 8 + 2 + 3] = 1;
        let h = PgenHeader::parse(&g, None, 5).unwrap();
        assert!(h.allele_counts(0, 3, &mut ac).is_err());
    }

    #[test]
    fn extensions_mode_0x11() {
        // Header flags 0x2|0x4 (writer id "ab", 3 zero padding bytes), no footer.
        let mut f = base(0x11, 3, 5, 0x00);
        let start = 12 + 8 + 2 + 3 + 1 + 1 + 2 + 2 + 3;
        f.extend((start as u64).to_le_bytes());
        f.extend([0x10, 0x02]);
        f.extend([2, 3, 1]);
        f.extend([0x06, 0x00, 2, 3]);
        f.extend(b"ab");
        f.extend([0, 0, 0]);
        f.extend(vec![0u8; 6]);
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        assert_eq!(h.mode(), StorageMode::VarExt);
        assert_eq!(recs(&h, 0, 1).unwrap()[0].offset, start as u64);
        // Non-zero padding is rejected.
        let mut g = f.clone();
        g[start - 1] = 1;
        assert!(PgenHeader::parse(&g, None, 5).is_err());
        // Header flag past 1<<255 is rejected: 37 continuation bytes then a high payload.
        let mut g = base(0x11, 0, 5, 0x00);
        g.extend(vec![0x80u8; 36]);
        g.push(0x7f); // bits 252..258
        g.push(0);
        assert!(PgenHeader::parse(&g, None, 5).is_err());
    }

    #[test]
    fn footer_offset_bounds_last_block() {
        // Footer flag 0x1 present; the footer starts right after the records.
        let mut f = base(0x11, 3, 5, 0x00);
        let start = 12 + 8 + 2 + 3 + 1 + 1 + 8;
        f.extend((start as u64).to_le_bytes());
        f.extend([0x10, 0x02]);
        f.extend([2, 3, 1]);
        f.extend([0x00, 0x01]);
        f.extend(((start + 6) as u64).to_le_bytes());
        f.extend(vec![0u8; 6]);
        f.extend([1, 0xaa]); // footer: length varint + body
        let h = PgenHeader::parse(&f, None, 5).unwrap();
        assert_eq!(recs(&h, 0, 3).unwrap().len(), 3);
        // A footer offset that cuts a record short breaks the last-block check.
        let mut g = f.clone();
        g[start - 8] -= 1;
        let h = PgenHeader::parse(&g, None, 5).unwrap();
        assert!(recs(&h, 0, 3).is_err());
    }

    #[test]
    fn corrupted_files_never_panic() {
        let f = var3();
        for i in 0..f.len() {
            for v in [0u8, 1, 2, 0x7f, 0x80, 0xff] {
                let mut g = f.clone();
                g[i] = v;
                if let Ok(h) = PgenHeader::parse(&g, None, 5) {
                    let mut o = Vec::new();
                    let mut a = Vec::new();
                    let _ = h.records(0, h.n_variants(), &mut o);
                    let _ = h.allele_counts(0, h.n_variants(), &mut a);
                    let _ = h.record_bytes(0, h.n_variants());
                    for v in 0..h.n_variants() {
                        let _ = h.ld_anchor(v);
                        let _ = h.provisional_ref(v);
                    }
                }
            }
            let _ = PgenHeader::parse(&f[..i], None, 5);
        }
    }
}
