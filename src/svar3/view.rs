//! `SparseVar3.write_view`: a new SVAR3 store holding a region and sample
//! subset of an existing one.
//!
//! Per contig, one at a time (memory is O(selected sites of the contig),
//! as conversion, plus one tile of chunks): the source LUT is copied
//! byte for byte (so every source key stays valid), then for each source
//! callset that keeps at least one sample, in store order, a callset of the
//! view is written:
//!
//! 1. The callset's site list rows selected by the regions
//!    ([`select_rows`]) are merged into one position-ordered stream.
//! 2. Tile by tile, every source block of the callset holding a kept
//!    haplotype has its chunk read ([`read_block`], in parallel over
//!    blocks): each kept hap's carrier and missing calls at selected sites,
//!    with FORMAT values in the staged domain.
//! 3. Each selected site is pushed, with its carriers and missing haps
//!    remapped to the view's haps, into the writer's [`Tiler`]
//!    ([`Tiler::push_keyed`]), which re-tiles, re-blocks (the view's
//!    `block_size` blocks over the kept haps), rebuilds continuation rows and
//!    `dup` ordinals; chunks are re-encoded (and re-routed sparse/dense for
//!    the new block widths) by the same [`ChunkWriter`] as conversion.
//! 4. INFO rows of the selected sites are copied in the source's resolved
//!    dtype; FORMAT keeps the source dtypes (chunks hold staged values).
//!
//! By default **a selected site with no remaining carrier stays listed** in its
//! callset (unlike conversion, which drops zero-carrier atoms): a listed
//! site reads as hom-ref (or missing) for the callset's haps, an unlisted
//! one as unknown. Dropping it would turn the kept samples' hom-ref and
//! missing calls into unknown, changing `call_rate` and `decode(missing=
//! True)` against the source restricted to the same samples.
//!
//! With [`ViewParams::drop_empty_sites`], a selected site is instead
//! dropped when no kept haplotype of **any** view callset has a carrier or
//! a missing call at it after `call_filter`: exactly the sites that are
//! hom-ref for every kept hap, so reading them as unlisted (reference) is
//! lossless; only `call_rate` changes (the site is absent). A call the
//! filter makes missing (recorded store) keeps the site. The site leaves
//! every callset's list together, never one list alone: a site listed in
//! one callset but not another reads as unknown for the other's haps, not
//! hom-ref. For the same reason a site that some view callset does not
//! list is never dropped: its haps read it as unknown, and dropping it
//! would make that reference. Sites are matched across callsets by
//! `(pos, class, key)`, as the readers union them. With several callsets
//! this takes a pre-pass
//! (carrier and missing calls, no FORMAT values) over the chunks of
//! callsets `1..` (callset 0 decides inline); the set of live sites is
//! O(selected sites of the contig).
//!
//! Samples are grouped by source callset (callsets in store order, samples
//! in the caller's order within one), since a callset's blocks are
//! contiguous. Callsets with no kept sample are dropped.
//!
//! A view that keeps several callsets gets each contig's site-id map
//! (`site_ids/{n}.bin`, [`super::site_ids`]), written from the view's site
//! lists by the append-time writer; the view declares `site_ids_map` as
//! every new store does. Ids are those of the view (the union of its
//! callsets' selected sites), not the source's.

use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;

use rayon::prelude::*;

use crate::error::ConversionError;
use crate::field::{FieldCategory, StorageDtype};
use crate::field_finalize::is_staged_missing;
use crate::logging::EventSink;
use crate::nrvk::LongAlleleTableWriter;

use super::chunk::{CallKind, CallLoc, Class};
use super::layout::Paths3;
use super::meta::{BlockMeta, CallsetMeta, CommittedLens, Meta3, Missingness, Phasing, sync_dir};
use super::reader::{ContigReader3, Overlap, STREAM_LOOKAHEAD};
use super::site_table::SbCursor;
use super::sitelist;
use super::tile::{HapSet, SiteFormat, Tile, Tiler};
use super::write::{
    ChunkWriter, FormatSpec, IlenPrefix, StoreLock, committed_lens, create_dir, io_err,
    read_prefix, write_site_ids, write_sites_bin, write_synced,
};

/// Comparison of a [`CallFilter3`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl CmpOp {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "<" => Self::Lt,
            "<=" => Self::Le,
            ">" => Self::Gt,
            ">=" => Self::Ge,
            "==" => Self::Eq,
            "!=" => Self::Ne,
            _ => return None,
        })
    }

    fn holds(self, a: f64, b: f64) -> bool {
        match self {
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
            Self::Eq => a == b,
            Self::Ne => a != b,
        }
    }
}

/// A call-level predicate over one source FORMAT field (`CallFilter`): a
/// carrier call of an in-scope sample whose value fails `value op
/// threshold` is no longer a carrier in the view. On a `recorded` store it
/// becomes a missing call (a filtered genotype is a no-call); on an
/// `unknown` store, which cannot record one, it reads as reference.
#[derive(Debug, Clone)]
pub struct CallFilter3 {
    /// Index into the source `meta.fields` (must be FORMAT).
    pub field: usize,
    pub op: CmpOp,
    pub threshold: f64,
    /// Keep (`true`) or filter calls whose value is missing.
    pub keep_missing: bool,
    /// Source sample indices the filter applies to; `None`: every sample.
    pub scope: Option<HashSet<u32>>,
}

/// What [`write_view`] writes.
#[derive(Debug, Clone)]
pub struct ViewParams {
    /// Contigs of the view, in order (source spellings).
    pub contigs: Vec<String>,
    /// Per contig: sorted `[start, end)` regions (`(0, u32::MAX)` for the
    /// whole contig).
    pub regions: Vec<Vec<(u32, u32)>>,
    pub overlap: Overlap,
    /// Source sample indices, in the caller's order (grouped by callset
    /// here).
    pub samples: Vec<u32>,
    /// Indices into the source `meta.fields` to keep.
    pub fields: Vec<usize>,
    pub call_filter: Option<CallFilter3>,
    /// Drop every selected site at which no kept haplotype of any view
    /// callset has a carrier or missing call (after `call_filter`), i.e. is
    /// hom-ref for every kept hap, from every callset's list together
    /// (`drop_empty_sites`), unless some view callset does not list it
    /// (unknown for its haps). `false` (default): keep them listed.
    pub drop_empty_sites: bool,
    pub threads: usize,
}

/// Kept haps of one source block: `(local hap, view hap, source sample)`.
type BlockHaps = Vec<(u32, u32, u32)>;

/// One callset of the view: its source callset and kept samples.
struct ViewCallset {
    src: usize,
    /// Source sample indices, in view order.
    samples: Vec<u32>,
    /// View blocks: `[lo, hi)` over the callset's haps.
    blocks: Vec<(u32, u32)>,
    /// Per source block holding kept haps: `(block, [(local hap, view hap,
    /// source sample)])`.
    plan: Vec<(usize, BlockHaps)>,
}

fn input(m: impl Into<String>) -> ConversionError {
    ConversionError::Input(m.into())
}

/// Group `samples` by source callset and build each callset's read plan.
fn plan_callsets(meta: &Meta3, samples: &[u32]) -> Result<Vec<ViewCallset>, ConversionError> {
    let p = meta.ploidy;
    let n = meta.samples.len() as u32;
    let mut seen = HashSet::new();
    for &s in samples {
        if s >= n {
            return Err(input(format!(
                "sample index {s} out of range ({n} samples)"
            )));
        }
        if !seen.insert(s) {
            return Err(input(format!(
                "sample {} repeated",
                meta.samples[s as usize]
            )));
        }
    }
    // Block of each global hap: cumulative block ends.
    let mut ends = Vec::with_capacity(meta.blocks.len());
    let mut h = 0u32;
    for b in &meta.blocks {
        h += b.n_haps;
        ends.push(h);
    }
    if h != n * p {
        return Err(input(format!(
            "meta.json blocks hold {h} haplotypes, not {} samples x ploidy {p}",
            n
        )));
    }
    // Each callset owns blocks first_block..first_block + n_blocks.
    for (c, cs) in meta.callsets.iter().enumerate() {
        let (lo, hi) = (
            cs.first_block as usize,
            (cs.first_block + cs.n_blocks) as usize,
        );
        if hi > meta.blocks.len() || meta.blocks[lo..hi].iter().any(|b| b.callset as usize != c) {
            return Err(input(format!(
                "meta.json callset {c} (blocks {lo}..{hi}) disagrees with blocks[].callset"
            )));
        }
    }
    if meta
        .callsets
        .iter()
        .map(|c| c.n_blocks as usize)
        .sum::<usize>()
        != meta.blocks.len()
    {
        return Err(input(
            "meta.json callsets do not cover every block exactly once",
        ));
    }
    let block_of = |hap: u32| ends.partition_point(|&e| e <= hap);
    let mut by_cs: Vec<Vec<u32>> = vec![Vec::new(); meta.callsets.len()];
    for &s in samples {
        let cs = meta.blocks[block_of(s * p)].callset as usize;
        by_cs
            .get_mut(cs)
            .ok_or_else(|| input(format!("block callset {cs} out of range")))?
            .push(s);
    }
    let bs = meta.block_size;
    let mut out = Vec::new();
    for (src, samples) in by_cs.into_iter().enumerate() {
        if samples.is_empty() {
            continue;
        }
        let n_haps = samples.len() as u32 * p;
        let blocks = (0..n_haps)
            .step_by(bs as usize)
            .map(|lo| (lo, (lo + bs).min(n_haps)))
            .collect();
        // Kept haps per source block, indexed by block.
        let mut per_block: Vec<BlockHaps> = vec![Vec::new(); meta.blocks.len()];
        for (i, &s) in samples.iter().enumerate() {
            for k in 0..p {
                let g = s * p + k;
                let b = block_of(g);
                let start = if b == 0 { 0 } else { ends[b - 1] };
                per_block[b].push((g - start, i as u32 * p + k, s));
            }
        }
        let plan: Vec<(usize, BlockHaps)> = per_block
            .into_iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .map(|(b, mut v)| {
                v.sort_unstable();
                (b, v)
            })
            .collect();
        out.push(ViewCallset {
            src,
            samples,
            blocks,
            plan,
        });
    }
    if out.is_empty() {
        return Err(input("write_view needs at least one sample"));
    }
    Ok(out)
}

/// Copy the first `len` bytes of `src` to `dst` and fsync it.
fn copy_prefix(src: &Path, dst: &Path, len: u64) -> Result<(), ConversionError> {
    let bytes = if len == 0 {
        Vec::new()
    } else {
        read_prefix(src, len)?
    };
    write_synced(dst, &bytes)
}

/// Rows of callset `c`'s `class` list selected by `regions` under
/// `overlap`, ascending and unique.
fn select_rows(
    reader: &ContigReader3,
    c: usize,
    class: Class,
    regions: &[(u32, u32)],
    overlap: Overlap,
) -> Vec<u32> {
    let list = reader.callset_sites(c, class);
    let max_del = match class {
        Class::Snp => 0,
        Class::Indel => reader.callset_max_del(c),
    };
    let mut rows = Vec::new();
    for &(qs, qe) in regions {
        match overlap {
            Overlap::Pos => {
                let a = list.lower_bound(0, qs);
                let b = list.lower_bound(a, qe);
                rows.extend(a as u32..b as u32);
            }
            Overlap::Variant => {
                let a = list.lower_bound(0, qs.saturating_sub(max_del.saturating_add(1)));
                let b = list.lower_bound(a, qe);
                for r in a..b {
                    let pos = list.pos_at(r) as u64;
                    let del = match class {
                        Class::Snp => 0,
                        Class::Indel => svar2_codec::deletion_len(list.key_at(r)),
                    };
                    if pos + 1 + del as u64 > qs as u64 {
                        rows.push(r as u32);
                    }
                }
            }
        }
    }
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// One selected site of a callset: list row, position, key.
#[derive(Clone, Copy)]
struct Atom {
    pos: u32,
    class: Class,
    key: u32,
    row: u32,
}

/// Calls one source block contributed to a tile's sites.
#[derive(Default)]
struct BlockCalls {
    /// `(atom index in the tile, view hap)`.
    carriers: Vec<(u32, u32)>,
    /// Staged FORMAT bits, `n_fmt` per carrier, parallel to `carriers`.
    fvals: Vec<u32>,
    missing: Vec<(u32, u32)>,
}

/// Shared, read-only context of one callset's tile reads.
struct TileCx<'a> {
    reader: &'a ContigReader3,
    src_cs: usize,
    /// Source chunk FORMAT column and staged-float flag of each kept
    /// FORMAT field (view order).
    fmt_cols: &'a [(u32, bool)],
    /// The call filter's source chunk FORMAT column, staged-float flag and
    /// dtype, plus the filter.
    filter: Option<(u32, bool, StorageDtype, bool, &'a CallFilter3)>,
    want_missing: bool,
}

/// `v` (staged) at its stored dtype's precision, as `CallFilter` compares.
fn at_stored_precision(v: f64, dtype: StorageDtype) -> f64 {
    match dtype {
        StorageDtype::F16 => half::f16::from_f64(v).to_f64(),
        StorageDtype::F32 => v as f32 as f64,
        _ => v,
    }
}

/// Read block `b`'s chunk of tile `t` for the kept `haps`: every call at a
/// selected site (`atoms`; `tile_rows` are the list rows inside the tile).
#[allow(clippy::too_many_arguments)]
fn read_block(
    cx: &TileCx,
    b: usize,
    haps: &[(u32, u32, u32)],
    t: u32,
    atoms: &[Atom],
    tile_rows: &[Range<usize>; 2],
    by_class: &[Vec<(u32, u32)>; 2],
) -> Result<BlockCalls, ConversionError> {
    let mut out = BlockCalls::default();
    let corrupt = |e: &dyn std::fmt::Display| {
        input(format!(
            "source chunk (block {b}, tile {t}) is corrupt: {e}"
        ))
    };
    let Some(chunk) = cx.reader.chunk_at(b, t).map_err(|e| corrupt(&e))? else {
        return Ok(out);
    };
    let view = chunk.view();
    let ts = t as u64 * cx.reader.tile_size() as u64;
    let need_cols = !cx.fmt_cols.is_empty() || cx.filter.is_some();
    let cols = if need_cols {
        view.format_cols().map_err(|e| corrupt(&e))?
    } else {
        None
    };
    // Per class: the chunk's candidate rows and each one's atom (or none).
    let mut ranges: [Range<u32>; 2] = [0..0, 0..0];
    let mut site_atom: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    for class in [Class::Snp, Class::Indel] {
        let ci = class as usize;
        let sel = &by_class[ci];
        let (Some(first), Some(last)) = (sel.first(), sel.last()) else {
            continue;
        };
        let lo = (atoms[first.1 as usize].pos as u64 - ts) as u32;
        let hi = (atoms[last.1 as usize].pos as u64 - ts) as u32 + 1;
        let range = view.candidate_range(class, lo, hi);
        let list = cx.reader.callset_sites(cx.src_cs, class);
        let mut cur = SbCursor::default();
        let mut map = Vec::with_capacity(range.len());
        for idx in range.clone() {
            let s = view.site_at(idx, &mut cur);
            let a = if s.cont_start.is_some() {
                None
            } else {
                let pos = u32::try_from(ts + s.pos_off as u64)
                    .map_err(|_| corrupt(&"site position past u32"))?;
                list.row_of_in(tile_rows[ci].clone(), pos, s.key, s.dup)
                    .and_then(|r| {
                        sel.binary_search_by_key(&(r as u32), |&(row, _)| row)
                            .ok()
                            .map(|i| sel[i].1)
                    })
            };
            map.push(a.unwrap_or(u32::MAX));
        }
        ranges[ci] = range;
        site_atom[ci] = map;
    }
    let n_fmt = cx.fmt_cols.len();
    let mut calls: Vec<(u32, CallLoc)> = Vec::new();
    for &(l, o, smp) in haps {
        let run = view.hap_run(l).map_err(|e| corrupt(&e))?;
        if let Some(c) = &cols {
            c.check_run(&run).map_err(|e| corrupt(&e))?;
        }
        let filtered = cx
            .filter
            .filter(|f| f.4.scope.as_ref().is_none_or(|s| s.contains(&smp)));
        for ci in 0..2 {
            let range = ranges[ci].clone();
            if range.is_empty() {
                continue;
            }
            let map = &site_atom[ci];
            calls.clear();
            view.run_calls_at(&run, range.clone(), CallKind::Carrier, |i, loc| {
                calls.push((i, loc))
            })
            .map_err(|e| corrupt(&e))?;
            for &(i, loc) in &calls {
                let a = map[(i - range.start) as usize];
                if a == u32::MAX {
                    continue;
                }
                let value = |col: u32| {
                    cols.as_ref()
                        .and_then(|c| c.value(col, l, loc))
                        .ok_or_else(|| corrupt(&"FORMAT value out of range"))
                };
                if let Some((col, is_float, dtype, has_default, f)) = filtered {
                    let v = value(col)?;
                    let keep = if !has_default && is_staged_missing(v, is_float) {
                        f.keep_missing
                    } else {
                        let thr = if is_float {
                            f.threshold as f32 as f64
                        } else {
                            f.threshold
                        };
                        f.op.holds(at_stored_precision(v, dtype), thr)
                    };
                    if !keep {
                        if cx.want_missing {
                            out.missing.push((a, o));
                        }
                        continue;
                    }
                }
                out.carriers.push((a, o));
                for &(col, is_float) in cx.fmt_cols {
                    let v = value(col)?;
                    out.fvals.push(if is_float {
                        (v as f32).to_bits()
                    } else {
                        v as i32 as u32
                    });
                }
                debug_assert_eq!(out.fvals.len(), out.carriers.len() * n_fmt);
            }
            if cx.want_missing {
                let mut err = None;
                view.run_calls(&run, range.clone(), CallKind::Missing, |i| {
                    let a = map[(i - range.start) as usize];
                    if a != u32::MAX {
                        out.missing.push((a, o));
                    }
                })
                .map_err(|e| corrupt(&e))
                .unwrap_or_else(|e| err = Some(e));
                if let Some(e) = err {
                    return Err(e);
                }
            }
        }
    }
    Ok(out)
}

/// List rows of `list` whose position lies in tile `[ts, ts + tile_size)`.
fn tile_rows(list: &sitelist::SiteList, ts: u64, tile_size: u32) -> Range<usize> {
    let lo = u32::try_from(ts).unwrap_or(u32::MAX);
    let a = list.lower_bound(0, lo);
    let end = ts + tile_size as u64;
    let b = if end > u32::MAX as u64 {
        list.n_rows()
    } else {
        list.lower_bound(a, end as u32)
    };
    a..b
}

/// Callset `c`'s rows selected by `regions`, as atoms merged into one
/// position-ordered stream.
fn callset_atoms(
    reader: &ContigReader3,
    contig: &str,
    c: usize,
    regions: &[(u32, u32)],
    overlap: Overlap,
) -> Result<Vec<Atom>, ConversionError> {
    let sel = [Class::Snp, Class::Indel].map(|cl| select_rows(reader, c, cl, regions, overlap));
    let lists = [Class::Snp, Class::Indel].map(|cl| reader.callset_sites(c, cl));
    let mut atoms: Vec<Atom> = Vec::with_capacity(sel[0].len() + sel[1].len());
    let mk = |cl: Class, r: u32| Atom {
        pos: lists[cl as usize].pos_at(r as usize),
        class: cl,
        key: lists[cl as usize].key_at(r as usize),
        row: r,
    };
    let (mut i, mut k) = (0, 0);
    while i < sel[0].len() || k < sel[1].len() {
        let snp = sel[0].get(i).map(|&r| mk(Class::Snp, r));
        let ind = sel[1].get(k).map(|&r| mk(Class::Indel, r));
        match (snp, ind) {
            (Some(s), Some(d)) if s.pos <= d.pos => {
                atoms.push(s);
                i += 1;
            }
            (_, Some(d)) => {
                atoms.push(d);
                k += 1;
            }
            (Some(s), None) => {
                atoms.push(s);
                i += 1;
            }
            (None, None) => unreachable!(),
        }
    }
    // The tiler asserts sorted positions; a corrupt source list must fail
    // as an error instead.
    if let Some(w) = atoms.windows(2).find(|w| w[1].pos < w[0].pos) {
        return Err(io_err(format!("read {contig} callset {c} site list"))(
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "store is corrupt: site positions are not sorted ({} after {})",
                    w[1].pos, w[0].pos
                ),
            ),
        ));
    }
    Ok(atoms)
}

/// `[lo, hi)` ranges of `atoms` sharing one tile, with the tile index.
fn tile_spans(atoms: &[Atom], tile_size: u32) -> Vec<(u32, Range<usize>)> {
    let mut out = Vec::new();
    let mut lo = 0;
    while lo < atoms.len() {
        let t = atoms[lo].pos / tile_size;
        let hi = lo + atoms[lo..].partition_point(|a| a.pos / tile_size == t);
        out.push((t, lo..hi));
        lo = hi;
    }
    out
}

/// Callset list rows inside tile `t` (per class) and `tile_atoms` grouped
/// by class as `(list row, atom index)`, for [`read_block`].
type TilePrep = ([Range<usize>; 2], [Vec<(u32, u32)>; 2]);

fn prep_tile(tcx: &TileCx, t: u32, tile_atoms: &[Atom]) -> TilePrep {
    let tile_size = tcx.reader.tile_size();
    let ts = t as u64 * tile_size as u64;
    let lists = [Class::Snp, Class::Indel].map(|c| tcx.reader.callset_sites(tcx.src_cs, c));
    let trows = [
        tile_rows(&lists[0], ts, tile_size),
        tile_rows(&lists[1], ts, tile_size),
    ];
    let mut by_class: [Vec<(u32, u32)>; 2] = [Vec::new(), Vec::new()];
    for (i, a) in tile_atoms.iter().enumerate() {
        by_class[a.class as usize].push((a.row, i as u32));
    }
    (trows, by_class)
}

/// Read tile `t` of callset `vc` for `tile_atoms`: one [`BlockCalls`] per
/// planned source block (in parallel over blocks).
fn read_tile(
    tcx: &TileCx,
    vc: &ViewCallset,
    pool: &rayon::ThreadPool,
    t: u32,
    tile_atoms: &[Atom],
) -> Result<Vec<BlockCalls>, ConversionError> {
    let (trows, by_class) = prep_tile(tcx, t, tile_atoms);
    pool.install(|| {
        vc.plan
            .par_iter()
            .map(|(b, haps)| read_block(tcx, *b, haps, t, tile_atoms, &trows, &by_class))
            .collect::<Result<_, _>>()
    })
}

/// Site identity across callsets, as the readers union them.
type SiteKey = (u32, u8, u32);

/// Every view callset's atoms and their union site ids.
type Preselected = (Vec<Vec<Atom>>, Vec<Vec<u32>>);

fn site_key(a: &Atom) -> SiteKey {
    (a.pos, a.class as u8, a.key)
}

/// The sites of every callset's `selected` atoms, unioned by [`SiteKey`]:
/// each atom's index into the sorted union, and whether every callset
/// lists the site. Sorting, no hashing.
fn union_ids(selected: &[Vec<Atom>]) -> (Vec<Vec<u32>>, Vec<bool>) {
    let mut union: Vec<SiteKey> = selected.iter().flatten().map(site_key).collect();
    union.sort_unstable();
    union.dedup();
    let ids: Vec<Vec<u32>> = selected
        .iter()
        .map(|atoms| {
            atoms
                .iter()
                .map(|a| union.binary_search(&site_key(a)).expect("key in union") as u32)
                .collect()
        })
        .collect();
    // Callsets listing each site (a callset's duplicate rows count once).
    let mut n_list = vec![0u32; union.len()];
    let mut stamp = vec![u32::MAX; union.len()];
    for (c, ids) in ids.iter().enumerate() {
        for &u in ids {
            if stamp[u as usize] != c as u32 {
                stamp[u as usize] = c as u32;
                n_list[u as usize] += 1;
            }
        }
    }
    let all = n_list
        .iter()
        .map(|&n| n as usize == selected.len())
        .collect();
    (ids, all)
}

/// Pre-pass of `drop_empty_sites` over callset `vc`: mark `live` every site
/// of `atoms` (union ids `ids`) not yet live at which a kept hap has a
/// carrier or (`tcx.want_missing`) a missing call. Only tiles holding such
/// sites are read, in parallel over `(tile, block)` pairs.
#[allow(clippy::too_many_arguments)]
fn prepass_callset(
    tcx: &TileCx,
    vc: &ViewCallset,
    pool: &rayon::ThreadPool,
    sink: &EventSink,
    contig: &str,
    atoms: &[Atom],
    ids: &[u32],
    live: &mut [bool],
) -> Result<(), ConversionError> {
    let (todo, todo_ids): (Vec<Atom>, Vec<u32>) = atoms
        .iter()
        .zip(ids)
        .filter(|(_, u)| !live[**u as usize])
        .map(|(a, &u)| (*a, u))
        .unzip();
    let tile_size = tcx.reader.tile_size();
    let tiles: Vec<(u32, Range<usize>, TilePrep)> = tile_spans(&todo, tile_size)
        .into_iter()
        .map(|(t, span)| {
            let prep = prep_tile(tcx, t, &todo[span.clone()]);
            (t, span, prep)
        })
        .collect();
    let pairs: Vec<(usize, usize)> = (0..tiles.len())
        .flat_map(|i| (0..vc.plan.len()).map(move |b| (i, b)))
        .collect();
    let hit: Vec<u32> = pool.install(|| {
        pairs
            .par_iter()
            .map(|&(i, pb)| {
                let (t, span, (trows, by_class)) = &tiles[i];
                let (b, haps) = &vc.plan[pb];
                let part = read_block(tcx, *b, haps, *t, &todo[span.clone()], trows, by_class)?;
                let mut out: Vec<u32> = part
                    .carriers
                    .iter()
                    .chain(&part.missing)
                    .map(|&(a, _)| todo_ids[span.start + a as usize])
                    .collect();
                out.sort_unstable();
                out.dedup();
                Ok(out)
            })
            .try_fold(Vec::new, |mut acc, r: Result<Vec<u32>, ConversionError>| {
                acc.extend(r?);
                Ok::<_, ConversionError>(acc)
            })
            .try_reduce(Vec::new, |mut a, b| {
                a.extend(b);
                Ok(a)
            })
    })?;
    for u in hit {
        live[u as usize] = true;
    }
    sink.tick(contig, todo.len() as u64);
    Ok(())
}

/// Everything one contig's view write needs.
struct ContigViewCx<'a> {
    src: &'a Path,
    out: &'a Path,
    src_meta: &'a Meta3,
    meta: &'a Meta3,
    callsets: &'a [ViewCallset],
    params: &'a ViewParams,
    pool: &'a rayon::ThreadPool,
    sink: &'a EventSink,
}

/// Write contig `contig` of the view; returns its committed lengths.
fn view_contig(
    cx: &ContigViewCx,
    contig: &str,
    regions: &[(u32, u32)],
) -> Result<(CommittedLens, bool), ConversionError> {
    let started = std::time::Instant::now();
    cx.sink.contig_start(contig, None);
    let reader = ContigReader3::open(cx.src, contig, cx.src_meta)
        .map_err(io_err(format!("open {contig} of {}", cx.src.display())))?;
    let sc = cx
        .src_meta
        .committed
        .get(contig)
        .ok_or_else(|| input(format!("contig {contig} is not in the source store")))?;
    let sp = Paths3::new(cx.src, contig);
    let paths = Paths3::new(cx.out, contig);
    create_dir(paths.contig_dir())?;
    create_dir(&paths.indel_dir())?;
    // The LUT, byte for byte: every source key stays valid in the view.
    copy_prefix(
        &sp.long_alleles_bin(),
        &paths.long_alleles_bin(),
        sc.long_alleles,
    )?;
    copy_prefix(
        &sp.long_allele_offsets_bin(),
        &paths.long_allele_offsets_bin(),
        sc.long_allele_offsets,
    )?;
    let mut hap_dict = false;
    let ip_on = cx.meta.ilen_prefix;
    let mut base = CommittedLens {
        long_alleles: sc.long_alleles,
        long_allele_offsets: sc.long_allele_offsets,
        ilen_prefix: ip_on.then_some(0),
        ilen_prefix_dir: ip_on.then_some(0),
        ..CommittedLens::default()
    };
    let recorded = cx.meta.missingness == Missingness::Recorded;
    let ploidy = cx.meta.ploidy;
    let tile_size = cx.meta.tile_size;
    // Kept fields: source chunk FORMAT columns (in view order) and INFO.
    let src_fmt_col = |i: usize| {
        cx.src_meta.fields[..i]
            .iter()
            .filter(|f| f.category == FieldCategory::Format)
            .count() as u32
    };
    let is_float = |d: StorageDtype| matches!(d, StorageDtype::F16 | StorageDtype::F32);
    let fmt_cols: Vec<(u32, bool)> = cx
        .params
        .fields
        .iter()
        .filter(|&&i| cx.src_meta.fields[i].category == FieldCategory::Format)
        .map(|&i| (src_fmt_col(i), is_float(cx.src_meta.fields[i].dtype)))
        .collect();
    let fmt = FormatSpec {
        ploidy,
        fields: fmt_cols.iter().map(|&(_, f)| f).collect(),
        coding: None,
    };
    let filter = cx.params.call_filter.as_ref().map(|f| {
        let rf = &cx.src_meta.fields[f.field];
        (
            src_fmt_col(f.field),
            is_float(rf.dtype),
            rf.dtype,
            rf.default.is_some(),
            f,
        )
    });
    let drop_empty = cx.params.drop_empty_sites;
    let multi_drop = drop_empty && cx.callsets.len() > 1;
    // Several callsets and drop_empty_sites: every callset's atoms up front
    // (O(selected sites)), each atom's union site id, and a live flag per
    // site: set for sites some callset does not list (unknown for its
    // haps; dropping one would turn that into reference), then by a
    // pre-pass over callsets 1.. for sites with a carrier or missing call.
    // Callset 0 decides inline and marks its own. Otherwise atoms are
    // built one callset at a time, as without the option.
    let mut pre: Option<Preselected> = None;
    let mut live: Vec<bool> = Vec::new();
    if multi_drop {
        let selected: Vec<Vec<Atom>> = cx
            .callsets
            .iter()
            .map(|vc| callset_atoms(&reader, contig, vc.src, regions, cx.params.overlap))
            .collect::<Result<_, _>>()?;
        let (ids, all_list) = union_ids(&selected);
        live = all_list.into_iter().map(|all| !all).collect();
        for (c, vc) in cx.callsets.iter().enumerate().skip(1) {
            let tcx = TileCx {
                reader: &reader,
                src_cs: vc.src,
                fmt_cols: &[],
                filter,
                want_missing: recorded,
            };
            prepass_callset(
                &tcx,
                vc,
                cx.pool,
                cx.sink,
                contig,
                &selected[c],
                &ids[c],
                &mut live,
            )?;
        }
        pre = Some((selected, ids));
    }
    let mut n_sites = 0u64;
    for (j, vc) in cx.callsets.iter().enumerate() {
        let owned;
        let (atoms, ids): (&[Atom], &[u32]) = match &pre {
            Some((sel, ids)) => (&sel[j], &ids[j]),
            None => {
                owned = callset_atoms(&reader, contig, vc.src, regions, cx.params.overlap)?;
                (&owned, &[])
            }
        };
        for class in [Class::Snp, Class::Indel] {
            create_dir(&paths.callset_class_dir(j, class))?;
        }
        let n_haps = vc.samples.len() as u32 * ploidy;
        let lists = [Class::Snp, Class::Indel].map(|c| reader.callset_sites(vc.src, c));
        // Selected rows written to the view, per class (ascending).
        let mut kept: [Vec<u32>; 2] = [Vec::new(), Vec::new()];

        let (tx, _rx) = crossbeam_channel::unbounded();
        let mut tiler = Tiler::new(tile_size, n_haps, LongAlleleTableWriter::new(tx, 0));
        if !recorded {
            tiler = tiler.with_missing_unknown();
        }
        let mut cw = ChunkWriter::create(
            &paths.chunks_bin(),
            vc.blocks.len(),
            base.chunks,
            cx.meta.has_chunk_checksum(),
        )?;
        let mut ip = if ip_on {
            Some(IlenPrefix::create(&paths, n_haps)?)
        } else {
            None
        };
        let write = |tile: &Tile, cw: &mut ChunkWriter, ip: &mut Option<IlenPrefix>| {
            if let Some(ip) = ip {
                ip.push(tile)?;
            }
            cw.write_tile(tile, tile_size, &vc.blocks, &fmt, cx.pool)
        };
        let tcx = TileCx {
            reader: &reader,
            src_cs: vc.src,
            fmt_cols: &fmt_cols,
            filter,
            want_missing: recorded,
        };
        let n_fmt = fmt_cols.len();
        let spans = tile_spans(atoms, tile_size);
        let plan_blocks = || vc.plan.iter().map(|&(b, _)| b);
        for (i, (t, span)) in spans.iter().cloned().enumerate() {
            // Two tiles ahead of the one being decoded (the first step also
            // asks for the tile itself).
            let ahead = |k: usize| spans.get(k).map(|s| s.0 as u64);
            if i == 0 {
                for k in 0..=STREAM_LOOKAHEAD as usize {
                    if let Some(t) = ahead(k) {
                        reader.prefetch_tiles(plan_blocks(), t..t + 1);
                    }
                }
            } else if let Some(t) = ahead(i + STREAM_LOOKAHEAD as usize) {
                reader.prefetch_tiles(plan_blocks(), t..t + 1);
            }
            let tile_ids = if ids.is_empty() {
                &[][..]
            } else {
                &ids[span.clone()]
            };
            let tile_atoms = &atoms[span];
            let parts = read_tile(&tcx, vc, cx.pool, t, tile_atoms)?;
            // Per atom: (view hap, part, carrier index) and missing haps.
            let mut car: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new(); tile_atoms.len()];
            let mut mis: Vec<Vec<u32>> = vec![Vec::new(); tile_atoms.len()];
            for (pi, part) in parts.iter().enumerate() {
                for (ci, &(a, o)) in part.carriers.iter().enumerate() {
                    car[a as usize].push((o, pi as u32, ci as u32));
                }
                for &(a, o) in &part.missing {
                    mis[a as usize].push(o);
                }
            }
            for (i, a) in tile_atoms.iter().enumerate() {
                let mut c = std::mem::take(&mut car[i]);
                let mut m = std::mem::take(&mut mis[i]);
                if drop_empty {
                    let called = !c.is_empty() || !m.is_empty();
                    if multi_drop {
                        let u = tile_ids[i] as usize;
                        // Callsets 1.. were pre-passed; callset 0 adds its own.
                        if called {
                            live[u] = true;
                        } else if !live[u] {
                            continue;
                        }
                    } else if !called {
                        continue;
                    }
                }
                kept[a.class as usize].push(a.row);
                c.sort_unstable();
                m.sort_unstable();
                m.dedup();
                let mut format = SiteFormat::default();
                if n_fmt > 0 {
                    format.vals = vec![Vec::new(); n_fmt];
                    for &(o, pi, ci) in &c {
                        let smp = o / ploidy;
                        if format.samples.last() == Some(&smp) {
                            continue;
                        }
                        format.samples.push(smp);
                        let at = ci as usize * n_fmt;
                        let v = &parts[pi as usize].fvals[at..at + n_fmt];
                        for (f, &x) in v.iter().enumerate() {
                            format.vals[f].push(x);
                        }
                    }
                }
                let ilen = reader
                    .alt_of(a.class, a.key)
                    .map_err(|e| input(format!("source {contig}: {e}")))?
                    .0;
                let carriers = HapSet::from_sorted(c.into_iter().map(|x| x.0).collect(), n_haps);
                let missing = HapSet::from_sorted(m, n_haps);
                for tile in tiler.push_keyed(a.pos, a.class, a.key, ilen, carriers, missing, format)
                {
                    write(&tile, &mut cw, &mut ip)?;
                }
            }
            cx.sink.tick(contig, tile_atoms.len() as u64);
        }
        n_sites += (kept[0].len() + kept[1].len()) as u64;
        let (tiles, sites, _) = tiler.finish();
        for tile in &tiles {
            write(tile, &mut cw, &mut ip)?;
        }
        hap_dict |= cw.finish(&paths, &base, 0)?;
        if let Some(ip) = ip {
            let bases = (
                base.ilen_prefix.unwrap_or(0),
                base.ilen_prefix_dir.unwrap_or(0),
            );
            ip.finish(&paths, bases, 0, &vc.blocks)?;
        }
        if sites.snp_pos.len() != kept[0].len() || sites.indel_pos.len() != kept[1].len() {
            return Err(input(format!(
                "{contig}: view site list ({} SNP, {} indel rows) does not match the {} / {} \
                 kept source rows",
                sites.snp_pos.len(),
                sites.indel_pos.len(),
                kept[0].len(),
                kept[1].len()
            )));
        }
        write_sites_bin(
            &paths,
            j,
            Class::Snp,
            &sitelist::encode(&sites.snp_pos, &sites.snp_key),
        )?;
        write_sites_bin(
            &paths,
            j,
            Class::Indel,
            &sitelist::encode(&sites.indel_pos, &sites.indel_key),
        )?;
        // INFO: the selected rows (SNP, then indel) in the stored dtype.
        let info: Vec<usize> = cx
            .params
            .fields
            .iter()
            .copied()
            .filter(|&i| cx.src_meta.fields[i].category == FieldCategory::Info)
            .collect();
        if !info.is_empty() {
            let dir = paths.callset_dir(j).join("info");
            create_dir(&dir)?;
            let n_snp_src = lists[0].n_rows();
            for &i in &info {
                let rf = &cx.src_meta.fields[i];
                let w = rf
                    .dtype
                    .width_bytes()
                    .ok_or_else(|| input(format!("field {} has no concrete dtype", rf.name)))?;
                let src = reader
                    .callset_info_bytes(vc.src, i)
                    .ok_or_else(|| input(format!("INFO {} has no column", rf.name)))?;
                let mut out = Vec::with_capacity(w * (kept[0].len() + kept[1].len()));
                let rows = kept[0]
                    .iter()
                    .map(|&r| r as usize)
                    .chain(kept[1].iter().map(|&r| n_snp_src + r as usize));
                for r in rows {
                    out.extend_from_slice(&src[r * w..(r + 1) * w]);
                }
                write_synced(&paths.callset_info_bin(j, &rf.name), &out)?;
            }
            sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
        }
        for dir in [
            paths.callset_class_dir(j, Class::Snp),
            paths.callset_class_dir(j, Class::Indel),
            paths.callset_dir(j),
        ] {
            sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
        }
        base = committed_lens(&paths, ip_on, cx.meta.has_chunk_checksum())?;
    }
    // Several callsets: the contig's site-id map, from the view's lists.
    if cx.callsets.len() > 1 {
        write_site_ids(cx.out, contig, cx.callsets.len())?;
    }
    for dir in [
        paths.contig_dir().join("callsets"),
        paths.indel_dir(),
        paths.contig_dir().to_path_buf(),
    ] {
        sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
    }
    cx.sink.flush(contig);
    cx.sink
        .contig_done(contig, n_sites, 0, started.elapsed().as_millis() as u64);
    Ok((base, hap_dict))
}

/// Write the view of the store at `src` described by `params` as a new
/// store at `out` (created; must not hold a store), holding its
/// [`StoreLock`], and commit its `meta.json`. Returns the view's meta.
pub fn write_view(
    src: &Path,
    out: &Path,
    params: &ViewParams,
    sink: &EventSink,
) -> Result<Meta3, ConversionError> {
    let src_meta = Meta3::load(src).map_err(io_err(format!(
        "read {}",
        super::layout::meta_json(src).display()
    )))?;
    // Spec §6.1: a store-rewriting tool refuses features it does not know.
    src_meta
        .check_writable()
        .map_err(io_err(format!("{}", src.display())))?;
    if params.regions.len() != params.contigs.len() {
        return Err(input("one region list per contig is required"));
    }
    for c in &params.contigs {
        if !src_meta.committed.contains_key(c) {
            return Err(input(format!("contig {c:?} is not in the source store")));
        }
    }
    let mut fields = params.fields.clone();
    fields.sort_unstable();
    fields.dedup();
    if fields != params.fields {
        return Err(input("fields must be ascending source field indices"));
    }
    if let Some(&i) = fields.iter().find(|&&i| i >= src_meta.fields.len()) {
        return Err(input(format!("field index {i} out of range")));
    }
    if let Some(f) = &params.call_filter
        && src_meta
            .fields
            .get(f.field)
            .is_none_or(|rf| rf.category != FieldCategory::Format)
    {
        return Err(input("call_filter needs a FORMAT field of the source"));
    }
    let callsets = plan_callsets(&src_meta, &params.samples)?;

    let mut meta = Meta3::new(
        src_meta.ploidy,
        src_meta.tile_size,
        src_meta.block_size,
        src_meta.missingness,
    );
    meta.ilen_prefix = src_meta.ilen_prefix;
    // The view's calls are a subset of the source's, whose per-call phase is
    // not stored: it cannot be recomputed, so the status is the source's.
    meta.phasing = src_meta.phasing;
    meta.fields = fields.iter().map(|&i| src_meta.fields[i].clone()).collect();
    meta.contigs = params.contigs.clone();
    for (j, vc) in callsets.iter().enumerate() {
        let first_block = meta.blocks.len() as u32;
        meta.samples.extend(
            vc.samples
                .iter()
                .map(|&s| src_meta.samples[s as usize].clone()),
        );
        meta.blocks
            .extend(vc.blocks.iter().map(|&(lo, hi)| BlockMeta {
                callset: j as u32,
                n_haps: hi - lo,
            }));
        meta.callsets.push(CallsetMeta {
            first_block,
            n_blocks: vc.blocks.len() as u32,
            sources: src_meta.callsets[vc.src].sources.clone(),
        });
    }

    // A fresh layout from this build: its own features (chunk checksums,
    // recomputed by ChunkWriter), whatever the source had.
    meta.check_writable().map_err(io_err("view meta"))?;
    create_dir(out)?;
    let _lock = StoreLock::acquire(out)?;
    if super::layout::meta_json(out).exists() {
        return Err(input(format!("{} already holds a store", out.display())));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(params.threads.max(1))
        .thread_name(|i| format!("svar3-view-{i}"))
        .build()
        .expect("build SVAR3 view pool");
    let cx = ContigViewCx {
        src,
        out,
        src_meta: &src_meta,
        meta: &meta,
        callsets: &callsets,
        params,
        pool: &pool,
        sink,
    };
    let mut committed = Vec::with_capacity(params.contigs.len());
    let mut hap_dict = false;
    for (contig, regions) in params.contigs.iter().zip(&params.regions) {
        let (lens, dict) = view_contig(&cx, contig, regions)?;
        hap_dict |= dict;
        committed.push((contig.clone(), lens));
    }
    if hap_dict {
        meta.declare_hap_dict();
    }
    for (c, lens) in committed {
        meta.committed.insert(c, lens);
    }
    sync_dir(out).map_err(io_err(format!("fsync dir {}", out.display())))?;
    meta.commit(out).map_err(io_err(format!(
        "commit {}",
        super::layout::meta_json(out).display()
    )))?;
    Ok(meta)
}

/// Keys of `meta.json` that may differ between stores combined by
/// [`compose_meta`]: per-contig state and the per-callset source lists.
fn structure_of(meta: &Meta3) -> Result<serde_json::Value, ConversionError> {
    let mut v = serde_json::to_value(meta).map_err(|e| input(format!("meta.json: {e}")))?;
    if let Some(o) = v.as_object_mut() {
        o.remove("contigs");
        o.remove("committed");
        // Informational writer revision; `features` is what must match.
        o.remove("format_minor");
        // Combined, not compared ([`Phasing::combine`]); the feature naming it
        // is dropped from the comparison for the same reason, so stores from
        // before and after it combine.
        o.remove("phasing");
        if let Some(opt) = o
            .get_mut("features")
            .and_then(|f| f.get_mut("optional"))
            .and_then(|f| f.as_array_mut())
        {
            opt.retain(|f| f != super::meta::FEATURE_PHASING);
        }
        // `cold_chunks` and `hap_dict` are derived from the kept contigs' own
        // files (see the end of `compose_meta`), not from the sources' flags.
        if let Some(req) = o
            .get_mut("features")
            .and_then(|f| f.get_mut("required"))
            .and_then(|f| f.as_array_mut())
        {
            req.retain(|f| {
                f != super::meta::FEATURE_COLD_CHUNKS && f != super::meta::FEATURE_HAP_DICT
            });
        }
        if let Some(cs) = o.get_mut("callsets").and_then(|c| c.as_array_mut()) {
            for c in cs {
                if let Some(c) = c.as_object_mut() {
                    c.remove("sources");
                }
            }
        }
    }
    Ok(v)
}

/// Name the top-level `meta.json` keys on which `a` and `b` differ.
fn differing_keys(a: &serde_json::Value, b: &serde_json::Value) -> Vec<String> {
    let (Some(a), Some(b)) = (a.as_object(), b.as_object()) else {
        return vec!["<root>".into()];
    };
    let mut keys: Vec<String> = a
        .keys()
        .chain(b.keys())
        .filter(|k| a.get(*k) != b.get(*k))
        .cloned()
        .collect();
    keys.sort();
    keys.dedup();
    keys
}

/// The `meta.json` of a store made of `parts` (`(store, contigs)` pairs,
/// each contig's directory copied byte for byte from its store), for
/// `subset_contigs`, `concat` and `split_by_contig`. Every store must share
/// the same structure: every `meta.json` key except `contigs`, `committed`
/// and the callsets' `sources` (so samples and their order, ploidy, tile and
/// block size, missingness, ilen prefix, fields with their resolved dtypes,
/// blocks and callsets, and `features`: a store with `chunk_checksum` does
/// not combine with one without; `format_minor` may differ and becomes the
/// largest source's). `phasing` is the exception to "must match": the result's
/// is the sources' [`Phasing::combine`] (a subset of contigs keeps its store's).
/// Every store must pass [`Meta3::check_writable`]. Contigs must
/// be committed in their store and appear once overall. The result keeps
/// the first store's structure; each callset's `sources` is the union, in
/// order of first appearance.
///
/// The contigs' files are read from `placed`, the store their directories
/// were already copied, linked or moved to, or from each source when `None`.
/// Only `meta.json` is read from the sources when `placed` is given: a moved
/// contig directory is no longer there.
pub fn compose_meta(
    parts: &[(&Path, Vec<String>)],
    placed: Option<&Path>,
) -> Result<Meta3, ConversionError> {
    let mut out: Option<(Meta3, serde_json::Value, &Path)> = None;
    let mut seen = HashSet::new();
    let mut contigs = Vec::new();
    let mut minor = 0;
    let mut phasing: Option<Phasing> = None;
    // (store, contig, callset count) of every kept contig: the features that
    // describe chunk content are derived from these, not from the sources'
    // store-level flags.
    let mut kept: Vec<(&Path, String, usize)> = Vec::new();
    for (store, wanted) in parts {
        let m = Meta3::load(store).map_err(io_err(format!(
            "read {}",
            super::layout::meta_json(store).display()
        )))?;
        // Copied files keep the source's features; refuse ones this build
        // cannot vouch for.
        m.check_writable()
            .map_err(io_err(format!("{}", store.display())))?;
        let s = structure_of(&m)?;
        minor = minor.max(m.format_minor);
        phasing = Some(phasing.map_or(m.phasing, |p| p.combine(m.phasing)));
        for c in wanted {
            let lens = m.committed.get(c).ok_or_else(|| {
                input(format!(
                    "contig {c:?} is not in {} (contigs: {:?})",
                    store.display(),
                    m.contigs
                ))
            })?;
            if lens.chunk_crc32.is_some() != m.has_chunk_checksum() {
                return Err(input(format!(
                    "{}: contig {c:?} chunk checksums do not match the store's features \
                     (chunk_checksum: {}); the store is damaged",
                    store.display(),
                    m.has_chunk_checksum()
                )));
            }
            if !seen.insert(c.clone()) {
                return Err(input(format!(
                    "contig {c:?} appears in more than one source; contigs must be disjoint"
                )));
            }
            kept.push((store, c.clone(), m.callsets.len()));
            contigs.push((c.clone(), lens.clone()));
        }
        match &mut out {
            None => out = Some((m, s, store)),
            Some((first, fs, fpath)) => {
                if *fs != s {
                    let keys = differing_keys(fs, &s);
                    let hint = if keys.iter().any(|k| k == "fields") {
                        " (fields differ: names, categories, defaults and resolved dtypes must \
                         all match; write the sources with explicit field dtypes)"
                    } else {
                        ""
                    };
                    return Err(input(format!(
                        "{} is not compatible with {}: meta.json differs on {}{hint}; \
                         samples (and their order), ploidy, tile_size, block_size, \
                         missingness, ilen_prefix, fields, blocks and callsets must match",
                        store.display(),
                        fpath.display(),
                        keys.join(", ")
                    )));
                }
                for (a, b) in first.callsets.iter_mut().zip(&m.callsets) {
                    for src in &b.sources {
                        if !a.sources.contains(src) {
                            a.sources.push(src.clone());
                        }
                    }
                }
            }
        }
    }
    let (mut meta, _, _) = out.ok_or_else(|| input("no source stores"))?;
    // Copied bytes are no newer than the newest source's writer.
    meta.format_minor = minor;
    // Contigs of different phase status make a store of `mixed` phase.
    meta.phasing = phasing.unwrap_or_default();
    meta.declare_phasing();
    // Chunks and site lists are copied verbatim, so the result needs the
    // readers of exactly what the kept contigs hold.
    meta.remove_cold_chunks();
    meta.remove_hap_dict();
    for ((store, c, n_callsets), (_, lens)) in kept.iter().zip(&contigs) {
        let store = placed.unwrap_or(store);
        if !meta.has_cold_chunks() && super::compress::contig_is_cold(store, c, *n_callsets)? {
            meta.declare_cold_chunks();
        }
        if !meta.has_hap_dict() && super::compress::contig_uses_hap_dict(store, c, lens)? {
            meta.declare_hap_dict();
        }
    }
    meta.contigs = contigs.iter().map(|(c, _)| c.clone()).collect();
    meta.committed = contigs.into_iter().collect();
    Ok(meta)
}

/// [`compose_meta`], then commit it to `out` (holding its [`StoreLock`]),
/// whose contig directories the caller has already copied, linked or moved.
pub fn commit_composed(
    parts: &[(&Path, Vec<String>)],
    out: &Path,
) -> Result<Meta3, ConversionError> {
    let meta = compose_meta(parts, Some(out))?;
    create_dir(out)?;
    let _lock = StoreLock::acquire(out)?;
    sync_dir(out).map_err(io_err(format!("fsync dir {}", out.display())))?;
    meta.commit(out).map_err(io_err(format!(
        "commit {}",
        super::layout::meta_json(out).display()
    )))?;
    Ok(meta)
}
