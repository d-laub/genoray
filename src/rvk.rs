use crate::cost_model::{Class, Representation, choose_representation};
use crate::dense::{DenseClass, DenseMap};
use crate::enum_map::EnumKey;
use crate::error::ConversionError;
use crate::field::{FieldCategory, FieldSpec};
use crate::layout;
use crate::nrvk::LongAlleleTableWriter;
use crate::streams::StreamTag;
use crate::types::{
    DenseChunk, DenseSubChunk, MAX_INLINE_ALT_LEN, SparseChunk, SparseSubStream, StagedColumn,
};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

// SNP 2-bit key primitives and the indel key codec (encode/decode) now live in
// `svar2-codec`. Re-exported so existing `crate::rvk::<name>` call sites
// (query.rs, max_del.rs, tests) resolve.
pub use svar2_codec::{
    DecodedKey, decode_alt_inline, decode_key, decode_snp_2bit, deletion_len, encode_snp_2bit,
    pack_snp_keys, snp_code_to_key, unpack_snp_key_at, unpack_snp_keys,
};

// Post-merge pass for the SNP stream: read the merged `alleles.bin` (one
// u8 code per call) and rewrite it 2-bit packed (4 calls/byte). Streams in
// 4-MiB blocks (a multiple of 4, so no pack straddles a block boundary except
// the genuine EOF tail). Offsets are call-indexed and need no change.
pub fn pack_snp_key_file(dir: &Path) -> Result<(), ConversionError> {
    let src = layout::alleles(dir);
    let tmp = dir.join("alleles.packed.tmp");

    let mut reader = BufReader::new(File::open(&src).map_err(|e| ConversionError::Io {
        context: format!("opening {}", src.display()),
        source: e,
    })?);
    let mut writer = BufWriter::new(File::create(&tmp).map_err(|e| ConversionError::Io {
        context: format!("creating {}", tmp.display()),
        source: e,
    })?);

    const BLOCK: usize = 4 * 1024 * 1024; // multiple of 4
    let mut buf = vec![0u8; BLOCK];
    loop {
        // Fill `buf` fully unless we hit EOF (so intermediate blocks stay a
        // multiple of 4 and pack cleanly byte-aligned).
        let mut filled = 0usize;
        while filled < BLOCK {
            let n = reader
                .read(&mut buf[filled..])
                .map_err(|e| ConversionError::Io {
                    context: format!("reading {}", src.display()),
                    source: e,
                })?;
            match n {
                0 => break,
                n => filled += n,
            }
        }
        if filled == 0 {
            break;
        }
        let packed = pack_snp_keys(&buf[..filled]);
        writer.write_all(&packed).map_err(|e| ConversionError::Io {
            context: format!("writing {}", tmp.display()),
            source: e,
        })?;
        if filled < BLOCK {
            break; // EOF tail handled
        }
    }
    writer.flush().map_err(|e| ConversionError::Io {
        context: format!("flushing {}", tmp.display()),
        source: e,
    })?;
    drop(writer);
    drop(reader);

    std::fs::rename(&tmp, &src).map_err(|e| ConversionError::Io {
        context: format!("renaming {} -> {}", tmp.display(), src.display()),
        source: e,
    })?;
    Ok(())
}

// Pack a single variant into its 32-bit key.
//
// Layout (LSB → MSB):
//   bit 0       lookup flag (1 = bank row index, 0 = inline)
//   bits 1..31  payload, interpreted by the discriminator below
//
// Inline discriminator:
//   bit 31 = 0 → INS/SNP. Top 5 bits = ilen, base[i] at bits[26-2i:25-2i],
//                alt_len = ilen + 1 ≤ 13.
//   bit 31 = 1 → pure DEL. Bits[31:1] = signed ilen (i31). alt_len = 1 implicit.
//
// Spill: only long INS (alt_len > 13) goes to the bank. Atomized DELs always
// fit in i31 (chromosomes ≤ 250 Mbp), so they never spill.
#[inline(always)]
pub fn pack_variant(ilen: i32, alt_allele: &[u8], bank: &mut LongAlleleTableWriter) -> u32 {
    if ilen >= 0 {
        if alt_allele.len() <= MAX_INLINE_ALT_LEN {
            return svar2_codec::encode_alt_inline(alt_allele, ilen as u32);
        }
        let row_index = bank.push_long_allele(alt_allele);
        return svar2_codec::encode_lookup(row_index);
    }
    svar2_codec::encode_pure_del(ilen)
}

// The two inline flavors, tagged for stream routing (the encoding-seam output;
// see architecture.md#the-encoding-agnostic-seam).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarKey {
    /// SNP: a bare 2-bit ALT code (0..=3) for the SNP stream.
    Snp(u8),
    /// Indel: the 32-bit key (inline value or LUT pointer) for the indel stream.
    Indel(u32),
}

// Classify one atomized variant into its stream + key.
//
// Under the atomization precondition, `ilen == 0` ⟺ SNP (ref_len == 1 &&
// alt_len == 1); `ilen != 0` ⟺ indel (INS ilen > 0, pure DEL ilen < 0). SNPs
// never spill; indels spill long insertions to the bank via `pack_variant`.
#[inline(always)]
pub fn classify_variant(ilen: i32, alt_allele: &[u8], bank: &mut LongAlleleTableWriter) -> VarKey {
    if ilen == 0 {
        debug_assert_eq!(
            alt_allele.len(),
            1,
            "ilen == 0 must be an atomized SNP (alt_len == 1)"
        );
        VarKey::Snp(encode_snp_2bit(alt_allele[0]))
    } else {
        VarKey::Indel(pack_variant(ilen, alt_allele, bank))
    }
}

// Per-variant routing record built in the pre-pass shared by
// `dense2sparse_vk_by_scan` and `dense2sparse_vk`.
enum Route {
    VarKey(VarKey),
    // dense variant: which class + its column index within that class's table
    Dense { class: DenseClass, col: u32 },
}

// Read a staged column's value back as `f64` (the common currency for field
// resolution). `Int` also carries Flag columns (staged as 0/1). Shared by the
// routing pre-pass (dense per-sample fill) and `emit_call` below.
#[inline(always)]
fn staged_f64(col: &StagedColumn, idx: usize) -> f64 {
    match col {
        StagedColumn::Int(v) => v[idx] as f64,
        StagedColumn::Float(v) => v[idx] as f64,
    }
}

// Emit one located call: push it into its var_key stream (with field values,
// in FLAT `fields` order) or set its bit in the dense class's hap-major geno
// block. This is today's `Route::VarKey` / `Route::Dense` arm bodies, moved
// here verbatim so the grid-scan (`dense2sparse_vk_by_scan`) and the
// carrier-driven transpose (`dense2sparse_vk`) can never diverge on what a
// located call actually does -- only on how they locate it. Preserves exactly:
// the `hap = s * ploidy + p` derivation (passed in as `hap` since each caller
// computes it its own way), the `field_calls` push order, and the `counts`
// bookkeeping.
#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_call(
    route: &Route,
    chunk: &DenseChunk,
    v: usize,
    s: usize,
    hap: usize,
    num_samples: usize,
    per_cat: &[(bool, usize)],
    format_specs: &[&FieldSpec],
    streams: &mut crate::streams::StreamMap<SparseSubStream>,
    dense: &mut DenseMap<DenseSubChunk>,
    counts: &mut crate::streams::StreamMap<u32>,
) {
    match route {
        Route::VarKey(vk) => {
            // SAFETY: every caller bounds `v` to `0..v_variants`, and
            // `chunk.pos.len() == v_variants` (see the routing pre-pass'
            // dense-branch comment), so `pos[v]` is in bounds.
            let pos = unsafe { *chunk.pos.get_unchecked(v) };
            let (tag, key_le): (StreamTag, [u8; 4]) = match vk {
                VarKey::Snp(code) => (StreamTag::VarKeySnp, [*code, 0, 0, 0]),
                VarKey::Indel(key) => (StreamTag::VarKeyIndel, key.to_le_bytes()),
            };
            let spec = &crate::streams::REGISTRY[tag.index()];
            let st = streams.get_mut(tag);
            st.push_call(pos, &key_le[..spec.key_bytes]);
            // Genotype-aligned (Option A) per-call field push, aligned to call
            // order: INFO uses the variant's single value; FORMAT uses the
            // calling sample's.
            for (i, &(is_format, idx)) in per_cat.iter().enumerate() {
                let val = if is_format {
                    match chunk.format_by_carrier.as_ref() {
                        // Carrier-sparse: resolve for this calling sample. The
                        // ByCarrier arm ignores source_alt_index (values were
                        // resolved against each file's own ALT at merge time),
                        // so 0 is inert. `idx` is the per-category FORMAT index,
                        // which is also the field index into FormatVals.
                        Some(fbc) => crate::record_source::resolve_format(
                            &fbc[v],
                            format_specs[idx],
                            0,
                            s,
                            idx,
                        ),
                        None => staged_f64(&chunk.format_staged[idx], v * num_samples + s),
                    }
                } else {
                    staged_f64(&chunk.info_staged[idx], v)
                };
                st.field_calls[i].push_f64(val);
            }
            *counts.get_mut(tag) += 1;
        }
        Route::Dense { class, col } => {
            let sub = dense.get_mut(*class);
            let bit = hap * sub.n_dense_variants + (*col as usize);
            crate::bits::set_bit(&mut sub.geno_bits, bit);
        }
    }
}

// Output of the routing pre-pass shared by `dense2sparse_vk_by_scan` and
// `dense2sparse_vk`: one `Route` per variant (in chunk order), the dense
// per-class tables (sized + INFO/FORMAT-staged), and `per_cat` -- the
// per-field (is_format, per-category index) map both functions' emission
// loops pass straight through to `emit_call`.
struct RoutingPrePass {
    routes: Vec<Route>,
    dense: DenseMap<DenseSubChunk>,
    per_cat: Vec<(bool, usize)>,
}

// Classify every variant into `Route::VarKey` / `Route::Dense`, sizing and
// INFO/FORMAT-staging the dense per-class tables as dense variants are
// discovered. Shared verbatim by `dense2sparse_vk_by_scan` and
// `dense2sparse_vk` -- the two functions differ only in how cheaply they can
// obtain a variant's carrier count `x` (a grid popcount vs. a carrier list's
// length), so that's the one thing left to the caller via `carrier_count`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn route_variants(
    chunk: &DenseChunk,
    bank: &mut LongAlleleTableWriter,
    sidecar_bits_enabled: bool,
    fields: &[FieldSpec],
    v_variants: usize,
    num_samples: usize,
    ploidy: usize,
    columns: usize,
    carrier_count: impl Fn(usize) -> usize,
) -> RoutingPrePass {
    // Map each flat index in `fields` to (is_format, per-category index) so
    // both routing branches can index straight into `chunk.info_staged` /
    // `chunk.format_staged` without re-filtering `fields` per variant/call.
    // INVARIANT (reader-side): `info_staged`/`format_staged` are ordered to
    // match the INFO/FORMAT-filtered order of `fields` (see types.rs).
    let per_cat: Vec<(bool, usize)> = {
        let mut info_i = 0usize;
        let mut fmt_i = 0usize;
        fields
            .iter()
            .map(|f| match f.category {
                FieldCategory::Info => {
                    let idx = info_i;
                    info_i += 1;
                    (false, idx)
                }
                FieldCategory::Format => {
                    let idx = fmt_i;
                    fmt_i += 1;
                    (true, idx)
                }
            })
            .collect()
    };
    let format_specs: Vec<&FieldSpec> = fields
        .iter()
        .filter(|f| f.category == FieldCategory::Format)
        .collect();

    // Genotype-aligned carrier test: sample `s` carries variant `v` iff any
    // of its ploidy bits are set in `chunk.genos`. Used only for the dense
    // FORMAT per-sample fill (Option A semantics) — not the hot bit-test in
    // the transpose loop below, which walks bits directly for speed.
    let is_carrier = |v: usize, s: usize| -> bool {
        (0..ploidy).any(|p| {
            let flat_idx = v * columns + s * ploidy + p;
            (chunk.genos.words[flat_idx >> 6] >> (flat_idx & 63)) & 1 == 1
        })
    };

    // Dense per-class tables accumulate positions + keys as we discover dense
    // variants; geno_bits and field staging are sized after the pre-pass
    // (n_dense known per class -- see below). This also ensures a long
    // insertion is pushed to the bank a single time, not once per carrying
    // haplotype.
    let mut dense = DenseMap::from_fn(|c| DenseSubChunk::empty(c.key_bytes()));
    let mut routes: Vec<Route> = Vec::with_capacity(v_variants);

    // Summed per-record storage width (bits) of the active INFO/FORMAT
    // fields, computed once outside the per-variant loop. `Auto` dtype has
    // no fixed width yet, so it's estimated at the 4-byte (32-bit) staged
    // i32/f32 width used during staging.
    let info_bits: u64 = fields
        .iter()
        .filter(|f| f.category == FieldCategory::Info)
        .map(|f| f.dtype.width_bytes().unwrap_or(4) as u64 * 8)
        .sum();
    let format_bits: u64 = fields
        .iter()
        .filter(|f| f.category == FieldCategory::Format)
        .map(|f| f.dtype.width_bytes().unwrap_or(4) as u64 * 8)
        .sum();

    for v in 0..v_variants {
        // SAFETY: `v` ranges over `0..v_variants` and `chunk.ilens.len() ==
        // v_variants` (one entry per variant), so `ilens[v]` is in bounds.
        // `chunk.alt_offsets` is a CSR offset array of length `v_variants + 1`
        // (one extra sentinel past the last variant), so both `alt_offsets[v]`
        // and `alt_offsets[v + 1]` are in bounds for `v < v_variants`. By CSR
        // construction those two offsets are monotonically non-decreasing and
        // bound exactly the ALT bytes for variant `v` within `chunk.alt`, so
        // `alt[start_idx..end_idx]` is a valid sub-slice.
        let ilen = unsafe { *chunk.ilens.get_unchecked(v) };
        let start_idx = unsafe { *chunk.alt_offsets.get_unchecked(v) } as usize;
        let end_idx = unsafe { *chunk.alt_offsets.get_unchecked(v + 1) } as usize;
        let alt_allele = unsafe { chunk.alt.get_unchecked(start_idx..end_idx) };

        let vk = classify_variant(ilen, alt_allele, bank);
        let (class, dclass) = match vk {
            VarKey::Snp(_) => (Class::Snp, DenseClass::Snp),
            VarKey::Indel(_) => (Class::Indel, DenseClass::Indel),
        };
        // `carrier_count` is `chunk.genos.popcount_plane(v)` for the scan
        // path, or a carrier list's length for the carrier-driven path --
        // see the two call sites below for why those are equal.
        let x = carrier_count(v);

        let sidecar_bits = if sidecar_bits_enabled {
            match class {
                Class::Snp => crate::cost_model::SIDECAR_BITS_SNP,
                Class::Indel => crate::cost_model::SIDECAR_BITS_INDEL,
            }
        } else {
            0
        };
        match choose_representation(
            class,
            num_samples,
            ploidy,
            x,
            sidecar_bits,
            info_bits,
            format_bits,
        ) {
            Representation::VarKey => routes.push(Route::VarKey(vk)),
            Representation::Dense => {
                let sub = dense.get_mut(dclass);
                let col = sub.n_dense_variants as u32;
                // SAFETY: `v` is the same loop index bound by `0..v_variants`
                // above, and `chunk.pos.len() == v_variants`, so `pos[v]` is
                // in bounds.
                let pos = unsafe { *chunk.pos.get_unchecked(v) };
                sub.positions.push(pos);
                match vk {
                    VarKey::Snp(code) => sub.keys.push(code),
                    VarKey::Indel(key) => sub.keys.extend_from_slice(&key.to_le_bytes()),
                }
                sub.n_dense_variants += 1;

                routes.push(Route::Dense { class: dclass, col });
            }
        }
    }

    // Every variant is now classified, so each class's dense count is known
    // exactly (`sub.n_dense_variants`). Reserve the geno bit block and field
    // staging on that count, not `v_variants` -- reserving the whole chunk
    // for both classes before any variant was classified dense cost ~10 GB
    // of address space per chunk at N=7089, F=7, in a cohort where ~nothing
    // routes dense (untouched pages cost VmData, not RSS, but a `ulimit -v`
    // still sees it). A class with zero dense variants keeps its
    // default-empty `field_info`/`field_format` (`DenseSubChunk::empty`) --
    // the writer skips a class entirely when `n_dense_variants == 0` (see
    // writer.rs), so nothing downstream ever reads them.
    for (_c, sub) in dense.iter_mut() {
        let bits = columns * sub.n_dense_variants;
        sub.geno_bits = vec![0u8; bits.div_ceil(8)];
        if sub.n_dense_variants == 0 {
            continue;
        }
        sub.field_info = fields
            .iter()
            .filter(|f| f.category == FieldCategory::Info)
            .map(|f| StagedColumn::with_capacity(f.stage_is_float(), sub.n_dense_variants))
            .collect();
        sub.field_format = fields
            .iter()
            .filter(|f| f.category == FieldCategory::Format)
            .map(|f| {
                StagedColumn::with_capacity(f.stage_is_float(), sub.n_dense_variants * num_samples)
            })
            .collect();
    }

    // Second pass: push the dense variants' field values now that their
    // columns are correctly sized. Walks `routes` rather than re-classifying
    // `chunk` -- `classify_variant`/`pack_variant` push long alleles into
    // `bank`, so re-running classification here would double-push them.
    for (v, route) in routes.iter().enumerate() {
        let Route::Dense { class, .. } = route else {
            continue;
        };
        let sub = dense.get_mut(*class);
        // Genotype-aligned (Option A) dense field push: INFO once per dense
        // variant; FORMAT as a full per-sample column, with non-carrier
        // samples filled with the field's sentinel/default.
        for &(is_format, idx) in &per_cat {
            if is_format {
                let spec = format_specs[idx];
                for s in 0..num_samples {
                    let val = match chunk.format_by_carrier.as_ref() {
                        // Carrier source: value() returns None for a non-carrier,
                        // which resolve_format maps to the field default -- exactly
                        // the `is_carrier ? staged : default` the grid path did.
                        Some(fbc) => crate::record_source::resolve_format(&fbc[v], spec, 0, s, idx),
                        None => {
                            if is_carrier(v, s) {
                                staged_f64(&chunk.format_staged[idx], v * num_samples + s)
                            } else {
                                spec.missing_sentinel()
                            }
                        }
                    };
                    sub.field_format[idx].push_f64(val);
                }
            } else {
                let val = staged_f64(&chunk.info_staged[idx], v);
                sub.field_info[idx].push_f64(val);
            }
        }
    }

    RoutingPrePass {
        routes,
        dense,
        per_cat,
    }
}

// Today's Dense-to-Sparse Matrix Transposer: a 64-column-blocked scan that
// reads each variant's presence bits one machine word at a time, skipping
// variants with no carrier in the block, and buckets the survivors by column
// (#177). It recovers the carriers from `genos` rather than being handed them.
// Its routing pre-pass (`route_variants`) and emission arms (`emit_call`) are
// shared with `dense2sparse_vk`'s carrier-driven path below -- the two
// functions differ only in *iteration order*: this one recovers carriers from
// the grid, the carrier-driven path is handed them. Used two ways: as the
// production path for chunks whose source is natively dense
// (`chunk.carriers == None`, where scanning `genos` is both correct and
// cheapest -- see `DenseChunk::carriers` in types.rs), and as one side of
// `dense2sparse_vk`'s differential test, which runs a carrier-bearing chunk
// through directly (with `carriers` withheld) to prove the two iteration
// orders emit byte-identical output. Because routing and emission are shared
// code, that test proves emission-order and carrier-count equivalence -- it
// does NOT differentially cover `route_variants` itself; a routing bug would
// reproduce identically on both paths and the test would still pass.
fn dense2sparse_vk_by_scan(
    chunk: &DenseChunk,
    bank: &mut LongAlleleTableWriter,
    sidecar_bits_enabled: bool,
    fields: &[FieldSpec],
) -> SparseChunk {
    let (v_variants, num_samples, ploidy) = chunk.genos.shape;
    let columns = num_samples * ploidy;

    let RoutingPrePass {
        routes,
        mut dense,
        per_cat,
    } = route_variants(
        chunk,
        bank,
        sidecar_bits_enabled,
        fields,
        v_variants,
        num_samples,
        ploidy,
        columns,
        |v| chunk.genos.popcount_plane(v),
    );

    let format_specs: Vec<&FieldSpec> = fields
        .iter()
        .filter(|f| f.category == FieldCategory::Format)
        .collect();

    let estimated_nnz = (v_variants * columns) / 20;
    let mut streams = crate::streams::StreamMap::from_fn(|tag| {
        let spec = &crate::streams::REGISTRY[tag.index()];
        SparseSubStream::with_capacity(spec.key_bytes, estimated_nnz, columns)
    });
    for (_tag, st) in streams.iter_mut() {
        st.field_calls = fields
            .iter()
            .map(|f| StagedColumn::with_capacity(f.stage_is_float(), estimated_nnz))
            .collect();
    }

    let words: &[u64] = &chunk.genos.words;

    // Blocked transpose (#177). The grid is (V, S, P) with `columns` bits per
    // variant, so 64 CONSECUTIVE COLUMNS OF ONE VARIANT share a `u64`. Walking
    // column-outer/variant-inner therefore costs one strided bit test per
    // (variant, column) slot -- `V * columns`, which is 5.36e9 per chunk at
    // 535,662 samples and is what made the executor the bottleneck in #176.
    //
    // Instead, take one 64-column block at a time: read each variant's 64-bit
    // window once and skip the variant outright when it is zero, then BUCKET
    // the surviving set bits by column. Cost becomes `V * columns/64` window
    // reads + O(calls) + O(columns).
    //
    // The bucketing is load-bearing, not a tidiness choice. The obvious
    // alternative -- keep the block's nonzero windows and test each of the 64
    // columns against them -- reverts toward the old cost as allele frequency
    // rises, because the nonzero set stops being small. That comparison is an
    // OPERATION-COUNT MODEL and was never built or measured; take it as a
    // reason to prefer bucketing, not as a number.
    //
    // MEASURED speedup of this loop over the one it replaced, from
    // `src/bin/bench_dense2sparse.rs` (one allocation on cn-02, V = 2000, a
    // separate target dir per arm, output confirmed byte-identical by digest):
    //
    //     S = 535,662    AF 0.01%: 6.3x   0.1%: 5.9x   1%: 3.7x
    //     S =  16,000    AF 0.01%: 7.4x   0.1%: 6.1x   1%: 3.0x
    //
    // That is ~10x SHORT of what the operation-count model predicted
    // (63x/59x/39x), and the gap is instructive: window reads do drop 64-fold,
    // but both arms are bound by memory LATENCY rather than instruction count.
    // Consecutive variants within a block are still `columns` bits apart, so
    // every window read is its own cache line -- the change buys 64x fewer
    // misses, not 64x cheaper ones. What remains is O(calls) emission, which no
    // amount of scan restructuring removes.
    //
    // THOSE FIGURES ARE THE BEST CASE FOR THE OLD LOOP, because they were
    // measured with transparent huge pages working. The dominant resource here
    // is not cache but the TLB, and that changes the numbers by almost an order
    // of magnitude.
    //
    // Both loops walk the same footprint: the inner stride is `columns` bits
    // (131 KB at S = 535,662), so V consecutive reads touch V distinct pages.
    // At V = 5000 that is 5000 pages -- well past a ~1536-entry STLB with 4 KB
    // pages, and only ~313 entries with 2 MB pages, which fits. The old loop
    // walks that footprint once PER COLUMN (1,071,324 times); this one walks it
    // once per BLOCK (16,739 times). Same cliff, 64x fewer trips over it.
    //
    // Measured by re-running the same two binaries under
    // `prctl(PR_SET_THP_DISABLE)` (`scripts/nothp.c`, `scripts/issue177_thp.sbatch`;
    // cn-02, V = 2000, digests identical across all four arms):
    //
    //                    THP on    THP off   degradation   dTLB miss rate
    //     old, AF 0.01%   4.53 s   48.97 s      10.8x       0.008% -> 33%
    //     new, AF 0.01%   0.71 s    1.06 s       1.49x      0.002% -> 8.6%
    //     old, AF 1%      5.40 s   52.99 s       9.8x       0.006% -> 30%
    //     new, AF 1%      1.30 s    2.29 s       1.76x      0.001% -> 5.8%
    //
    // So the speedup is 6.4x when the memory system is healthy and 46x when it
    // is not, and the new loop with THP DISABLED still beats the old loop with
    // THP working (1.06 s vs 4.53 s). This is not hypothetical: #176 reports
    // the executor's cost per unit varying ~6x WITHIN one contig while
    // saturated and alone on the host, 1.6 ms/variant to 26-37 ms/variant --
    // which brackets the 2.27 -> 24.5 ms/variant above. That variance was read
    // there as data-dependent; holding the data fixed and changing only the
    // page size reproduces it, so it is memory-system state. The practical
    // consequence is that this loop removes host THP/fragmentation state as a
    // variable, collapsing that 10.8x sensitivity to 1.49x.
    //
    // Emission order is unchanged and must stay that way: columns ascending,
    // and variants ascending within a column (which buckets get for free, as
    // they are filled in ascending `v`). `merge` reads `sample_lengths`
    // positionally, so a reordered or short push shifts every downstream
    // column rather than corrupting one value -- hence `sample_lengths` is
    // still pushed for EVERY column, including empty ones.
    const BLOCK: usize = 64;
    // One bucket per column in the block, reused across blocks. Holds variant
    // indices, ascending by construction.
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); BLOCK];

    for block in 0..columns.div_ceil(BLOCK) {
        let col0 = block * BLOCK;
        let width = BLOCK.min(columns - col0);
        for bucket in buckets[..width].iter_mut() {
            bucket.clear();
        }

        for v in 0..v_variants {
            let start = (v * columns) + col0;
            let wi = start >> 6;
            let sh = start & 63;
            // SAFETY: `col0 < columns` and `v < v_variants`, so `start <
            // v_variants * columns == total_bits` (the `BitGrid3`'s (V, S, P)
            // shape product) and `words.len() == total_bits.div_ceil(64)`,
            // making `wi` a valid word index.
            let mut window = unsafe { *words.get_unchecked(wi) } >> sh;
            // Rows are NOT word-aligned in general: a variant's row starts at
            // bit `v * columns`, and `columns` need not be a multiple of 64
            // (1,071,324 % 64 == 28 at cohort width). When the window straddles
            // two words, funnel in the low bits of the next one. The `sh != 0`
            // guard is required -- `w << 64` is UB in Rust, not zero -- and
            // `get` covers the final block of the final variant, where there
            // is no next word.
            if sh != 0
                && let Some(&next) = words.get(wi + 1)
            {
                window |= next << (64 - sh);
            }
            // A partial tail block would otherwise pull in bits belonging to
            // variant `v + 1`. Guarded because `1u64 << 64` is UB.
            if width < BLOCK {
                window &= (1u64 << width) - 1;
            }
            while window != 0 {
                let k = window.trailing_zeros() as usize;
                buckets[k].push(v as u32);
                window &= window - 1; // clear lowest set bit
            }
        }

        for (k, bucket) in buckets[..width].iter().enumerate() {
            let hap = col0 + k; // hap index in sample-major order
            let s = hap / ploidy;
            // per-tag running counts for this column
            let mut counts = crate::streams::StreamMap::from_fn(|_| 0u32);
            for &v in bucket.iter() {
                let v = v as usize;
                // SAFETY: `routes` was built by the pre-pass loop above, which
                // pushes exactly one `Route` per `v in 0..v_variants`, so
                // `routes.len() == v_variants`. Bucket entries come from the
                // `0..v_variants` loop above, so `v` is in bounds.
                let route = unsafe { routes.get_unchecked(v) };
                emit_call(
                    route,
                    chunk,
                    v,
                    s,
                    hap,
                    num_samples,
                    &per_cat,
                    &format_specs,
                    &mut streams,
                    &mut dense,
                    &mut counts,
                );
            }
            for (tag, c) in counts.into_iter_tagged() {
                streams.get_mut(tag).sample_lengths.push(c);
            }
        }
    }

    SparseChunk {
        chunk_id: chunk.chunk_id,
        streams,
        dense,
    }
}

// The core Dense-to-Sparse Matrix Transposer, and the entry point every
// caller uses. Routes each chunk by how its presence data arrived:
//
// - `chunk.carriers == None` (a natively dense source -- a multi-sample VCF,
//   PGEN): falls straight through to `dense2sparse_vk_by_scan`, the blocked
//   grid scan. This is the path `from_vcf` takes, and therefore the one #176
//   measured. For these sources `genos` IS the cheapest and only source of
//   truth (see `DenseChunk::carriers` in types.rs).
// - `chunk.carriers == Some(..)` (the k-way merge over single-sample VCFs):
//   runs the carrier-driven emission below, which counting-sorts the chunk's
//   carriers by column and walks only the (variant, column) pairs that are
//   actually present -- O(carriers + columns), with no need to recover them
//   from the grid at all. Sparse-routed variants never touch `chunk.genos`; the
//   routing pre-pass and emission arms are shared with
//   `dense2sparse_vk_by_scan` (`route_variants`, `emit_call`) rather than
//   duplicated -- the two functions differ only in iteration order, so the
//   differential test between them proves emission-order and carrier-count
//   equivalence, not that `route_variants` itself is correct.
pub fn dense2sparse_vk(
    chunk: &DenseChunk,
    bank: &mut LongAlleleTableWriter,
    sidecar_bits_enabled: bool,
    fields: &[FieldSpec],
) -> SparseChunk {
    let Some(carriers) = chunk.carriers.as_ref() else {
        return dense2sparse_vk_by_scan(chunk, bank, sidecar_bits_enabled, fields);
    };

    debug_assert!(
        chunk.format_by_carrier.is_some()
            || fields.iter().all(|f| f.category != FieldCategory::Format),
        "carrier-bearing chunk must carry format_by_carrier whenever FORMAT fields are requested"
    );
    debug_assert!(
        chunk.format_staged.is_empty() || chunk.format_by_carrier.is_none(),
        "carrier-bearing chunk must not also stage a dense FORMAT grid"
    );

    let (v_variants, num_samples, ploidy) = chunk.genos.shape;
    let columns = num_samples * ploidy;
    debug_assert_eq!(
        carriers.len(),
        v_variants,
        "DenseChunk::carriers must have one entry per variant, in chunk order"
    );

    // `carriers[v].len()` is equivalent to `chunk.genos.popcount_plane(v)`
    // (`dense2sparse_vk_by_scan`'s source of `x`): `carriers[v]` was built
    // (chunk_assembler.rs) from exactly the columns where this atom's own
    // allele is present -- the same presence bits `pack_row` set for it --
    // so its length is that popcount by construction. Using it here means
    // the routing pre-pass doesn't need `chunk.genos` to count carriers for a
    // sparse-routed variant -- but it can still read `chunk.genos.words` via
    // the `is_carrier` closure when a variant routes *dense* and FORMAT
    // fields are requested, regardless of whether the chunk's source was
    // sparse or dense.
    let RoutingPrePass {
        routes,
        mut dense,
        per_cat,
    } = route_variants(
        chunk,
        bank,
        sidecar_bits_enabled,
        fields,
        v_variants,
        num_samples,
        ploidy,
        columns,
        |v| unsafe { carriers.get_unchecked(v) }.len(),
    );

    let format_specs: Vec<&FieldSpec> = fields
        .iter()
        .filter(|f| f.category == FieldCategory::Format)
        .collect();

    let estimated_nnz = (v_variants * columns) / 20;
    let mut streams = crate::streams::StreamMap::from_fn(|tag| {
        let spec = &crate::streams::REGISTRY[tag.index()];
        SparseSubStream::with_capacity(spec.key_bytes, estimated_nnz, columns)
    });
    for (_tag, st) in streams.iter_mut() {
        st.field_calls = fields
            .iter()
            .map(|f| StagedColumn::with_capacity(f.stage_is_float(), estimated_nnz))
            .collect();
    }

    // Counting sort the chunk's carriers by column. The streams are
    // sample-major, so we must emit in column order; bucketing is O(carriers
    // + columns) and replaces a scan of every (variant, column) slot.
    let mut counts_per_col = vec![0u32; columns + 1];
    for cs in carriers.iter() {
        for (col, _allele) in cs.iter() {
            counts_per_col[col as usize + 1] += 1;
        }
    }
    for i in 0..columns {
        counts_per_col[i + 1] += counts_per_col[i];
    }
    let total: usize = counts_per_col[columns] as usize;
    let mut by_col: Vec<u32> = vec![0u32; total]; // variant index, grouped by column
    {
        let mut cursor = counts_per_col.clone();
        for (v, cs) in carriers.iter().enumerate() {
            for (col, _allele) in cs.iter() {
                let slot = &mut cursor[col as usize];
                by_col[*slot as usize] = v as u32;
                *slot += 1;
            }
        }
    }

    for column in 0..columns {
        let s = column / ploidy;
        let lo = counts_per_col[column] as usize;
        let hi = counts_per_col[column + 1] as usize;
        let mut counts = crate::streams::StreamMap::from_fn(|_| 0u32);
        for &v in &by_col[lo..hi] {
            let v = v as usize;
            // SAFETY: `by_col` entries come from `carriers.iter().enumerate()`,
            // bounded by `carriers.len() == v_variants` (asserted above), and
            // `routes` has exactly one entry per `v in 0..v_variants` from the
            // pre-pass loop above, so `routes[v]` is in bounds.
            let route = unsafe { routes.get_unchecked(v) };
            emit_call(
                route,
                chunk,
                v,
                s,
                column,
                num_samples,
                &per_cat,
                &format_specs,
                &mut streams,
                &mut dense,
                &mut counts,
            );
        }
        for (tag, c) in counts.into_iter_tagged() {
            streams.get_mut(tag).sample_lengths.push(c);
        }
    }

    SparseChunk {
        chunk_id: chunk.chunk_id,
        streams,
        dense,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record_source::Carriers;
    use crate::types::{BitGrid3, MIN_I31};
    use crossbeam_channel::bounded;
    use proptest::prelude::*;

    #[test]
    fn pack_snp_key_file_errors_on_missing_dir() {
        let missing = std::path::Path::new("/nonexistent-sp3-pack/dir");
        let err = pack_snp_key_file(missing).unwrap_err();
        match err {
            crate::error::ConversionError::Io { .. } => {}
            other => panic!("expected Io, got {other:?}"),
        }
    }

    // Big-capacity bank so push_long_allele never flushes during tests.
    fn make_bank() -> LongAlleleTableWriter {
        let (tx, _rx) = bounded(1024);
        LongAlleleTableWriter::new(tx, 1 << 20)
    }

    // Build a synthetic DenseChunk for engine tests. `bit_pattern` is row-major
    // (V, S, P) — exactly what BitGrid3 stores. `alts` and `refs` parallel pos.
    fn build_test_chunk(
        n_variants: usize,
        n_samples: usize,
        ploidy: usize,
        refs: &[&[u8]],
        alts: &[&[u8]],
        bit_pattern: &[bool],
    ) -> DenseChunk {
        assert_eq!(refs.len(), n_variants);
        assert_eq!(alts.len(), n_variants);
        assert_eq!(bit_pattern.len(), n_variants * n_samples * ploidy);

        let mut alt_buf = Vec::new();
        let mut alt_offsets = vec![0u32];
        let mut ilens = Vec::new();
        for v in 0..n_variants {
            alt_buf.extend_from_slice(alts[v]);
            alt_offsets.push(alt_buf.len() as u32);
            ilens.push(alts[v].len() as i32 - refs[v].len() as i32);
        }

        let mut genos = BitGrid3::zeros(n_variants, n_samples, ploidy);
        for (i, &b) in bit_pattern.iter().enumerate() {
            genos.or_bit(i, b);
        }

        let pos: Vec<u32> = (0..n_variants as u32).map(|i| 100 + i * 10).collect();
        let global_idx: Vec<i32> = vec![-1; n_variants];

        DenseChunk {
            chunk_id: 0,
            pos,
            global_idx,
            ilens,
            alt: alt_buf,
            alt_offsets,
            genos,
            missing: BitGrid3::zeros(0, 0, 0),
            sparse: None,
            info_staged: Vec::new(),
            format_staged: Vec::new(),
            carriers: None,
            format_by_carrier: None,
        }
    }

    // Build a DenseChunk whose variant `i` is carried by exactly one hap --
    // sample `i % s`'s first ploidy slot (SNP A->C, source_alt_index 1
    // throughout) -- with `genos` and `carriers` populated as two consistent
    // encodings of the same presence data, per the differential test's
    // premise. Also populates `format_by_carrier` with two fields' worth of
    // deterministic values (DP = v*n_samples+s, GQ = 2*(v*n_samples+s), for
    // the variant's sole carrier sample `s`) so a test that requests
    // `two_format_fields()` has real data to push; harmless (unread) for a
    // test that passes no fields. `format_staged` is left empty -- per Task
    // 3, a carrier-bearing chunk never stages the dense FORMAT grid, so this
    // mirrors what `ChunkAssembler::read_next_chunk` actually produces.
    fn private_chunk(v_variants: usize, n_samples: usize) -> DenseChunk {
        use crate::record_source::{CarrierFormat, FormatVals};
        use std::sync::Arc;

        let ploidy = 2usize;
        let columns = n_samples * ploidy;
        let refs: Vec<&[u8]> = vec![b"A"; v_variants];
        let alts: Vec<&[u8]> = vec![b"C"; v_variants];
        let mut bit_pattern = vec![false; v_variants * columns];
        let mut carriers = Vec::with_capacity(v_variants);
        let mut format_by_carrier: Vec<Arc<FormatVals>> = Vec::with_capacity(v_variants);
        for i in 0..v_variants {
            let hap = (i % n_samples) * ploidy; // p = 0
            bit_pattern[i * columns + hap] = true;
            let mut c = Carriers::new();
            c.push(hap as u32, 1);
            carriers.push(c);

            let s = i % n_samples;
            let flat = (i * n_samples + s) as f64;
            let mut cf = CarrierFormat::new(2);
            cf.push_sample(s as u32, &[flat, flat * 2.0]);
            format_by_carrier.push(Arc::new(FormatVals::ByCarrier(cf)));
        }
        let mut chunk = build_test_chunk(v_variants, n_samples, ploidy, &refs, &alts, &bit_pattern);
        chunk.carriers = Some(carriers);
        chunk.format_by_carrier = Some(format_by_carrier);
        chunk
    }

    // Build a DenseChunk where the first `n_dense` variants are carried by
    // every hap (all columns set -- `choose_representation` routes these
    // Dense) and the remaining `v_variants - n_dense` are carried by a single
    // hap each (routes VarKey). `carriers` is left `None` so `dense2sparse_vk`
    // takes the grid-scan path, which reads `x` straight from `genos` --
    // exactly what `route_variants` sizes its dense staging from.
    fn chunk_with_dense_variants(
        v_variants: usize,
        n_dense: usize,
        n_samples: usize,
    ) -> DenseChunk {
        let ploidy = 2usize;
        let columns = n_samples * ploidy;
        let refs: Vec<&[u8]> = vec![b"A"; v_variants];
        let alts: Vec<&[u8]> = vec![b"C"; v_variants];
        let mut bit_pattern = vec![false; v_variants * columns];
        for v in 0..v_variants {
            if v < n_dense {
                for c in 0..columns {
                    bit_pattern[v * columns + c] = true;
                }
            } else {
                bit_pattern[v * columns] = true;
            }
        }
        let mut chunk = build_test_chunk(v_variants, n_samples, ploidy, &refs, &alts, &bit_pattern);
        chunk.format_staged = vec![
            StagedColumn::Int((0..v_variants * n_samples).map(|i| i as i32).collect()),
            StagedColumn::Int(
                (0..v_variants * n_samples)
                    .map(|i| (i * 2) as i32)
                    .collect(),
            ),
        ];
        chunk
    }

    // Two FORMAT FieldSpecs, so the field-push order inside `emit_call` is
    // covered by the differential test (not just the empty-`fields` case).
    fn two_format_fields() -> Vec<FieldSpec> {
        use crate::field::{HtslibType, StorageDtype};
        vec![
            FieldSpec {
                name: "DP".into(),
                category: FieldCategory::Format,
                htype: HtslibType::Int,
                dtype: StorageDtype::Auto,
                default: None,
            },
            FieldSpec {
                name: "GQ".into(),
                category: FieldCategory::Format,
                htype: HtslibType::Int,
                dtype: StorageDtype::Auto,
                default: None,
            },
        ]
    }

    // Task 9: dense field staging must be sized on the number of variants
    // that actually route Dense, not the whole chunk -- reserving
    // `v_variants * num_samples` per column for every class, before any
    // variant is classified, is ~10 GB of address space per chunk at
    // production scale (N=7089, F=7) for a cohort where almost nothing
    // routes dense.
    #[test]
    fn dense_staging_reserves_on_the_dense_count_not_the_chunk() {
        let chunk = chunk_with_dense_variants(
            /* v_variants */ 1000, /* n_dense */ 2, /* samples */ 64,
        );
        let mut bank = make_bank();
        let out = dense2sparse_vk(&chunk, &mut bank, false, &two_format_fields());

        for (_class, sub) in out.dense.iter() {
            for col in sub.field_format.iter() {
                assert!(
                    col.capacity() <= 2 * 64 * 2,
                    "reserved {} for 2 dense variants x 64 samples",
                    col.capacity()
                );
            }
        }
    }

    // Task 8 (extended by Task 4): carrier-driven emission (`dense2sparse_vk`
    // with `chunk.carriers == Some`) must be byte-identical to the grid scan
    // (`dense2sparse_vk_by_scan`, reached via `dense2sparse_vk` when
    // `chunk.carriers == None`) -- same presence data, same calls, same
    // order, same sample_lengths. Order matters: `merge_mini_sc`'s ledger
    // arithmetic depends on it.
    //
    // `via_carriers` and `via_scan` also resolve FORMAT through two DIFFERENT
    // encodings, not just two iteration orders: `via_carriers` reads
    // `chunk.format_by_carrier` (the `ByCarrier` arm of `resolve_format`);
    // `via_scan` is a dense-encoded sibling built from scratch (carriers ==
    // None AND format_by_carrier == None, so Task 3's carrier-only
    // debug_asserts never fire) whose `format_staged` grid holds the same
    // values `private_chunk` encodes per-carrier (DP = v*n_samples+s, GQ =
    // 2*(v*n_samples+s) at the sole carrier sample s = v % n_samples), read
    // through the `Dense` arm. The two sides can only agree if both FORMAT
    // arms resolve to the same values for the same underlying data -- this is
    // now a cross-encoding FORMAT parity test, not just a scan-order check.
    #[test]
    fn carrier_driven_emission_matches_the_grid_scan_exactly() {
        for (v_variants, n_samples) in [(64usize, 8usize), (64, 512), (1000, 64)] {
            let chunk = private_chunk(v_variants, n_samples); // carriers: Some(..)
            let fields = two_format_fields();

            let mut bank_carriers = make_bank();
            let via_carriers = dense2sparse_vk(&chunk, &mut bank_carriers, false, &fields);

            // Dense-encoded sibling of the SAME data: carriers withheld (=> the
            // grid-scan path) AND format_by_carrier withheld, with the dense
            // FORMAT grid populated to the values `private_chunk`'s carrier
            // FORMAT encodes at each variant's sole carrier cell (DP = v*n+s,
            // GQ = 2*(v*n+s) at flat index v*n_samples+s). So `via_carriers`
            // resolves FORMAT via the ByCarrier arm and `via_scan` reads the
            // Dense grid -- the assert below now proves the two ENCODINGS agree,
            // not just the two iteration orders. Respects the Task 3 invariant:
            // this dense sibling has carriers == None, so it never hits the
            // carrier-only debug-asserts in dense2sparse_vk.
            let mut scanned = chunk.clone();
            scanned.carriers = None;
            scanned.format_by_carrier = None;
            scanned.format_staged = vec![
                StagedColumn::Int((0..v_variants * n_samples).map(|i| i as i32).collect()),
                StagedColumn::Int(
                    (0..v_variants * n_samples)
                        .map(|i| (i * 2) as i32)
                        .collect(),
                ),
            ];
            let mut bank_scan = make_bank();
            let via_scan = dense2sparse_vk(&scanned, &mut bank_scan, false, &fields);

            assert_eq!(
                via_carriers, via_scan,
                "carrier-driven and grid-scan emission diverged at {v_variants}x{n_samples}"
            );
        }
    }

    // Frozen copy of `dense2sparse_vk_by_scan`'s pre-#177 emission loop:
    // column-outer, variant-inner, one bit test per (variant, column) slot.
    // `by_scan` itself is now 64-column blocked (#177), so this is the only
    // remaining witness to the original iteration order. Keep it byte-exact --
    // it is an oracle, not code to tidy. Everything except the loop
    // (`route_variants`, `emit_call`, the stream setup) is deliberately shared
    // with the real function so a divergence can only come from the loop.
    fn by_scan_rowwise_reference(
        chunk: &DenseChunk,
        bank: &mut LongAlleleTableWriter,
        sidecar_bits_enabled: bool,
        fields: &[FieldSpec],
    ) -> SparseChunk {
        let (v_variants, num_samples, ploidy) = chunk.genos.shape;
        let columns = num_samples * ploidy;

        let RoutingPrePass {
            routes,
            mut dense,
            per_cat,
        } = route_variants(
            chunk,
            bank,
            sidecar_bits_enabled,
            fields,
            v_variants,
            num_samples,
            ploidy,
            columns,
            |v| chunk.genos.popcount_plane(v),
        );

        let format_specs: Vec<&FieldSpec> = fields
            .iter()
            .filter(|f| f.category == FieldCategory::Format)
            .collect();

        let estimated_nnz = (v_variants * columns) / 20;
        let mut streams = crate::streams::StreamMap::from_fn(|tag| {
            let spec = &crate::streams::REGISTRY[tag.index()];
            SparseSubStream::with_capacity(spec.key_bytes, estimated_nnz, columns)
        });
        for (_tag, st) in streams.iter_mut() {
            st.field_calls = fields
                .iter()
                .map(|f| StagedColumn::with_capacity(f.stage_is_float(), estimated_nnz))
                .collect();
        }

        let words: &[u64] = &chunk.genos.words;
        for s in 0..num_samples {
            for p in 0..ploidy {
                let mut counts = crate::streams::StreamMap::from_fn(|_| 0u32);
                let base_idx = (s * ploidy) + p;
                let hap = base_idx;
                // Index form, not `routes.iter().enumerate()`: this function is
                // a transcription of the loop that shipped, and its value as a
                // reference comes from looking like it. Rewriting it to please a
                // style lint would make future readers unable to diff it by eye
                // against the version in git history.
                #[allow(clippy::needless_range_loop)]
                for v in 0..v_variants {
                    let flat_idx = (v * columns) + base_idx;
                    let word = words[flat_idx >> 6];
                    if (word >> (flat_idx & 63)) & 1 == 0 {
                        continue;
                    }
                    emit_call(
                        &routes[v],
                        chunk,
                        v,
                        s,
                        hap,
                        num_samples,
                        &per_cat,
                        &format_specs,
                        &mut streams,
                        &mut dense,
                        &mut counts,
                    );
                }
                for (tag, c) in counts.into_iter_tagged() {
                    streams.get_mut(tag).sample_lengths.push(c);
                }
            }
        }

        SparseChunk {
            chunk_id: chunk.chunk_id,
            streams,
            dense,
        }
    }

    // Deterministic pseudo-random chunk with `carriers == None` (the by_scan
    // path). `density_pct` drives the alt-call rate, which is what decides
    // whether `choose_representation` routes a variant VarKey or Dense -- so
    // sweeping it is what gets both `emit_call` arms under test. ALTs cycle
    // SNP / INS / DEL / long-INS so both streams and the long-allele bank are
    // exercised.
    fn scan_chunk(
        v_variants: usize,
        n_samples: usize,
        ploidy: usize,
        density_pct: u32,
        seed: u64,
    ) -> DenseChunk {
        let mut state = seed | 1;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let bits: Vec<bool> = (0..v_variants * n_samples * ploidy)
            .map(|_| next() % 100 < density_pct)
            .collect();

        let long_alt = [b'T'; 20];
        let refs: Vec<&[u8]> = (0..v_variants)
            .map(|v| match v % 4 {
                2 => &b"AT"[..], // pure DEL: ref longer than alt
                _ => &b"A"[..],
            })
            .collect();
        let alts: Vec<&[u8]> = (0..v_variants)
            .map(|v| match v % 4 {
                0 => &b"C"[..],     // SNP        (ilen 0)
                1 => &b"AT"[..],    // INS        (ilen +1, inline)
                2 => &b"A"[..],     // pure DEL   (ilen -1)
                _ => &long_alt[..], // long INS   (ilen +19, spills to bank)
            })
            .collect();

        let mut chunk = build_test_chunk(v_variants, n_samples, ploidy, &refs, &alts, &bits);
        // Stage two dense FORMAT columns unconditionally. `emit_call` and
        // `route_variants`' dense second pass index `format_staged[idx]` at
        // `v * num_samples + s` whenever a FORMAT field is requested, so a
        // chunk with fields but no staging panics. Harmless when `fields` is
        // empty: `per_cat` is then empty and nothing reads these.
        chunk.format_staged = vec![
            StagedColumn::Int((0..v_variants * n_samples).map(|i| i as i32).collect()),
            StagedColumn::Int(
                (0..v_variants * n_samples)
                    .map(|i| (i * 2) as i32)
                    .collect(),
            ),
        ];
        chunk
    }

    // #177: the blocked rewrite must be byte-identical to the row-wise loop it
    // replaces -- same calls, same order, same `sample_lengths`, same dense
    // bits. Order is not cosmetic: `merge` reads `sample_lengths` positionally,
    // so a short or reordered push shifts every downstream column rather than
    // corrupting one value.
    //
    // Shapes are chosen to stress the block scanner's edges, since `columns`
    // is what it slices on:
    //   - `columns` a multiple of 64 (aligned) and not (a partial tail block)
    //   - `columns` < 64 (a single partial block)
    //   - `v_variants * columns` not a multiple of 64, so each variant's row
    //     starts mid-word and the window needs a funnel shift
    //   - density 0 (every column empty -- `sample_lengths` must still be
    //     pushed for every column) and 100 (every word nonzero, no skipping)
    #[test]
    fn blocked_by_scan_matches_the_rowwise_reference_on_edge_shapes() {
        let shapes = [
            (1usize, 1usize, 1usize), // columns = 1
            (7, 5, 1),                // columns = 5, single partial block
            (3, 32, 2),               // columns = 64, aligned
            (5, 64, 2),               // columns = 128, aligned, 5 rows
            (9, 33, 2),               // columns = 66, tail block of 2
            (4, 70, 1),               // columns = 70, odd ploidy 1
            (17, 37, 3),              // columns = 111, ploidy 3
        ];
        for (v, s, p) in shapes {
            for density in [0u32, 1, 12, 50, 100] {
                for fields in [Vec::new(), two_format_fields()] {
                    let chunk = scan_chunk(v, s, p, density, 0xC0FFEE);
                    let mut bank_ref = make_bank();
                    let expected = by_scan_rowwise_reference(&chunk, &mut bank_ref, false, &fields);
                    let mut bank_new = make_bank();
                    let actual = dense2sparse_vk(&chunk, &mut bank_new, false, &fields);
                    assert_eq!(
                        expected,
                        actual,
                        "blocked by_scan diverged at v={v} s={s} p={p} \
                         columns={} density={density} fields={}",
                        s * p,
                        fields.len()
                    );
                }
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(96))]

        // The randomized companion to the edge-shape test above. Ranges are
        // kept small enough to stay fast but wide enough that `columns` lands
        // on both sides of 64 and rows are usually word-unaligned.
        #[test]
        fn prop_blocked_by_scan_matches_the_rowwise_reference(
            v_variants in 1usize..24,
            n_samples in 1usize..70,
            ploidy in 1usize..4,
            density_pct in 0u32..101,
            seed in any::<u64>(),
        ) {
            let chunk = scan_chunk(v_variants, n_samples, ploidy, density_pct, seed);
            let mut bank_ref = make_bank();
            let expected = by_scan_rowwise_reference(&chunk, &mut bank_ref, false, &[]);
            let mut bank_new = make_bank();
            let actual = dense2sparse_vk(&chunk, &mut bank_new, false, &[]);
            prop_assert_eq!(expected, actual);
        }
    }

    // `carrier_driven_emission_matches_the_grid_scan_exactly` above only ever
    // routes VarKey -- `private_chunk`'s bit pattern is one carrier per
    // variant, so `choose_representation` never picks `Representation::Dense`
    // there. That leaves `route_variants`' Dense second-pass FORMAT fill (the
    // `Some(fbc)` branch at ~line 430, added when Task 7 carried FORMAT
    // sparsely all the way through instead of re-densifying) untested by any
    // fast, hermetic Rust unit -- only a Python oracle exercises it
    // end-to-end. Build a CARRIER-encoded chunk with the SAME genotype /
    // routing as `chunk_with_dense_variants` (which has real all-hap,
    // Dense-routed variants) but carrier-sparse FORMAT, and check its
    // resolved FORMAT is byte-identical to the dense-grid encoding of the
    // exact same data.
    #[test]
    fn dense_routed_carrier_format_matches_the_grid_fill_exactly() {
        use crate::record_source::{CarrierFormat, FormatVals};
        use std::sync::Arc;

        let v_variants = 8usize;
        let n_dense = 3usize;
        let n_samples = 4usize;
        let ploidy = 2usize;
        let columns = n_samples * ploidy;

        // Reference: dense-grid encoding. `carriers == None` takes the
        // grid-scan path (`dense2sparse_vk_by_scan`), which reads FORMAT
        // straight out of `format_staged`'s ramp grid (col0 = i, col1 = 2*i
        // at flat index v*n_samples+s).
        let dense_sib = chunk_with_dense_variants(v_variants, n_dense, n_samples);

        // Twin: identical genos/pos/ilens/alt/alt_offsets (same routing
        // decisions), but carrier-sparse FORMAT/carriers instead of the dense
        // grid -- exactly the encoding a k-way-merged chunk with a Dense-routed
        // variant would carry. `carriers` matches `dense_sib`'s bit pattern
        // exactly: all columns for v < n_dense (all-hap -> routes Dense),
        // column 0 only for v >= n_dense (single-hap -> routes VarKey).
        let mut carrier_twin = dense_sib.clone();
        let mut carriers = Vec::with_capacity(v_variants);
        let mut format_by_carrier: Vec<Arc<FormatVals>> = Vec::with_capacity(v_variants);
        for v in 0..v_variants {
            let mut c = Carriers::new();
            let mut cf = CarrierFormat::new(2);
            if v < n_dense {
                for col in 0..columns {
                    c.push(col as u32, 1);
                }
                for s in 0..n_samples {
                    let flat = (v * n_samples + s) as f64;
                    cf.push_sample(s as u32, &[flat, flat * 2.0]);
                }
            } else {
                c.push(0, 1);
                let flat = (v * n_samples) as f64;
                cf.push_sample(0, &[flat, flat * 2.0]);
            }
            carriers.push(c);
            format_by_carrier.push(Arc::new(FormatVals::ByCarrier(cf)));
        }
        carrier_twin.carriers = Some(carriers);
        carrier_twin.format_by_carrier = Some(format_by_carrier);
        // Per Task 3's invariant, a carrier-bearing chunk never stages the
        // dense FORMAT grid -- `dense2sparse_vk` debug_asserts this.
        carrier_twin.format_staged = Vec::new();

        let fields = two_format_fields();
        let via_grid = dense2sparse_vk(&dense_sib, &mut make_bank(), false, &fields);
        let via_carrier = dense2sparse_vk(&carrier_twin, &mut make_bank(), false, &fields);

        // Non-vacuity: at least one class must actually have routed variants
        // Dense, or this "parity" check would silently degrade into an
        // all-VarKey comparison that never touches the arm under test.
        let any_dense = via_grid
            .dense
            .iter()
            .any(|(_, sub)| sub.n_dense_variants > 0);
        assert!(
            any_dense,
            "expected at least one variant to route Dense -- test would be vacuous otherwise"
        );

        assert_eq!(
            via_carrier, via_grid,
            "carrier vs grid FORMAT diverged on the Dense-routed second-pass fill"
        );
    }

    // The carrier path must resolve FORMAT from `format_by_carrier`, NOT the
    // `format_staged` grid. Build a carrier-bearing chunk whose carrier
    // FORMAT is correct; the emitted field values must match it. Per Task 3,
    // a carrier-bearing chunk's `format_staged` is always empty (structurally
    // enforced by the `debug_assert!`s at the top of `dense2sparse_vk`), so
    // "poisoning the grid" is no longer a representable state to test against
    // -- `private_chunk` already leaves `format_staged` empty, which is the
    // strongest possible proof against a stray read: there is nothing there
    // to read.
    #[test]
    fn carrier_format_read_prefers_format_by_carrier() {
        use crate::record_source::{CarrierFormat, FormatVals};
        use std::sync::Arc;

        let v_variants = 8usize;
        let n_samples = 4usize;
        let mut chunk = private_chunk(v_variants, n_samples); // carriers: Some(..)

        // Correct carrier FORMAT: variant i carried by sample (i % n_samples);
        // DP = 100 + i, GQ = 200 + i for that one carrier sample.
        let mut fbc: Vec<Arc<FormatVals>> = Vec::with_capacity(v_variants);
        for i in 0..v_variants {
            let mut cf = CarrierFormat::new(2);
            cf.push_sample(
                (i % n_samples) as u32,
                &[(100 + i) as f64, (200 + i) as f64],
            );
            fbc.push(Arc::new(FormatVals::ByCarrier(cf)));
        }
        chunk.format_by_carrier = Some(fbc);
        debug_assert!(
            chunk.format_staged.is_empty(),
            "the poison-free guard relies on an empty grid: a stray format_staged read must panic, not return a stale value"
        );

        let mut bank = make_bank();
        let out = dense2sparse_vk(&chunk, &mut bank, false, &two_format_fields());

        // All variants are single-carrier SNPs => VarKey stream. Collect its
        // two field columns and assert they equal the carrier FORMAT, never -1.
        let snp = out.streams.get(crate::streams::StreamTag::VarKeySnp);
        assert_eq!(snp.field_calls.len(), 2);
        let dp: Vec<i32> = match &snp.field_calls[0] {
            StagedColumn::Int(v) => v.clone(),
            _ => panic!("DP staged as non-int"),
        };
        assert!(
            dp.iter().all(|&x| x != -1),
            "resolved value was the -1 default sentinel, not a carrier value: {dp:?}"
        );
        assert_eq!(dp.len(), v_variants);
        // Emission is column-major; every value is 100 + (its variant index).
        let mut sorted = dp.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            (0..v_variants)
                .map(|i| (100 + i) as i32)
                .collect::<Vec<_>>()
        );
    }

    // sample_lengths must receive one entry per column per chunk, including
    // zeros for columns with no calls -- merge.rs's per-(chunk, column)
    // ledger arithmetic silently corrupts the store otherwise.
    #[test]
    fn carrier_emission_still_writes_one_sample_length_per_column() {
        let chunk = private_chunk(64, 8);
        let mut bank = make_bank();
        let out = dense2sparse_vk(&chunk, &mut bank, false, &[]);
        for (_tag, st) in out.streams.iter() {
            assert_eq!(
                st.sample_lengths.len(),
                8 * 2,
                "one entry per column, zeros included"
            );
        }
    }

    // Deterministic xorshift bit pattern keyed off `seed`.
    fn random_bits(n: usize, seed: u64) -> Vec<bool> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state & 1 == 1
            })
            .collect()
    }

    #[test]
    fn test_decode_key_roundtrips_pack_variant() {
        let mut bank = make_bank();
        // SNP A->C: ilen 0, alt "C" inline.
        let snp = pack_variant(0, b"C", &mut bank);
        assert_eq!(decode_key(snp), DecodedKey::Inline { alt: b"C".to_vec() });
        assert_eq!(deletion_len(snp), 0);
        // INS A->AT: ilen 1, alt "AT" inline.
        let ins = pack_variant(1, b"AT", &mut bank);
        assert_eq!(
            decode_key(ins),
            DecodedKey::Inline {
                alt: b"AT".to_vec()
            }
        );
        assert_eq!(deletion_len(ins), 0);
        // Pure DEL of 2 bases: ilen -2, alt "A".
        let del = pack_variant(-2, b"A", &mut bank);
        assert_eq!(decode_key(del), DecodedKey::PureDel { ilen: -2 });
        assert_eq!(deletion_len(del), 2);
        // Long INS (> 13 bases) spills to the bank -> Lookup, deletion_len 0.
        let long = pack_variant(19, b"ACGTACGTACGTACGTACGT", &mut bank);
        assert!(matches!(decode_key(long), DecodedKey::Lookup { .. }));
        assert_eq!(deletion_len(long), 0);
    }

    #[test]
    fn test_deletion_len_near_min_i31() {
        let mut bank = make_bank();
        let big = pack_variant(MIN_I31, b"A", &mut bank);
        assert_eq!(deletion_len(big), (-(MIN_I31 as i64)) as u32);
    }

    // pack_variant lane-dispatch tests — exercise SNP/INS, pure DEL, lookup
    #[test]
    fn test_pack_variant_snp() {
        // SNP: ref=A alt=C, ilen=0. Inline lane, LSB=0, top 5 bits = 0 (ilen=0).
        // 'C' code = 01 → bits[26:25] = 01 → 1 << 25 = 0x02000000.
        let mut bank = make_bank();
        let key = pack_variant(0, b"C", &mut bank);
        assert_eq!(key & 1, 0, "SNP must not set lookup flag");
        assert_eq!(key, 0x02000000);
        assert_eq!(decode_alt_inline(key), b"C".to_vec());
    }

    #[test]
    fn test_pack_variant_insertion() {
        // INS: ref=A alt=ACG, ilen=2. Inline lane.
        let mut bank = make_bank();
        let key = pack_variant(2, b"ACG", &mut bank);
        assert_eq!(key & 1, 0);
        assert_eq!(decode_alt_inline(key), b"ACG".to_vec());
    }

    #[test]
    fn test_pack_variant_pure_del() {
        // DEL: ref=ACGT alt=A, ilen=-3. Direct integer pack: (ilen << 1), LSB=0.
        let mut bank = make_bank();
        let key = pack_variant(-3, b"A", &mut bank);
        assert_eq!(key & 1, 0);
        assert_eq!(((key as i32) >> 1), -3);
        // (-3i32 << 1) = -6 → as u32 = 0xFFFFFFFA
        assert_eq!(key, 0xFFFFFFFAu32);
    }

    #[test]
    fn test_deletion_len_snp_and_ins_are_zero() {
        let mut bank = make_bank();
        // SNP (ilen 0) and INS (ilen > 0) carry no deletion.
        let snp = pack_variant(0, b"C", &mut bank);
        let ins = pack_variant(2, b"ACG", &mut bank);
        assert_eq!(deletion_len(snp), 0);
        assert_eq!(deletion_len(ins), 0);
    }

    #[test]
    fn test_deletion_len_small_and_large_del() {
        let mut bank = make_bank();
        // ref=ACGT alt=A → ilen=-3, deletion of 3 reference bases.
        let small = pack_variant(-3, b"A", &mut bank);
        assert_eq!(deletion_len(small), 3);
        // Largest atomizable deletion: ilen == MIN_I31 → d == 1 << 30.
        let large = pack_variant(crate::types::MIN_I31, b"A", &mut bank);
        assert_eq!(deletion_len(large), (1u32 << 30));
    }

    // Note: test_deletion_len_lookup_key_is_zero moved to svar2-codec — it is a
    // pure-decode edge case (raw keys, no bank), now codec-native.

    #[test]
    fn test_classify_variant_routes_by_ilen() {
        let mut bank = make_bank();

        // SNP: ilen == 0 → Snp(2-bit code). ref=A alt=C → code 1.
        match classify_variant(0, b"C", &mut bank) {
            VarKey::Snp(code) => assert_eq!(code, 1),
            other => panic!("expected Snp, got {:?}", other),
        }

        // INS: ilen > 0 → Indel(inline key), decodes back to the ALT.
        match classify_variant(2, b"ACG", &mut bank) {
            VarKey::Indel(key) => {
                assert_eq!(key & 1, 0, "inline INS clears lookup flag");
                assert_eq!(decode_alt_inline(key), b"ACG".to_vec());
            }
            other => panic!("expected Indel, got {:?}", other),
        }

        // Pure DEL: ilen < 0 → Indel(signed key).
        match classify_variant(-3, b"A", &mut bank) {
            VarKey::Indel(key) => assert_eq!((key as i32) >> 1, -3),
            other => panic!("expected Indel, got {:?}", other),
        }
    }

    #[test]
    fn test_pack_variant_lookup_long_insertion() {
        // alt > 13bp → spills to long-allele bank, returns (row << 1) | 1
        let mut bank = make_bank();
        let alt = b"ACGTACGTACGTACGT"; // 16 bp
        let key = pack_variant(15, alt, &mut bank);
        assert_eq!(key & 1, 1, "Long allele must set lookup flag");
        assert_eq!(key >> 1, 0, "First long allele → row index 0");
    }

    // Note: huge DEL (ilen < MIN_I31) is unreachable in atomized real-world data
    // (chromosomes ≤ 250 Mbp << 2^30), so pure DEL has no bank fallback path.
    // pack_variant carries a debug_assert that fires in debug builds if violated.

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2000))]

        // Inline lane: any ALT 1..=13bp must roundtrip via pack→decode_alt_inline.
        #[test]
        fn test_pack_variant_inline_roundtrip(dna in "[ACGT]{1,13}") {
            let alt = dna.as_bytes();
            let ilen = alt.len() as i32 - 1; // single-base ref
            let mut bank = make_bank();
            let key = pack_variant(ilen, alt, &mut bank);
            prop_assert_eq!(key & 1, 0, "inline lane must clear lookup flag");
            let temp_alt = decode_alt_inline(key);
            prop_assert_eq!(temp_alt.as_slice(), alt);
        }

        // Pure DEL lane: ilen ∈ [MIN_I31, 0) packs as (ilen << 1) and recovers
        // exactly via arithmetic right shift by 1.
        #[test]
        fn test_pack_variant_pure_del_roundtrip(ilen in MIN_I31..0i32) {
            let mut bank = make_bank();
            let key = pack_variant(ilen, b"A", &mut bank);
            prop_assert_eq!(key & 1, 0);
            prop_assert_eq!((key as i32) >> 1, ilen);
        }

        // Lookup lane: oversized ALTs land in the bank and the returned key has
        // LSB=1 with row index strictly increasing per push.
        #[test]
        fn test_pack_variant_lookup_indices_monotonic(
            dnas in proptest::collection::vec("[ACGT]{14,40}", 1..6),
        ) {
            let mut bank = make_bank();
            let mut prev_row: Option<u32> = None;
            for dna in &dnas {
                let alt = dna.as_bytes();
                let ilen = alt.len() as i32 - 1;
                let key = pack_variant(ilen, alt, &mut bank);
                prop_assert_eq!(key & 1, 1);
                let row = key >> 1;
                if let Some(prev) = prev_row {
                    prop_assert!(row > prev, "row index must strictly increase");
                }
                prev_row = Some(row);
            }
        }
    }

    // dense2sparse_vk engine tests — mutation conservation and per-sample order

    #[test]
    fn test_dense2sparse_empty_chunk() {
        // Zero variants, just shape edge case.
        let chunk = build_test_chunk(0, 2, 2, &[], &[], &[]);
        let mut bank = make_bank();
        let sparse = dense2sparse_vk(&chunk, &mut bank, false, &[]);
        let snp = sparse.streams.get(StreamTag::VarKeySnp);
        let indel = sparse.streams.get(StreamTag::VarKeyIndel);
        assert_eq!(snp.call_positions.len(), 0);
        assert_eq!(snp.call_keys.len(), 0);
        assert_eq!(snp.sample_lengths, vec![0u32; 4]);
        assert_eq!(indel.call_positions.len(), 0);
        assert_eq!(indel.sample_lengths, vec![0u32; 4]);
    }

    #[test]
    fn test_dense2sparse_all_true_sample_major_layout() {
        // 6 variants x 2 samples x 2 ploidy (np=4). Each variant has exactly
        // ONE carrier (x=1), well under the dense crossover (34*1=34 <=
        // 34+np=38), so every variant stays var_key. hap0 carries the
        // even-indexed variants, hap1 the odd-indexed ones — exercising
        // multiple var_key calls per hap, across multiple haps, in v-order.
        let refs: Vec<&[u8]> = vec![b"A"; 6];
        let alts: Vec<&[u8]> = vec![b"C", b"G", b"T", b"C", b"G", b"T"];
        let n_variants = 6;
        let n_samples = 2;
        let ploidy = 2;
        let columns = n_samples * ploidy;
        let mut bit_pattern = vec![false; n_variants * columns];
        for v in 0..n_variants {
            let hap = if v % 2 == 0 { 0 } else { 1 };
            bit_pattern[v * columns + hap] = true;
        }

        let chunk = build_test_chunk(n_variants, n_samples, ploidy, &refs, &alts, &bit_pattern);
        let mut bank = make_bank();
        let sparse = dense2sparse_vk(&chunk, &mut bank, false, &[]);
        let snp = sparse.streams.get(StreamTag::VarKeySnp);
        let indel = sparse.streams.get(StreamTag::VarKeyIndel);

        assert_eq!(snp.call_positions.len(), 6);
        assert_eq!(snp.sample_lengths, vec![3, 3, 0, 0]);
        // hap0's slice is v-ordered [v0, v2, v4] = [100, 120, 140]
        assert_eq!(&snp.call_positions[0..3], &[100, 120, 140]);
        // hap1's slice is v-ordered [v1, v3, v5] = [110, 130, 150]
        assert_eq!(&snp.call_positions[3..6], &[110, 130, 150]);
        assert_eq!(indel.call_positions.len(), 0);
        // No variant meets the dense crossover with a single carrier.
        assert_eq!(sparse.dense.get(DenseClass::Snp).n_dense_variants, 0);
    }

    // A mixed chunk: variant 0 is a SNP (A→C), variant 1 is an INS (A→AT),
    // variant 2 is a pure DEL (AT→A). Each variant has a SINGLE carrier
    // (x=1), which always stays var_key regardless of cohort size
    // (var_key_bits = key_bits+32 <= dense_bits = key_bits+32+np for np>=0).
    // hap0 carries the SNP + INS, hap1 carries the DEL, so a hap sees both
    // streams and calls stay v-ordered. The SNP must land in `snp`, the
    // INS/DEL in `indel`.
    #[test]
    fn test_dense2sparse_splits_snp_and_indel() {
        let refs: Vec<&[u8]> = vec![b"A", b"A", b"AT"];
        let alts: Vec<&[u8]> = vec![b"C", b"AT", b"A"];
        // (variant, hap): v0(SNP)->hap0, v1(INS)->hap0, v2(DEL)->hap1
        #[rustfmt::skip]
        let bit_pattern = vec![
            true, false, // v0: hap0 carries
            true, false, // v1: hap0 carries
            false, true, // v2: hap1 carries
        ];
        let chunk = build_test_chunk(3, 1, 2, &refs, &alts, &bit_pattern);

        let mut bank = make_bank();
        let sparse = dense2sparse_vk(&chunk, &mut bank, false, &[]);
        let snp = sparse.streams.get(StreamTag::VarKeySnp);
        let indel = sparse.streams.get(StreamTag::VarKeyIndel);

        // hap0: 1 SNP call + 1 indel call (INS); hap1: 1 indel call (DEL).
        assert_eq!(snp.sample_lengths, vec![1, 0]);
        assert_eq!(indel.sample_lengths, vec![1, 1]);

        // SNP stream: position 100 (variant 0), code for 'C' == 1.
        assert_eq!(snp.call_positions, vec![100]);
        assert_eq!(snp.call_keys, vec![1u8]);

        // Indel stream: hap0's INS@110 then hap1's DEL@120, keys decode back.
        assert_eq!(indel.call_positions, vec![110, 120]);
        let decode_key =
            |i: usize| u32::from_le_bytes(indel.call_keys[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(decode_alt_inline(decode_key(0)), b"AT".to_vec());
        assert_eq!((decode_key(1) as i32) >> 1, -1); // DEL ilen = -1

        // Every variant has a single carrier → all stayed var_key.
        assert_eq!(sparse.dense.get(DenseClass::Snp).n_dense_variants, 0);
        assert_eq!(sparse.dense.get(DenseClass::Indel).n_dense_variants, 0);
    }

    // A SNP carried by every hap in a small cohort routes to DENSE, leaving the
    // var_key snp stream empty; its bit lands in the dense geno block.
    #[test]
    fn test_common_snp_routes_to_dense() {
        // n=2 diploid, np=4. One SNP A→C, all 4 haps carry it.
        // dense = 32+2+4 = 38 bits; var_key = 4*(32+2)=136 → dense wins.
        let refs: Vec<&[u8]> = vec![b"A"];
        let alts: Vec<&[u8]> = vec![b"C"];
        let bits = vec![true; 2 * 2]; // n_variants=1 * n_samples=2 * ploidy=2
        let chunk = build_test_chunk(1, 2, 2, &refs, &alts, &bits);

        let mut bank = make_bank();
        let sparse = dense2sparse_vk(&chunk, &mut bank, false, &[]);

        // var_key snp stream is empty (variant went dense)
        let snp = sparse.streams.get(StreamTag::VarKeySnp);
        assert_eq!(snp.call_positions.len(), 0);

        // dense snp table has 1 variant, all 4 haps' bits set
        let d = sparse.dense.get(DenseClass::Snp);
        assert_eq!(d.n_dense_variants, 1);
        assert_eq!(d.positions, vec![100]);
        assert_eq!(d.keys, vec![1u8]); // 'C' code == 1
        // np=4 haps, v_dense=1 → 4 bits, one per hap at flat idx h*1+0
        for h in 0..4 {
            assert!(crate::bits::get_bit(&d.geno_bits, h), "hap {} bit", h);
        }
    }

    // A rare SNP (single carrier) stays var_key; dense table empty.
    #[test]
    fn test_rare_snp_stays_var_key() {
        // n=100 diploid np=200. One SNP, single carrier → var_key wins
        // (34 < dense 32+2+200=234).
        let n = 100;
        let refs: Vec<&[u8]> = vec![b"A"];
        let alts: Vec<&[u8]> = vec![b"C"];
        let mut bits = vec![false; n * 2]; // n_variants=1 * n_samples=n * ploidy=2
        bits[0] = true; // one hap carries it
        let chunk = build_test_chunk(1, n, 2, &refs, &alts, &bits);

        let mut bank = make_bank();
        let sparse = dense2sparse_vk(&chunk, &mut bank, false, &[]);
        assert_eq!(
            sparse
                .streams
                .get(StreamTag::VarKeySnp)
                .call_positions
                .len(),
            1
        );
        assert_eq!(sparse.dense.get(DenseClass::Snp).n_dense_variants, 0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(1500))]

        // Mutation conservation: every true bit in the dense grid produces exactly
        // one sparse call, either var_key or dense. Total calls == popcount(genos).
        // Catches lost mutations and double-counting, across ALL buckets.
        #[test]
        fn test_dense2sparse_mutation_conservation(
            n_variants in 1usize..30,
            n_samples in 1usize..8,
            ploidy in 1usize..3,
            seed in any::<u64>(),
        ) {
            let total_bits = n_variants * n_samples * ploidy;
            let bit_pattern = random_bits(total_bits, seed);
            let true_count = bit_pattern.iter().filter(|&&b| b).count();

            // SNPs only — keeps everything in the inline lane. Some may still
            // route to dense under the cost model, so conservation must be
            // checked across both var_key and dense buckets.
            let refs: Vec<&[u8]> = vec![&b"A"[..]; n_variants];
            let alts: Vec<&[u8]> = vec![&b"C"[..]; n_variants];
            let chunk = build_test_chunk(n_variants, n_samples, ploidy, &refs, &alts, &bit_pattern);

            let mut bank = make_bank();
            let sparse = dense2sparse_vk(&chunk, &mut bank, false, &[]);
            let snp = sparse.streams.get(StreamTag::VarKeySnp);
            let indel = sparse.streams.get(StreamTag::VarKeyIndel);

            let vk_calls: usize = snp.sample_lengths.iter().map(|&c| c as usize).sum::<usize>()
                + indel.sample_lengths.iter().map(|&c| c as usize).sum::<usize>();
            let dense_calls: usize = sparse
                .dense
                .iter()
                .map(|(_c, sub)| sub.geno_bits.iter().map(|b| b.count_ones() as usize).sum::<usize>())
                .sum();

            prop_assert_eq!(vk_calls + dense_calls, true_count, "lost or double-counted a call");
            prop_assert_eq!(snp.sample_lengths.len(), n_samples * ploidy);
            prop_assert_eq!(indel.sample_lengths.len(), n_samples * ploidy);
        }

        // Per-sample correctness: for each (s,p) hap, the slice of call_positions
        // identified by sample_lengths must exactly match the variants where
        // that hap's bit is set AND the variant stayed var_key, in v-order.
        // (Variants routed to dense are excluded from the var_key stream —
        // this replicates the routing decision from the bit pattern itself.)
        #[test]
        fn test_dense2sparse_per_sample_calls(
            n_variants in 1usize..15,
            n_samples in 1usize..6,
            ploidy in 1usize..3,
            seed in any::<u64>(),
        ) {
            let total_bits = n_variants * n_samples * ploidy;
            let bit_pattern = random_bits(total_bits, seed);

            let refs: Vec<&[u8]> = vec![&b"A"[..]; n_variants];
            let alts: Vec<&[u8]> = vec![&b"C"[..]; n_variants];
            let chunk = build_test_chunk(n_variants, n_samples, ploidy, &refs, &alts, &bit_pattern);

            let mut bank = make_bank();
            let sparse = dense2sparse_vk(&chunk, &mut bank, false, &[]);
            let snp = sparse.streams.get(StreamTag::VarKeySnp);

            let np = n_samples * ploidy;
            // Replicate the routing decision per variant: SNP stays var_key
            // iff 34*x <= 34+np (see cost_model::choose_representation).
            let stays_var_key: Vec<bool> = (0..n_variants)
                .map(|v| {
                    let x: usize = (0..np).filter(|&c| bit_pattern[v * np + c]).count();
                    34 * x <= 34 + np
                })
                .collect();

            let mut cursor = 0usize;
            for s in 0..n_samples {
                for p in 0..ploidy {
                    let hap_idx = s * ploidy + p;
                    let calls = snp.sample_lengths[hap_idx] as usize;

                    // Compute expected positions from the bit pattern + chunk.pos,
                    // filtered to variants that stayed var_key.
                    let expected: Vec<u32> = (0..n_variants).filter_map(|v| {
                        let flat_idx = v * n_samples * ploidy + s * ploidy + p;
                        if bit_pattern[flat_idx] && stays_var_key[v] { Some(chunk.pos[v]) } else { None }
                    }).collect();

                    let actual: Vec<u32> = snp.call_positions[cursor..cursor + calls].to_vec();
                    prop_assert_eq!(&actual, &expected, "hap {} positions mismatch", hap_idx);
                    cursor += calls;
                }
            }
            prop_assert_eq!(cursor, snp.call_positions.len());
        }

        // Conservation across routing: every set genotype bit is stored exactly
        // once — either as a var_key call or a dense set bit.
        #[test]
        fn test_routing_conserves_all_calls(
            n_variants in 1usize..20,
            n_samples in 1usize..6,
            ploidy in 1usize..3,
            seed in any::<u64>(),
        ) {
            let bits = random_bits(n_variants * n_samples * ploidy, seed);
            let true_count = bits.iter().filter(|&&b| b).count();
            let refs: Vec<&[u8]> = vec![&b"A"[..]; n_variants];
            let alts: Vec<&[u8]> = vec![&b"C"[..]; n_variants]; // all SNPs
            let chunk = build_test_chunk(n_variants, n_samples, ploidy, &refs, &alts, &bits);

            let mut bank = make_bank();
            let sparse = dense2sparse_vk(&chunk, &mut bank, false, &[]);

            let vk_calls: usize = sparse.streams.get(StreamTag::VarKeySnp)
                .sample_lengths.iter().map(|&c| c as usize).sum::<usize>()
                + sparse.streams.get(StreamTag::VarKeyIndel)
                .sample_lengths.iter().map(|&c| c as usize).sum::<usize>();

            let mut dense_calls = 0usize;
            for (_c, sub) in sparse.dense.iter() {
                dense_calls += sub.geno_bits.iter().map(|b| b.count_ones() as usize).sum::<usize>();
            }
            prop_assert_eq!(vk_calls + dense_calls, true_count, "lost or double-counted a call");
        }
    }

    // Genotype-aligned (Option A) field routing: one INFO (Int) + one FORMAT
    // (Float) field, engineered so v0 stays var_key (single carrier) and v1
    // routes dense (4/6 haps carry, well over the 34*x<=34+np crossover),
    // with v1 leaving sample 2 a genuine non-carrier (both ploidy bits unset)
    // to exercise the default-fill path.
    #[test]
    fn test_dense2sparse_routes_field_values_option_a() {
        use crate::field::{HtslibType, StorageDtype};

        let refs: Vec<&[u8]> = vec![b"A", b"A"];
        let alts: Vec<&[u8]> = vec![b"C", b"G"];
        let n_variants = 2;
        let n_samples = 3;
        let ploidy = 2;
        let columns = n_samples * ploidy; // 6, np = 6

        #[rustfmt::skip]
        let bit_pattern = vec![
            // v0: only s0p0 carries -> x=1, var_key (34*1 <= 34+6=40)
            true, false, false, false, false, false,
            // v1: s0(p0,p1) + s1(p0,p1) carry, s2 fully absent -> x=4, dense
            true, true, true, true, false, false,
        ];
        assert_eq!(bit_pattern.len(), n_variants * columns);

        let mut chunk = build_test_chunk(n_variants, n_samples, ploidy, &refs, &alts, &bit_pattern);
        chunk.info_staged = vec![StagedColumn::Int(vec![10, 20])];
        chunk.format_staged = vec![StagedColumn::Float(vec![
            1.5, 2.5, 3.5, // v0: s0,s1,s2
            10.5, 20.5, 30.5, // v1: s0,s1,s2
        ])];

        let fields = vec![
            FieldSpec {
                name: "AF".into(),
                category: FieldCategory::Info,
                htype: HtslibType::Int,
                dtype: StorageDtype::Auto,
                default: None,
            },
            FieldSpec {
                name: "DS".into(),
                category: FieldCategory::Format,
                htype: HtslibType::Float,
                dtype: StorageDtype::Auto,
                default: Some(-1.0),
            },
        ];

        let mut bank = make_bank();
        let sparse = dense2sparse_vk(&chunk, &mut bank, false, &fields);

        // Routing sanity, asserted before trusting the field data below.
        let vk = sparse.streams.get(StreamTag::VarKeySnp);
        assert_eq!(vk.call_positions.len(), 1, "v0 must stay var_key");
        let d = sparse.dense.get(DenseClass::Snp);
        assert_eq!(d.n_dense_variants, 1, "v1 must route dense");

        // var_key: field_calls aligned to the single call (v0, hap s0p0).
        assert_eq!(vk.field_calls.len(), 2);
        match &vk.field_calls[0] {
            StagedColumn::Int(v) => {
                assert_eq!(v.len(), vk.call_positions.len());
                assert_eq!(v[0], 10, "INFO value is the variant's single value");
            }
            other => panic!(
                "expected Int INFO field_calls[0], got {:?}",
                other_kind(other)
            ),
        }
        match &vk.field_calls[1] {
            StagedColumn::Float(v) => {
                assert_eq!(v.len(), vk.call_positions.len());
                assert_eq!(v[0], 1.5, "FORMAT value is the calling sample's value");
            }
            other => panic!(
                "expected Float FORMAT field_calls[1], got {:?}",
                other_kind(other)
            ),
        }

        // dense: field_info one-per-variant.
        assert_eq!(d.field_info.len(), 1);
        match &d.field_info[0] {
            StagedColumn::Int(v) => {
                assert_eq!(v.len(), d.n_dense_variants);
                assert_eq!(
                    v[0], 20,
                    "dense INFO value matches the dense variant's staged value"
                );
            }
            other => panic!(
                "expected Int dense field_info[0], got {:?}",
                other_kind(other)
            ),
        }

        // dense: field_format is a full per-sample column; carriers get the
        // read value, the non-carrier gets the field's default.
        assert_eq!(d.field_format.len(), 1);
        match &d.field_format[0] {
            StagedColumn::Float(v) => {
                assert_eq!(v.len(), d.n_dense_variants * n_samples);
                assert_eq!(v[0], 10.5, "carrier sample 0 keeps its staged value");
                assert_eq!(v[1], 20.5, "carrier sample 1 keeps its staged value");
                assert_eq!(v[2], -1.0, "non-carrier sample 2 gets the field default");
            }
            other => panic!(
                "expected Float dense field_format[0], got {:?}",
                other_kind(other)
            ),
        }
    }

    // Debug helper for panic messages above (StagedColumn has no Debug impl).
    fn other_kind(col: &StagedColumn) -> &'static str {
        match col {
            StagedColumn::Int(_) => "Int",
            StagedColumn::Float(_) => "Float",
        }
    }
}
