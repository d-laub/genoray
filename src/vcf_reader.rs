use crate::error::ConversionError;
use crate::field::{FieldCategory, FieldSpec, HtslibType};
use crate::record_source::{Calls, DenseField, PhaseFlags, RawRecord, RecordSource};
use crate::svar2_view::{self, OverlapMode};
use crate::vcf_gt_fast::{self, Ev, GtDecode, Line, SampleMap, TextReader};
use rust_htslib::bcf::header::HeaderView;
use rust_htslib::bcf::record::Record;
use rust_htslib::bcf::{IndexedReader, Read};
use rust_htslib::errors::Error as HtslibError;
use std::collections::HashMap;
use std::sync::Arc;

/// Resolve requested sample names to header column indices in O(S) total.
///
/// `HeaderView::sample_id` is `samples().iter().position(..)` — a linear scan
/// that also rebuilds the full name vector on every call. Invoking it once per
/// requested sample is therefore O(S^2): at S=500,000 that is ~2.5e11 byte
/// comparisons, measured at ~1,150s per resolution and ~100% of phase-1 CPU
/// (regressing cpu_s on shard count gave a statistically zero intercept).
/// Build the name→index map once instead.
///
/// Duplicate names keep the FIRST index, matching `position`'s semantics, and
/// the not-found message is byte-identical to the old one so the error-parity
/// test between `new` and `resolve_sample_indices` still holds.
fn resolve_against_header(
    header: &HeaderView,
    samples: &[&str],
) -> Result<Vec<usize>, ConversionError> {
    let all = header.samples();
    let mut by_name: HashMap<&[u8], usize> = HashMap::with_capacity(all.len());
    for (i, name) in all.iter().enumerate() {
        by_name.entry(*name).or_insert(i);
    }
    samples
        .iter()
        .map(|name| {
            by_name
                .get(name.as_bytes())
                .copied()
                .ok_or_else(|| ConversionError::Input(format!("Sample '{name}' not found in VCF")))
        })
        .collect()
}

// Decode one INFO field for the CURRENT record, once. `Ok(None)` means the
// field is absent from this record (a normal, expected occurrence — NOT an
// error); a genuine htslib read failure (bad type, corrupt buffer) surfaces
// as `ConversionError::Input`, matching the GT-decode error style.
fn decode_info_raw(record: &Record, spec: &FieldSpec) -> Result<Option<Vec<f64>>, ConversionError> {
    let pos = record.pos();
    match spec.htype {
        HtslibType::Flag => {
            // A Flag is never "missing": absent ⇒ false ⇒ 0.0.
            let present = record.info(spec.name.as_bytes()).flag().map_err(|e| {
                ConversionError::Input(format!(
                    "Failed to read INFO/{} flag at pos {pos}: {e}",
                    spec.name
                ))
            })?;
            Ok(Some(vec![if present { 1.0 } else { 0.0 }]))
        }
        HtslibType::Int => match record.info(spec.name.as_bytes()).integer() {
            Ok(Some(buf)) => Ok(Some(buf.iter().map(|&v| v as f64).collect())),
            Ok(None) => Ok(None),
            Err(e) => Err(ConversionError::Input(format!(
                "Failed to read INFO/{} at pos {pos}: {e}",
                spec.name
            ))),
        },
        HtslibType::Float => match record.info(spec.name.as_bytes()).float() {
            Ok(Some(buf)) => Ok(Some(buf.iter().map(|&v| v as f64).collect())),
            Ok(None) => Ok(None),
            Err(e) => Err(ConversionError::Input(format!(
                "Failed to read INFO/{} at pos {pos}: {e}",
                spec.name
            ))),
        },
    }
}

/// Gather the SELECTED samples out of htslib's header-sample-indexed,
/// rectangular FORMAT buffer straight into one flat `DenseField`.
///
/// Two things this deliberately does not do: allocate per sample (the nested
/// `Vec<f64>` this replaced cost ~56 B of header and allocator overhead each,
/// see `DenseField`), and materialize anything HEADER-width -- a conversion
/// selecting 100 of 500,000 samples now copies 100 rows, not 500,000.
fn gather_selected<T>(rows: &[&[T]], sample_indices: &[usize]) -> DenseField
where
    T: Copy + Into<f64>,
{
    // htslib's buffers are rectangular, so row 0's width is every row's width.
    let stride = rows.first().map_or(0, |r| r.len());
    let mut values = Vec::with_capacity(sample_indices.len() * stride);
    for &vcf_idx in sample_indices {
        let row = rows[vcf_idx];
        // Clamp and pad rather than trust the rectangularity: a short row would
        // otherwise shift every LATER sample's slice, which reads as silently
        // wrong data rather than as an error. htslib never produces one.
        debug_assert_eq!(row.len(), stride, "htslib FORMAT buffers are rectangular");
        values.extend(row.iter().take(stride).map(|&v| v.into()));
        values.resize(values.len() + stride.saturating_sub(row.len()), f64::NAN);
    }
    DenseField::new(values, stride)
}

// Decode one FORMAT field for the CURRENT record and gather the SELECTED
// samples into a flat `DenseField` (`gather_selected` above). htslib decodes
// the full header-width buffer either way -- that is its API -- but only the
// selected rows are copied out of it, so nothing header-width is retained.
// `Ok(None)` means the field is absent from this record for all samples
// (htslib reports this as `BcfMissingTag`, a normal, expected per-record
// occurrence, NOT an error). Any other htslib error is a genuine read failure
// and surfaces as `ConversionError::Input`.
//
// FORMAT Flag is not valid VCF (Flag is INFO-only); defensively treated as Int.
fn decode_format_raw(
    record: &Record,
    spec: &FieldSpec,
    sample_indices: &[usize],
) -> Result<Option<DenseField>, ConversionError> {
    let pos = record.pos();
    let result = match spec.htype {
        HtslibType::Float => record
            .format(spec.name.as_bytes())
            .float()
            .map(|bb| gather_selected(&bb, sample_indices)),
        HtslibType::Int | HtslibType::Flag => record
            .format(spec.name.as_bytes())
            .integer()
            .map(|bb| gather_selected(&bb, sample_indices)),
    };
    match result {
        Ok(v) => Ok(Some(v)),
        Err(HtslibError::BcfMissingTag { .. }) => Ok(None),
        Err(e) => Err(ConversionError::Input(format!(
            "Failed to read FORMAT/{} at pos {pos}: {e}",
            spec.name
        ))),
    }
}

/// The four mutually-equivalent mitochondrial spellings (mirrors
/// `genoray._contigs._MITO_ALIASES`).
const MITO_ALIASES: [&str; 4] = ["M", "MT", "chrM", "chrMT"];

/// Resolve `query` to the FASTA's own spelling of the same contig, mirroring
/// Python's `ContigNormalizer`: exact match wins, then `chr`-prefix add/strip,
/// then the {M, MT, chrM, chrMT} mito-alias group. Returns `None` if no contig
/// in `fasta_contigs` is equivalent. Pure (no I/O) so it is unit-testable.
fn resolve_contig_name(fasta_contigs: &[String], query: &str) -> Option<String> {
    use std::collections::HashMap;

    // Build the alias -> canonical map in the SAME precedence order as
    // ContigNormalizer.__init__'s dict merge: derived first, exact next
    // (overwrites derived), mito last (overwrites exact for the four aliases).
    let mut m: HashMap<String, String> = HashMap::new();
    // Single loop (vs Python's two-phase strip|add merge): the strip-derived and
    // chr-add-derived keys can only collide for a double-"chr" contig (e.g.
    // "chrchr2"), which no real reference contains, so order-independence holds.
    for c in fasta_contigs {
        if let Some(stripped) = c.strip_prefix("chr") {
            m.insert(stripped.to_string(), c.clone()); // "chr1" registers "1"
        } else {
            m.insert(format!("chr{c}"), c.clone()); // "1" registers "chr1"
        }
    }
    for c in fasta_contigs {
        m.insert(c.clone(), c.clone()); // exact spelling wins over derived
    }
    if let Some(mito) = fasta_contigs
        .iter()
        .find(|c| MITO_ALIASES.contains(&c.as_str()))
    {
        for a in MITO_ALIASES {
            m.insert(a.to_string(), mito.clone()); // mito group wins over exact
        }
    }
    m.get(query).cloned()
}

/// FASTA-backed wrapper over `resolve_contig_name`.
fn resolve_fasta_contig(fasta: &rust_htslib::faidx::Reader, query: &str) -> Option<String> {
    let names = fasta.seq_names().ok()?;
    resolve_contig_name(&names, query)
}

/// Load `chrom`'s full sequence from the FASTA at `fasta_path`, uppercased to
/// ASCII (matching the classifiers'/normalizer's expectation). Shared by
/// `ChunkAssembler::new` (validate_ref/left_align) and the orchestrator's
/// write-time `signatures` annotation — keep both call sites byte-identical.
pub(crate) fn load_contig_seq(fasta_path: &str, chrom: &str) -> Result<Vec<u8>, ConversionError> {
    // A wrong reference path reaches Rust unchecked (Python does not validate
    // it), so surface it as FileNotFoundError specifically.
    if !std::path::Path::new(fasta_path).exists() {
        return Err(ConversionError::MissingFile {
            path: fasta_path.to_string(),
        });
    }
    let fasta = rust_htslib::faidx::Reader::from_path(fasta_path).map_err(|e| {
        ConversionError::Input(format!(
            "Failed to open reference FASTA '{fasta_path}' (is there a .fai?): {e}"
        ))
    })?;
    let resolved = match resolve_fasta_contig(&fasta, chrom) {
        Some(name) => name,
        None => {
            return Err(ConversionError::Input(format!(
                "Contig '{chrom}' not found in reference FASTA"
            )));
        }
    };
    if resolved != chrom {
        tracing::info!(requested = %chrom, resolved = %resolved,
            "contig name resolved via normalization");
    }
    // htslib's faidx_seq_len returns -1 for an unknown contig, surfaced via
    // rust-htslib as u64::MAX — check explicitly for a clear message.
    let contig_len_raw = fasta.fetch_seq_len(resolved.as_str());
    if contig_len_raw == u64::MAX {
        return Err(ConversionError::Input(format!(
            "Contig '{chrom}' not found in reference FASTA"
        )));
    }
    let contig_len = contig_len_raw as usize;
    let mut ref_seq = if contig_len == 0 {
        Vec::new()
    } else {
        fasta
            .fetch_seq(resolved.as_str(), 0, contig_len - 1)
            .map_err(|e| ConversionError::Io {
                context: format!("fetching contig '{chrom}' from reference FASTA"),
                source: std::io::Error::other(e.to_string()),
            })?
    };
    ref_seq.make_ascii_uppercase();
    Ok(ref_seq)
}

/// Cheaply validate that `fasta_path` is openable and contains every contig in
/// `chroms`, WITHOUT fetching any full sequence — opens the faidx once and
/// checks each contig via `fetch_seq_len` (the same checks `load_contig_seq`
/// runs before it fetches bytes). Used by `run_slice_view`'s fail-fast band so
/// a bad `reference=` raises before any output byte is written, while the
/// per-contig loop still loads each sequence lazily (peak O(1 contig), not
/// O(genome)). Error variants/messages are byte-identical to `load_contig_seq`
/// so the raise is indistinguishable from the loop's.
pub(crate) fn validate_contigs_in_fasta(
    fasta_path: &str,
    chroms: &[String],
) -> Result<(), ConversionError> {
    if !std::path::Path::new(fasta_path).exists() {
        return Err(ConversionError::MissingFile {
            path: fasta_path.to_string(),
        });
    }
    let fasta = rust_htslib::faidx::Reader::from_path(fasta_path).map_err(|e| {
        ConversionError::Input(format!(
            "Failed to open reference FASTA '{fasta_path}' (is there a .fai?): {e}"
        ))
    })?;
    for chrom in chroms {
        if resolve_fasta_contig(&fasta, chrom.as_str()).is_none() {
            return Err(ConversionError::Input(format!(
                "Contig '{chrom}' not found in reference FASTA"
            )));
        }
    }
    Ok(())
}

/// Where raw records come from: htslib's synced reader (BCF, and any text VCF
/// the fast route does not take) or a raw-line tabix reader (GT-only text VCF).
enum Backend {
    Htslib(IndexedReader),
    Text(TextReader),
}

pub struct VcfRecordSource {
    backend: Backend,
    chrom: String,
    rid: u32,
    /// The ORIGINAL (unwidened) coalesced query intervals, indexed by
    /// `current_region`. These are what `active_region()` returns for the
    /// per-record overlap predicate — NOT the (possibly widened) fetch bounds.
    regions: Vec<(u32, u32)>,
    /// Per-region fetch bounds, `query_window(&regions, overlap)` — parallel to
    /// `regions` (same length, same order), so `fetch_regions[current_region]`
    /// is the htslib-fetch interval for `regions[current_region]`. `Record` mode
    /// widens the end by one base here so a variant at `POS == q_end` is
    /// surfaced by the fetch, then kept by `keeps(Record, ..)` (inclusive upper).
    fetch_regions: Vec<(u32, u32)>,
    /// How a record's overlap with `regions[current_region]` is judged.
    overlap: OverlapMode,
    current_region: usize,
    num_samples: usize,
    ploidy: usize,
    sample_indices: Vec<usize>,
    info_fields: Vec<FieldSpec>,
    format_fields: Vec<FieldSpec>,
    record: Record,
    eof: bool,
    /// Phase states of the het calls served so far ([`RecordSource::phase_flags`]).
    phase: PhaseFlags,
    /// Fast GT decode policy (see [`crate::vcf_gt_fast`]).
    gt_decode: GtDecode,
    /// Header-column -> selected-sample map for the fast scanners; `None`
    /// disables them (out-of-range sample indices stay on the htslib route).
    sample_map: Option<SampleMap>,
    n_header_samples: usize,
    /// Reused per-record scratch for the fast scanners.
    events: Vec<Ev>,
    scratch: Vec<(u32, i32)>,
    /// Records served by the fast scanners (tests assert the route was taken).
    fast_records: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VcfShard {
    pub fetch_start: u32,
    pub fetch_end: u32,
    pub own_start: u32,
    pub own_end: u32,
    pub ordinal: usize,
}

pub(crate) fn coalesce_fetch_regions(
    mut regions: Vec<(u32, u32)>,
    chrom: &str,
) -> Result<Vec<(u32, u32)>, ConversionError> {
    if regions.is_empty() {
        return Ok(regions);
    }
    regions.sort_unstable_by_key(|&(start, end)| (start, end));

    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(regions.len());
    for (start, end) in regions {
        if end <= start {
            return Err(ConversionError::Input(format!(
                "Invalid fetch interval for {chrom}: start {start} must be less than end {end}"
            )));
        }
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
            continue;
        }
        merged.push((start, end));
    }
    Ok(merged)
}

impl From<crate::shard::WorkUnit> for VcfShard {
    fn from(u: crate::shard::WorkUnit) -> Self {
        VcfShard {
            fetch_start: u.fetch_start,
            fetch_end: u.fetch_end,
            own_start: u.own_start,
            own_end: u.own_end,
            ordinal: u.ordinal,
        }
    }
}

pub(crate) fn plan_vcf_shards(
    regions: &[(u32, u32)],
    chrom: &str,
    max_shards: usize,
    target_bp: u32,
) -> Result<Vec<VcfShard>, ConversionError> {
    let regions = coalesce_fetch_regions(regions.to_vec(), chrom)?;
    if regions.is_empty() {
        return Ok(Vec::new());
    }
    Ok(
        crate::shard::plan_ranges(&regions, max_shards, target_bp, crate::normalize::L_MAX)
            .into_iter()
            .map(VcfShard::from)
            .collect(),
    )
}

fn fetch_region(
    reader: &mut IndexedReader,
    rid: u32,
    chrom: &str,
    region: Option<(u32, u32)>,
) -> Result<(), ConversionError> {
    let (start, end, label) = match region {
        Some((start, end)) => (
            start as u64,
            Some(end as u64),
            format!("{chrom}:{start}-{end}"),
        ),
        None => (0, None, format!("chromosome '{chrom}'")),
    };
    reader
        .fetch(rid, start, end)
        .map_err(|e| ConversionError::Io {
            context: format!("fetching region for {label}"),
            source: std::io::Error::other(e.to_string()),
        })
}

/// The raw-line text route only ever produces GT calls, so it needs a GT-only
/// request on a diploid cohort, and the process-wide decode policy on `Auto`.
fn text_fast_applies(ploidy: usize, fields: &[FieldSpec], decode: GtDecode) -> bool {
    ploidy == 2 && fields.is_empty() && decode == GtDecode::Auto
}

/// Everything `new` and `with_sample_indices` must do exactly once, before
/// either diverges on how it resolves `sample_indices`: open the file, spin
/// up HTSlib threads, resolve the header/rid, coalesce+fetch the first
/// region, and allocate the empty record buffer. Opening happens exactly
/// once here — callers must not call this more than once per constructor.
struct OpenedVcf {
    backend: Backend,
    header: Arc<HeaderView>,
    rid: u32,
    regions: Vec<(u32, u32)>,
    fetch_regions: Vec<(u32, u32)>,
    overlap: OverlapMode,
    record: Record,
}

/// Open a bgzipped, tabix-indexed text VCF for the raw-line fast route.
/// `Ok(None)` = not applicable here; the caller takes the htslib route.
fn open_text(
    vcf_path: &str,
    chrom: &str,
    htslib_threads: usize,
    regions: &[(u32, u32)],
    overlap: OverlapMode,
) -> Result<Option<OpenedVcf>, ConversionError> {
    let Some((mut reader, header)) = TextReader::open(vcf_path, chrom, htslib_threads) else {
        return Ok(None);
    };
    let Ok(rid) = header.name2rid(chrom.as_bytes()) else {
        return Ok(None);
    };
    let regions = coalesce_fetch_regions(regions.to_vec(), chrom)?;
    let fetch_regions = svar2_view::query_window(&regions, overlap);
    let start = fetch_regions.first().map_or(0, |r| r.0);
    reader.seek(start).map_err(|_| ConversionError::Io {
        context: format!("fetching region for chromosome '{chrom}'"),
        source: std::io::Error::other("tabix seek failed"),
    })?;
    let header = Arc::new(header);
    let record = Record::new(Arc::clone(&header));
    Ok(Some(OpenedVcf {
        backend: Backend::Text(reader),
        header,
        rid,
        regions,
        fetch_regions,
        overlap,
        record,
    }))
}

fn open_vcf(
    vcf_path: &str,
    chrom: &str,
    htslib_threads: usize,
    regions: Vec<(u32, u32)>,
    overlap: OverlapMode,
    text_fast: bool,
) -> Result<OpenedVcf, ConversionError> {
    // A wrong VCF path reaches Rust when the file was removed after Python's
    // upstream indexing/open; surface it as FileNotFoundError, not a ".tbi?" Input.
    if !std::path::Path::new(vcf_path).exists() {
        return Err(ConversionError::MissingFile {
            path: vcf_path.to_string(),
        });
    }

    if text_fast
        && let Some(opened) = open_text(vcf_path, chrom, htslib_threads, &regions, overlap)?
    {
        return Ok(opened);
    }

    let mut reader = IndexedReader::from_path(vcf_path).map_err(|e| {
        ConversionError::Input(format!(
            "Failed to open VCF/BCF index for '{vcf_path}' \
             (is there a .tbi or .csi file?): {e}"
        ))
    })?;

    // rust-htslib asserts n_threads > 0, so 0 must skip the call entirely rather
    // than pass through. 0 => htslib decompresses inline on the reading thread.
    if htslib_threads > 0 {
        reader
            .set_threads(htslib_threads)
            .map_err(|e| ConversionError::Io {
                context: format!("allocating {htslib_threads} HTSlib background threads"),
                source: std::io::Error::other(e.to_string()),
            })?;
    }

    let header = Arc::new(reader.header().clone());

    let rid =
        header
            .name2rid(chrom.as_bytes())
            .map_err(|_| ConversionError::ContigNotInHeader {
                chrom: chrom.to_string(),
            })?;

    // Coalesce the ORIGINAL regions first — this canonical list stays in
    // `self.regions` and is what the per-record overlap predicate tests.
    // The fetch bounds are `query_window`-widened per mode (a 1:1 map that
    // preserves length + order), kept parallel by `current_region`; do NOT
    // re-coalesce them or the index correspondence breaks.
    let regions = coalesce_fetch_regions(regions, chrom)?;
    let fetch_regions = svar2_view::query_window(&regions, overlap);
    fetch_region(&mut reader, rid, chrom, fetch_regions.first().copied())?;

    let record = reader.empty_record();

    Ok(OpenedVcf {
        backend: Backend::Htslib(reader),
        header,
        rid,
        regions,
        fetch_regions,
        overlap,
        record,
    })
}

impl VcfRecordSource {
    /// Resolves each of `samples` to its header-column index in `vcf_path`,
    /// the SAME lookup `new` performs internally (and the same
    /// `ConversionError::Input` on an unknown name). Opens the VCF/BCF for
    /// this lookup only — callers that plan to construct a `VcfRecordSource`
    /// for the same `vcf_path` right after should prefer resolving indices
    /// once (e.g. per-VCF, not per-window) and passing them to
    /// `with_sample_indices`, which skips this O(k requested + n header
    /// samples) walk — plus the file open and header parse — entirely.
    pub fn resolve_sample_indices(
        vcf_path: &str,
        samples: &[&str],
    ) -> Result<Vec<usize>, ConversionError> {
        if !std::path::Path::new(vcf_path).exists() {
            return Err(ConversionError::MissingFile {
                path: vcf_path.to_string(),
            });
        }
        let reader = IndexedReader::from_path(vcf_path).map_err(|e| {
            ConversionError::Input(format!(
                "Failed to open VCF/BCF index for '{vcf_path}' \
                 (is there a .tbi or .csi file?): {e}"
            ))
        })?;
        let header = reader.header();

        resolve_against_header(header, samples)
    }

    // opens the file, applies the sample filter at the C-level, and jumps to the chromosome.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vcf_path: &str,
        chrom: &str,
        samples: &[&str],
        htslib_threads: usize,
        ploidy: usize,
        fields: &[FieldSpec],
        regions: Vec<(u32, u32)>,
        overlap: OverlapMode,
    ) -> Result<Self, ConversionError> {
        let opened = open_vcf(
            vcf_path,
            chrom,
            htslib_threads,
            regions,
            overlap,
            text_fast_applies(ploidy, fields, GtDecode::current()),
        )?;

        let sample_indices = resolve_against_header(&opened.header, samples)?;
        let num_samples = samples.len();

        Self::from_opened(
            opened,
            chrom,
            ploidy,
            sample_indices,
            num_samples,
            fields,
            GtDecode::current(),
        )
    }

    /// Same as `new`, but takes header-column `sample_indices` already
    /// resolved (via `resolve_sample_indices`) instead of re-deriving them
    /// from `samples` names on every call. Skips the `header.sample_id`
    /// lookup entirely — this is the whole point: a caller that constructs
    /// many `VcfRecordSource`s for the same cohort (e.g. one per streaming
    /// window) resolves indices once and reuses them here.
    ///
    /// Trusts the caller: `sample_indices` must be valid header-column
    /// indices for `vcf_path` (i.e. resolved via `resolve_sample_indices` on
    /// this SAME file). Passing indices resolved against a different VCF, or
    /// out-of-range indices, is undefined as far as this API's contract goes
    /// — HTSlib will surface out-of-bounds access as a decode error, not a
    /// clean `ConversionError`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_sample_indices(
        vcf_path: &str,
        chrom: &str,
        sample_indices: Vec<usize>,
        htslib_threads: usize,
        ploidy: usize,
        fields: &[FieldSpec],
        regions: Vec<(u32, u32)>,
        overlap: OverlapMode,
    ) -> Result<Self, ConversionError> {
        Self::with_sample_indices_decode(
            vcf_path,
            chrom,
            sample_indices,
            htslib_threads,
            ploidy,
            fields,
            regions,
            overlap,
            GtDecode::current(),
        )
    }

    /// [`Self::with_sample_indices`] with an explicit GT decode policy
    /// (differential tests and benches; the output is identical either way).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_sample_indices_decode(
        vcf_path: &str,
        chrom: &str,
        sample_indices: Vec<usize>,
        htslib_threads: usize,
        ploidy: usize,
        fields: &[FieldSpec],
        regions: Vec<(u32, u32)>,
        overlap: OverlapMode,
        gt_decode: GtDecode,
    ) -> Result<Self, ConversionError> {
        let opened = open_vcf(
            vcf_path,
            chrom,
            htslib_threads,
            regions,
            overlap,
            text_fast_applies(ploidy, fields, gt_decode),
        )?;
        let num_samples = sample_indices.len();

        Self::from_opened(
            opened,
            chrom,
            ploidy,
            sample_indices,
            num_samples,
            fields,
            gt_decode,
        )
    }

    /// Shared tail of `new`/`with_sample_indices`: split `fields` into
    /// INFO/FORMAT and assemble `Self` from an already-`open_vcf`'d reader
    /// plus the resolved `sample_indices`.
    fn from_opened(
        opened: OpenedVcf,
        chrom: &str,
        ploidy: usize,
        sample_indices: Vec<usize>,
        num_samples: usize,
        fields: &[FieldSpec],
        gt_decode: GtDecode,
    ) -> Result<Self, ConversionError> {
        let info_fields: Vec<FieldSpec> = fields
            .iter()
            .filter(|f| f.category == FieldCategory::Info)
            .cloned()
            .collect();
        let format_fields: Vec<FieldSpec> = fields
            .iter()
            .filter(|f| f.category == FieldCategory::Format)
            .cloned()
            .collect();

        let n_header_samples = opened.header.sample_count() as usize;
        let sample_map = if gt_decode == GtDecode::Auto && ploidy == 2 {
            SampleMap::new(&sample_indices, n_header_samples)
        } else {
            None
        };

        Ok(Self {
            backend: opened.backend,
            chrom: chrom.to_string(),
            rid: opened.rid,
            regions: opened.regions,
            fetch_regions: opened.fetch_regions,
            overlap: opened.overlap,
            current_region: 0,
            num_samples,
            ploidy,
            sample_indices,
            info_fields,
            format_fields,
            record: opened.record,
            eof: false,
            phase: PhaseFlags::NONE,
            gt_decode,
            sample_map,
            n_header_samples,
            events: Vec::new(),
            scratch: Vec::new(),
            fast_records: 0,
        })
    }

    fn active_region(&self) -> Option<(u32, u32)> {
        self.regions.get(self.current_region).copied()
    }

    fn advance_region(&mut self) -> Result<bool, ConversionError> {
        if self.regions.is_empty() || self.current_region + 1 >= self.regions.len() {
            return Ok(false);
        }
        self.current_region += 1;
        // Fetch the WIDENED interval; the per-record predicate still tests the
        // original `regions[current_region]` returned by `active_region()`.
        let window = self.fetch_regions.get(self.current_region).copied();
        match &mut self.backend {
            Backend::Htslib(reader) => fetch_region(reader, self.rid, &self.chrom, window)?,
            Backend::Text(reader) => {
                reader
                    .seek(window.map_or(0, |w| w.0))
                    .map_err(|_| ConversionError::Io {
                        context: format!("fetching region for chromosome '{}'", self.chrom),
                        source: std::io::Error::other("tabix seek failed"),
                    })?
            }
        }
        Ok(true)
    }

    /// Inclusive end of the current fetch window: the first record past it ends
    /// the window (mirrors rust-htslib's `IndexedReader::read`).
    fn window_end(&self) -> u64 {
        self.fetch_regions
            .get(self.current_region)
            .map_or(u64::MAX, |w| w.1 as u64)
    }
}

/// Whether a record at `pos` is kept for the original query window `region`
/// (`None` = whole contig) under `overlap`. `alts` is only read in `Variant`
/// mode, so POS-rule callers may pass an empty slice.
fn region_kept(
    overlap: OverlapMode,
    region: Option<(u32, u32)>,
    pos: u32,
    reference: &[u8],
    alts: &[&[u8]],
) -> bool {
    let Some((q_start, q_end)) = region else {
        return true;
    };
    match overlap {
        OverlapMode::Variant => svar2_view::extent_overlaps(
            pos,
            reference.len() as u32,
            alts,
            reference,
            q_start,
            q_end,
        ),
        m => svar2_view::keeps(m, q_start, q_end, pos),
    }
}

/// One step of the record loop.
enum Step {
    Rec(RawRecord),
    /// Record filtered out; read the next one.
    Skip,
    /// This fetch window has no more records.
    EndRegion,
}

impl RecordSource for VcfRecordSource {
    fn next_record(&mut self) -> Result<Option<RawRecord>, ConversionError> {
        if self.eof {
            return Ok(None);
        }
        loop {
            let step = match self.backend {
                Backend::Htslib(_) => self.step_htslib()?,
                Backend::Text(_) => self.step_text()?,
            };
            match step {
                Step::Rec(r) => return Ok(Some(r)),
                Step::Skip => {}
                Step::EndRegion => {
                    if !self.advance_region()? {
                        self.eof = true;
                        return Ok(None);
                    }
                }
            }
        }
    }

    fn phase_flags(&self) -> PhaseFlags {
        self.phase
    }
}

impl VcfRecordSource {
    /// Read and filter one record through htslib's synced reader.
    fn step_htslib(&mut self) -> Result<Step, ConversionError> {
        let Backend::Htslib(reader) = &mut self.backend else {
            unreachable!("step_htslib on a text backend");
        };
        match reader.read(&mut self.record) {
            None => return Ok(Step::EndRegion),
            Some(Err(e)) => {
                return Err(ConversionError::Io {
                    context: "reading next VCF record".to_string(),
                    source: std::io::Error::other(e.to_string()),
                });
            }
            Some(Ok(())) => {}
        }
        self.filter_parsed_record()
    }

    /// Apply the region predicate to `self.record` and decode it if kept.
    fn filter_parsed_record(&mut self) -> Result<Step, ConversionError> {
        let pos = self.record.pos() as u32;
        // `active_region()` returns the ORIGINAL (unwidened) interval for
        // this record's fetch window; the fetch itself used the widened
        // `fetch_regions[current_region]`. `Variant` is an extent rule
        // (`extent_overlaps`, the only arm that needs allele bytes); `Pos`/
        // `Record` are POS rules (`keeps`, `pos` only). Bind `alleles` ONLY
        // for the Variant arm so the default/full-conversion and Pos/Record
        // paths pay zero extra allele-decode cost per record.
        let kept = if self.overlap == OverlapMode::Variant {
            let alleles = self.record.alleles();
            region_kept(
                self.overlap,
                self.active_region(),
                pos,
                alleles[0],
                &alleles[1..],
            )
        } else {
            region_kept(self.overlap, self.active_region(), pos, &[], &[])
        };
        if !kept {
            return Ok(Step::Skip);
        }
        Ok(match self.record_to_raw(pos)? {
            Some(r) => Step::Rec(r),
            None => Step::Skip,
        })
    }

    /// Read one raw tabix line; decode GT with the word scanner when the line
    /// is regular, else parse it with htslib's `vcf_parse` and take the shared
    /// per-record route.
    fn step_text(&mut self) -> Result<Step, ConversionError> {
        let window_end = self.window_end();
        let region = self.active_region();
        let Backend::Text(reader) = &mut self.backend else {
            unreachable!("step_text on an htslib backend");
        };
        match reader.next_line() {
            Line::Eof => return Ok(Step::EndRegion),
            Line::Err(code) => {
                return Err(ConversionError::Io {
                    context: "reading next VCF record".to_string(),
                    source: std::io::Error::other(format!("htslib status {code}")),
                });
            }
            Line::Ok => {}
        }
        let line = reader.line();
        if self.gt_decode == GtDecode::Auto
            && let Some(map) = &self.sample_map
            && let Some(fixed) = vcf_gt_fast::parse_fixed(line)
            && let Some(off) = fixed.gt_samples
            && let Some(alts) = vcf_gt_fast::split_alts(fixed.alt)
        {
            if fixed.pos as u64 > window_end {
                return Ok(Step::EndRegion);
            }
            if !region_kept(self.overlap, region, fixed.pos, fixed.reference, &alts) {
                return Ok(Step::Skip);
            }
            if vcf_gt_fast::scan_text(&line[off..], self.n_header_samples, &mut self.events) {
                self.fast_records += 1;
                let calls = vcf_gt_fast::events_to_calls(
                    &self.events,
                    map,
                    &mut self.phase,
                    &mut self.scratch,
                );
                return Ok(Step::Rec(RawRecord {
                    pos: fixed.pos,
                    reference: fixed.reference.to_vec(),
                    alts: alts.iter().map(|a| a.to_vec()).collect(),
                    calls,
                    info_raw: Vec::new(),
                    format_vals: crate::record_source::FormatVals::Dense(Vec::new()),
                    global_idx: -1,
                }));
            }
        }
        // Irregular line (or fast route off): htslib parses the same bytes.
        // SAFETY: the header pointer belongs to the live `self.record`'s header.
        let hdr = unsafe { self.record.header().as_ptr() };
        // SAFETY: `hdr` and `record.inner` are the live header and bcf1_t of `self.record`.
        let status = unsafe { reader.parse_into(hdr, self.record.inner) };
        if status != 0 {
            return Err(ConversionError::Io {
                context: "reading next VCF record".to_string(),
                source: std::io::Error::other(format!("vcf_parse status {status}")),
            });
        }
        if self.record.pos() as u64 > window_end {
            return Ok(Step::EndRegion);
        }
        self.filter_parsed_record()
    }

    /// BCF-style GT decode straight from the record's int8 FORMAT/GT bytes
    /// (no widening, no per-sample slices). `None` = not applicable (non-int8
    /// storage, ploidy != 2, fast route off); the caller widens through htslib.
    fn fast_bcf_calls(&mut self) -> Option<Calls> {
        use rust_htslib::htslib;
        // Sparse calls make the chunk carrier-addressed, and FORMAT values must
        // then arrive per carrier (`FormatVals::ByCarrier`); this reader only
        // gathers them densely, so FORMAT requests keep the dense route.
        if self.gt_decode != GtDecode::Auto || self.ploidy != 2 || !self.format_fields.is_empty() {
            return None;
        }
        let map = self.sample_map.as_ref()?;
        let n = self.n_header_samples;
        // SAFETY: the record is unpacked (`IndexedReader::read` / `parse_into`
        // unpack everything) and its header outlives this call; the fmt block
        // and its payload stay valid until the next read.
        let bytes = unsafe {
            let fmt = htslib::bcf_get_fmt(
                self.record.header().as_ptr(),
                self.record.inner,
                c"GT".as_ptr(),
            );
            if fmt.is_null() {
                return None;
            }
            let f = &*fmt;
            if f.type_ != htslib::BCF_BT_INT8 as i32
                || f.n != 2
                || f.size != 2
                || (f.p_len as usize) < 2 * n
            {
                return None;
            }
            std::slice::from_raw_parts(f.p as *const u8, 2 * n)
        };
        if !vcf_gt_fast::scan_bcf_i8(bytes, n, &mut self.events) {
            return None;
        }
        self.fast_records += 1;
        Some(vcf_gt_fast::events_to_calls(
            &self.events,
            map,
            &mut self.phase,
            &mut self.scratch,
        ))
    }
}

impl VcfRecordSource {
    fn record_to_raw(&mut self, pos: u32) -> Result<Option<RawRecord>, ConversionError> {
        let reference: Vec<u8>;
        let alts: Vec<Vec<u8>>;
        {
            let alleles = self.record.alleles();
            reference = alleles[0].to_vec();
            alts = alleles[1..].iter().map(|a| a.to_vec()).collect();
        }

        // Decode GT straight from the raw BCF integer buffer instead of
        // `record.genotypes().get(i)`, which allocates a per-sample
        // `Genotype(Vec<GenotypeAllele>)` for every sample of every record -- the
        // dominant reader-side allocation churn. BCF GT encoding: an allele is
        // `(idx + 1) << 1 | phased`, so `e >= 2` decodes to `(e >> 1) - 1`; `e` of
        // 0/1 is missing and `i32::MIN` is vector-end padding -- both `< 2`, so a
        // single `e >= 2` test reproduces `GenotypeAllele::index()` exactly.
        // The phase bit of a diploid het call is the 2nd allele's (VCF spec: the
        // separator before it; the 1st allele's bit is ignored), tallied here
        // for the store's `phasing` (SVAR3 spec 5.5).
        let calls = if let Some(calls) = self.fast_bcf_calls() {
            calls
        } else {
            let mut phase = self.phase;
            let columns = self.num_samples * self.ploidy;
            let mut gt = vec![-1i32; columns];
            {
                let gts = self.record.format(b"GT").integer().map_err(|e| {
                    ConversionError::Input(format!("Failed to read GT format at pos {pos}: {e}"))
                })?;
                let ploidy = self.ploidy;
                for (s_idx, &vcf_idx) in self.sample_indices.iter().enumerate() {
                    let raw = gts[vcf_idx];
                    let base = s_idx * ploidy;
                    for p in 0..ploidy {
                        gt[base + p] = match raw.get(p) {
                            Some(&e) if e >= 2 => (e >> 1) - 1,
                            _ => -1,
                        };
                    }
                    if ploidy == 2
                        && !phase.is_saturated()
                        && raw.len() >= 2
                        && raw.get(2).is_none_or(|&e| e < 2)
                    {
                        let (a, b) = (raw[0], raw[1]);
                        if a >= 2 && b >= 2 && (a >> 1) != (b >> 1) {
                            phase.observe(b & 1 == 1);
                        }
                    }
                }
            }
            self.phase = phase;
            crate::record_source::Calls::Dense(gt)
        };

        let info_raw: Vec<Option<Vec<f64>>> = self
            .info_fields
            .iter()
            .map(|spec| decode_info_raw(&self.record, spec))
            .collect::<Result<_, _>>()?;

        // `decode_format_raw` gathers htslib's header-sample-indexed buffers into
        // SELECTED-sample order as it decodes, so the assembler never needs to
        // know about `sample_indices` and nothing header-width is materialized.
        let format_raw: Vec<Option<DenseField>> = self
            .format_fields
            .iter()
            .map(|spec| decode_format_raw(&self.record, spec, &self.sample_indices))
            .collect::<Result<_, _>>()?;

        Ok(Some(RawRecord {
            pos,
            reference,
            alts,
            calls,
            info_raw,
            format_vals: crate::record_source::FormatVals::Dense(format_raw),
            global_idx: -1,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_htslib::bcf::record::GenotypeAllele;
    use rust_htslib::bcf::{Format, Header, Writer};

    // htslib hands back every HEADER sample; a conversion that selected a subset
    // must get those samples, in selection order, and nothing header-width in
    // between. An off-by-one here reassigns every FORMAT value to the wrong
    // sample, which no shape assertion downstream would catch.
    #[test]
    fn gather_selected_picks_samples_in_selection_order() {
        let rows: Vec<&[f32]> = vec![&[1.0, 1.5], &[2.0, 2.5], &[3.0, 3.5], &[4.0, 4.5]];
        let f = super::gather_selected(&rows, &[2, 0]);
        assert_eq!(f.stride(), 2);
        assert_eq!(f.num_samples(), 2);
        assert_eq!(f.sample(0), [3.0, 3.5]);
        assert_eq!(f.sample(1), [1.0, 1.5]);
    }

    #[test]
    fn gather_selected_handles_an_empty_selection() {
        let rows: Vec<&[i32]> = vec![&[7], &[8]];
        let f = super::gather_selected(&rows, &[]);
        assert_eq!(f.num_samples(), 0);
    }

    // One-sample, CSI-indexed BCF fixture: `records` are (0-based pos, REF,
    // ALT, GT string e.g. "1/1"). Mirrors `vcf_list_reader::tests::write_ss_vcf`
    // but keyed by an inline GT string rather than a pre-split allele Vec, and
    // always on contig "1". Returns the path as a `String` so callers can pass
    // `&path` directly where a `&str` is expected (deref coercion).
    fn write_one_sample_vcf(
        dir: &std::path::Path,
        sample: &str,
        records: &[(u32, &str, &str, &str)],
    ) -> String {
        let path = dir.join("one_sample.bcf");
        let mut header = Header::new();
        header.push_record(b"##contig=<ID=1,length=1000>");
        header.push_record(b"##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">");
        header.push_sample(sample.as_bytes());
        {
            let mut writer =
                Writer::from_path(&path, &header, false, Format::Bcf).expect("open BCF writer");
            for &(pos, r, a, gt) in records {
                let mut record = writer.empty_record();
                record.set_rid(Some(0));
                record.set_pos(pos as i64);
                record
                    .set_alleles(&[r.as_bytes(), a.as_bytes()])
                    .expect("set alleles");
                let alleles = gt_alleles(gt);
                record.push_genotypes(&alleles).expect("push genotypes");
                writer.write(&record).expect("write record");
            }
        }
        rust_htslib::bcf::index::build(&path, None, 0, rust_htslib::bcf::index::Type::Csi(14))
            .expect("build BCF index");
        path.to_str().expect("utf8 path").to_string()
    }

    // Parse a GT string into BCF alleles, keeping the separator before each
    // allele after the first as its phase bit (VCF spec; the first allele's bit
    // is ignored on read).
    fn gt_alleles(gt: &str) -> Vec<GenotypeAllele> {
        let mut out = Vec::new();
        let mut phased = true;
        let mut tok = String::new();
        let flush = |tok: &mut String, phased: bool, out: &mut Vec<GenotypeAllele>| {
            let missing = tok == ".";
            let idx = if missing {
                0
            } else {
                tok.parse().expect("genotype allele index")
            };
            out.push(match (missing, phased) {
                (true, true) => GenotypeAllele::PhasedMissing,
                (true, false) => GenotypeAllele::UnphasedMissing,
                (false, true) => GenotypeAllele::Phased(idx),
                (false, false) => GenotypeAllele::Unphased(idx),
            });
            tok.clear();
        };
        for ch in gt.chars() {
            if ch == '/' || ch == '|' {
                flush(&mut tok, phased, &mut out);
                phased = ch == '|';
            } else {
                tok.push(ch);
            }
        }
        flush(&mut tok, phased, &mut out);
        out
    }

    // Multi-sample, CSI-indexed BCF fixture: `records` are (0-based pos, REF,
    // ALT, per-sample GT strings, ordered/parallel to `samples`). Lets the
    // `with_sample_indices` equivalence test request a REORDERED SUBSET of
    // the header's samples, the case `sample_indices` exists to speed up.
    fn write_multi_sample_vcf(
        dir: &std::path::Path,
        samples: &[&str],
        records: &[(u32, &str, &str, &[&str])],
    ) -> String {
        let path = dir.join("multi_sample.bcf");
        let mut header = Header::new();
        header.push_record(b"##contig=<ID=1,length=1000>");
        header.push_record(b"##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">");
        for s in samples {
            header.push_sample(s.as_bytes());
        }
        {
            let mut writer =
                Writer::from_path(&path, &header, false, Format::Bcf).expect("open BCF writer");
            for &(pos, r, a, gts) in records {
                assert_eq!(gts.len(), samples.len(), "one GT string per sample");
                let mut record = writer.empty_record();
                record.set_rid(Some(0));
                record.set_pos(pos as i64);
                record
                    .set_alleles(&[r.as_bytes(), a.as_bytes()])
                    .expect("set alleles");
                let alleles: Vec<GenotypeAllele> = gts
                    .iter()
                    .flat_map(|gt| gt.split(['/', '|']))
                    .map(|tok| {
                        if tok == "." {
                            GenotypeAllele::PhasedMissing
                        } else {
                            GenotypeAllele::Phased(tok.parse().expect("genotype allele index"))
                        }
                    })
                    .collect();
                record.push_genotypes(&alleles).expect("push genotypes");
                writer.write(&record).expect("write record");
            }
        }
        rust_htslib::bcf::index::build(&path, None, 0, rust_htslib::bcf::index::Type::Csi(14))
            .expect("build BCF index");
        path.to_str().expect("utf8 path").to_string()
    }

    // Drains a `VcfRecordSource` fully, using `Debug` on `RawRecord` fields
    // as the comparison surface (`RawRecord` derives `PartialEq`).
    fn drain(mut src: VcfRecordSource) -> Vec<RawRecord> {
        let mut out = Vec::new();
        while let Some(rec) = src.next_record().expect("next_record") {
            out.push(rec);
        }
        out
    }

    #[test]
    fn with_sample_indices_matches_new_byte_identically() {
        let dir = tempfile::tempdir().unwrap();
        let samples = ["sB", "sA", "sC", "sD"];
        let path = write_multi_sample_vcf(
            dir.path(),
            &samples,
            &[
                (100u32, "A", "T", &["1/1", "0/1", "0/0", "1/0"]),
                (205u32, "G", "GA", &["0/1", "1/1", "1/0", "0/0"]),
                (400u32, "C", "A", &["0/0", "0/0", "1/1", "0/1"]),
            ],
        );

        // A reordered, non-trivial SUBSET of the header's samples — exactly
        // the shape a downstream per-window caller re-requests every time.
        let requested = ["sC", "sB", "sD"];

        let via_new = VcfRecordSource::new(
            &path,
            "1",
            &requested,
            0,
            2,
            &[],
            Vec::new(),
            crate::svar2_view::OverlapMode::Pos,
        )
        .expect("VcfRecordSource::new");

        let resolved =
            VcfRecordSource::resolve_sample_indices(&path, &requested).expect("resolve indices");
        // `sample_indices` are the requested samples' HEADER-column positions
        // (0-based, in header push order sB=0,sA=1,sC=2,sD=3), NOT the
        // requested order -- proof this is a real lookup, not an identity passthrough.
        assert_eq!(resolved, vec![2, 0, 3]);

        let via_precomputed = VcfRecordSource::with_sample_indices(
            &path,
            "1",
            resolved,
            0,
            2,
            &[],
            Vec::new(),
            crate::svar2_view::OverlapMode::Pos,
        )
        .expect("VcfRecordSource::with_sample_indices");

        let records_new = drain(via_new);
        let records_precomputed = drain(via_precomputed);
        assert_eq!(
            records_new, records_precomputed,
            "with_sample_indices must produce byte-identical records to new"
        );
        assert_eq!(records_new.len(), 3, "sanity: all 3 records were kept");
    }

    #[test]
    fn phase_flags_count_only_fully_called_het_calls() {
        let dir = tempfile::tempdir().unwrap();
        let flags = |gts: &[&str]| {
            let recs: Vec<(u32, &str, &str, &str)> = gts
                .iter()
                .enumerate()
                .map(|(i, g)| (100 + i as u32, "A", "T", *g))
                .collect();
            let path = write_one_sample_vcf(dir.path(), "s0", &recs);
            let mut src = VcfRecordSource::new(
                &path,
                "1",
                &["s0"],
                0,
                2,
                &[],
                Vec::new(),
                crate::svar2_view::OverlapMode::Pos,
            )
            .expect("VcfRecordSource::new");
            assert_eq!(src.phase_flags(), PhaseFlags::NONE, "nothing served yet");
            while src.next_record().expect("next_record").is_some() {}
            src.phase_flags()
        };
        let f = |phased, unphased| PhaseFlags { phased, unphased };
        assert_eq!(flags(&["0|1"]), f(true, false));
        assert_eq!(flags(&["1|0"]), f(true, false));
        assert_eq!(flags(&["0/1"]), f(false, true));
        assert_eq!(flags(&["0|1", "1/0"]), f(true, true));
        // Homozygous (either allele), missing and half-called calls carry none.
        assert_eq!(flags(&["1|1", "0/0", "1/1"]), PhaseFlags::NONE);
        assert_eq!(flags(&[".|.", "./.", "0|.", "./1"]), PhaseFlags::NONE);
    }

    #[test]
    fn resolve_sample_indices_errors_identically_to_new_on_unknown_sample() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_one_sample_vcf(dir.path(), "s0", &[(100u32, "A", "T", "1/1")]);

        let new_err = VcfRecordSource::new(
            &path,
            "1",
            &["nope"],
            0,
            2,
            &[],
            Vec::new(),
            crate::svar2_view::OverlapMode::Pos,
        )
        .map(|_| ()) // VcfRecordSource has no Debug impl; expect_err needs Ok: Debug.
        .expect_err("new must reject an unknown sample name");
        let resolve_err = VcfRecordSource::resolve_sample_indices(&path, &["nope"])
            .expect_err("resolve_sample_indices must reject an unknown sample name");

        assert_eq!(format!("{new_err}"), format!("{resolve_err}"));
    }

    #[test]
    fn zero_htslib_threads_opens_without_a_decode_pool() {
        // rust-htslib's set_threads asserts n_threads > 0 (bcf/mod.rs:171), so 0 must mean
        // "skip the call", not "pass 0". from_vcf_list holds N files open per contig, so a
        // per-file thread is N threads per contig -- the arena driver behind #120.
        let dir = tempfile::tempdir().unwrap();
        let path = write_one_sample_vcf(dir.path(), "s0", &[(100u32, "A", "T", "1/1")]);
        let src = VcfRecordSource::new(
            &path,
            "1",
            &["s0"],
            0,
            2,
            &[],
            Vec::new(),
            crate::svar2_view::OverlapMode::Pos,
        );
        assert!(
            src.is_ok(),
            "htslib_threads = 0 must open cleanly: {:?}",
            src.err()
        );
    }

    #[test]
    fn shard_planner_covers_owned_ranges_with_padded_fetches() {
        let shards = plan_vcf_shards(&[(0, 12)], "chr1", 3, 3).unwrap();
        assert_eq!(
            shards
                .iter()
                .map(|s| (s.own_start, s.own_end, s.ordinal))
                .collect::<Vec<_>>(),
            vec![(0, 4, 0), (4, 8, 1), (8, 12, 2)]
        );
        assert_eq!(shards[0].fetch_start, 0);
        assert!(shards[0].fetch_end >= shards[1].own_start);
        assert!(shards[1].fetch_start <= shards[0].own_end);
        assert!(shards[1].fetch_end >= shards[2].own_start);
    }

    #[test]
    fn shard_planner_coalesces_overlapping_regions_before_split() {
        let shards = plan_vcf_shards(&[(8, 12), (0, 5), (4, 9)], "chr1", 4, 20).unwrap();
        assert_eq!(shards.len(), 1);
        assert_eq!((shards[0].own_start, shards[0].own_end), (0, 12));
    }

    #[test]
    fn shard_planner_treats_max_shards_as_an_upper_bound() {
        let shards = plan_vcf_shards(&[(0, 100)], "chr1", 4, 1).unwrap();
        assert_eq!(shards.len(), 4);
        assert!(shards.len() <= 4);
        assert_eq!(
            shards
                .iter()
                .map(|s| (s.own_start, s.own_end))
                .collect::<Vec<_>>(),
            vec![(0, 25), (25, 50), (50, 75), (75, 100)]
        );
    }

    // ---- fast GT decode vs htslib (differential) -------------------------

    /// xorshift64: deterministic fixtures without a rand dependency.
    fn rng(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Text VCF body: `n` samples, records of assorted shapes. `weird` mixes in
    /// calls the fast scanner must refuse (haploid, triploid, multi-digit).
    fn fixture_lines(n: usize, n_rec: usize, weird_every: usize, seed: u64) -> Vec<String> {
        let mut st = seed;
        let alt_sets = [
            "T",
            "T,G",
            "T,G,C",
            ".",
            "<DEL>",
            "*,T",
            "AC",
            "C,G,T,AC,AG,AT,CA,CG,CT,GA,GT", // 11 alts -> two-digit allele 10/11
        ];
        let calls = [
            "0|0", "0|0", "0|0", "0|0", "0|0", "0|1", "1|0", "1|1", "0/1", "1/0", "1/1", "./.",
            ".|.", "0|.", ".|1", "./1", "1|2", "2|1", "2/2", "1/2",
        ];
        let mut out = Vec::new();
        let mut pos = 100u32;
        for r in 0..n_rec {
            pos += (rng(&mut st) % 4) as u32; // 0 => duplicate POS
            let alt = alt_sets[(rng(&mut st) % alt_sets.len() as u64) as usize];
            let n_alt = if alt == "." {
                0
            } else {
                alt.split(',').count()
            };
            let reference = if r % 7 == 3 { "acgt" } else { "ACGT" };
            let sparsity = 1 + (rng(&mut st) % 4) as usize; // 1 = dense row
            let mut row = Vec::with_capacity(n);
            for _ in 0..n {
                let c = if rng(&mut st).is_multiple_of(sparsity as u64 * 6) {
                    calls[(rng(&mut st) % calls.len() as u64) as usize]
                } else {
                    "0|0"
                };
                // keep allele indices inside this record's ALT count
                let c = if n_alt == 0 {
                    "0|0"
                } else if n_alt == 1 && c.contains('2') {
                    "1|1"
                } else {
                    c
                };
                row.push(c.to_string());
            }
            if n_alt >= 11 {
                let k = (rng(&mut st) % n as u64) as usize;
                row[k] = "10|11".replace('|', if r % 2 == 0 { "|" } else { "/" });
            }
            if weird_every != 0 && r % weird_every == weird_every - 1 {
                let k = (rng(&mut st) % n as u64) as usize;
                row[k] = ["1", "0|1|1", ".", "0"][r % 4].to_string();
            }
            out.push(format!(
                "1\t{pos}\t.\t{reference}\t{alt}\t.\t.\t.\tGT\t{}",
                row.join("\t")
            ));
        }
        out
    }

    fn write_text_vcf(
        dir: &std::path::Path,
        name: &str,
        samples: &[String],
        lines: &[String],
        format_col: &str,
    ) -> String {
        use std::io::Write;
        let path = dir.join(name);
        let mut w = rust_htslib::bgzf::Writer::from_path(&path).expect("bgzf writer");
        writeln!(w, "##fileformat=VCFv4.2").unwrap();
        writeln!(w, "##contig=<ID=1,length=100000>").unwrap();
        writeln!(
            w,
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">"
        )
        .unwrap();
        writeln!(
            w,
            "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">"
        )
        .unwrap();
        writeln!(
            w,
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{}",
            samples.join("\t")
        )
        .unwrap();
        for l in lines {
            writeln!(w, "{}", l.replace("\tGT\t", &format!("\t{format_col}\t"))).unwrap();
        }
        drop(w);
        rust_htslib::bcf::index::build(&path, None, 0, rust_htslib::bcf::index::Type::Tbx)
            .expect("tabix index");
        path.to_str().unwrap().to_string()
    }

    /// Re-encode a text VCF as BCF (same header/records, int8 GT).
    fn text_to_bcf(dir: &std::path::Path, vcf: &str) -> String {
        use rust_htslib::bcf::Read;
        let path = dir.join("fixture.bcf");
        let mut r = rust_htslib::bcf::Reader::from_path(vcf).unwrap();
        let header = Header::from_template(r.header());
        let mut w = Writer::from_path(&path, &header, false, Format::Bcf).unwrap();
        for rec in r.records() {
            let mut rec = rec.unwrap();
            w.translate(&mut rec);
            w.write(&rec).unwrap();
        }
        drop(w);
        rust_htslib::bcf::index::build(&path, None, 0, rust_htslib::bcf::index::Type::Csi(14))
            .unwrap();
        path.to_str().unwrap().to_string()
    }

    /// `(pos, ref, alts, non-ref calls, format)` for every record plus the phase
    /// flags -- the representation-independent view of a `RawRecord` stream.
    type View = (
        Vec<(u32, Vec<u8>, Vec<Vec<u8>>, Vec<(u32, i32)>)>,
        PhaseFlags,
    );

    fn drain_view(mut src: VcfRecordSource) -> View {
        let mut recs = Vec::new();
        while let Some(r) = src.next_record().expect("next_record") {
            assert!(r.info_raw.is_empty());
            recs.push((
                r.pos,
                r.reference.clone(),
                r.alts.clone(),
                r.calls.iter_non_ref().collect(),
            ));
        }
        FAST_SEEN.with(|c| c.set(src.fast_records));
        (recs, src.phase_flags())
    }

    thread_local! {
        /// `fast_records` of the source most recently drained by `drain_view`.
        static FAST_SEEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    fn open_decode(
        path: &str,
        idx: &[usize],
        fields: &[FieldSpec],
        regions: &[(u32, u32)],
        overlap: OverlapMode,
        decode: GtDecode,
    ) -> VcfRecordSource {
        VcfRecordSource::with_sample_indices_decode(
            path,
            "1",
            idx.to_vec(),
            0,
            2,
            fields,
            regions.to_vec(),
            overlap,
            decode,
        )
        .expect("open")
    }

    fn assert_fast_matches_htslib(path: &str, n_header: usize, expect_text_fast: bool) {
        let ident: Vec<usize> = (0..n_header).collect();
        let reversed: Vec<usize> = (0..n_header).rev().collect();
        let subset: Vec<usize> = (0..n_header).filter(|i| i % 3 != 1).rev().collect();
        let dup: Vec<usize> = vec![n_header - 1, 0, 0, n_header / 2];
        let region_sets: [&[(u32, u32)]; 4] =
            [&[], &[(130, 400)], &[(105, 140), (300, 330)], &[(0, 90)]];
        for idx in [&ident, &reversed, &subset, &dup] {
            for regions in region_sets {
                for overlap in [OverlapMode::Pos, OverlapMode::Record, OverlapMode::Variant] {
                    let fast = open_decode(path, idx, &[], regions, overlap, GtDecode::Auto);
                    assert_eq!(
                        matches!(fast.backend, Backend::Text(_)),
                        expect_text_fast,
                        "backend selection"
                    );
                    let slow = open_decode(path, idx, &[], regions, overlap, GtDecode::ForceHtslib);
                    assert!(matches!(slow.backend, Backend::Htslib(_)));
                    let a = drain_view(fast);
                    let fast_n = FAST_SEEN.with(|c| c.get());
                    let b = drain_view(slow);
                    assert_eq!(FAST_SEEN.with(|c| c.get()), 0, "forced htslib never scans");
                    if regions.is_empty() && overlap == OverlapMode::Pos {
                        assert!(fast_n > 20, "fast route served only {fast_n} records");
                    }
                    assert!(
                        !b.0.is_empty() || regions == [(0, 90)],
                        "fixture yields records"
                    );
                    assert_eq!(a, b, "idx={idx:?} regions={regions:?} overlap={overlap:?}");
                }
            }
        }
    }

    fn samples(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("s{i}")).collect()
    }

    #[test]
    fn fast_text_gt_matches_htslib() {
        let dir = tempfile::tempdir().unwrap();
        let n = 83; // > 16-sample blocks, ragged tail
        let lines = fixture_lines(n, 120, 5, 0x9E37_79B9);
        let path = write_text_vcf(dir.path(), "a.vcf.gz", &samples(n), &lines, "GT");
        assert_fast_matches_htslib(&path, n, true);
    }

    #[test]
    fn fast_text_gt_matches_htslib_on_tiny_cohorts() {
        let dir = tempfile::tempdir().unwrap();
        for n in [1usize, 2, 15, 16, 17, 33] {
            let lines = fixture_lines(n, 40, 0, n as u64 + 1);
            let path = write_text_vcf(
                dir.path(),
                &format!("t{n}.vcf.gz"),
                &samples(n),
                &lines,
                "GT",
            );
            let ident: Vec<usize> = (0..n).collect();
            let a = drain_view(open_decode(
                &path,
                &ident,
                &[],
                &[],
                OverlapMode::Pos,
                GtDecode::Auto,
            ));
            let b = drain_view(open_decode(
                &path,
                &ident,
                &[],
                &[],
                OverlapMode::Pos,
                GtDecode::ForceHtslib,
            ));
            assert_eq!(a, b, "n={n}");
        }
    }

    #[test]
    fn fast_bcf_gt_matches_htslib() {
        let dir = tempfile::tempdir().unwrap();
        let n = 83;
        // No weird (haploid/triploid) calls: BCF would widen the record to
        // the max ploidy and leave the int8 diploid fast route.
        let lines = fixture_lines(n, 120, 0, 0xBEEF);
        let vcf = write_text_vcf(dir.path(), "b.vcf.gz", &samples(n), &lines, "GT");
        let bcf = text_to_bcf(dir.path(), &vcf);
        assert_fast_matches_htslib(&bcf, n, false);
    }

    #[test]
    fn fast_bcf_gt_matches_htslib_with_irregular_records() {
        let dir = tempfile::tempdir().unwrap();
        let n = 40;
        let lines = fixture_lines(n, 90, 4, 0xF00D);
        let vcf = write_text_vcf(dir.path(), "c.vcf.gz", &samples(n), &lines, "GT");
        let bcf = text_to_bcf(dir.path(), &vcf);
        assert_fast_matches_htslib(&bcf, n, false);
    }

    // Subfields after GT, or a GT column the scanner cannot take, must still
    // decode identically (per-record htslib fallback behind the raw reader).
    #[test]
    fn text_fallback_for_extra_subfields_matches_htslib() {
        let dir = tempfile::tempdir().unwrap();
        let n = 30;
        let lines: Vec<String> = fixture_lines(n, 30, 0, 7)
            .into_iter()
            .map(|l| {
                // "0|1" -> "0|1:7" on every sample column
                let (head, cols) = l.split_once("\tGT\t").unwrap();
                let cols: Vec<String> = cols.split('\t').map(|c| format!("{c}:7")).collect();
                format!("{head}\tGT:DP\t{}", cols.join("\t"))
            })
            .collect();
        let path = write_text_vcf(dir.path(), "d.vcf.gz", &samples(n), &lines, "GT:DP");
        let ident: Vec<usize> = (0..n).collect();
        let a = drain_view(open_decode(
            &path,
            &ident,
            &[],
            &[],
            OverlapMode::Pos,
            GtDecode::Auto,
        ));
        let b = drain_view(open_decode(
            &path,
            &ident,
            &[],
            &[],
            OverlapMode::Pos,
            GtDecode::ForceHtslib,
        ));
        assert_eq!(a, b);
        assert!(!a.0.is_empty());
    }

    // Requested INFO/FORMAT fields keep the htslib route entirely.
    #[test]
    fn requested_fields_stay_on_htslib_backend() {
        let dir = tempfile::tempdir().unwrap();
        let n = 5;
        let lines = fixture_lines(n, 5, 0, 3);
        let path = write_text_vcf(dir.path(), "e.vcf.gz", &samples(n), &lines, "GT");
        let spec = FieldSpec {
            name: "DP".into(),
            category: FieldCategory::Format,
            htype: HtslibType::Int,
            dtype: crate::field::StorageDtype::Auto,
            default: None,
        };
        let src = open_decode(
            &path,
            &(0..n).collect::<Vec<_>>(),
            &[spec],
            &[],
            OverlapMode::Pos,
            GtDecode::Auto,
        );
        assert!(matches!(src.backend, Backend::Htslib(_)));
    }

    // MUST match tests/test_contig_resolver_parity.py::PARITY_CASES verbatim.
    #[test]
    fn resolve_contig_name_parity() {
        let cases: &[(&[&str], &str, Option<&str>)] = &[
            (&["chr1", "chr2", "chrM"], "1", Some("chr1")),
            (&["chr1", "chr2", "chrM"], "chr1", Some("chr1")),
            (&["1", "2", "MT"], "chr1", Some("1")),
            (&["1", "2", "MT"], "1", Some("1")),
            (&["chr1", "chrM"], "MT", Some("chrM")),
            (&["chr1", "chrM"], "chrMT", Some("chrM")),
            (&["1", "MT"], "chrM", Some("MT")),
            (&["chr1", "chr2"], "chrZ", None),
            (&["chr1", "chr2"], "MT", None),
        ];
        for (contigs, query, expected) in cases {
            let owned: Vec<String> = contigs.iter().map(|s| s.to_string()).collect();
            assert_eq!(
                super::resolve_contig_name(&owned, query).as_deref(),
                *expected,
                "query {query:?} against {contigs:?}"
            );
        }
    }
}
