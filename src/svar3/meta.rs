//! SVAR3 `meta.json` schema (globals decisions 3, 4). One type, [`Meta3`],
//! used by the writer and by the reader, so GVL can open a store without
//! Python.
//!
//! `meta.json` is the commit point: [`Meta3::commit`] writes
//! `meta.json.tmp`, fsyncs it, renames it over `meta.json`, then fsyncs the
//! store directory. A reader that sees a `meta.json` sees a complete store,
//! clamped to `committed`. (SVAR2's `crate::meta::write_meta` is a plain
//! `fs::write` and is deliberately not reused.)
//!
//! # Format evolution (spec §6.1)
//!
//! `format_version` is the major version: a reader refuses any other value
//! ([`Meta3::load`]). Everything added within major 3 is named by a
//! *feature* in `features`: `required` features change how existing bytes
//! must be read (a reader that does not know one refuses the store, naming
//! it), `optional` features only add data an old reader can ignore (a new
//! file with its own `committed` key, an optional chunk flag or trailing
//! section). `format_minor` is informational: the writer's format revision,
//! bumped with each new feature; readers never gate on it. A writer
//! (append) refuses a store with any feature it does not know, required or
//! optional ([`Meta3::check_writable`]): it cannot keep data it does not
//! understand consistent with what it adds. A `meta.json` without
//! `format_minor` / `features` is minor 0 with no features. Unknown JSON
//! keys are ignored on read (and dropped by a rewrite, which only a writer
//! that passed `check_writable` does), so every new key must come with a
//! feature name.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};

use crate::field_finalize::ResolvedField;

use super::layout;

/// The major format version: readers refuse any other.
pub const FORMAT_VERSION: u32 = 3;
/// The format revision this writer produces (`meta.format_minor`): the
/// newest feature a fresh store of this build may declare (1 =
/// `chunk_checksum`, 2 = `site_ids_map`, 3 = `phasing`, 4 =
/// `cold_chunks`, 5 = `hap_dict`). Informational only: features
/// gate readers. Minor 0 is a store written before features existed; an
/// append keeps a store's minor, so a minor-0 store appended by this build
/// declares `site_ids_map`.
pub const FORMAT_MINOR: u32 = 5;

/// Optional feature: `chunk_crc32.bin` holds a CRC-32 of every chunk
/// ([`super::layout`]); stores without it read the same, unverified.
/// A tool that copies, concatenates, subsets or rewrites a store calls
/// [`Meta3::check_writable`], then carries (copied chunks) or recomputes
/// (re-laid-out chunks) the `chunk_crc32.bin` row of every chunk-index row
/// it writes, with a matching `committed[c].chunk_crc32`; otherwise it drops
/// this feature (and the key) from the output.
pub const FEATURE_CHUNK_CHECKSUM: &str = "chunk_checksum";
/// Optional feature: the store keeps a site-id map
/// (`{contig}/site_ids/{n}.bin`, [`super::site_ids`]) for its committed
/// callset count `n` whenever `n > 1`. Every new store declares it (a
/// single-callset store has no map yet: declaring it means a build that
/// does not know the map refuses to append, rather than making a
/// multi-callset store without one); an append writes the map for its new
/// count and declares it. Readers use the map only on a store that declares
/// it: on a multi-callset store without it, id queries fail ("re-convert")
/// and every other read works. A tool that copies, concatenates, subsets or
/// rewrites a store calls [`Meta3::check_writable`], then either writes the
/// output's `site_ids/{n}.bin` for its callset count and site lists (a
/// byte copy is valid only when callsets and their site lists are copied
/// unchanged), or drops this feature and writes no map.
pub const FEATURE_SITE_IDS_MAP: &str = "site_ids_map";
/// Required feature: some chunk is stored cold (`chunk_codec.bin` names a
/// non-zero codec, [`super::cold`]) or some `sites.bin.zst` exists. Declared
/// iff so; older readers refuse the store by name.
pub const FEATURE_COLD_CHUNKS: &str = "cold_chunks";
/// Required feature: some chunk stores its site-major data as a haplotype
/// dictionary (spec 6), hot or inside a cold H chunk. Declared iff some
/// chunk sets the flag; older readers refuse the store by name.
pub const FEATURE_HAP_DICT: &str = "hap_dict";

/// Optional feature: `meta.json` carries `phasing` ([`Phasing`], spec 5.5).
/// Only metadata: no store file changes, so a reader that ignores it reads
/// every byte the same. A writer that does not know it refuses to append
/// (it would drop the key). Every new store declares it; an append from this
/// build declares it on a store that predates it (whose `phasing` reads as
/// `unknown`). A tool that copies or concatenates stores sets `phasing` with
/// [`Phasing::combine`] and declares it.
pub const FEATURE_PHASING: &str = "phasing";
/// Required features this build reads.
pub const KNOWN_REQUIRED: &[&str] = &[FEATURE_COLD_CHUNKS, FEATURE_HAP_DICT];
/// Optional features this build reads and writes.
pub const KNOWN_OPTIONAL: &[&str] = &[
    FEATURE_CHUNK_CHECKSUM,
    FEATURE_SITE_IDS_MAP,
    FEATURE_PHASING,
];

/// `meta.features`: format features the store uses, by name (module doc,
/// "Format evolution").
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Features {
    /// Readers that do not know one of these must refuse the store.
    #[serde(default)]
    pub required: Vec<String>,
    /// Readers that do not know one of these ignore it.
    #[serde(default)]
    pub optional: Vec<String>,
}

impl Features {
    /// Whether the store uses feature `name` (either kind).
    pub fn has(&self, name: &str) -> bool {
        self.required
            .iter()
            .chain(&self.optional)
            .any(|f| f == name)
    }

    /// Required features this build does not know.
    pub fn unknown_required(&self) -> Vec<&str> {
        unknown(&self.required, KNOWN_REQUIRED)
    }

    /// Features of either kind this build does not know.
    pub fn unknown_any(&self) -> Vec<&str> {
        let mut v = self.unknown_required();
        v.extend(unknown(&self.optional, KNOWN_OPTIONAL));
        v
    }
}

fn unknown<'a>(names: &'a [String], known: &[&str]) -> Vec<&'a str> {
    names
        .iter()
        .map(String::as_str)
        .filter(|n| !known.contains(n))
        .collect()
}

/// Whether the store's missing calls are known (spec §5.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Missingness {
    /// VCF, VCF list and PGEN sources: no-calls are recorded per chunk.
    Recorded,
    /// SVAR1/SVAR2 sources: no-calls were never recorded.
    Unknown,
}

/// Whether the store's calls were phased in their source (spec §5.5).
///
/// Judged from heterozygous, fully-called, diploid calls only: homozygous
/// phase is meaningless (PGEN stores phase for hets only) and missing-allele
/// or haploid calls carry none. A store with no such call (all hom, or not
/// diploid) is `Unknown`, not `Phased`: nothing was observed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Phasing {
    /// Every het call was phased.
    Phased,
    /// No het call was phased.
    Unphased,
    /// Some het calls were phased and some were not.
    Mixed,
    /// Not known: SVAR1/SVAR2 sources, no het calls, or a store written
    /// before `phasing` existed (the default when the key is absent).
    #[default]
    Unknown,
}

impl Phasing {
    /// Status of a source whose het calls showed `flags`.
    pub fn from_flags(flags: crate::record_source::PhaseFlags) -> Self {
        match (flags.phased, flags.unphased) {
            (true, true) => Self::Mixed,
            (true, false) => Self::Phased,
            (false, true) => Self::Unphased,
            (false, false) => Self::Unknown,
        }
    }

    /// Status of data made of two parts with statuses `self` and `other`:
    /// `Unknown` if either is, `self` if they agree, else `Mixed`.
    pub fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (a, b) if a == b => a,
            _ => Self::Mixed,
        }
    }
}

/// One haplotype block (spec §5.1), in block order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockMeta {
    /// Index into `Meta3::callsets` of the callset that wrote this block.
    pub callset: u32,
    /// Haplotypes in the block (`block_size`, or fewer for a callset's last
    /// block).
    pub n_haps: u32,
}

/// One callset (spec §5.2): the blocks one conversion or append wrote.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallsetMeta {
    pub first_block: u32,
    pub n_blocks: u32,
    /// Source paths the callset was converted from.
    pub sources: Vec<String>,
}

/// Committed byte length of every append-only file of one contig (decision
/// 3). Readers clamp to these; an append first truncates to them. Serialized
/// with each file's path relative to the contig dir as its key.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommittedLens {
    #[serde(rename = "chunks.bin")]
    pub chunks: u64,
    #[serde(rename = "chunk_offset.bin")]
    pub chunk_offset: u64,
    #[serde(rename = "chunk_len.bin")]
    pub chunk_len: u64,
    /// `chunk_crc32.bin`: present iff the store has the `chunk_checksum`
    /// feature.
    #[serde(
        rename = "chunk_crc32.bin",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub chunk_crc32: Option<u64>,
    #[serde(rename = "block_ntiles.bin")]
    pub block_ntiles: u64,
    /// `None` when the store has no `ilen_prefix.bin` (decision 2, Task 14).
    #[serde(
        rename = "ilen_prefix.bin",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub ilen_prefix: Option<u64>,
    /// `ilen_prefix_dir.bin`: present iff `ilen_prefix` is (a store with
    /// `ilen_prefix.bin` but no directory is a pre-release raw-i32 store).
    #[serde(
        rename = "ilen_prefix_dir.bin",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub ilen_prefix_dir: Option<u64>,
    #[serde(rename = "indel/long_alleles.bin")]
    pub long_alleles: u64,
    #[serde(rename = "indel/long_allele_offsets.bin")]
    pub long_allele_offsets: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Meta3 {
    /// Always [`FORMAT_VERSION`] (the major version).
    pub format_version: u32,
    /// The writer's format revision ([`FORMAT_MINOR`] for a new store);
    /// informational, never checked. 0 when absent.
    #[serde(default)]
    pub format_minor: u32,
    /// Format features the store uses (module doc). Empty when absent.
    #[serde(default)]
    pub features: Features,
    /// Sample names in block order.
    pub samples: Vec<String>,
    pub ploidy: u32,
    /// Contigs present in the store, in conversion order.
    pub contigs: Vec<String>,
    pub tile_size: u32,
    /// Haplotypes per block.
    pub block_size: u32,
    pub missingness: Missingness,
    /// Phase status of the source calls (feature [`FEATURE_PHASING`]);
    /// `unknown` when absent.
    #[serde(default)]
    pub phasing: Phasing,
    /// The store has `ilen_prefix.bin` on every contig (spec §5.6; layout in
    /// [`super::layout`]). Fixed at creation: appends write rows for their
    /// blocks iff this is set.
    #[serde(default)]
    pub ilen_prefix: bool,
    /// INFO/FORMAT fields. Always empty until Task 10.
    pub fields: Vec<ResolvedField>,
    pub blocks: Vec<BlockMeta>,
    pub callsets: Vec<CallsetMeta>,
    pub committed: BTreeMap<String, CommittedLens>,
}

/// Number of [`Meta3::load`] calls in this process (test hook: the Python
/// layer asserts one parse per `SparseVar3` open).
static LOADS: AtomicUsize = AtomicUsize::new(0);

/// See [`LOADS`].
pub fn load_count() -> usize {
    LOADS.load(Ordering::Relaxed)
}

impl Meta3 {
    /// An empty store description: no samples, blocks, callsets or contigs.
    pub fn new(ploidy: u32, tile_size: u32, block_size: u32, missingness: Missingness) -> Self {
        Self {
            format_version: FORMAT_VERSION,
            format_minor: FORMAT_MINOR,
            features: Features {
                required: Vec::new(),
                optional: vec![
                    FEATURE_CHUNK_CHECKSUM.into(),
                    FEATURE_SITE_IDS_MAP.into(),
                    FEATURE_PHASING.into(),
                ],
            },
            samples: Vec::new(),
            ploidy,
            contigs: Vec::new(),
            tile_size,
            block_size,
            missingness,
            phasing: Phasing::Unknown,
            ilen_prefix: false,
            fields: Vec::new(),
            blocks: Vec::new(),
            callsets: Vec::new(),
            committed: BTreeMap::new(),
        }
    }

    /// Read `store/meta.json`. Errors with `InvalidData` on a parse failure,
    /// a `format_version` other than 3, or a required feature this build
    /// does not know (the error names it). Unknown optional features are
    /// ignored.
    pub fn load(store: &Path) -> io::Result<Self> {
        let bytes = fs::read(layout::meta_json(store))?;
        LOADS.fetch_add(1, Ordering::Relaxed);
        // One full parse. Only if it fails, or names another major, is the
        // (cheap) major probe run, so a store of another major gets this
        // message, not a schema error.
        let parsed = serde_json::from_slice::<Meta3>(&bytes);
        if parsed
            .as_ref()
            .map_or(true, |m| m.format_version != FORMAT_VERSION)
        {
            #[derive(Deserialize)]
            struct Major {
                format_version: Option<u32>,
            }
            let major: Major = serde_json::from_slice(&bytes)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if major.format_version != Some(FORMAT_VERSION) {
                let v = major
                    .format_version
                    .map_or_else(|| "missing".to_string(), |v| v.to_string());
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "meta.json format_version is {v}; this genoray reads SVAR3 \
                         format_version {FORMAT_VERSION} only (re-convert the store with this \
                         genoray, or read it with the genoray that wrote it)"
                    ),
                ));
            }
        }
        let meta = parsed.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let unknown = meta.features.unknown_required();
        if !unknown.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "this SVAR3 store requires format feature(s) {unknown:?} (format_minor {}), \
                     which this genoray does not support; upgrade genoray to read it",
                    meta.format_minor
                ),
            ));
        }
        if meta.tile_size == 0 || meta.block_size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "meta.json tile_size ({}) and block_size ({}) must be positive",
                    meta.tile_size, meta.block_size
                ),
            ));
        }
        Ok(meta)
    }

    /// Error unless this build can write into the store: every feature,
    /// required or optional, must be known (a writer cannot keep data it
    /// does not understand consistent with what it appends).
    pub fn check_writable(&self) -> io::Result<()> {
        let unknown = self.features.unknown_any();
        if unknown.is_empty() {
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "cannot write into this SVAR3 store: it uses format feature(s) {unknown:?} \
                 (format_minor {}) that this genoray does not know, and a writer cannot keep \
                 them consistent with what it adds; upgrade genoray to append to it",
                self.format_minor
            ),
        ))
    }

    /// Whether the store has per-chunk checksums (`chunk_crc32.bin`).
    pub fn has_chunk_checksum(&self) -> bool {
        self.features.has(FEATURE_CHUNK_CHECKSUM)
    }

    /// Whether the store keeps a site-id map per multi-callset contig
    /// ([`FEATURE_SITE_IDS_MAP`]).
    pub fn has_site_ids_map(&self) -> bool {
        self.features.has(FEATURE_SITE_IDS_MAP)
    }

    /// Declare [`FEATURE_SITE_IDS_MAP`] (an append that wrote the maps).
    pub fn declare_site_ids_map(&mut self) {
        if !self.has_site_ids_map() {
            self.features.optional.push(FEATURE_SITE_IDS_MAP.into());
        }
    }

    /// Declare [`FEATURE_PHASING`] (a writer that set `phasing`).
    pub fn declare_phasing(&mut self) {
        if !self.features.has(FEATURE_PHASING) {
            self.features.optional.push(FEATURE_PHASING.into());
        }
    }

    /// Whether [`FEATURE_COLD_CHUNKS`] is declared.
    pub fn has_cold_chunks(&self) -> bool {
        self.features
            .required
            .iter()
            .any(|f| f == FEATURE_COLD_CHUNKS)
    }

    /// Declare [`FEATURE_COLD_CHUNKS`] (a tool that wrote a cold chunk or
    /// site list) and raise `format_minor` to 4. Idempotent.
    pub fn declare_cold_chunks(&mut self) {
        if !self.has_cold_chunks() {
            self.features.required.push(FEATURE_COLD_CHUNKS.into());
        }
        self.format_minor = self.format_minor.max(4);
    }

    /// Whether [`FEATURE_HAP_DICT`] is declared.
    pub fn has_hap_dict(&self) -> bool {
        self.features.required.iter().any(|f| f == FEATURE_HAP_DICT)
    }

    /// Declare [`FEATURE_HAP_DICT`] (a tool that wrote a dictionary chunk)
    /// and raise `format_minor` to 5. Idempotent.
    pub fn declare_hap_dict(&mut self) {
        if !self.has_hap_dict() {
            self.features.required.push(FEATURE_HAP_DICT.into());
        }
        self.format_minor = self.format_minor.max(5);
    }

    /// Drop [`FEATURE_COLD_CHUNKS`] (a tool that rewrote every chunk and site
    /// list hot). Idempotent.
    pub fn remove_cold_chunks(&mut self) {
        self.features.required.retain(|f| f != FEATURE_COLD_CHUNKS);
    }

    /// Drop [`FEATURE_HAP_DICT`] (a tool that rewrote every chunk without a
    /// dictionary). Idempotent.
    pub fn remove_hap_dict(&mut self) {
        self.features.required.retain(|f| f != FEATURE_HAP_DICT);
    }

    /// Atomically write `store/meta.json`: `meta.json.tmp`, fsync, rename
    /// over `meta.json`, fsync the store directory.
    pub fn commit(&self, store: &Path) -> io::Result<()> {
        let bytes = serde_json::to_vec_pretty(self).map_err(io::Error::other)?;
        let tmp = layout::meta_json_tmp(store);
        {
            let mut f = File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, layout::meta_json(store))?;
        sync_dir(store)
    }
}

/// fsync a directory so a rename (or a file creation) in it is durable.
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{FieldCategory, StorageDtype};
    use serde_json::{Value, json};

    fn sample_meta() -> Meta3 {
        let mut m = Meta3::new(2, 16, 2, Missingness::Recorded);
        m.samples = vec!["a".into(), "b".into()];
        m.contigs = vec!["chr1".into()];
        m.blocks = vec![
            BlockMeta {
                callset: 0,
                n_haps: 2,
            },
            BlockMeta {
                callset: 0,
                n_haps: 2,
            },
        ];
        m.callsets = vec![CallsetMeta {
            first_block: 0,
            n_blocks: 2,
            sources: vec!["x.vcf.gz".into()],
        }];
        m.committed.insert(
            "chr1".into(),
            CommittedLens {
                chunks: 160,
                chunk_offset: 32,
                chunk_len: 16,
                chunk_crc32: Some(16),
                block_ntiles: 8,
                ilen_prefix: None,
                ilen_prefix_dir: None,
                long_alleles: 0,
                long_allele_offsets: 8,
            },
        );
        m
    }

    #[test]
    fn declare_cold_chunks_is_idempotent() {
        let mut m = sample_meta();
        m.format_minor = 0;
        m.declare_cold_chunks();
        m.declare_cold_chunks();
        assert_eq!(m.features.required, vec![FEATURE_COLD_CHUNKS.to_string()]);
        assert_eq!(m.format_minor, 4);
        assert!(m.has_cold_chunks());
        assert!(m.features.unknown_required().is_empty());
    }

    #[test]
    fn declare_hap_dict_is_idempotent() {
        let mut m = sample_meta();
        m.format_minor = 0;
        m.declare_hap_dict();
        m.declare_hap_dict();
        assert_eq!(m.features.required, vec![FEATURE_HAP_DICT.to_string()]);
        assert_eq!(m.format_minor, 5);
        assert!(m.has_hap_dict());
        assert!(m.features.unknown_required().is_empty());
    }

    #[test]
    fn phasing_from_flags_and_combine() {
        use crate::record_source::PhaseFlags;
        let f = |phased, unphased| Phasing::from_flags(PhaseFlags { phased, unphased });
        assert_eq!(f(true, false), Phasing::Phased);
        assert_eq!(f(false, true), Phasing::Unphased);
        assert_eq!(f(true, true), Phasing::Mixed);
        // No het call observed: not safe to call it phased.
        assert_eq!(f(false, false), Phasing::Unknown);

        use Phasing::*;
        for a in [Phased, Unphased, Mixed, Unknown] {
            assert_eq!(a.combine(Unknown), Unknown);
            assert_eq!(Unknown.combine(a), Unknown);
            assert_eq!(a.combine(a), a, "equal statuses keep it");
        }
        assert_eq!(Phased.combine(Unphased), Mixed);
        assert_eq!(Unphased.combine(Phased), Mixed);
        assert_eq!(Phased.combine(Mixed), Mixed);
        assert_eq!(Mixed.combine(Unphased), Mixed);
    }

    #[test]
    fn phasing_absent_reads_unknown_and_roundtrips() {
        let tmp = tempfile::tempdir().unwrap();
        let mut m = sample_meta();
        m.phasing = Phasing::Mixed;
        m.commit(tmp.path()).unwrap();
        assert_eq!(Meta3::load(tmp.path()).unwrap().phasing, Phasing::Mixed);
        let mut v: Value =
            serde_json::from_slice(&fs::read(layout::meta_json(tmp.path())).unwrap()).unwrap();
        assert_eq!(v["phasing"], "mixed");
        v.as_object_mut().unwrap().remove("phasing");
        fs::write(
            layout::meta_json(tmp.path()),
            serde_json::to_vec(&v).unwrap(),
        )
        .unwrap();
        assert_eq!(Meta3::load(tmp.path()).unwrap().phasing, Phasing::Unknown);
        assert!(
            Meta3::new(2, 16, 2, Missingness::Recorded)
                .features
                .has(FEATURE_PHASING)
        );
    }

    #[test]
    fn commit_then_load_roundtrips() {
        let tmp = tempfile::tempdir().unwrap();
        let m = sample_meta();
        m.commit(tmp.path()).unwrap();
        assert!(!layout::meta_json_tmp(tmp.path()).exists());
        assert_eq!(Meta3::load(tmp.path()).unwrap(), m);

        // A second commit replaces the first.
        let mut m2 = m.clone();
        m2.contigs.push("chr2".into());
        m2.commit(tmp.path()).unwrap();
        assert_eq!(Meta3::load(tmp.path()).unwrap(), m2);
    }

    #[test]
    fn json_shape() {
        let mut m = sample_meta();
        m.fields.push(ResolvedField {
            name: "DS".into(),
            category: FieldCategory::Format,
            dtype: StorageDtype::F32,
            default: None,
        });
        let v: Value = serde_json::to_value(&m).unwrap();
        assert_eq!(v["format_version"], 3);
        assert_eq!(v["format_minor"], FORMAT_MINOR);
        assert_eq!(
            v["features"],
            json!({
                "required": [],
                "optional": ["chunk_checksum", "site_ids_map", "phasing"]
            })
        );
        assert_eq!(v["missingness"], "recorded");
        assert_eq!(v["phasing"], "unknown");
        assert_eq!(v["blocks"][1], json!({"callset": 0, "n_haps": 2}));
        assert_eq!(
            v["callsets"][0],
            json!({"first_block": 0, "n_blocks": 2, "sources": ["x.vcf.gz"]})
        );
        // Keys are paths relative to the contig dir; absent ilen_prefix is
        // omitted, not null.
        assert_eq!(
            v["committed"]["chr1"],
            json!({
                "chunks.bin": 160,
                "chunk_offset.bin": 32,
                "chunk_len.bin": 16,
                "chunk_crc32.bin": 16,
                "block_ntiles.bin": 8,
                "indel/long_alleles.bin": 0,
                "indel/long_allele_offsets.bin": 8,
            })
        );
        // Same field-entry spelling as SVAR2's meta.json.
        assert_eq!(
            v["fields"][0],
            json!({"name": "DS", "category": "format", "dtype": "f32", "default": null})
        );
        assert_eq!(
            serde_json::to_value(Missingness::Unknown).unwrap(),
            "unknown"
        );
    }

    #[test]
    fn field_enums_serialize_as_str() {
        use StorageDtype::*;
        for d in [Auto, Bool, I8, U8, I16, U16, I32, U32, F16, F32] {
            assert_eq!(serde_json::to_value(d).unwrap(), d.as_str());
        }
        for c in [FieldCategory::Info, FieldCategory::Format] {
            assert_eq!(serde_json::to_value(c).unwrap(), c.as_str());
        }
    }

    #[test]
    fn load_rejects_other_versions() {
        let tmp = tempfile::tempdir().unwrap();
        let mut m = sample_meta();
        m.format_version = 1;
        m.commit(tmp.path()).unwrap();
        let err = Meta3::load(tmp.path()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("format_version is 1"), "{err}");
        // A future major whose schema this build cannot parse still gets
        // the version message.
        fs::write(
            layout::meta_json(tmp.path()),
            br#"{"format_version": 4, "samples": 7}"#,
        )
        .unwrap();
        let err = Meta3::load(tmp.path()).unwrap_err();
        assert!(err.to_string().contains("format_version is 4"), "{err}");
    }

    /// Rewrite `meta.json` through a JSON edit.
    fn edit(store: &Path, f: impl FnOnce(&mut Value)) {
        let p = layout::meta_json(store);
        let mut v: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
        f(&mut v);
        fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
    }

    #[test]
    fn features_gate_reads_and_writes() {
        let tmp = tempfile::tempdir().unwrap();
        let m = sample_meta();
        m.commit(tmp.path()).unwrap();
        m.check_writable().unwrap();
        assert!(m.has_chunk_checksum());
        assert!(m.has_site_ids_map());

        // Unknown optional feature and the unknown keys of a future minor:
        // readable, but not writable.
        edit(tmp.path(), |v| {
            v["format_minor"] = json!(7);
            v["features"]["optional"] = json!(["chunk_checksum", "site_ids_map", "future_opt"]);
            v["future_key"] = json!({"x": 1});
            v["committed"]["chr1"]["future.bin"] = json!(64);
        });
        let got = Meta3::load(tmp.path()).unwrap();
        assert_eq!(got.format_minor, 7);
        assert!(got.has_chunk_checksum());
        let err = got.check_writable().unwrap_err();
        assert!(err.to_string().contains("future_opt"), "{err}");

        // Unknown required feature: refused, naming it.
        edit(tmp.path(), |v| {
            v["features"]["required"] = json!(["future_req"]);
        });
        let err = Meta3::load(tmp.path()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("future_req"), "{err}");
    }

    #[test]
    fn minor_zero_meta_without_features_loads() {
        let tmp = tempfile::tempdir().unwrap();
        sample_meta().commit(tmp.path()).unwrap();
        edit(tmp.path(), |v| {
            let o = v.as_object_mut().unwrap();
            o.remove("format_minor");
            o.remove("features");
            o["committed"]["chr1"]
                .as_object_mut()
                .unwrap()
                .remove("chunk_crc32.bin");
        });
        let m = Meta3::load(tmp.path()).unwrap();
        assert_eq!(m.format_minor, 0);
        assert_eq!(m.features, Features::default());
        assert!(!m.has_chunk_checksum());
        assert!(!m.has_site_ids_map());
        assert_eq!(m.committed["chr1"].chunk_crc32, None);
        m.check_writable().unwrap();
    }
}
