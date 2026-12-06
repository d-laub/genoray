//! SVAR3 `meta.json` schema (globals decisions 3, 4). One type, [`Meta3`],
//! used by the writer and by the reader, so GVL can open a store without
//! Python.
//!
//! `meta.json` is the commit point: [`Meta3::commit`] writes
//! `meta.json.tmp`, fsyncs it, renames it over `meta.json`, then fsyncs the
//! store directory. A reader that sees a `meta.json` sees a complete store,
//! clamped to `committed`. (SVAR2's `crate::meta::write_meta` is a plain
//! `fs::write` and is deliberately not reused.)

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::field_finalize::ResolvedField;

use super::layout;

pub const FORMAT_VERSION: u32 = 3;

/// Whether the store's missing calls are known (spec §5.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Missingness {
    /// VCF, VCF list and PGEN sources: no-calls are recorded per chunk.
    Recorded,
    /// SVAR1/SVAR2 sources: no-calls were never recorded.
    Unknown,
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
    /// Always [`FORMAT_VERSION`].
    pub format_version: u32,
    /// Sample names in block order.
    pub samples: Vec<String>,
    pub ploidy: u32,
    /// Contigs present in the store, in conversion order.
    pub contigs: Vec<String>,
    pub tile_size: u32,
    /// Haplotypes per block.
    pub block_size: u32,
    pub missingness: Missingness,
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

impl Meta3 {
    /// An empty store description: no samples, blocks, callsets or contigs.
    pub fn new(ploidy: u32, tile_size: u32, block_size: u32, missingness: Missingness) -> Self {
        Self {
            format_version: FORMAT_VERSION,
            samples: Vec::new(),
            ploidy,
            contigs: Vec::new(),
            tile_size,
            block_size,
            missingness,
            ilen_prefix: false,
            fields: Vec::new(),
            blocks: Vec::new(),
            callsets: Vec::new(),
            committed: BTreeMap::new(),
        }
    }

    /// Read `store/meta.json`. Errors with `InvalidData` on a parse failure
    /// or a `format_version` other than 3.
    pub fn load(store: &Path) -> io::Result<Self> {
        let bytes = fs::read(layout::meta_json(store))?;
        let meta: Meta3 = serde_json::from_slice(&bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if meta.format_version != FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "meta.json format_version {} is not an SVAR3 store (expected {FORMAT_VERSION})",
                    meta.format_version
                ),
            ));
        }
        Ok(meta)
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
        assert_eq!(v["missingness"], "recorded");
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
    }
}
