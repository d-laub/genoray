//! Single source of truth for the SVAR3 on-disk layout (spec §6, with globals
//! decisions 1, 2, 12 and ruling R4). Every path the SVAR3 writer and reader
//! touch is built here.
//!
//! ```text
//! store/
//! ├── meta.json                       # Meta3; written last (the commit point)
//! ├── .lock                           # empty; writers flock it (single writer)
//! └── {contig}/
//!     ├── chunks.bin                  # append-only; chunks back to back
//!     ├── chunk_offset.bin            # u64 LE, ragged block-major (decision 1)
//!     ├── chunk_len.bin               # u32 LE, parallel to chunk_offset.bin
//!     ├── chunk_codec.bin             # optional (feature cold_chunks): u8 codec per row (cold.rs)
//!     ├── chunk_crc32.bin             # optional (feature chunk_checksum): u32 LE, parallel
//!     ├── block_ntiles.bin            # u32 LE, one per block: its row count
//!     ├── ilen_prefix.bin             # optional, packed rows (decision 2; see below)
//!     ├── ilen_prefix_dir.bin         # optional, 16 B per ilen_prefix row
//!     ├── callsets/{i}/{snp,indel}/sites.bin      # compact (pos, key) list (decision 12; svar3::sitelist)
//!     ├── callsets/{i}/info/{name}.bin             # INFO: SNP rows then indel rows, resolved dtype
//!     ├── site_ids/{n}.bin            # multi-callset stores: site-id map for n callsets (svar3::site_ids; feature `site_ids_map`)
//!     └── indel/
//!         ├── long_alleles.bin        # LUT bytes, append-only
//!         └── long_allele_offsets.bin # u64 LE, append-only (ruling R4)
//! ```
//!
//! # Chunk index contract (decision 1; read by Task 7)
//!
//! `chunk_offset.bin` / `chunk_len.bin` hold, for block 0 then block 1 ...,
//! `block_ntiles[b]` rows each, row `t` being tile `t` of that block. The row
//! of `(b, t)` is therefore `sum(block_ntiles[..b]) + t`.
//!
//! - `chunk_len == 0` is an **empty chunk**: no site in the tile has a carrier
//!   or a missing call in the block. No bytes are written for it; its offset
//!   is the end of `chunks.bin` at the time it was recorded (so offsets are
//!   non-decreasing in write order), and readers must not parse it.
//! - A tile `t >= block_ntiles[b]` is also an empty chunk.
//! - A non-empty chunk is `chunks.bin[offset .. offset + len]`, parsed with
//!   `svar3::chunk::ChunkView::parse`. In a hot-only store, offsets and lengths are
//!   multiples of 8; in a cold store (`chunk_codec.bin`) they are arbitrary
//!   byte offsets and lengths of the stored (encoded) bytes.
//!
//! `chunk_crc32.bin` (present iff `meta.features` has `chunk_checksum`)
//! holds, parallel to `chunk_len.bin`, the CRC-32 (IEEE 802.3 polynomial,
//! as zlib's `crc32`; computed with `crc32fast`) of each chunk's bytes,
//! 0 for an empty chunk. It is part of the index, not of the chunk, so
//! chunk bytes are the same with or without it. Readers verify it only on
//! request ([`crate::svar3::reader::OpenOptions3`]). Any tool that copies,
//! concatenates, subsets or rewrites a store must first call
//! [`crate::svar3::meta::Meta3::check_writable`], then for every chunk-index
//! row it writes either carry the matching `chunk_crc32.bin` row (copied
//! chunk bytes) or recompute it (re-laid-out chunks), and set
//! `committed[c].chunk_crc32` to match; if it cannot, it must drop
//! `chunk_checksum` from the features and not write the file (key `None`).
//!
//! `block_ntiles[b]` is `max tile index + 1` over the tiles the callset
//! writing block `b` produced on this contig (0 if none): every block of one
//! callset has the same count.
//!
//! # `ilen_prefix.bin` (spec §5.6, decision 2; present iff `meta.ilen_prefix`)
//!
//! Block-major like the chunk index: block 0's rows, then block 1's ...
//! Block `b` has `block_ntiles[b] + 1` rows of `n_haps(b)` i32 values each
//! (hap order within the block), frame-of-reference packed per row
//! ([`crate::svar3::ilen_prefix`]): `ilen_prefix_dir.bin` has one 16-byte
//! entry per row (data offset, base, bit width) and `ilen_prefix.bin` the
//! rows' packed words. Row `t <= block_ntiles[b]` of hap `h` is the sum
//! of the full `ilen` (`decode`'s: INS > 0, DEL < 0, SNP 0) of every call of
//! `h` whose position lies in a tile `< t`, deletions crossing into later
//! tiles included and counted once, in their start tile. The extra last row
//! (`t = block_ntiles[b]`) is therefore the hap's total on the contig, which
//! is also the value of every tile `t > block_ntiles[b]` (a block has no call
//! there), so readers answer any tile without the block's rows ever being
//! widened by a later append. The directory entry of block `b`'s first row
//! is therefore entry `sum(block_ntiles[c] + 1 for c < b)`.
//!
//! # Evolving the files (spec §6.1)
//!
//! Headerless files (the chunk index, `block_ntiles.bin`, `ilen_prefix*`,
//! the LUT, INFO columns) never change shape within format major 3: a new
//! per-row value goes in a new parallel file, declared by an optional
//! feature in `meta.json` and given its own `committed` key (as
//! `chunk_crc32.bin`). The three zero bytes of an `ilen_prefix_dir.bin`
//! entry are checked to be zero, so giving them meaning is a required
//! feature. Chunks (`SV3C`) and site lists (`SV3SITES`) carry a codec
//! version and a flags field in their header ([`crate::svar3::chunk`],
//! [`crate::svar3::sitelist`]).
//!
//! # Long-allele LUT
//!
//! `long_allele_offsets.bin` holds `n_long + 1` u64 byte offsets into
//! `long_alleles.bin`, starting with 0; long allele `i` is
//! `long_alleles[off[i] .. off[i + 1]]`. Indel keys with the long-allele flag
//! index this table (svar2-codec).

use std::path::{Path, PathBuf};

/// The `meta.json` path of a store.
pub fn meta_json(store: &Path) -> PathBuf {
    store.join("meta.json")
}

/// The file every writer holds an exclusive `flock` on for the whole of a
/// write (`write::StoreLock`): a store takes a single writer at a time.
/// Readers never lock.
pub fn lock_file(store: &Path) -> PathBuf {
    store.join(".lock")
}

/// The temp file `Meta3::commit` writes before renaming over `meta.json`.
pub fn meta_json_tmp(store: &Path) -> PathBuf {
    store.join("meta.json.tmp")
}

/// Relative paths (from the contig dir) of the append-only files, used as the
/// keys of `meta.committed[contig]`.
pub const CHUNKS_BIN: &str = "chunks.bin";
pub const CHUNK_OFFSET_BIN: &str = "chunk_offset.bin";
pub const CHUNK_LEN_BIN: &str = "chunk_len.bin";
pub const SITES_BIN_ZST: &str = "sites.bin.zst";
pub const CHUNK_CODEC_BIN: &str = "chunk_codec.bin";
pub const CHUNK_CRC32_BIN: &str = "chunk_crc32.bin";
pub const BLOCK_NTILES_BIN: &str = "block_ntiles.bin";
pub const ILEN_PREFIX_BIN: &str = "ilen_prefix.bin";
pub const ILEN_PREFIX_DIR_BIN: &str = "ilen_prefix_dir.bin";
pub const LONG_ALLELES_BIN: &str = "indel/long_alleles.bin";
pub const LONG_ALLELE_OFFSETS_BIN: &str = "indel/long_allele_offsets.bin";

/// Per-contig paths of an SVAR3 store.
#[derive(Debug, Clone)]
pub struct Paths3 {
    contig_dir: PathBuf,
}

impl Paths3 {
    pub fn new(store: &Path, contig: &str) -> Self {
        Self {
            contig_dir: store.join(contig),
        }
    }

    pub fn contig_dir(&self) -> &Path {
        &self.contig_dir
    }

    pub fn chunks_bin(&self) -> PathBuf {
        self.contig_dir.join(CHUNKS_BIN)
    }

    pub fn chunk_offset_bin(&self) -> PathBuf {
        self.contig_dir.join(CHUNK_OFFSET_BIN)
    }

    pub fn chunk_len_bin(&self) -> PathBuf {
        self.contig_dir.join(CHUNK_LEN_BIN)
    }

    /// `chunk_codec.bin` (feature `cold_chunks`): one codec id per chunk row;
    /// absent means every chunk is hot.
    pub fn chunk_codec_bin(&self) -> PathBuf {
        self.contig_dir.join(CHUNK_CODEC_BIN)
    }

    /// `chunk_crc32.bin` (feature `chunk_checksum`).
    pub fn chunk_crc32_bin(&self) -> PathBuf {
        self.contig_dir.join(CHUNK_CRC32_BIN)
    }

    pub fn block_ntiles_bin(&self) -> PathBuf {
        self.contig_dir.join(BLOCK_NTILES_BIN)
    }

    pub fn ilen_prefix_bin(&self) -> PathBuf {
        self.contig_dir.join(ILEN_PREFIX_BIN)
    }

    /// `ilen_prefix_dir.bin`: one 16-byte entry per `ilen_prefix` row
    /// ([`crate::svar3::ilen_prefix`]).
    pub fn ilen_prefix_dir_bin(&self) -> PathBuf {
        self.contig_dir.join(ILEN_PREFIX_DIR_BIN)
    }

    /// Writer scratch: `ilen_prefix.bin` rows tile-major, transposed to
    /// block-major once the contig ends, then deleted. Never committed.
    pub fn ilen_prefix_spool(&self) -> PathBuf {
        self.contig_dir.join("ilen_prefix.spool")
    }

    pub fn indel_dir(&self) -> PathBuf {
        self.contig_dir.join("indel")
    }

    pub fn long_alleles_bin(&self) -> PathBuf {
        self.contig_dir.join(LONG_ALLELES_BIN)
    }

    pub fn long_allele_offsets_bin(&self) -> PathBuf {
        self.contig_dir.join(LONG_ALLELE_OFFSETS_BIN)
    }

    /// `callsets/{i}/`: the callset site list of callset `i` on this contig.
    pub fn callset_dir(&self, callset: usize) -> PathBuf {
        self.contig_dir.join("callsets").join(callset.to_string())
    }

    /// `callsets/{i}/{snp,indel}/` (decision 12).
    pub fn callset_class_dir(&self, callset: usize, class: crate::svar3::chunk::Class) -> PathBuf {
        let sub = match class {
            crate::svar3::chunk::Class::Snp => "snp",
            crate::svar3::chunk::Class::Indel => "indel",
        };
        self.callset_dir(callset).join(sub)
    }

    /// `callsets/{i}/{class}/sites.bin`: the class's compact site list,
    /// sorted by `(pos, key)` ([`crate::svar3::sitelist`]).
    pub fn callset_sites_bin(&self, callset: usize, class: crate::svar3::chunk::Class) -> PathBuf {
        self.callset_class_dir(callset, class).join("sites.bin")
    }

    /// `callsets/{i}/{class}/sites.bin.zst`: the cold form of
    /// [`Self::callset_sites_bin`] ([`crate::svar3::cold::sites_encode`]).
    pub fn callset_sites_zst(&self, callset: usize, class: crate::svar3::chunk::Class) -> PathBuf {
        self.callset_class_dir(callset, class).join(SITES_BIN_ZST)
    }

    /// `site_ids/`: the site-id maps of a multi-callset store.
    pub fn site_ids_dir(&self) -> PathBuf {
        self.contig_dir.join("site_ids")
    }

    /// `site_ids/{n}.bin`: the site-id map ([`crate::svar3::site_ids`]) of
    /// the store with `n_callsets` callsets, written by the append that
    /// made it (`n_callsets >= 2`).
    pub fn site_ids_bin(&self, n_callsets: usize) -> PathBuf {
        self.site_ids_dir().join(format!("{n_callsets}.bin"))
    }

    /// `callsets/{i}/info/{name}.bin`: one INFO value per callset site (SNP
    /// rows, then indel rows), in the field's resolved `meta.json` dtype.
    pub fn callset_info_bin(&self, callset: usize, name: &str) -> PathBuf {
        self.callset_dir(callset)
            .join("info")
            .join(format!("{name}.bin"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::svar3::chunk::Class;

    #[test]
    fn paths_match_spec() {
        let p = Paths3::new(Path::new("/s"), "chr1");
        assert_eq!(p.chunks_bin(), Path::new("/s/chr1/chunks.bin"));
        assert_eq!(p.chunk_offset_bin(), Path::new("/s/chr1/chunk_offset.bin"));
        assert_eq!(p.chunk_len_bin(), Path::new("/s/chr1/chunk_len.bin"));
        assert_eq!(p.block_ntiles_bin(), Path::new("/s/chr1/block_ntiles.bin"));
        assert_eq!(p.ilen_prefix_bin(), Path::new("/s/chr1/ilen_prefix.bin"));
        assert_eq!(
            p.long_alleles_bin(),
            Path::new("/s/chr1/indel/long_alleles.bin")
        );
        assert_eq!(
            p.long_allele_offsets_bin(),
            Path::new("/s/chr1/indel/long_allele_offsets.bin")
        );
        assert_eq!(
            p.callset_sites_bin(0, Class::Snp),
            Path::new("/s/chr1/callsets/0/snp/sites.bin")
        );
        assert_eq!(
            p.callset_sites_bin(3, Class::Indel),
            Path::new("/s/chr1/callsets/3/indel/sites.bin")
        );
        assert_eq!(
            p.callset_info_bin(0, "AF"),
            Path::new("/s/chr1/callsets/0/info/AF.bin")
        );
        assert_eq!(p.site_ids_bin(2), Path::new("/s/chr1/site_ids/2.bin"));
        assert_eq!(meta_json(Path::new("/s")), Path::new("/s/meta.json"));
    }
}
