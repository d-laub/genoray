//! `SparseVar3.compress` / `decompress`: rewrite a store as a new one whose
//! chunks and callset site lists are cold (or hot again), cold design §5.
//!
//! Per contig, one at a time: every file but the chunk store and the site
//! lists is copied as is (the chunk index keeps its meaning, so
//! `chunk_crc32.bin`, the `ilen_prefix` files, the LUT and the site-id maps
//! carry over), then:
//!
//! * `chunks.bin` is rewritten in the writer's physical order (callset, tile,
//!   block), `chunk_offset.bin` / `chunk_len.bin` address the new stored
//!   bytes, and `chunk_codec.bin` names each row's codec. Chunks are encoded
//!   in parallel in bounded batches and written in order, so the output does
//!   not depend on the thread count. Decompressing a store the writer made
//!   reproduces its chunk files byte for byte.
//! * each site list becomes `sites.bin.zst` ([`sites_encode`]), or `sites.bin`.
//!
//! Compress keeps a hot chunk hot when no enabled codec makes it smaller (ties
//! go to the lower codec id), when it is over [`MAX_HOT`] (the decoders refuse
//! larger frames), or, for H, when [`h_encode`] cannot round-trip it. A chunk
//! already cold is copied as stored.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::error::ConversionError;

use super::chunk::Class;
use super::cold::{Codec, MAX_HOT, sites_encode, z_encode};
use super::cold_h::h_encode;
use super::layout::{self, Paths3};
use super::meta::{Meta3, sync_dir};
use super::reader::{ContigReader3, OpenOptions3};
use super::write::{
    StoreLock, create_dir, io_err, open_sites, u32s_le, u64s_le, write_sites_bin, write_sites_zst,
    write_synced,
};

/// Chunk rows encoded per parallel batch (bounds memory to a batch of
/// chunks, KB to a few MB each).
const BATCH_ROWS: usize = 512;

/// What a rewrite does to each chunk and site list.
#[derive(Clone, Copy)]
enum Mode<'a> {
    Compress { codecs: &'a [Codec], level: i32 },
    Decompress,
}

fn input(m: impl Into<String>) -> ConversionError {
    ConversionError::Input(m.into())
}

/// Write a cold copy of the store `src` at `out`: each hot chunk takes the
/// smallest of the hot bytes and its encoding under every codec in `codecs`
/// (ties to the lower id), site lists become `sites.bin.zst`, and the store
/// declares `cold_chunks`. `level` is the zstd level. Output bytes do not
/// depend on `threads` (`None`: all CPUs).
pub fn compress_store(
    src: &Path,
    out: &Path,
    codecs: &[Codec],
    level: i32,
    threads: Option<usize>,
) -> Result<(), ConversionError> {
    let mut codecs: Vec<Codec> = codecs
        .iter()
        .copied()
        .filter(|&c| c != Codec::Hot)
        .collect();
    codecs.sort_unstable();
    codecs.dedup();
    rewrite_store(
        src,
        out,
        Mode::Compress {
            codecs: &codecs,
            level,
        },
        threads,
    )
}

/// Write a hot copy of the store `src` at `out`: every chunk and site list
/// decoded, no `chunk_codec.bin`, no `cold_chunks` feature.
pub fn decompress_store(
    src: &Path,
    out: &Path,
    threads: Option<usize>,
) -> Result<(), ConversionError> {
    rewrite_store(src, out, Mode::Decompress, threads)
}

fn rewrite_store(
    src: &Path,
    out: &Path,
    mode: Mode,
    threads: Option<usize>,
) -> Result<(), ConversionError> {
    let src_meta =
        Meta3::load(src).map_err(io_err(format!("read {}", layout::meta_json(src).display())))?;
    src_meta
        .check_writable()
        .map_err(io_err(format!("{}", src.display())))?;
    create_dir(out)?;
    let _lock = StoreLock::acquire(out)?;
    if layout::meta_json(out).exists() {
        return Err(input(format!("{} already holds a store", out.display())));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        // 0: rayon's default (all CPUs).
        .num_threads(threads.unwrap_or(0))
        .thread_name(|i| format!("svar3-cold-{i}"))
        .build()
        .expect("build SVAR3 cold pool");
    let mut meta = src_meta.clone();
    for contig in &src_meta.contigs {
        let end = rewrite_contig(src, out, &src_meta, contig, mode, &pool)?;
        meta.committed
            .get_mut(contig)
            .ok_or_else(|| input(format!("contig {contig:?} has no committed lengths")))?
            .chunks = end;
    }
    match mode {
        Mode::Compress { .. } => meta.declare_cold_chunks(),
        Mode::Decompress => meta.remove_cold_chunks(),
    }
    sync_dir(out).map_err(io_err(format!("fsync dir {}", out.display())))?;
    meta.commit(out).map_err(io_err(format!(
        "commit {}",
        layout::meta_json(out).display()
    )))
}

/// Files a rewrite regenerates: never copied.
const REWRITTEN: [&str; 6] = [
    layout::CHUNKS_BIN,
    layout::CHUNK_OFFSET_BIN,
    layout::CHUNK_LEN_BIN,
    layout::CHUNK_CODEC_BIN,
    "sites.bin",
    layout::SITES_BIN_ZST,
];

/// Copy the tree `src` to `dst`, skipping [`REWRITTEN`] files.
fn copy_tree(src: &Path, dst: &Path) -> Result<(), ConversionError> {
    create_dir(dst)?;
    let rd = fs::read_dir(src).map_err(io_err(format!("read dir {}", src.display())))?;
    for e in rd {
        let e = e.map_err(io_err(format!("read dir {}", src.display())))?;
        let (from, to) = (e.path(), dst.join(e.file_name()));
        if from.is_dir() {
            copy_tree(&from, &to)?;
        } else if e
            .file_name()
            .to_str()
            .is_none_or(|n| !REWRITTEN.contains(&n))
        {
            let ctx = format!("copy {} to {}", from.display(), to.display());
            fs::copy(&from, &to)
                .and_then(|_| File::open(&to)?.sync_all())
                .map_err(io_err(ctx))?;
        }
    }
    sync_dir(dst).map_err(io_err(format!("fsync dir {}", dst.display())))?;
    Ok(())
}

/// One chunk row's output: its codec and stored bytes.
fn encode_row(
    reader: &ContigReader3,
    row: u64,
    mode: Mode,
) -> Result<(Codec, Vec<u8>), ConversionError> {
    let read = |e: super::reader::ReadError| input(format!("chunk row {row}: {e}"));
    let stored = reader.chunk_bytes(row).map_err(read)?;
    if stored.is_empty() {
        return Ok((Codec::Hot, Vec::new()));
    }
    let src_codec = reader.chunk_codec(row).map_err(read)?;
    match mode {
        Mode::Decompress => {
            // The decoded bytes must match the stored CRC-32 (hot ones too).
            let hot = reader.hot_chunk(row).map_err(read)?;
            reader.check_hot_crc(row, &hot).map_err(read)?;
            Ok((Codec::Hot, hot.to_vec()))
        }
        // Already cold: copied as stored.
        Mode::Compress { .. } if src_codec != Codec::Hot => Ok((src_codec, stored.to_vec())),
        // Hot, and over what the decoders accept: stays hot.
        Mode::Compress { .. } if stored.len() as u64 > MAX_HOT => {
            reader.check_hot_crc(row, stored).map_err(read)?;
            Ok((Codec::Hot, stored.to_vec()))
        }
        Mode::Compress { codecs, level } => {
            reader.check_hot_crc(row, stored).map_err(read)?;
            let mut best = (Codec::Hot, stored.to_vec());
            for &codec in codecs {
                let enc = match codec {
                    Codec::Z => Some(z_encode(stored, level)),
                    // An H failure (it cannot round-trip this chunk) leaves
                    // the other candidates.
                    Codec::H => h_encode(stored, &reader.row_ctx(row), level).ok(),
                    Codec::Hot => None,
                };
                // Strictly smaller: ties keep the lower id.
                if let Some(enc) = enc.filter(|e| e.len() < best.1.len()) {
                    best = (codec, enc);
                }
            }
            Ok(best)
        }
    }
}

/// Rewrite one contig; returns the new `chunks.bin` length.
fn rewrite_contig(
    src: &Path,
    out: &Path,
    meta: &Meta3,
    contig: &str,
    mode: Mode,
    pool: &rayon::ThreadPool,
) -> Result<u64, ConversionError> {
    let (sp, op) = (Paths3::new(src, contig), Paths3::new(out, contig));
    copy_tree(sp.contig_dir(), op.contig_dir())?;
    let reader = ContigReader3::open_with(
        src,
        contig,
        meta,
        // Chunks are read once: nothing to cache.
        OpenOptions3 {
            verify_checksums: false,
            chunk_cache_bytes: 0,
        },
    )
    .map_err(io_err(format!("open contig {contig:?}")))?;

    // The writer's physical order: callset, tile, block.
    let n_rows = reader.n_rows();
    let key = |row: u64| {
        let (b, t) = reader.row_loc(row);
        (meta.blocks[b].callset, t, b)
    };
    let mut order: Vec<u64> = (0..n_rows).collect();
    order.sort_by_key(|&r| key(r));

    let mut offs = vec![0u64; n_rows as usize];
    let mut lens = vec![0u32; n_rows as usize];
    let mut codecs = vec![0u8; n_rows as usize];
    let chunks_path = op.chunks_bin();
    let mut w = BufWriter::with_capacity(
        1 << 20,
        File::create(&chunks_path).map_err(io_err(format!("create {}", chunks_path.display())))?,
    );
    let mut end = 0u64;
    for batch in order.chunks(BATCH_ROWS) {
        let encoded: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|&row| encode_row(&reader, row, mode))
                .collect()
        });
        for (&row, enc) in batch.iter().zip(encoded) {
            let (codec, bytes) = enc.map_err(|e| input(format!("contig {contig:?}: {e}")))?;
            let r = row as usize;
            offs[r] = end;
            lens[r] = u32::try_from(bytes.len())
                .map_err(|_| input(format!("chunk row {row} is over the u32 chunk_len limit")))?;
            codecs[r] = codec as u8;
            w.write_all(&bytes).map_err(io_err("write chunks.bin"))?;
            end += bytes.len() as u64;
        }
    }
    let f = w
        .into_inner()
        .map_err(|e| io_err("flush chunks.bin")(e.into_error()))?;
    f.sync_all().map_err(io_err("fsync chunks.bin"))?;
    write_synced(&op.chunk_offset_bin(), &u64s_le(&offs))?;
    write_synced(&op.chunk_len_bin(), &u32s_le(&lens))?;
    if matches!(mode, Mode::Compress { .. }) {
        write_synced(&op.chunk_codec_bin(), &codecs)?;
    }

    // Callset site lists.
    let jobs: Vec<(usize, Class)> = (0..meta.callsets.len())
        .flat_map(|j| [(j, Class::Snp), (j, Class::Indel)])
        .collect();
    let lists: Vec<Result<Vec<u8>, ConversionError>> = pool.install(|| {
        jobs.par_iter()
            .map(|&(j, class)| {
                let cold_only = !sp.callset_sites_bin(j, class).exists();
                match mode {
                    // Already `sites.bin.zst`: copied as is.
                    Mode::Compress { .. } if cold_only => {
                        let p = sp.callset_sites_zst(j, class);
                        fs::read(&p).map_err(io_err(format!("read {}", p.display())))
                    }
                    Mode::Compress { level, .. } => {
                        Ok(sites_encode(open_sites(&sp, j, class)?.get(), level))
                    }
                    Mode::Decompress => Ok(open_sites(&sp, j, class)?.get().to_vec()),
                }
            })
            .collect()
    });
    for (&(j, class), bytes) in jobs.iter().zip(lists) {
        let bytes = bytes?;
        match mode {
            Mode::Compress { .. } => write_sites_zst(&op, j, class, &bytes)?,
            Mode::Decompress => write_sites_bin(&op, j, class, &bytes)?,
        }
        // The new entry and the removed sibling live in the class dir.
        let dir = op.callset_class_dir(j, class);
        sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
    }
    for dir in [
        op.contig_dir().to_path_buf(),
        op.contig_dir().join("callsets"),
    ]
    .into_iter()
    .chain((0..meta.callsets.len()).map(|j| op.callset_dir(j)))
    {
        sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
    }
    Ok(end)
}

/// Whether a contig directory holds cold data: a non-zero byte in
/// `chunk_codec.bin` or any callset `sites.bin.zst`. The one definition of
/// "cold" behind the `cold_chunks` feature.
pub fn contig_is_cold(
    store: &Path,
    contig: &str,
    n_callsets: usize,
) -> Result<bool, ConversionError> {
    let p = Paths3::new(store, contig);
    let codec = p.chunk_codec_bin();
    match fs::read(&codec) {
        Ok(b) if b.iter().any(|&c| c != 0) => return Ok(true),
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(io_err(format!("read {}", codec.display()))(e)),
    }
    Ok((0..n_callsets).any(|j| {
        [Class::Snp, Class::Indel]
            .into_iter()
            .any(|c| p.callset_sites_zst(j, c).exists())
    }))
}

/// Whether any chunk of `contig` is a hap-dictionary chunk, read from the
/// chunk headers only (hot: header flag; H: flags byte; Z: the first bytes
/// of the frame). `lens` are the contig's committed lengths.
pub fn contig_uses_hap_dict(
    store: &Path,
    contig: &str,
    lens: &super::meta::CommittedLens,
) -> Result<bool, ConversionError> {
    let p = Paths3::new(store, contig);
    // Row count from the committed metadata (as `read_prefix` did).
    let rows = (lens.chunk_len / 4) as usize;
    let offs = map_at_least(&p.chunk_offset_bin(), 8 * rows as u64)?;
    let ls = map_at_least(&p.chunk_len_bin(), 4 * rows as u64)?;
    let chunks = map_at_least(&p.chunks_bin(), lens.chunks)?;
    // Absent: every chunk is hot. Any other failure to read it is an error.
    let codec_path = p.chunk_codec_bin();
    let codecs = match File::open(&codec_path) {
        Ok(f) => {
            let m = map_file(&f, &codec_path)?;
            if m.as_ref().map_or(0, |b| b.len()) != rows {
                return Err(input(format!(
                    "chunk_codec.bin of {contig} does not match its {rows} rows"
                )));
            }
            m
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(io_err(format!("open {}", codec_path.display()))(e)),
    };
    let (offs, ls, chunks) = (
        offs.as_deref().unwrap_or(&[]),
        ls.as_deref().unwrap_or(&[]),
        chunks.as_deref().unwrap_or(&[]),
    );
    for r in 0..rows {
        // `map_at_least` guarantees `offs` and `ls` cover every row.
        let len = u32::from_le_bytes(ls[4 * r..4 * r + 4].try_into().unwrap()) as usize;
        if len == 0 {
            continue;
        }
        let off = u64::from_le_bytes(offs[8 * r..8 * r + 8].try_into().unwrap()) as usize;
        let stored = off
            .checked_add(len)
            .and_then(|end| chunks.get(off..end))
            .ok_or_else(|| input(format!("chunk row {r} of {contig} runs past chunks.bin")))?;
        let id = codecs.as_ref().map_or(0, |c| c[r]);
        let codec = Codec::try_from(id)
            .ok()
            .ok_or_else(|| input(format!("chunk row {r} of {contig} has unknown codec {id}")))?;
        if super::cold::stored_uses_hap_dict(codec, stored)
            .map_err(|e| input(format!("{contig}: {e}")))?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Map an open file read-only; `None` when it is empty (a zero-length map
/// fails).
fn map_file(f: &File, path: &Path) -> Result<Option<memmap2::Mmap>, ConversionError> {
    let len = f
        .metadata()
        .map_err(io_err(format!("stat {}", path.display())))?
        .len();
    if len == 0 {
        return Ok(None);
    }
    // SAFETY: the store is not modified while it is being composed.
    unsafe { memmap2::Mmap::map(f) }
        .map(Some)
        .map_err(io_err(format!("map {}", path.display())))
}

/// Map `path`, which must hold at least `min` bytes (its committed length).
/// A missing file is only acceptable when `min` is 0.
fn map_at_least(path: &Path, min: u64) -> Result<Option<memmap2::Mmap>, ConversionError> {
    let m = match File::open(path) {
        Ok(f) => map_file(&f, path)?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && min == 0 => None,
        Err(e) => return Err(io_err(format!("open {}", path.display()))(e)),
    };
    let have = m.as_ref().map_or(0, |b| b.len() as u64);
    if have < min {
        return Err(input(format!(
            "{} has {have} bytes, fewer than its committed {min}",
            path.display()
        )));
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::svar3::meta::CommittedLens;

    /// A contig dir with `chunk_len` = `lens`, `chunk_offset` = `offs`
    /// (lengths and offsets as written) and `chunks`; committed lengths
    /// follow the files unless `committed_rows` overrides the row count.
    fn probe(
        offs: &[u64],
        lens: &[u32],
        chunks: &[u8],
        committed_rows: usize,
        truncate_offsets: usize,
    ) -> Result<bool, ConversionError> {
        let dir = tempfile::tempdir().unwrap();
        let p = Paths3::new(dir.path(), "chr1");
        fs::create_dir_all(p.contig_dir()).unwrap();
        let mut ob: Vec<u8> = offs.iter().flat_map(|o| o.to_le_bytes()).collect();
        ob.truncate(ob.len() - truncate_offsets);
        fs::write(p.chunk_offset_bin(), ob).unwrap();
        fs::write(
            p.chunk_len_bin(),
            lens.iter()
                .flat_map(|l| l.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        fs::write(p.chunks_bin(), chunks).unwrap();
        let c = CommittedLens {
            chunks: chunks.len() as u64,
            chunk_offset: 8 * committed_rows as u64,
            chunk_len: 4 * committed_rows as u64,
            ..Default::default()
        };
        contig_uses_hap_dict(dir.path(), "chr1", &c)
    }

    #[test]
    fn hap_dict_probe_reads_hot_headers() {
        let mut dict = vec![0u8; 16];
        dict[6] = 1; // FLAG_HAP_DICT
        assert!(probe(&[0], &[16], &dict, 1, 0).unwrap());
        assert!(!probe(&[0], &[16], &[0u8; 16], 1, 0).unwrap());
    }

    #[test]
    fn hap_dict_probe_zero_rows_is_false() {
        assert!(!probe(&[], &[], &[], 0, 0).unwrap());
    }

    #[test]
    fn hap_dict_probe_truncated_offsets_errs() {
        assert!(probe(&[0, 16], &[16, 16], &[0u8; 32], 2, 4).is_err());
        // Committed rows beyond the files.
        assert!(probe(&[0], &[16], &[0u8; 16], 2, 0).is_err());
    }

    #[test]
    fn hap_dict_probe_chunk_past_chunks_bin_errs() {
        assert!(probe(&[0], &[64], &[0u8; 16], 1, 0).is_err());
        assert!(probe(&[u64::MAX], &[16], &[0u8; 16], 1, 0).is_err());
    }

    #[test]
    fn hap_dict_probe_empty_chunks_with_rows_errs() {
        // A nonempty chunk row over an empty chunks.bin (committed 0 bytes).
        assert!(probe(&[0], &[16], &[], 1, 0).is_err());
    }
}
