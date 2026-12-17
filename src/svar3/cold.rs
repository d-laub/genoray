//! Cold chunks: the per-chunk codec container and the codec-Z (zstd) codec
//! (cold design §4, §6, §7).
//!
//! A contig's optional `chunk_codec.bin` holds one `u8` per chunk-index row
//! naming how that row's *stored* bytes (the span `chunk_offset.bin` /
//! `chunk_len.bin` address) are coded: `0` hot (the stored bytes are the hot
//! chunk), `1` Z (zstd of the hot chunk), `2` H ([`super::cold_h`]). `3` (P) is
//! reserved and refused. An absent file means every chunk is hot.
//! `chunk_crc32.bin` always covers the **hot** bytes, so a cold read checks
//! the rebuilt bytes.
//!
//! The reader decodes a cold chunk on first touch into a [`ChunkCache`], a
//! byte-bounded LRU of decoded chunks shared by all threads of a reader.
//! Hot (mmapped) chunks never touch it.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::sync::{Arc, Mutex};

use super::chunk::ChunkError;
use super::reader::ReadError;
use super::sitelist::{self, SiteListLayout};

/// How a chunk's stored bytes are coded (`chunk_codec.bin`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Codec {
    Hot = 0,
    Z = 1,
    H = 2,
}

impl TryFrom<u8> for Codec {
    /// The unknown id.
    type Error = u8;

    fn try_from(v: u8) -> Result<Self, u8> {
        match v {
            0 => Ok(Codec::Hot),
            1 => Ok(Codec::Z),
            2 => Ok(Codec::H),
            other => Err(other),
        }
    }
}

/// A decoded (hot) chunk is never larger than this; same order as H's bound
/// (`cold_h::MAX_RAW_TOTAL`). The writer's real chunks are KB to a few MB.
pub(crate) const MAX_HOT: u64 = 256 << 20;

/// Codec Z: zstd of the hot chunk bytes at `level`. The frame records its
/// content size, which [`z_decode`] relies on.
pub fn z_encode(hot: &[u8], level: i32) -> Vec<u8> {
    zstd::bulk::compress(hot, level).expect("zstd compress into a Vec cannot fail")
}

/// Inverse of [`z_encode`]. Refuses a frame that does not declare its
/// content size or declares more than `MAX_HOT`, before allocating.
pub fn z_decode(stored: &[u8]) -> Result<Vec<u8>, ChunkError> {
    let size = match zstd::zstd_safe::get_frame_content_size(stored) {
        Ok(Some(n)) => n,
        Ok(None) => return Err(ChunkError::Corrupt("z: frame has no content size")),
        Err(_) => return Err(ChunkError::Corrupt("z: bad zstd frame")),
    };
    if size > MAX_HOT {
        return Err(ChunkError::Corrupt("z: chunk too large"));
    }
    let out = zstd::bulk::decompress(stored, size as usize)
        .map_err(|_| ChunkError::Corrupt("z: bad zstd frame"))?;
    if out.len() as u64 != size {
        return Err(ChunkError::Corrupt("z: frame size mismatch"));
    }
    Ok(out)
}

/// Whether the chunk stored as `stored` under `codec` is a hap-dictionary
/// chunk, without decoding it: the hot header flag, the H flags byte, or (Z)
/// the first 8 bytes of the zstd stream. An empty chunk is not.
pub fn stored_uses_hap_dict(codec: Codec, stored: &[u8]) -> Result<bool, ChunkError> {
    match codec {
        Codec::Hot => Ok(super::chunk::chunk_uses_hap_dict(stored)),
        // Bit 1 of the flags byte: the hot chunk is a dictionary chunk.
        Codec::H => Ok(stored.first().is_some_and(|f| f & 2 != 0)),
        Codec::Z => {
            let mut head = Vec::with_capacity(8);
            zstd::Decoder::new(stored)
                .and_then(|d| d.take(8).read_to_end(&mut head))
                .map_err(|_| ChunkError::Corrupt("z: bad zstd frame"))?;
            Ok(super::chunk::chunk_uses_hap_dict(&head))
        }
    }
}

/// Compress a callset `sites.bin` (cold design §5.4). Byte 0 is the mode:
/// `1` stores `n_rows: u32` and one zstd frame of the position deltas then the
/// keys (both `u32` LE columns); `0` is plain zstd of the bytes, used when
/// the input is not a canonical site list (so the roundtrip is always exact).
pub fn sites_encode(sites_bin: &[u8], level: i32) -> Vec<u8> {
    let columns = SiteListLayout::parse(sites_bin).ok().and_then(|l| {
        let (pos, key) = l.view(sites_bin).decode_all();
        (sitelist::encode(&pos, &key) == sites_bin).then_some((pos, key))
    });
    let Some((pos, key)) = columns else {
        let mut out = vec![0];
        out.extend(z_encode(sites_bin, level));
        return out;
    };
    let mut raw = Vec::with_capacity(8 * pos.len());
    let mut prev = 0u32;
    for &p in &pos {
        raw.extend_from_slice(&p.wrapping_sub(prev).to_le_bytes());
        prev = p;
    }
    for &k in &key {
        raw.extend_from_slice(&k.to_le_bytes());
    }
    let mut out = vec![1];
    out.extend_from_slice(&(pos.len() as u32).to_le_bytes());
    out.extend(z_encode(&raw, level));
    out
}

/// Inverse of [`sites_encode`]: the exact `sites.bin` bytes. The output size
/// is bounded by the header (mode 1: exactly `8 * n_rows`), so a corrupt
/// frame cannot make this allocate more.
pub fn sites_decode(zst: &[u8]) -> Result<Vec<u8>, String> {
    let bad = |m: &str| format!("sites.bin.zst: {m}");
    match zst.split_first() {
        Some((0, rest)) => z_decode(rest).map_err(|e| bad(&e.to_string())),
        Some((1, rest)) if rest.len() >= 4 => {
            let n = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
            let want = 8 * n;
            if want as u64 >= MAX_HOT {
                return Err(bad("row count too large"));
            }
            let mut raw = Vec::new();
            zstd::Decoder::new(&rest[4..])
                .and_then(|d| d.take(want as u64 + 1).read_to_end(&mut raw))
                .map_err(|_| bad("bad zstd frame"))?;
            if raw.len() != want {
                return Err(bad("column size disagrees with its header"));
            }
            let (d, k) = raw.split_at(4 * n);
            let u = |c: &[u8]| u32::from_le_bytes(c.try_into().unwrap());
            let mut prev = 0u32;
            let pos: Vec<u32> = d
                .chunks_exact(4)
                .map(|c| {
                    prev = prev.wrapping_add(u(c));
                    prev
                })
                .collect();
            let key: Vec<u32> = k.chunks_exact(4).map(u).collect();
            Ok(sitelist::encode(&pos, &key))
        }
        _ => Err(bad("unknown mode or truncated header")),
    }
}

#[derive(Debug, Default)]
struct Lru {
    /// row -> (bytes, recency tick).
    map: HashMap<u64, (Arc<[u8]>, u64)>,
    /// recency tick -> row, oldest first.
    order: BTreeMap<u64, u64>,
    tick: u64,
    bytes: u64,
}

impl Lru {
    fn touch(&mut self, row: u64) -> Option<Arc<[u8]>> {
        let (data, old) = self.map.get_mut(&row)?;
        self.order.remove(old);
        self.tick += 1;
        *old = self.tick;
        self.order.insert(self.tick, row);
        Some(data.clone())
    }
}

/// Byte-bounded LRU cache of decoded chunks, keyed by chunk-index row.
#[derive(Debug)]
pub struct ChunkCache {
    max_bytes: u64,
    inner: Mutex<Lru>,
}

impl ChunkCache {
    pub fn new(max_bytes: u64) -> Self {
        ChunkCache {
            max_bytes,
            inner: Mutex::new(Lru::default()),
        }
    }

    /// The decoded bytes of `row`: cached, or produced by `f` (run outside
    /// the lock, so a slow decode does not block other rows; two threads
    /// racing on a row both decode, harmlessly). An entry larger than
    /// `max_bytes` is returned but not cached. Evicts least recently used
    /// entries to stay within `max_bytes`.
    pub fn get_or_insert(
        &self,
        row: u64,
        f: impl FnOnce() -> Result<Vec<u8>, ReadError>,
    ) -> Result<Arc<[u8]>, ReadError> {
        let lock = || self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = lock().touch(row) {
            return Ok(hit);
        }
        let data: Arc<[u8]> = f()?.into();
        let len = data.len() as u64;
        if len > self.max_bytes {
            return Ok(data);
        }
        let mut g = lock();
        if let Some(hit) = g.touch(row) {
            return Ok(hit);
        }
        while g.bytes + len > self.max_bytes {
            let Some((_, old)) = g.order.pop_first() else {
                break;
            };
            if let Some((d, _)) = g.map.remove(&old) {
                g.bytes -= d.len() as u64;
            }
        }
        g.tick += 1;
        let t = g.tick;
        g.order.insert(t, row);
        g.map.insert(row, (data.clone(), t));
        g.bytes += len;
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn codec_ids() {
        assert_eq!(Codec::try_from(0), Ok(Codec::Hot));
        assert_eq!(Codec::try_from(1), Ok(Codec::Z));
        assert_eq!(Codec::try_from(2), Ok(Codec::H));
        assert_eq!(Codec::try_from(3), Err(3));
        assert_eq!(Codec::try_from(255), Err(255));
    }

    #[test]
    fn z_roundtrip() {
        for hot in [
            vec![],
            vec![7u8],
            (0..5000u32).map(|i| (i % 13) as u8).collect(),
        ] {
            assert_eq!(z_decode(&z_encode(&hot, 19)).unwrap(), hot);
        }
        assert!(z_decode(b"not zstd").is_err());
    }

    #[test]
    fn z_decode_refuses_huge_declared_size() {
        // Magic, frame header descriptor (8-byte content size, single
        // segment), size 2^40; no block data follows.
        let mut f = vec![0x28, 0xb5, 0x2f, 0xfd, 0xe0];
        f.extend_from_slice(&(1u64 << 40).to_le_bytes());
        assert_eq!(
            z_decode(&f).unwrap_err(),
            ChunkError::Corrupt("z: chunk too large")
        );
        // A real frame of an unknown size is refused too.
        let mut e = zstd::stream::Encoder::new(Vec::new(), 3).unwrap();
        std::io::Write::write_all(&mut e, &[1u8; 100]).unwrap();
        assert!(z_decode(&e.finish().unwrap()).is_err());
    }

    #[test]
    fn sites_roundtrip() {
        use proptest::prelude::*;
        proptest!(|(mut rows in proptest::collection::vec((0u32..1_000_000, 0u32..40), 0..3000))| {
            rows.sort();
            let (pos, key): (Vec<u32>, Vec<u32>) = rows.into_iter().unzip();
            let b = sitelist::encode(&pos, &key);
            prop_assert_eq!(sites_decode(&sites_encode(&b, 3)).unwrap(), b);
        });
        // Non-site-list input falls back to plain zstd.
        assert_eq!(sites_decode(&sites_encode(b"junk", 3)).unwrap(), b"junk");
        // Hostile frames fail instead of allocating.
        assert!(sites_decode(&[]).is_err());
        assert!(sites_decode(&[1, 255, 255, 255, 255, 1, 2]).is_err());
        let mut lie = sites_encode(&sitelist::encode(&[1, 2], &[3, 4]), 3);
        lie[1] = 9;
        assert!(sites_decode(&lie).is_err());
    }

    fn row_bytes(n: usize) -> Result<Vec<u8>, ReadError> {
        Ok(vec![n as u8; 10])
    }

    #[test]
    fn cache_hits_and_lru_eviction() {
        let c = ChunkCache::new(25); // two 10-byte entries
        let calls = AtomicUsize::new(0);
        let get = |row: u64| {
            c.get_or_insert(row, || {
                calls.fetch_add(1, Ordering::Relaxed);
                row_bytes(row as usize)
            })
            .unwrap()
        };
        assert_eq!(&*get(1), &[1u8; 10]);
        get(2);
        get(1); // hit; 2 is now the oldest
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        get(3); // evicts 2
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        get(1);
        get(3);
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        get(2);
        assert_eq!(calls.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn oversize_entry_is_not_cached() {
        let c = ChunkCache::new(5);
        let calls = AtomicUsize::new(0);
        for _ in 0..2 {
            let d = c
                .get_or_insert(0, || {
                    calls.fetch_add(1, Ordering::Relaxed);
                    row_bytes(9)
                })
                .unwrap();
            assert_eq!(d.len(), 10);
        }
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn decode_error_is_not_cached() {
        let c = ChunkCache::new(100);
        assert!(
            c.get_or_insert(0, || Err(ReadError::Corrupt("x".into())))
                .is_err()
        );
        assert!(c.get_or_insert(0, || row_bytes(1)).is_ok());
    }
}
