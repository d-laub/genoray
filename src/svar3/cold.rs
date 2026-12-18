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
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use super::chunk::ChunkError;
use super::reader::ReadError;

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

/// Compress a callset `sites.bin` (cold design §5.4): one zstd frame of the
/// bytes, so opening a cold store is a decompression and no rebuild. (The
/// compact list's blocks compress as well as delta columns do, see the
/// measurements note.)
pub fn sites_encode(sites_bin: &[u8], level: i32) -> Vec<u8> {
    z_encode(sites_bin, level)
}

/// Inverse of [`sites_encode`]: the exact `sites.bin` bytes. The frame must
/// declare its content size, bounded by `MAX_HOT`, so a corrupt frame cannot
/// make this allocate more.
pub fn sites_decode(zst: &[u8]) -> Result<Vec<u8>, String> {
    z_decode(zst).map_err(|e| format!("sites.bin.zst: {e}"))
}

/// Cache key: (owner id from [`ChunkCache::register`], chunk-index row).
/// Site-list plain rows use the reserved rows of [`plain_key`].
type Key = (u32, u64);

/// A site list's rows as plain `(pos, key)`.
pub type PlainRows = Arc<[(u32, u32)]>;

/// The key of `owner`'s plain rows for the list `list` (callset * 2 + class).
/// Counts down from `u64::MAX`, far above any chunk-index row.
pub fn plain_key(owner: u32, list: usize) -> Key {
    (owner, u64::MAX - list as u64)
}

#[derive(Debug, Clone)]
enum Entry {
    Chunk(Arc<[u8]>),
    Plain(PlainRows),
}

impl Entry {
    fn bytes(&self) -> u64 {
        match self {
            Entry::Chunk(d) => d.len() as u64,
            Entry::Plain(r) => std::mem::size_of_val(&**r) as u64,
        }
    }
}

#[derive(Debug, Default)]
struct Lru {
    /// key -> (entry, recency tick).
    map: HashMap<Key, (Entry, u64)>,
    /// recency tick -> key, oldest first.
    order: BTreeMap<u64, Key>,
    tick: u64,
    bytes: u64,
}

impl Lru {
    fn touch(&mut self, key: Key) -> Option<Entry> {
        let (data, old) = self.map.get_mut(&key)?;
        self.order.remove(old);
        self.tick += 1;
        *old = self.tick;
        self.order.insert(self.tick, key);
        Some(data.clone())
    }

    /// Evict least recently used entries until `bytes + extra <= limit`.
    fn evict_to(&mut self, limit: u64, extra: u64) {
        while self.bytes + extra > limit {
            let Some((_, old)) = self.order.pop_first() else {
                break;
            };
            if let Some((d, _)) = self.map.remove(&old) {
                self.bytes -= d.bytes();
            }
        }
    }

    fn insert(&mut self, key: Key, e: Entry, limit: u64) {
        let len = e.bytes();
        self.evict_to(limit, len);
        self.tick += 1;
        self.order.insert(self.tick, key);
        self.map.insert(key, (e, self.tick));
        self.bytes += len;
    }
}

/// Byte-bounded LRU cache shared by all the contig readers of one store
/// (each registers an owner id; entries are keyed by `(owner, row)`).
///
/// One budget covers everything the store keeps resident across queries:
/// decoded cold chunks, and the plain-row expansions of site lists that the
/// H codec decodes against. Both are evictable entries of the same LRU, so a
/// genome-wide pass recycles them. A plain-row list over half the budget is
/// not cached (the H decoder reads the compact list row by row instead). A
/// reader that is mid-decode keeps its entries alive past eviction.
#[derive(Debug)]
pub struct ChunkCache {
    max_bytes: u64,
    /// Largest plain-row list kept.
    plain_cap: u64,
    /// Keep decoded chunks (false: plain rows only).
    keep_chunks: bool,
    inner: Mutex<Lru>,
    next_owner: AtomicU32,
}

impl ChunkCache {
    pub fn new(max_bytes: u64) -> Self {
        ChunkCache {
            max_bytes,
            plain_cap: max_bytes / 2,
            keep_chunks: true,
            inner: Mutex::new(Lru::default()),
            next_owner: AtomicU32::new(0),
        }
    }

    /// A cache that keeps no decoded chunks, only plain site rows (up to
    /// `max_plain` bytes): for one-pass readers (store rewrites).
    pub fn plain_only(max_plain: u64) -> Self {
        ChunkCache {
            plain_cap: max_plain,
            keep_chunks: false,
            ..ChunkCache::new(max_plain)
        }
    }

    /// A fresh owner id for one contig reader.
    pub fn register(&self) -> u32 {
        self.next_owner.fetch_add(1, Ordering::Relaxed)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Lru> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Bytes currently resident (decoded chunks plus plain rows).
    pub fn resident_bytes(&self) -> u64 {
        self.lock().bytes
    }

    /// Owner ids with resident plain rows, and their total bytes. Test hook.
    pub fn plain_stats(&self) -> (Vec<u32>, u64) {
        let g = self.lock();
        let mut owners = Vec::new();
        let mut bytes = 0;
        for (&(o, _), (e, _)) in &g.map {
            if let Entry::Plain(_) = e {
                owners.push(o);
                bytes += e.bytes();
            }
        }
        owners.sort_unstable();
        owners.dedup();
        (owners, bytes)
    }

    /// The decoded bytes of `key`: cached, or produced by `f` (run outside
    /// the lock, so a slow decode does not block other rows; two threads
    /// racing on a row both decode, harmlessly). An entry larger than the
    /// budget (or any entry, for a plain-only cache) is returned but not
    /// cached. Evicts least recently used entries to stay within the budget.
    pub fn get_or_insert(
        &self,
        key: Key,
        f: impl FnOnce() -> Result<Vec<u8>, ReadError>,
    ) -> Result<Arc<[u8]>, ReadError> {
        if let Some(Entry::Chunk(hit)) = self.lock().touch(key) {
            return Ok(hit);
        }
        let data: Arc<[u8]> = f()?.into();
        if !self.keep_chunks || data.len() as u64 > self.max_bytes {
            return Ok(data);
        }
        let mut g = self.lock();
        if let Some(Entry::Chunk(hit)) = g.touch(key) {
            return Ok(hit);
        }
        g.insert(key, Entry::Chunk(data.clone()), self.max_bytes);
        Ok(data)
    }

    /// The plain rows of the list `key`, cached or built by `f`; `None`
    /// without calling `f` if `bytes` (the size of the rows) is over the
    /// plain-row cap.
    pub fn get_or_insert_plain(
        &self,
        key: Key,
        bytes: u64,
        f: impl FnOnce() -> Vec<(u32, u32)>,
    ) -> Option<PlainRows> {
        if bytes > self.plain_cap {
            return None;
        }
        if let Some(Entry::Plain(hit)) = self.lock().touch(key) {
            return Some(hit);
        }
        let rows: PlainRows = f().into();
        let mut g = self.lock();
        if let Some(Entry::Plain(hit)) = g.touch(key) {
            return Some(hit);
        }
        g.insert(key, Entry::Plain(rows.clone()), self.max_bytes);
        Some(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::super::sitelist;
    use super::*;
    use std::sync::atomic::AtomicUsize;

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
        assert_eq!(sites_decode(&sites_encode(b"junk", 3)).unwrap(), b"junk");
        // Hostile frames fail instead of allocating.
        assert!(sites_decode(&[]).is_err());
        assert!(sites_decode(&[1, 255, 255, 255, 255, 1, 2]).is_err());
        // Round-0 framing (a mode byte, then a frame) is refused.
        let frame = sites_encode(&sitelist::encode(&[1, 2], &[3, 4]), 3);
        for mode in [0u8, 1] {
            let old: Vec<u8> = std::iter::once(mode).chain(frame.iter().copied()).collect();
            assert!(sites_decode(&old).is_err());
        }
        // A frame declaring more than MAX_HOT is refused before allocating.
        // Magic, single-segment descriptor with an 8-byte content size, size.
        let mut big = vec![0x28, 0xB5, 0x2F, 0xFD, 0xE0];
        big.extend_from_slice(&(MAX_HOT + 1).to_le_bytes());
        let e = sites_decode(&big).unwrap_err();
        assert!(e.contains("too large"), "{e}");
    }

    fn row_bytes(n: usize) -> Result<Vec<u8>, ReadError> {
        Ok(vec![n as u8; 10])
    }

    #[test]
    fn cache_hits_and_lru_eviction() {
        let c = ChunkCache::new(25); // two 10-byte entries
        let calls = AtomicUsize::new(0);
        let get = |row: u64| {
            c.get_or_insert((0, row), || {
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
                .get_or_insert((0, 0), || {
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
            c.get_or_insert((0, 0), || Err(ReadError::Corrupt("x".into())))
                .is_err()
        );
        assert!(c.get_or_insert((0, 0), || row_bytes(1)).is_ok());
    }

    #[test]
    fn plain_rows_share_the_budget_and_evict() {
        let c = ChunkCache::new(80); // plain lists up to 40 bytes
        let rows = |n: usize| move || vec![(1u32, 2u32); n];
        let (a, b) = (plain_key(0, 0), plain_key(1, 0));
        assert!(
            c.get_or_insert_plain(a, 48, rows(6)).is_none(),
            "over the cap"
        );
        assert_eq!(c.get_or_insert_plain(a, 40, rows(5)).unwrap().len(), 5);
        c.get_or_insert((0, 0), || row_bytes(1)).unwrap();
        c.get_or_insert((0, 1), || row_bytes(2)).unwrap();
        assert_eq!(c.resident_bytes(), 60);
        // A second list evicts the oldest entries, never exceeding the budget.
        assert!(c.get_or_insert_plain(b, 40, rows(5)).is_some());
        assert!(c.resident_bytes() <= 80);
        assert!(c.plain_stats().0.contains(&1));
        for r in 2..8 {
            c.get_or_insert((0, r), || row_bytes(r as usize)).unwrap();
        }
        assert!(c.resident_bytes() <= 80);
    }

    #[test]
    fn plain_only_keeps_no_chunks() {
        let c = ChunkCache::plain_only(100);
        let calls = AtomicUsize::new(0);
        for _ in 0..2 {
            c.get_or_insert((0, 0), || {
                calls.fetch_add(1, Ordering::Relaxed);
                row_bytes(1)
            })
            .unwrap();
        }
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(
            c.get_or_insert_plain(plain_key(0, 0), 80, || vec![(0, 0); 10])
                .is_some()
        );
        assert_eq!(c.plain_stats(), (vec![0], 80));
    }

    #[test]
    fn owners_do_not_collide() {
        let c = ChunkCache::new(100);
        let (a, b) = (c.register(), c.register());
        assert_ne!(a, b);
        assert_eq!(
            &*c.get_or_insert((a, 0), || row_bytes(1)).unwrap(),
            &[1u8; 10]
        );
        assert_eq!(
            &*c.get_or_insert((b, 0), || row_bytes(2)).unwrap(),
            &[2u8; 10]
        );
    }
}
