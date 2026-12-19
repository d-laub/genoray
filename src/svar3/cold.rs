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
//! byte-bounded LRU of decoded chunks (plus H's plain site rows and the
//! hap-dictionary pattern masks) shared by all the contig readers of a store.
//! Hot (mmapped) chunks never touch it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};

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

/// Compact-read demand (stored chunk bytes decoded against an evicted
/// window) that admits rebuilding it, as a multiple of the window's plain
/// bytes. Measured on GDC chr1 (1 Mb tiles, ~0.9 MB windows, 8 threads, CPU
/// seconds, `scripts/bench_svar3/cold_read_bench.py`): building costs ~2 ns
/// per plain byte and a compact-read chunk costs ~22 ns more per stored byte
/// than a plain one, so a rebuild breaks even after ~0.1x demand; rebuilding
/// at once (0) costs +47% CPU on cyclic and random scans that outrun the
/// share, while 1 matches reading compact there and beats 16 by ~25% when
/// the working set moves (16 waits ~680 chunk reads, ~250 ms of compact
/// penalty, to save a ~2 ms build).
pub const REBUILD_DEMAND: u64 = 1;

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
    use std::io::Read;
    match codec {
        Codec::Hot => Ok(super::chunk::chunk_uses_hap_dict(stored)),
        Codec::H => Ok(super::cold_h::stored_is_dict(stored)),
        Codec::Z => {
            let mut head = Vec::with_capacity(8);
            zstd::Decoder::new(stored)
                .and_then(|d| d.take(8).read_to_end(&mut head))
                .map_err(|_| ChunkError::Corrupt("z: bad zstd frame"))?;
            Ok(super::chunk::chunk_uses_hap_dict(&head))
        }
    }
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

/// Cache key of a pattern-mask entry: (owner, chunk-index row, window).
pub type MaskKey = (u32, u64, u32);

/// A dictionary window's decoded pattern masks ([`ChunkCache::get_or_insert_masks`]).
pub type PatMasks = Arc<[u64]>;

/// Fixed per-entry overhead charged on top of a mask's words.
const MASK_OVERHEAD: u64 = 32;

/// A site list's rows as plain `(pos, key)`.
pub type PlainRows = Arc<[(u32, u32)]>;

/// Cache key of a plain-row window: (owner, list = callset * 2 + class, tile).
pub type PlainKey = (u32, u32, u64);

/// The key of `owner`'s plain rows for tile `tile` of the list `list`.
pub fn plain_key(owner: u32, list: usize, tile: u64) -> PlainKey {
    (owner, list as u32, tile)
}

impl Weigh for PatMasks {
    fn weigh(&self) -> u64 {
        std::mem::size_of_val(&**self) as u64 + MASK_OVERHEAD
    }
}

/// Resident size of a cached value.
trait Weigh {
    fn weigh(&self) -> u64;
}

impl Weigh for Arc<[u8]> {
    fn weigh(&self) -> u64 {
        self.len() as u64
    }
}

impl Weigh for PlainRows {
    fn weigh(&self) -> u64 {
        std::mem::size_of_val(&**self) as u64
    }
}

/// A recency-ordered map with a byte count; eviction policy is the caller's.
#[derive(Debug)]
struct Lru<K, V> {
    /// key -> (value, recency tick).
    map: HashMap<K, (V, u64)>,
    /// recency tick -> key, oldest first.
    order: BTreeMap<u64, K>,
    tick: u64,
    bytes: u64,
}

impl<K, V> Default for Lru<K, V> {
    fn default() -> Self {
        Lru {
            map: HashMap::new(),
            order: BTreeMap::new(),
            tick: 0,
            bytes: 0,
        }
    }
}

impl<K: std::hash::Hash + Eq + Copy, V: Weigh + Clone> Lru<K, V> {
    fn touch(&mut self, key: K) -> Option<V> {
        let (v, old) = self.map.get_mut(&key)?;
        self.order.remove(old);
        self.tick += 1;
        *old = self.tick;
        self.order.insert(self.tick, key);
        Some(v.clone())
    }

    /// Remove the least recently used entry.
    fn pop_oldest(&mut self) -> Option<K> {
        let (_, key) = self.order.pop_first()?;
        if let Some((v, _)) = self.map.remove(&key) {
            self.bytes -= v.weigh();
        }
        Some(key)
    }

    fn insert(&mut self, key: K, v: V) {
        self.tick += 1;
        self.order.insert(self.tick, key);
        self.bytes += v.weigh();
        if let Some((old, t)) = self.map.insert(key, (v, self.tick)) {
            self.order.remove(&t);
            self.bytes -= old.weigh();
        }
    }
}

/// Multiply-rotate hasher (Fx) for [`MaskKey`]: a lookup per probed window
/// per slab makes SipHash a measurable part of a dictionary slab.
#[derive(Default, Clone, Copy)]
struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u32(&mut self, n: u32) {
        self.write_u64(n as u64);
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// The pattern masks, with the recency of each (a tick stamped on every
/// hit). Hits are the hot operation, so they only stamp; eviction, rare
/// (only past the share), scans for the oldest.
#[derive(Debug, Default)]
struct MaskLru {
    map: HashMap<MaskKey, (PatMasks, u64), std::hash::BuildHasherDefault<FxHasher>>,
    tick: u64,
    bytes: u64,
}

impl std::fmt::Debug for FxHasher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FxHasher")
    }
}

impl MaskLru {
    fn touch(&mut self, key: MaskKey) -> Option<PatMasks> {
        let (v, t) = self.map.get_mut(&key)?;
        self.tick += 1;
        *t = self.tick;
        Some(v.clone())
    }

    /// Evict the least recently used entries until `incoming` more bytes fit
    /// within `room`. One sort per call, and at least an eighth of the
    /// entries go, so a churning cache pays O(log n) per insert amortized,
    /// not a scan.
    fn make_room(&mut self, room: u64, incoming: u64) {
        if self.bytes + incoming <= room {
            return;
        }
        let mut by_age: Vec<(u64, MaskKey)> = self.map.iter().map(|(k, (_, t))| (*t, *k)).collect();
        by_age.sort_unstable();
        let min_drop = by_age.len().div_ceil(8);
        for (i, (_, key)) in by_age.into_iter().enumerate() {
            if i >= min_drop && self.bytes + incoming <= room {
                break;
            }
            let (v, _) = self.map.remove(&key).expect("key just listed");
            self.bytes -= v.weigh();
        }
    }

    fn insert(&mut self, key: MaskKey, v: PatMasks) {
        self.tick += 1;
        self.bytes += v.weigh();
        if let Some((old, _)) = self.map.insert(key, (v, self.tick)) {
            self.bytes -= old.weigh();
        }
    }
}

#[derive(Debug, Default)]
struct State {
    chunks: Lru<Key, Arc<[u8]>>,
    plain: Lru<PlainKey, PlainRows>,
    masks: MaskLru,
    /// Plain lists being built now, and their total bytes (reserved).
    building: HashSet<PlainKey>,
    building_bytes: u64,
    /// Evicted plain lists -> demand (stored chunk bytes) served from the
    /// compact list since their eviction.
    evicted: HashMap<PlainKey, u64>,
    /// Test hooks: plain-list builds started; bytes of rebuilds admitted by
    /// demand; demand counted toward evicted lists' rebuilds.
    builds: u64,
    demand_rebuilt: u64,
    compact_demand: u64,
}

impl State {
    /// Plain bytes resident or being built.
    fn plain_used(&self) -> u64 {
        self.plain.bytes + self.building_bytes
    }

    /// Bytes held by the plain share's tenants: plain rows (resident or
    /// being built) and pattern masks. Chunks get the rest of the budget.
    fn held(&self) -> u64 {
        self.plain_used() + self.masks.bytes
    }
}

/// Byte-bounded cache shared by all the contig readers of one store (each
/// registers an owner id; entries are keyed by `(owner, row)`).
///
/// One budget `B` covers everything the store keeps resident across
/// queries: decoded cold chunks, and the plain-row expansions of site lists
/// that the H codec decodes against (cold design §7). Plain rows are kept
/// per tile window (a tile's rows plus the lookback that deletions reach
/// back through, keyed `(owner, list, tile)`), not per contig list, so a
/// contig list of any size (a biobank chromosome is ~1 GB of plain rows)
/// still gets plain rows tile by tile.
///
/// - Plain rows (resident plus builds in flight) and hap-dictionary pattern
///   masks together never exceed `B / 2`, the plain share, so chunks always
///   keep at least the other half, and a chunk insert never evicts plain
///   rows or masks. A mask insert evicts the oldest chunks if the chunks,
///   plain rows and masks together would pass `B`. Plain lists evict each
///   other least recently used.
///   Masks (one entry per dictionary window, keyed `(owner, row, window)`)
///   evict each other least recently used (in batches), are never cached past what the
///   plain rows leave of the share (they never evict plain rows), and are
///   evicted first when a plain list needs the room: a mask is a cache over
///   validated pattern data, so a miss just decodes again. Chunks use the
///   rest of `B`, least recently used.
/// - A mask is decoded outside the lock; that transient buffer (one
///   window's masks, per decoding task) is not counted, unlike a plain
///   list build, which is reserved.
/// - A window is built by one task at a time, outside the cache lock, with
///   its bytes reserved against the plain share before it starts: transient
///   build memory is inside the budget. Another task wanting the same window
///   meanwhile waits for it (a build is milliseconds and every block of the
///   tile wants the same rows). A builder never needs the rayon pool, so
///   waiting on it cannot deadlock.
/// - The H decoder reads the compact list row by row instead of building a
///   window when it is over the plain share, or when builds in flight hold
///   the share.
/// - Rebuilds are admitted by demand. A list never built before is built on
///   first use. An evicted list that fits without evicting another is
///   rebuilt at once. Otherwise it is read compact, and each such read adds
///   its demand (the stored bytes of the chunk being decoded) to the list's
///   count; once the count reaches [`REBUILD_DEMAND`] times the list's plain
///   bytes, the list is rebuilt (evicting the least recently used lists)
///   and the count restarts at its next eviction. So a list in use regains
///   the share after a bounded amount of compact work, lists nobody asks
///   for lose it, and lists that do not fit together (several callsets,
///   SNP + indel) rebuild at most once per `REBUILD_DEMAND x` list bytes of
///   chunks decoded against them, never per chunk.
///
/// A reader that is mid-decode keeps its entries alive past eviction.
#[derive(Debug)]
pub struct ChunkCache {
    max_bytes: u64,
    /// The plain share: cap on plain rows resident plus being built.
    plain_cap: u64,
    /// Keep decoded chunks (false: plain rows only).
    keep_chunks: bool,
    inner: Mutex<State>,
    /// Signalled when a plain build ends (resident, failed or unwound).
    built: Condvar,
    next_owner: AtomicU32,
}

/// Releases a build reservation, also on unwind.
struct Building<'a> {
    cache: &'a ChunkCache,
    key: PlainKey,
    bytes: u64,
}

impl Drop for Building<'_> {
    fn drop(&mut self) {
        let mut g = self.cache.lock();
        g.building.remove(&self.key);
        g.building_bytes -= self.bytes;
        drop(g);
        self.cache.built.notify_all();
    }
}

impl ChunkCache {
    pub fn new(max_bytes: u64) -> Self {
        ChunkCache {
            max_bytes,
            plain_cap: max_bytes / 2,
            keep_chunks: true,
            inner: Mutex::new(State::default()),
            built: Condvar::new(),
            next_owner: AtomicU32::new(0),
        }
    }

    /// A cache that keeps no decoded chunks, only plain site rows (up to
    /// half of `max_bytes`, like [`ChunkCache::new`]): for one-pass readers
    /// (store rewrites).
    pub fn plain_only(max_bytes: u64) -> Self {
        ChunkCache {
            keep_chunks: false,
            ..ChunkCache::new(max_bytes)
        }
    }

    /// A fresh owner id for one contig reader.
    pub fn register(&self) -> u32 {
        self.next_owner.fetch_add(1, Ordering::Relaxed)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Bytes currently resident (decoded chunks, plain rows, pattern masks).
    pub fn resident_bytes(&self) -> u64 {
        let g = self.lock();
        g.chunks.bytes + g.plain.bytes + g.masks.bytes
    }

    /// Bytes of pattern masks resident. Test hook.
    pub fn mask_bytes(&self) -> u64 {
        self.lock().masks.bytes
    }

    /// Owner ids with resident plain rows, their total bytes, and the number
    /// of plain-list builds so far. Test hook.
    pub fn plain_stats(&self) -> (Vec<u32>, u64, u64) {
        let g = self.lock();
        let mut owners: Vec<u32> = g.plain.map.keys().map(|&(o, _, _)| o).collect();
        owners.sort_unstable();
        owners.dedup();
        (owners, g.plain.bytes, g.builds)
    }

    /// Bytes of rebuilds admitted by demand, and the demand counted toward
    /// evicted lists' rebuilds: `REBUILD_DEMAND x` the first is at most the
    /// second. Test hook.
    pub fn rebuild_stats(&self) -> (u64, u64) {
        let g = self.lock();
        (g.demand_rebuilt, g.compact_demand)
    }

    /// The decoded bytes of `key`: cached, or produced by `f` (run outside
    /// the lock, so a slow decode does not block other rows; two threads
    /// racing on a row both decode, harmlessly). An entry that does not fit
    /// beside the plain rows (or any entry, for a plain-only cache) is
    /// returned but not cached. Evicts least recently used chunks to stay
    /// within the budget.
    pub fn get_or_insert(
        &self,
        key: Key,
        f: impl FnOnce() -> Result<Vec<u8>, ReadError>,
    ) -> Result<Arc<[u8]>, ReadError> {
        if let Some(hit) = self.lock().chunks.touch(key) {
            return Ok(hit);
        }
        let data: Arc<[u8]> = f()?.into();
        if !self.keep_chunks {
            return Ok(data);
        }
        let mut g = self.lock();
        if let Some(hit) = g.chunks.touch(key) {
            return Ok(hit);
        }
        let len = data.len() as u64;
        let room = self.max_bytes - g.held();
        if len > room {
            return Ok(data);
        }
        while g.chunks.bytes + len > room && g.chunks.pop_oldest().is_some() {}
        g.chunks.insert(key, data.clone());
        Ok(data)
    }

    /// The cached pattern masks of window `key`, if resident.
    pub fn peek_masks(&self, key: MaskKey) -> Option<PatMasks> {
        self.lock().masks.touch(key)
    }

    /// The pattern masks of dictionary window `key` (`bytes` is their size
    /// in bytes, as [`Weigh`] counts them), cached or decoded by `f` (outside
    /// the lock; two tasks racing on a window both decode, harmlessly), or
    /// `None`, without calling `f`, when they cannot be held: `bytes` does
    /// not fit in the plain share beside the plain rows. Evicts least
    /// recently used masks to make room, and then the oldest chunks if the
    /// total passes the budget; never plain rows.
    pub fn get_or_insert_masks(
        &self,
        key: MaskKey,
        bytes: usize,
        f: impl FnOnce() -> Result<Box<[u64]>, ChunkError>,
    ) -> Result<Option<PatMasks>, ChunkError> {
        let bytes = bytes as u64 + MASK_OVERHEAD;
        {
            let mut g = self.lock();
            if let Some(hit) = g.masks.touch(key) {
                return Ok(Some(hit));
            }
            if bytes > self.plain_cap.saturating_sub(g.plain_used()) {
                return Ok(None);
            }
        }
        let m: PatMasks = f()?.into();
        debug_assert_eq!(m.weigh(), bytes);
        let mut g = self.lock();
        if let Some(hit) = g.masks.touch(key) {
            return Ok(Some(hit));
        }
        let room = self.plain_cap.saturating_sub(g.plain_used());
        if bytes > room {
            return Ok(Some(m)); // plain rows grew meanwhile: use, not keep
        }
        g.masks.make_room(room, bytes);
        g.masks.insert(key, m.clone());
        // Chunks may fill the whole budget while masks are small: give back
        // what the masks now hold.
        while g.chunks.bytes + g.held() > self.max_bytes && g.chunks.pop_oldest().is_some() {}
        Ok(Some(m))
    }

    /// The plain rows of the list `key`, cached or built by `f` (outside the
    /// lock, see the type doc), or `None`, without calling `f`, when the
    /// caller should read the compact list instead: `bytes` (the size of the
    /// rows) cannot be reserved within the plain share, the list is being
    /// built by another task, or it was evicted and its compact-read demand
    /// has not yet reached [`REBUILD_DEMAND`] x `bytes`. `demand` is the
    /// stored size of the chunk the caller is decoding.
    pub fn get_or_insert_plain(
        &self,
        key: PlainKey,
        bytes: u64,
        demand: u64,
        f: impl FnOnce() -> Vec<(u32, u32)>,
    ) -> Option<PlainRows> {
        if bytes > self.plain_cap {
            return None;
        }
        let guard = {
            let mut g = self.lock();
            loop {
                if let Some(hit) = g.plain.touch(key) {
                    return Some(hit);
                }
                if !g.building.contains(&key) {
                    break;
                }
                // Another task is building this window (milliseconds):
                // wait for it, every decoder of the tile wants the same rows.
                g = self.built.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            if g.building_bytes + bytes > self.plain_cap {
                return None; // in-flight builds hold the share
            }
            let fits = g.plain_used() + bytes <= self.plain_cap;
            if let Some(seen) = g.evicted.get_mut(&key) {
                if !fits {
                    *seen = seen.saturating_add(demand);
                    let wait = *seen < REBUILD_DEMAND.saturating_mul(bytes);
                    g.compact_demand += demand;
                    if wait {
                        return None;
                    }
                    g.demand_rebuilt += bytes;
                }
                g.evicted.remove(&key);
            }
            // Masks give way to the list first.
            if g.held() + bytes > self.plain_cap {
                let keep = self.plain_cap.saturating_sub(g.plain_used() + bytes);
                g.masks.make_room(keep, 0);
            }
            // Room among the plain rows, evicting resident lists.
            while g.plain_used() + bytes > self.plain_cap {
                let old = g
                    .plain
                    .pop_oldest()
                    .expect("resident plain rows fill the gap");
                g.evicted.insert(old, 0);
            }
            // And in the whole budget, evicting chunks.
            while g.chunks.bytes + g.held() + bytes > self.max_bytes
                && g.chunks.pop_oldest().is_some()
            {}
            g.building.insert(key);
            g.building_bytes += bytes;
            g.builds += 1;
            Building {
                cache: self,
                key,
                bytes,
            }
        };
        let rows: PlainRows = f().into();
        debug_assert_eq!(rows.weigh(), bytes);
        let mut g = self.lock();
        g.building.remove(&key);
        g.building_bytes -= bytes;
        std::mem::forget(guard);
        g.plain.insert(key, rows.clone());
        drop(g);
        self.built.notify_all();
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
        let c = ChunkCache::new(80); // plain share 40 bytes
        let rows = |n: usize| move || vec![(1u32, 2u32); n];
        let (a, b) = (plain_key(0, 0, 0), plain_key(1, 0, 0));
        assert!(
            c.get_or_insert_plain(a, 48, 1, rows(6)).is_none(),
            "over the share"
        );
        assert_eq!(c.get_or_insert_plain(a, 40, 1, rows(5)).unwrap().len(), 5);
        // Chunks fill the rest of the budget and never evict plain rows.
        for r in 0..8 {
            c.get_or_insert((0, r), || row_bytes(r as usize)).unwrap();
        }
        assert_eq!(c.resident_bytes(), 80);
        assert_eq!(c.plain_stats(), (vec![0], 40, 1));
        // A second list evicts the first (LRU among plain lists).
        assert!(c.get_or_insert_plain(b, 40, 1, rows(5)).is_some());
        assert_eq!(c.plain_stats(), (vec![1], 40, 2));
        assert!(c.resident_bytes() <= 80);
    }

    #[test]
    fn evicted_list_is_rebuilt_on_demand() {
        let c = ChunkCache::new(80); // plain share 40
        let rows = |n: usize| move || vec![(0u32, 0u32); n];
        let k = |i: usize| plain_key(0, i, 0);
        let need = REBUILD_DEMAND * 24;
        // Every list built once, then a and b alternate: they do not fit
        // together.
        c.get_or_insert_plain(k(0), 24, 1, rows(3));
        c.get_or_insert_plain(k(1), 24, 1, rows(3)); // evicts a
        assert_eq!(c.plain_stats().2, 2);
        // a is read compact until its demand reaches REBUILD_DEMAND x 24.
        let mut served = 0;
        while c.get_or_insert_plain(k(0), 24, 4, rows(3)).is_none() {
            served += 4;
            assert!(served < need + 4, "a never came back");
        }
        assert_eq!(served + 4, need.max(4).div_ceil(4) * 4);
        assert_eq!(c.plain_stats(), (vec![0], 24, 3));
        // b, evicted by a's return, needs its own demand.
        assert!(c.get_or_insert_plain(k(1), 24, 4, rows(3)).is_none());
        // Alternating one chunk at a time: one rebuild per `need` of demand
        // per list, not one per chunk.
        for _ in 0..100 {
            c.get_or_insert_plain(k(0), 24, 4, rows(3));
            c.get_or_insert_plain(k(1), 24, 4, rows(3));
        }
        let builds = c.plain_stats().2;
        assert!(builds <= 3 + 2 * 100 * 4 / need + 2, "{builds}");
        let (rebuilt, demand) = c.rebuild_stats();
        assert!(REBUILD_DEMAND * rebuilt <= demand, "{rebuilt} {demand}");
        // A list that fits beside the resident ones is rebuilt freely.
        let big = ChunkCache::new(200);
        for _ in 0..3 {
            big.get_or_insert_plain(k(0), 24, 1, rows(3));
            big.get_or_insert_plain(k(1), 24, 1, rows(3));
        }
        assert_eq!(big.plain_stats().2, 2);
    }

    #[test]
    fn concurrent_askers_wait_for_one_build() {
        let c = ChunkCache::new(1000);
        let k = plain_key(0, 0, 0);
        let calls = AtomicUsize::new(0);
        let (go, started) = (std::sync::Barrier::new(2), std::sync::Barrier::new(2));
        std::thread::scope(|sc| {
            let builder = sc.spawn(|| {
                c.get_or_insert_plain(k, 8, 1, || {
                    calls.fetch_add(1, Ordering::Relaxed);
                    started.wait();
                    go.wait();
                    vec![(7, 7)]
                })
            });
            started.wait();
            // Builds in flight count against the plain share (500).
            assert!(
                c.get_or_insert_plain(plain_key(0, 1, 0), 496, 1, || unreachable!())
                    .is_none()
            );
            // The same window is waited for, not built twice nor read compact.
            let waiter = sc.spawn(|| c.get_or_insert_plain(k, 8, 1, || unreachable!()));
            std::thread::sleep(std::time::Duration::from_millis(50));
            go.wait();
            assert_eq!(&*builder.join().unwrap().unwrap(), &[(7, 7)]);
            assert_eq!(&*waiter.join().unwrap().unwrap(), &[(7, 7)]);
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(c.plain_stats().2, 1);
    }

    #[test]
    fn windows_of_one_list_are_separate_entries() {
        let c = ChunkCache::new(1000);
        for tile in 0..3 {
            let k = plain_key(0, 0, tile);
            assert_eq!(
                &*c.get_or_insert_plain(k, 8, 1, || vec![(tile as u32, 0)])
                    .unwrap(),
                &[(tile as u32, 0)]
            );
        }
        assert_eq!(c.plain_stats(), (vec![0], 24, 3));
        assert!(c.resident_bytes() <= 1000);
    }

    /// Mixed churn of chunks, plain windows and masks never takes the cache
    /// past its budget; entries a task still holds (the per-task pin of up
    /// to 64 decoded chunks, outside the budget) stay valid after eviction.
    #[test]
    fn churn_stays_within_budget_with_pinned_entries() {
        let budget = 4000u64;
        let c = ChunkCache::new(budget);
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut pinned: Vec<(Arc<[u8]>, u8)> = Vec::new();
        for i in 0..5000u64 {
            match next() % 3 {
                0 => {
                    let row = next() % 50;
                    let n = 1 + (next() % 300) as usize;
                    let d = c
                        .get_or_insert((0, row), || Ok(vec![row as u8; n]))
                        .unwrap();
                    assert!(d.iter().all(|&b| b == row as u8));
                    if pinned.len() < 64 {
                        pinned.push((d, row as u8));
                    }
                }
                1 => {
                    let tile = next() % 20;
                    let n = 1 + (next() % 80) as usize;
                    let r =
                        c.get_or_insert_plain(plain_key(0, 0, tile), n as u64 * 8, 1 << 20, || {
                            vec![(tile as u32, 0); n]
                        });
                    if let Some(r) = r {
                        assert!(r.iter().all(|&(p, _)| p == tile as u32));
                    }
                }
                _ => {
                    let w = (next() % 30) as u32;
                    let n = 1 + (next() % 40) as usize;
                    let m = c
                        .get_or_insert_masks((0, 0, w), n * 8, || Ok(vec![w as u64; n].into()))
                        .unwrap();
                    if let Some(m) = m {
                        assert!(m.iter().all(|&v| v == w as u64));
                    }
                }
            }
            assert!(
                c.resident_bytes() <= budget,
                "step {i}: {}",
                c.resident_bytes()
            );
        }
        // Evicted-but-pinned chunks are intact.
        assert!(pinned.iter().all(|(d, v)| d.iter().all(|b| b == v)));
        let pin_bytes: usize = pinned.iter().map(|(d, _)| d.len()).sum();
        assert!(pin_bytes as u64 <= 64 * 300);
    }

    #[test]
    fn panicking_build_releases_its_reservation() {
        let c = ChunkCache::new(100);
        let k = plain_key(0, 0, 0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c.get_or_insert_plain(k, 40, 1, || panic!("boom"))
        }));
        assert!(r.is_err());
        assert!(
            c.get_or_insert_plain(k, 40, 1, || vec![(0, 0); 5])
                .is_some()
        );
    }

    #[test]
    fn plain_only_keeps_no_chunks() {
        let c = ChunkCache::plain_only(100); // plain share 50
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
            c.get_or_insert_plain(plain_key(0, 0, 0), 80, 1, || vec![(0, 0); 10])
                .is_none()
        );
        assert!(
            c.get_or_insert_plain(plain_key(0, 0, 0), 48, 1, || vec![(0, 0); 6])
                .is_some()
        );
        assert_eq!(c.plain_stats(), (vec![0], 48, 1));
    }

    fn mask(n: usize) -> impl FnOnce() -> Result<Box<[u64]>, ChunkError> {
        move || Ok(vec![n as u64; n].into_boxed_slice())
    }

    #[test]
    fn masks_share_the_plain_share_and_evict() {
        let c = ChunkCache::new(400); // plain share 200
        let sz = MASK_OVERHEAD as usize;
        let k = |w: u32| (0u32, 0u64, w);
        // 8 words = 64 bytes + overhead = 96 each: two fit in 200.
        for w in 0..3 {
            assert_eq!(
                c.get_or_insert_masks(k(w), 64, mask(8))
                    .unwrap()
                    .unwrap()
                    .len(),
                8
            );
        }
        assert_eq!(c.mask_bytes(), 2 * (64 + sz as u64));
        assert!(c.peek_masks(k(0)).is_none(), "oldest evicted");
        assert!(c.peek_masks(k(2)).is_some());
        // A hit does not call the decoder.
        c.get_or_insert_masks(k(2), 64, || unreachable!()).unwrap();
        // Over the share: not cached, decoder not called.
        assert!(
            c.get_or_insert_masks(k(9), 400, || unreachable!())
                .unwrap()
                .is_none()
        );
        // A plain list evicts masks first and keeps the total within budget.
        assert!(
            c.get_or_insert_plain(plain_key(0, 0, 0), 160, 1, || vec![(0, 0); 20])
                .is_some()
        );
        assert_eq!(c.mask_bytes(), 0);
        assert!(c.resident_bytes() <= 400);
        // Masks never evict plain rows: no room left, not cached.
        assert!(
            c.get_or_insert_masks(k(5), 64, || unreachable!())
                .unwrap()
                .is_none()
        );
        assert_eq!(c.plain_stats().1, 160);
        // Chunks keep their half.
        for r in 0..50 {
            c.get_or_insert((0, r), || row_bytes(r as usize)).unwrap();
        }
        assert!(c.resident_bytes() <= 400);
    }

    #[test]
    fn masks_evict_chunks_to_stay_within_the_budget() {
        let c = ChunkCache::new(100);
        for r in 0..10 {
            c.get_or_insert((0, r), || row_bytes(r as usize)).unwrap();
        }
        assert_eq!(c.resident_bytes(), 100);
        // 18 words = 18 * 8 + 32 = 176 > the share (50): not cached.
        assert!(
            c.get_or_insert_masks((0, 0, 0), 144, mask(18))
                .unwrap()
                .is_none()
        );
        // 1 word = 8 + 32 = 40 fits the share: chunks give way.
        assert!(
            c.get_or_insert_masks((0, 0, 1), 8, mask(1))
                .unwrap()
                .is_some()
        );
        assert_eq!(c.mask_bytes(), 40);
        assert!(c.resident_bytes() <= 100, "{}", c.resident_bytes());
        // Chunks keep at least their half.
        assert!(c.resident_bytes() - c.mask_bytes() >= 50);
    }

    #[test]
    fn mask_churn_stays_bounded_and_correct() {
        let c = ChunkCache::new(40_000); // mask share 20_000
        let n = 5000u32;
        for w in 0..n {
            let m = c
                .get_or_insert_masks((0, 0, w), 8, || Ok(vec![w as u64].into_boxed_slice()))
                .unwrap()
                .unwrap();
            assert_eq!(m[0], w as u64);
            assert!(c.mask_bytes() <= 20_000);
        }
        // Recent windows are resident; whatever is resident is intact.
        assert_eq!(c.peek_masks((0, 0, n - 1)).unwrap()[0], (n - 1) as u64);
        let mut held = 0;
        for w in 0..n {
            if let Some(m) = c.peek_masks((0, 0, w)) {
                assert_eq!(m[0], w as u64);
                held += 1;
            }
        }
        assert_eq!(c.mask_bytes(), held * 40);
        assert!(held > 400, "{held}");
    }

    #[test]
    fn mask_decode_error_is_not_cached() {
        let c = ChunkCache::new(1000);
        let k = (0, 0, 0);
        assert!(
            c.get_or_insert_masks(k, 8, || Err(ChunkError::Corrupt("x")))
                .is_err()
        );
        assert!(c.peek_masks(k).is_none());
        assert_eq!(c.mask_bytes(), 0);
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
