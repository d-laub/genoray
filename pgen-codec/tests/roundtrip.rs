//! Round-trip properties (`encode → PgenFile → decode == model`) and malformed-input
//! robustness (truncation, random bytes, bit flips) for the PGEN decoder.
#![cfg(feature = "testenc")]

use pgen_codec::{
    PgenError,
    reader::{DecodedVariant, PgenFile, SampleMap, Want},
    testenc::{
        DosageLayout, EncodeOpts, Encoded, MainChoice, ModelVariant, arb_dataset, encode,
        encode_sparse,
    },
};
use proptest::{
    prelude::*,
    strategy::ValueTree,
    test_runner::{Config as PtConfig, TestRunner},
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

// ------------------------------------------------------------- counting allocator

/// Tracks live and peak heap bytes per thread, so concurrently running tests don't pollute
/// each other's measurements.
struct Counting;

thread_local! {
    static CUR: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn track(delta: isize) {
    // `try_with`: the slots may already be destroyed while a thread is exiting.
    let _ = CUR.try_with(|c| {
        let n = c.get() + delta;
        c.set(n);
        let _ = PEAK.try_with(|p| p.set(p.get().max(n)));
    });
}

#[allow(unsafe_code)]
// SAFETY: forwards every call to `System` unchanged and only adds bookkeeping.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        track(l.size() as isize);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        track(l.size() as isize);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        track(-(l.size() as isize));
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        track(new as isize - l.size() as isize);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// Runs `f`, returning its result and the peak heap growth (bytes) above the entry level.
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = CUR.with(Cell::get);
    PEAK.with(|p| p.set(base));
    let r = f();
    let peak = PEAK.with(Cell::get);
    (r, (peak - base).max(0) as usize)
}

// ------------------------------------------------------------- temp files

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "pgen-codec-rt-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Writes `enc` as `x.pgen` (+ `x.pgen.pgi` when external); `explicit` passes the index path.
fn write_enc(dir: &TempDir, enc: &Encoded) -> (PathBuf, Option<PathBuf>) {
    let pgen = dir.path("x.pgen");
    fs::write(&pgen, &enc.pgen).unwrap();
    let idx = enc.index.as_ref().map(|i| {
        let p = dir.path("x.pgen.pgi");
        fs::write(&p, i).unwrap();
        p
    });
    (pgen, idx)
}

// ------------------------------------------------------------- model → expected

#[derive(Debug, PartialEq)]
struct Row {
    vidx: u32,
    n_alleles: u32,
    cols: Vec<u32>,
    alleles: Vec<i32>,
    phased: bool,
    unphased: bool,
    /// Bit patterns so NaN == NaN.
    dosage: Vec<u32>,
}

fn from_decoded(o: &DecodedVariant) -> Row {
    Row {
        vidx: o.vidx,
        n_alleles: o.n_alleles,
        cols: o.hap_cols.clone(),
        alleles: o.alleles.clone(),
        phased: o.any_phased_het,
        unphased: o.any_unphased_het,
        dosage: o.dosage.iter().map(|x| x.to_bits()).collect(),
    }
}

/// Expected decode of variant `vidx` over output samples `out_to_file`.
fn expected(vidx: u32, v: &ModelVariant, out_to_file: &[u32], want: Want) -> Row {
    let mut r = Row {
        vidx,
        n_alleles: v.n_alleles,
        cols: vec![],
        alleles: vec![],
        phased: false,
        unphased: false,
        dosage: vec![],
    };
    for (o, &f) in out_to_file.iter().enumerate() {
        let f = f as usize;
        let col = 2 * o as u32;
        let mut hard = f32::NAN;
        match v.gts[f] {
            None => {
                r.cols.extend([col, col + 1]);
                r.alleles.extend([-1, -1]);
            }
            Some((a, b)) => {
                let swapped = a != b && want.phase && v.phase[f] == Some(true);
                let (x, y) = if swapped { (b, a) } else { (a, b) };
                if a != b && want.phase {
                    if v.phase[f].is_some() {
                        r.phased = true;
                    } else {
                        r.unphased = true;
                    }
                }
                for (h, z) in [x, y].into_iter().enumerate() {
                    if z != 0 {
                        r.cols.push(col + h as u32);
                        r.alleles.push(z as i32);
                    }
                }
                hard = f32::from(u8::from(a == 1) + u8::from(b == 1));
            }
        }
        if want.dosage {
            // A stored dosage is the ALT1 dosage: `v - sum(rare)` (spec §2.3.7), which is
            // `per_allele[0]` in the model. `sum(rare) > v` is unrepresentable here since
            // `v` is defined as the sum of all `per_allele`, so no case expects `Err`.
            let d = v.dosage.as_ref().and_then(|d| d[f].as_ref());
            r.dosage.push(
                d.map_or(hard, |d| d.per_allele[0] as f32 / 16384.0)
                    .to_bits(),
            );
        }
    }
    r
}

fn decode_rows(
    f: &PgenFile,
    lo: u32,
    hi: u32,
    map: &SampleMap,
    want: Want,
    hints: &[u32],
) -> Result<Vec<Row>, PgenError> {
    let mut d = f.decoder(lo, hi, map, want)?;
    let mut out = DecodedVariant::default();
    let mut rows = vec![];
    while d.next_variant(hints.get(lo as usize + rows.len()).copied(), &mut out)? {
        rows.push(from_decoded(&out));
    }
    Ok(rows)
}

const BOTH: Want = Want {
    phase: true,
    dosage: true,
};

/// Full check of one dataset: identity, reversed every-other sample, and a sub-range.
fn check_dataset(
    n: u32,
    vars: &[ModelVariant],
    opts: &EncodeOpts,
    range_seed: (u64, u64),
    explicit_index: bool,
) {
    let enc = encode(n, vars, opts);
    let dir = TempDir::new();
    let (pgen, idx) = write_enc(&dir, &enc);
    let f = PgenFile::open(&pgen, if explicit_index { idx.as_deref() } else { None }, n)
        .unwrap_or_else(|e| panic!("open failed: {e} (mode {:#x})", opts.mode));
    let m = vars.len() as u32;
    assert_eq!(f.header().n_variants(), m);
    // Hints: header counts when stored; otherwise supply the .pvar-style count.
    let hints: Vec<u32> = vars.iter().map(|v| v.n_alleles).collect();
    let hints: &[u32] = if opts.store_allele_counts && opts.mode >= 0x10 && range_seed.0 % 2 == 0 {
        &[]
    } else {
        &hints
    };

    let ident: Vec<u32> = (0..n).collect();
    let rev: Vec<u32> = (0..n).step_by(2).rev().collect();
    let (lo, hi) = {
        let (a, b) = (
            range_seed.0 % (u64::from(m) + 1),
            range_seed.1 % (u64::from(m) + 1),
        );
        (a.min(b) as u32, a.max(b) as u32)
    };
    for (map_ids, sm) in [
        (&ident, SampleMap::identity(n)),
        (&rev, SampleMap::new(n, &rev).unwrap()),
    ] {
        for want in [
            BOTH,
            Want::default(),
            Want {
                phase: true,
                dosage: false,
            },
            Want {
                phase: false,
                dosage: true,
            },
        ] {
            for (a, b) in [(0, m), (lo, hi)] {
                let got = decode_rows(&f, a, b, &sm, want, hints).unwrap_or_else(|e| {
                    panic!("decode [{a},{b}) failed: {e} (mode {:#x})", opts.mode)
                });
                let exp: Vec<Row> = (a..b)
                    .map(|i| expected(i, &vars[i as usize], map_ids, want))
                    .collect();
                assert_eq!(got.len(), exp.len());
                for (g, e) in got.iter().zip(&exp) {
                    assert_eq!(
                        g, e,
                        "variant {} want {want:?} types {:?}",
                        e.vidx, enc.types
                    );
                }
            }
        }
    }
}

// ------------------------------------------------------------- (a) round trips

/// Fixed seed and no persistence file: every run explores the same cases, so a CI failure
/// replays locally by running the same test.
fn pt_config(cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases,
        rng_seed: proptest::test_runner::RngSeed::Fixed(0x5eed_5eed),
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

/// Runs `f`; on panic, re-panics naming the input (`ctx`) so non-proptest loops identify it.
fn with_ctx<T>(ctx: impl FnOnce() -> String, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(t) => t,
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("<non-string panic>");
            panic!("{}: {msg}", ctx())
        }
    }
}

proptest! {
    #![proptest_config(pt_config(2000))]

    #[test]
    fn roundtrip_arb_dataset(
        (n, vars, opts) in arb_dataset(),
        seed in any::<(u64, u64)>(),
        explicit in any::<bool>(),
    ) {
        check_dataset(n, &vars, &opts, seed, explicit);
    }
}

/// Tiny deterministic generator for the explicit-N cases.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn simple_variants(n: u32, m: usize, rng: &mut Lcg) -> Vec<ModelVariant> {
    (0..m)
        .map(|i| {
            // Mix of sparse and dense columns; every 4th variant copies the previous (LD).
            let sparse = i % 3 != 0;
            let cats: Vec<u8> = (0..n)
                .map(|_| {
                    let r = rng.next() % 100;
                    if sparse && r < 94 {
                        0
                    } else {
                        (rng.next() % 4) as u8
                    }
                })
                .collect();
            let mut v = ModelVariant::from_cats(&cats);
            for (s, g) in v.gts.iter().enumerate() {
                if matches!(g, Some((0, 1))) && rng.next() % 3 == 0 {
                    v.phase[s] = Some(rng.next() % 2 == 0);
                }
            }
            v
        })
        .collect()
}

#[test]
fn roundtrip_explicit_sample_counts() {
    for n in [1u32, 2, 3, 7, 8, 15, 16, 31, 32, 33, 255, 256, 257] {
        let mut rng = Lcg(u64::from(n));
        let mut vars = simple_variants(n, 24, &mut rng);
        let dup = vars[3].clone();
        vars.insert(4, dup);
        let mut choices = vec![MainChoice::Auto];
        choices.extend((0..8).map(MainChoice::ForceType));
        for choice in choices {
            for mode in [0x10u8, 0x11, 0x20, 0x21] {
                let opts = EncodeOpts {
                    mode,
                    main_choice: choice,
                    extensions: mode & 1 == 1,
                    dosage_layout: DosageLayout::Auto,
                    ..Default::default()
                };
                check_dataset(n, &vars, &opts, (n.into(), 7 * u64::from(n)), n % 2 == 0);
            }
        }
        // Fixed-width modes (no phase).
        let mut nophase = vars.clone();
        nophase
            .iter_mut()
            .for_each(|v| v.phase.iter_mut().for_each(|p| *p = None));
        for mode in [0x01u8, 0x02] {
            let opts = EncodeOpts {
                mode,
                store_allele_counts: false,
                ..Default::default()
            };
            check_dataset(n, &nophase, &opts, (1, u64::from(n)), false);
        }
    }
}

/// Many-allele sites: patch allele-index widths and allele-count widths at the 8/16/24-bit
/// boundaries (A-2 and A-1 straddle 255/256/65535/65536).
#[test]
fn roundtrip_many_alts() {
    use pgen_codec::testenc::ModelDosage;
    let n = 6usize;
    for a in [255u32, 256, 257, 300, 65536 + 3] {
        let (x, y) = (a - 2, a - 1);
        let dose = |per: &[(usize, u16)]| {
            let mut v = vec![0u16; (a - 1) as usize];
            for &(i, u) in per {
                v[i] = u;
            }
            ModelDosage {
                per_allele: v,
                dphase: None,
            }
        };
        let mut v = ModelVariant {
            n_alleles: a,
            gts: vec![
                Some((0, y)),
                Some((1, y)),
                Some((x, y)),
                None,
                Some((y, y)),
                Some((0, 0)),
            ],
            phase: vec![Some(true), Some(false), Some(true), None, None, None],
            dosage: None,
        };
        let plain = v.clone();
        // Stored dosages incl. a rare ALT (index a-2 = ALT a-1) on a het and a hom.
        v.dosage = Some(vec![
            Some(dose(&[((a - 2) as usize, 16384)])),
            Some(dose(&[(0, 16384), ((a - 2) as usize, 16384)])),
            None,
            None,
            Some(dose(&[((a - 2) as usize, 32768)])),
            None,
        ]);
        assert_eq!(v.gts.len(), n);
        // Phased multiallelic hets with dosage would need explicit dosage-phase.
        v.phase = vec![None; n];
        let with_dosage = v;
        for store in [true, false] {
            for mode in [0x10u8, 0x20] {
                for vars in [
                    vec![plain.clone(), with_dosage.clone(), plain.clone()],
                    vec![with_dosage.clone()],
                ] {
                    let opts = EncodeOpts {
                        mode,
                        store_allele_counts: store,
                        ..Default::default()
                    };
                    check_dataset(n as u32, &vars, &opts, (3, 5), mode == 0x20);
                }
            }
        }
    }
}

#[test]
fn roundtrip_huge_n_sparse_only() {
    for n in [65536u32, 65537, 1 << 24, (1 << 24) + 3] {
        sparse_roundtrip(n);
    }
}

fn sparse_roundtrip(n: u32) {
    let vars: Vec<Vec<(u32, u8)>> = vec![
        vec![(0, 1), (7, 2), (n - 1, 3)],
        vec![],
        vec![(100, 2), (1000, 1), (n - 2, 1)],
        vec![(5, 3)],
        vec![(n - 1, 1)],
    ];
    for mode in [0x10u8, 0x20] {
        let opts = EncodeOpts {
            mode,
            ..Default::default()
        };
        let enc = encode_sparse(n, &vars, &opts);
        let dir = TempDir::new();
        let (pgen, idx) = write_enc(&dir, &enc);
        let f = PgenFile::open(&pgen, idx.as_deref(), n).unwrap();
        let sm = SampleMap::identity(n);
        let want = Want {
            phase: true,
            dosage: false,
        };
        let got = decode_rows(&f, 0, vars.len() as u32, &sm, want, &[]).unwrap();
        for (i, (g, v)) in got.iter().zip(&vars).enumerate() {
            let (mut cols, mut alleles) = (vec![], vec![]);
            for &(s, c) in v {
                let col = 2 * s;
                match c {
                    1 => (cols.extend([col + 1]), alleles.push(1)),
                    2 => (cols.extend([col, col + 1]), alleles.extend([1, 1])),
                    _ => (cols.extend([col, col + 1]), alleles.extend([-1, -1])),
                };
            }
            assert_eq!(g.cols, cols, "variant {i}");
            assert_eq!(g.alleles, alleles, "variant {i}");
            assert!(!g.phased);
            assert_eq!(g.unphased, v.iter().any(|e| e.1 == 1), "variant {i}");
        }
    }
}

// ------------------------------------------------------------- malformed input

/// Opens `bytes` (+ optional index) and decodes everything, with every `Want` and hint
/// combination. Returns whether anything reported an error. Must never panic.
fn drain(dir: &TempDir, bytes: &[u8], index: Option<&[u8]>, n: u32) -> bool {
    let pgen = dir.path("g.pgen");
    fs::write(&pgen, bytes).unwrap();
    let idx = index.map(|i| {
        let p = dir.path("g.pgen.pgi");
        fs::write(&p, i).unwrap();
        p
    });
    drain_files(&pgen, idx.as_deref(), n)
}

fn drain_files(pgen: &Path, idx: Option<&Path>, n: u32) -> bool {
    let f = match PgenFile::open(pgen, idx, n) {
        Ok(f) => f,
        Err(_) => return true,
    };
    let m = f.header().n_variants();
    let rev: Vec<u32> = (0..n).step_by(2).rev().collect();
    let maps = [SampleMap::identity(n), SampleMap::new(n, &rev).unwrap()];
    let mut errored = false;
    for sm in &maps {
        for want in [
            BOTH,
            Want::default(),
            Want {
                phase: false,
                dosage: true,
            },
            Want {
                phase: true,
                dosage: false,
            },
        ] {
            for (lo, hi) in [(0, m), (m / 4, m - m / 4)] {
                for hint in [None, Some(2)] {
                    let Ok(mut d) = f.decoder(lo, hi, sm, want) else {
                        errored = true;
                        continue;
                    };
                    let mut out = DecodedVariant::default();
                    loop {
                        match d.next_variant(hint, &mut out) {
                            Ok(true) => {}
                            Ok(false) => break,
                            Err(_) => {
                                errored = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    errored
}

fn sample_datasets(k: usize) -> Vec<(u32, Vec<ModelVariant>, EncodeOpts)> {
    let mut runner = TestRunner::new_with_rng(
        PtConfig::default(),
        proptest::test_runner::TestRng::deterministic_rng(
            proptest::test_runner::RngAlgorithm::ChaCha,
        ),
    );
    (0..k)
        .map(|_| arb_dataset().new_tree(&mut runner).unwrap().current())
        .collect()
}

#[test]
fn every_prefix_truncation_errors() {
    for (di, (n, vars, opts)) in sample_datasets(20).into_iter().enumerate() {
        let enc = encode(n, &vars, &opts);
        let dir = TempDir::new();
        let full = enc.pgen.len();
        // The extension footer (`03 'f' 't' 'r'`) is opaque to the decoder (accepted
        // behaviour): cutting only it leaves a complete set of records, which decodes fine.
        let footer = if opts.extensions && matches!(opts.mode, 0x11 | 0x21) {
            4
        } else {
            0
        };
        // Every prefix for small files, a dense sample (plus the last 64 lengths) otherwise.
        let step = (full / 3000).max(1);
        let lens = (0..full).filter(|l| l % step == 0 || *l + 64 >= full);
        for len in lens {
            let errored = with_ctx(
                || format!("dataset {di}: pgen prefix {len}/{full}"),
                || drain(&dir, &enc.pgen[..len], enc.index.as_deref(), n),
            );
            // PLINK 1 `.bed` has no header counts, so a record-aligned prefix is a valid
            // smaller file; everything else must be rejected.
            if opts.mode != 0x01 && len + footer < full {
                assert!(
                    errored,
                    "prefix {len}/{full} of mode {:#x} (fmt {}) decoded cleanly",
                    opts.mode, enc.header_fmt
                );
            }
        }
        if let Some(idx) = &enc.index {
            let pgen = dir.path("g.pgen");
            fs::write(&pgen, &enc.pgen).unwrap();
            for len in 0..idx.len() {
                let errored = with_ctx(
                    || format!("dataset {di}: index prefix {len}/{}", idx.len()),
                    || drain(&dir, &enc.pgen, Some(&idx[..len]), n),
                );
                assert!(errored, "index prefix {len}/{} decoded cleanly", idx.len());
            }
        }
    }
}

const MODES: [u8; 8] = [0x01, 0x02, 0x03, 0x04, 0x10, 0x11, 0x20, 0x21];

fn alloc_bound(len: usize) -> usize {
    64 * len + (16 << 20)
}

proptest! {
    #![proptest_config(pt_config(4000))]

    #[test]
    fn random_bytes_never_panic_and_stay_bounded(
        mode in prop::sample::select(MODES.to_vec()),
        body in prop::collection::vec(any::<u8>(), 0..2048),
        index in prop::option::of(prop::collection::vec(any::<u8>(), 0..512)),
        n in prop_oneof![1u32..=64, 1u32..=100_000, 1u32..=(1 << 20)],
    ) {
        let mut bytes = vec![0x6c, 0x1b, mode];
        bytes.extend(&body);
        let dir = TempDir::new();
        let len = bytes.len() + index.as_ref().map_or(0, Vec::len);
        // Allocated before measurement; its size is n, not input-derived.
        let (_, peak) = peak_of(|| drain(&dir, &bytes, index.as_deref(), n));
        prop_assert!(peak < alloc_bound(len) + 16 * n as usize,
            "peak {peak} for input {len} n {n}");
    }

    /// Valid files with a random byte range overwritten: gets past the header checks.
    #[test]
    fn corrupted_valid_files_never_panic(
        (n, vars, opts) in arb_dataset(),
        at in any::<u64>(),
        junk in prop::collection::vec(any::<u8>(), 1..16),
    ) {
        let enc = encode(n, &vars, &opts);
        let mut bytes = enc.pgen.clone();
        let start = (at % bytes.len() as u64) as usize;
        for (i, b) in junk.iter().enumerate() {
            if let Some(x) = bytes.get_mut(start + i) {
                *x = *b;
            }
        }
        let dir = TempDir::new();
        let len = bytes.len();
        let (_, peak) = peak_of(|| drain(&dir, &bytes, enc.index.as_deref(), n));
        prop_assert!(peak < alloc_bound(len) + 16 * n as usize, "peak {peak}");
    }
}

#[test]
fn single_bit_flips_never_panic() {
    for (di, (n, vars, opts)) in sample_datasets(12).into_iter().enumerate() {
        let enc = encode(n, &vars, &opts);
        let dir = TempDir::new();
        let mut buf = enc.pgen.clone();
        let step = (buf.len() * 8 / 4000).max(1);
        for bit in (0..buf.len() * 8).step_by(step) {
            buf[bit / 8] ^= 1 << (bit % 8);
            let (_, peak) = with_ctx(
                || format!("dataset {di}: pgen bit {bit} (byte {})", bit / 8),
                || peak_of(|| drain(&dir, &buf, enc.index.as_deref(), n)),
            );
            assert!(
                peak < alloc_bound(buf.len()) + 16 * n as usize,
                "dataset {di} bit {bit}: peak {peak}"
            );
            buf[bit / 8] ^= 1 << (bit % 8);
        }
        if let Some(idx) = &enc.index {
            let mut ib = idx.clone();
            for bit in (0..ib.len() * 8).step_by((ib.len() * 8 / 1000).max(1)) {
                ib[bit / 8] ^= 1 << (bit % 8);
                let (_, peak) = with_ctx(
                    || format!("dataset {di}: index bit {bit} (byte {})", bit / 8),
                    || peak_of(|| drain(&dir, &enc.pgen, Some(&ib), n)),
                );
                assert!(
                    peak < alloc_bound(ib.len() + enc.pgen.len()) + 16 * n as usize,
                    "dataset {di} index bit {bit}: peak {peak}"
                );
                ib[bit / 8] ^= 1 << (bit % 8);
            }
        }
    }
}

proptest! {
    #![proptest_config(pt_config(3000))]

    /// Valid header and index, one record's bytes replaced by random bytes of the same
    /// length (rewriting lengths would mean re-encoding the header). Reaches the per-track
    /// parsers with attacker-controlled content.
    #[test]
    fn random_record_content_never_panics(
        (n, vars, opts) in arb_dataset(),
        pick in any::<u64>(),
        junk in prop::collection::vec(any::<u8>(), 1..64),
        whole in any::<bool>(),
    ) {
        if opts.mode < 0x10 {
            return Ok(());
        }
        let enc = encode(n, &vars, &opts);
        let dir = TempDir::new();
        let (pgen, idx) = write_enc(&dir, &enc);
        let f = PgenFile::open(&pgen, idx.as_deref(), n).unwrap();
        let mut recs = vec![];
        f.header().records(0, vars.len() as u32, &mut recs).unwrap();
        drop(f);
        let r = recs[(pick % recs.len() as u64) as usize];
        if r.len == 0 {
            return Ok(());
        }
        let mut bytes = enc.pgen.clone();
        let span = &mut bytes[r.offset as usize..r.offset as usize + r.len as usize];
        // Either overwrite the whole record or just a random window of it.
        let start = if whole { 0 } else { (pick >> 32) as usize % span.len() };
        for (i, x) in span[start..].iter_mut().enumerate() {
            *x = junk[i % junk.len()];
        }
        let len = bytes.len();
        let (_, peak) = peak_of(|| drain(&dir, &bytes, enc.index.as_deref(), n));
        prop_assert!(peak < alloc_bound(len) + 16 * n as usize, "peak {peak}");
    }
}
