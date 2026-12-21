//! The encoder proper. Every layout rule below cites the spec section it implements.
use super::model::{DosageLayout, EncodeOpts, Encoded, MainChoice, ModelDosage, ModelVariant};

/// `EncodeOpts::header_fmt` value meaning "smallest of formats 0..=7 that fits".
pub const HEADER_AUTO: u8 = 0xff;

const BLOCK: usize = 1 << 16;

// ---------------------------------------------------------------- primitives

fn varint(out: &mut Vec<u8>, mut x: u64) {
    loop {
        let b = (x & 0x7f) as u8;
        x >>= 7;
        if x == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// Number of bytes needed to represent `x` itself (at least 1).
fn width_for(x: u64) -> usize {
    let mut w = 1;
    while w < 8 && (x >> (8 * w)) != 0 {
        w += 1;
    }
    w
}

fn put_le(out: &mut Vec<u8>, x: u64, w: usize) {
    out.extend_from_slice(&x.to_le_bytes()[..w]);
}

/// LSB-first bit writer; element widths up to 64.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    n: usize,
}

impl Bits {
    fn push(&mut self, v: u64, width: u32) {
        for i in 0..width {
            if self.n % 8 == 0 {
                self.bytes.push(0);
            }
            if (v >> i) & 1 == 1 {
                *self.bytes.last_mut().unwrap() |= 1 << (self.n % 8);
            }
            self.n += 1;
        }
    }
    fn pad(&mut self) {
        self.n = self.bytes.len() * 8;
    }
    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn bitarray(n: usize, f: impl Fn(usize) -> bool) -> Vec<u8> {
    let mut b = Bits::default();
    for i in 0..n {
        b.push(u64::from(f(i)), 1);
    }
    b.finish()
}

/// Spec §2.3.1.
fn difflist(ids: &[u32], cats: Option<&[u8]>, n: u32) -> Vec<u8> {
    let l = ids.len();
    assert!(
        l as u64 <= u64::from(n / 8),
        "difflist longer than floor(N/8)"
    );
    let mut out = Vec::new();
    varint(&mut out, l as u64);
    if l == 0 {
        return out;
    }
    assert!(ids.windows(2).all(|w| w[0] < w[1]) && *ids.last().unwrap() < n);
    let g = l.div_ceil(64);
    let w = width_for(u64::from(n));
    let mut sizes = Vec::new();
    let mut deltas = Vec::new();
    for gi in 0..g {
        let (lo, hi) = (gi * 64, (gi * 64 + 64).min(l));
        let start = deltas.len();
        for k in lo + 1..hi {
            varint(&mut deltas, u64::from(ids[k] - ids[k - 1]));
        }
        sizes.push(deltas.len() - start);
    }
    for gi in 0..g {
        put_le(&mut out, u64::from(ids[gi * 64]), w);
    }
    for &s in &sizes[..g - 1] {
        assert!((63..=255 + 63).contains(&s));
        out.push((s - 63) as u8);
    }
    if let Some(cats) = cats {
        assert_eq!(cats.len(), l);
        let mut b = Bits::default();
        for &c in cats {
            b.push(u64::from(c), 2);
        }
        out.extend(b.finish());
    }
    out.extend(deltas);
    out
}

/// Spec §2.3.2.
fn deltalist64(idx: &[u64], e: u64) -> Vec<u8> {
    let l = idx.len();
    let mut out = Vec::new();
    varint(&mut out, l as u64);
    if l == 0 {
        return out;
    }
    assert!(idx.windows(2).all(|w| w[0] < w[1]) && *idx.last().unwrap() < e);
    let g = l.div_ceil(64);
    let w = width_for(e);
    let mut sizes = Vec::new();
    let mut deltas = Vec::new();
    for gi in 0..g {
        let (lo, hi) = (gi * 64, (gi * 64 + 64).min(l));
        let start = deltas.len();
        for k in lo + 1..hi {
            varint(&mut deltas, idx[k] - idx[k - 1]);
        }
        sizes.push(deltas.len() - start);
    }
    for gi in 0..g {
        put_le(&mut out, idx[gi * 64], w);
    }
    for &s in &sizes[..g - 1] {
        put_le(&mut out, s as u64, 2);
    }
    out.extend(deltas);
    out
}

// ---------------------------------------------------------------- main track (§2.3.3)

fn invert(c: u8) -> u8 {
    match c {
        0 => 2,
        2 => 0,
        c => c,
    }
}

fn pack2(cats: &[u8]) -> Vec<u8> {
    let mut b = Bits::default();
    for &c in cats {
        b.push(u64::from(c), 2);
    }
    b.finish()
}

fn diff_entries(cats: &[u8], keep: impl Fn(usize, u8) -> bool) -> (Vec<u32>, Vec<u8>) {
    let mut ids = Vec::new();
    let mut vals = Vec::new();
    for (s, &c) in cats.iter().enumerate() {
        if keep(s, c) {
            ids.push(s as u32);
            vals.push(c);
        }
    }
    (ids, vals)
}

/// All valid main-track encodings `(main type, bytes)` of `cats`. `anchor` = the last
/// non-LD variant's categories when LD compression is permitted here.
fn main_candidates(n: u32, cats: &[u8], anchor: Option<&[u8]>) -> Vec<(u8, Vec<u8>)> {
    let lim = (n / 8) as usize;
    let mut out = vec![(0u8, pack2(cats))];
    if cats.iter().all(|&c| c == 0) {
        out.push((5, Vec::new()));
    }
    for (t, base) in [(4u8, 0u8), (6, 2), (7, 3)] {
        let (ids, vals) = diff_entries(cats, |_, c| c != base);
        if ids.len() <= lim {
            out.push((t, difflist(&ids, Some(&vals), n)));
        }
    }
    // Type 1: every pair of categories; the rest go in the difflist (L < floor(N/16)).
    for lo in 0..4u8 {
        for hi in lo + 1..4 {
            let (ids, vals) = diff_entries(cats, |_, c| c != lo && c != hi);
            if !ids.is_empty() && ids.len() >= (n / 16) as usize {
                continue;
            }
            let mut b = vec![3 * lo + hi];
            b.extend(bitarray(cats.len(), |s| cats[s] == hi));
            b.extend(difflist(&ids, Some(&vals), n));
            out.push((1, b));
        }
    }
    if let Some(a) = anchor {
        let (ids, vals) = diff_entries(cats, |s, c| c != a[s]);
        if ids.len() <= lim {
            out.push((2, difflist(&ids, Some(&vals), n)));
        }
        // Type 3: difflist values live in the anchor's (pre-inversion) space.
        let (ids, _) = diff_entries(cats, |s, c| invert(c) != a[s]);
        if ids.len() <= lim {
            let vals: Vec<u8> = ids.iter().map(|&s| invert(cats[s as usize])).collect();
            out.push((3, difflist(&ids, Some(&vals), n)));
        }
    }
    out
}

// ---------------------------------------------------------------- multiallelic (§2.3.4)

fn width1(nalt: u32) -> u32 {
    match nalt {
        0..=2 => 0,
        3 => 1,
        4..=5 => 2,
        6..=17 => 4,
        18..=257 => 8,
        258..=65537 => 16,
        _ => 24,
    }
}

fn width2(nalt: u32) -> u32 {
    match nalt {
        0..=4 => 2,
        5..=16 => 4,
        17..=256 => 8,
        257..=65536 => 16,
        _ => 24,
    }
}

/// Returns `(format nibble, bytes)` of the category-1 patch set.
fn patch1(n: u32, v: &ModelVariant, cats: &[u8]) -> (u8, Vec<u8>) {
    let nalt = v.n_alleles - 1;
    let c1: Vec<usize> = (0..cats.len()).filter(|&s| cats[s] == 1).collect();
    let set: Vec<usize> = (0..c1.len())
        .filter(|&j| v.gts[c1[j]].unwrap().1 >= 2)
        .collect();
    if set.is_empty() {
        return (15, Vec::new());
    }
    let w = width1(nalt);
    let mut vals = Bits::default();
    if w > 0 {
        for &j in &set {
            vals.push(u64::from(v.gts[c1[j]].unwrap().1 - 2), w);
        }
    }
    let vals = vals.finish();
    let mut f0 = bitarray(c1.len(), |j| v.gts[c1[j]].unwrap().1 >= 2);
    f0.extend(&vals);
    let ids: Vec<u32> = set.iter().map(|&j| c1[j] as u32).collect();
    if ids.len() <= (n / 8) as usize {
        let mut f1 = difflist(&ids, None, n);
        f1.extend(&vals);
        if f1.len() < f0.len() {
            return (1, f1);
        }
    }
    (0, f0)
}

fn patch2(n: u32, v: &ModelVariant, cats: &[u8]) -> (u8, Vec<u8>) {
    let nalt = v.n_alleles - 1;
    let c2: Vec<usize> = (0..cats.len()).filter(|&s| cats[s] == 2).collect();
    let not11 = |s: usize| v.gts[s].unwrap() != (1, 1);
    let set: Vec<usize> = (0..c2.len()).filter(|&j| not11(c2[j])).collect();
    if set.is_empty() {
        return (15, Vec::new());
    }
    let mut tail = Bits::default();
    if nalt == 2 {
        for &j in &set {
            tail.push(u64::from(v.gts[c2[j]].unwrap() == (2, 2)), 1);
        }
    } else {
        let w = width2(nalt);
        for &j in &set {
            let (a, b) = v.gts[c2[j]].unwrap();
            tail.push(u64::from(b - 1) << w | u64::from(a - 1), 2 * w);
        }
    }
    let tail = tail.finish();
    let mut f0 = bitarray(c2.len(), |j| not11(c2[j]));
    f0.extend(&tail);
    let ids: Vec<u32> = set.iter().map(|&j| c2[j] as u32).collect();
    if ids.len() <= (n / 8) as usize {
        let mut f1 = difflist(&ids, None, n);
        f1.extend(&tail);
        if f1.len() < f0.len() {
            return (1, f1);
        }
    }
    (0, f0)
}

/// Aux track #1, or `None` when bit 3 must be clear.
fn multiallelic_track(n: u32, v: &ModelVariant, cats: &[u8]) -> Option<Vec<u8>> {
    if v.n_alleles <= 2 {
        return None;
    }
    let (f1, b1) = patch1(n, v, cats);
    let (f2, b2) = patch2(n, v, cats);
    if f1 == 15 && f2 == 15 {
        return None; // first byte 0xff is forbidden; bit 3 stays clear
    }
    let mut out = vec![f1 | (f2 << 4)];
    out.extend(b1);
    out.extend(b2);
    Some(out)
}

// ---------------------------------------------------------------- phase (§2.3.5)

fn in_h(g: Option<(u32, u32)>, counts_alt: bool) -> bool {
    matches!(g, Some((a, b)) if a != b && (counts_alt || a == 0))
}

fn phase_track(v: &ModelVariant, counts_alt: bool) -> Option<Vec<u8>> {
    let h: Vec<usize> = (0..v.gts.len())
        .filter(|&s| in_h(v.gts[s], counts_alt))
        .collect();
    let phased: Vec<bool> = h.iter().map(|&s| v.phase[s].is_some()).collect();
    let swapped: Vec<bool> = h.iter().filter_map(|&s| v.phase[s]).collect();
    if swapped.is_empty() {
        return None;
    }
    let mut b = Bits::default();
    if phased.iter().all(|&p| p) {
        b.push(0, 1); // phasepresent omitted: phaseinfo starts at bit 1
    } else {
        b.push(1, 1);
        for &p in &phased {
            b.push(u64::from(p), 1);
        }
        b.pad();
    }
    for &sw in &swapped {
        b.push(u64::from(sw), 1);
    }
    Some(b.finish())
}

// ---------------------------------------------------------------- dosage (§2.3.6-2.3.9)

#[derive(Default, Clone)]
pub(crate) struct Tracks {
    pub type_bits: u8,
    pub t3: Vec<u8>,
    pub t4: Vec<u8>,
    pub t5: Vec<u8>,
    pub t6: Vec<u8>,
    pub t7: Vec<u8>,
    pub t8: Vec<u8>,
    pub t9: Vec<u8>,
    pub t10: Vec<u8>,
}

impl Tracks {
    pub(crate) fn concat(&self) -> Vec<u8> {
        [
            &self.t3, &self.t4, &self.t5, &self.t6, &self.t7, &self.t8, &self.t9, &self.t10,
        ]
        .into_iter()
        .flatten()
        .copied()
        .collect()
    }
}

fn ceil_log2(x: u32) -> u32 {
    x.next_power_of_two().trailing_zeros()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lay {
    Difflist,
    Bitarray,
    Full,
}

fn tracks_for(
    n: u32,
    v: &ModelVariant,
    lay: Lay,
    variable: bool,
    force_bit7: bool,
) -> Option<Tracks> {
    let dos = v.dosage.as_ref()?;
    let ds: Vec<usize> = (0..dos.len()).filter(|&s| dos[s].is_some()).collect();
    let d = |s: usize| -> &ModelDosage { dos[s].as_ref().unwrap() };
    let mut t = Tracks::default();
    match lay {
        Lay::Difflist => {
            if ds.len() > (n / 8) as usize {
                return None;
            }
            t.type_bits = 0x20;
            let ids: Vec<u32> = ds.iter().map(|&s| s as u32).collect();
            t.t3 = difflist(&ids, None, n);
        }
        Lay::Bitarray => {
            t.type_bits = 0x60;
            t.t3 = bitarray(dos.len(), |s| dos[s].is_some());
        }
        Lay::Full => {
            if (0..dos.len()).any(|s| dos[s].is_none() && v.gts[s].is_some()) {
                return None;
            }
            t.type_bits = 0x40;
        }
    }
    let mut t4 = Vec::new();
    if lay == Lay::Full {
        for x in dos {
            let x = x.as_ref().map_or(65535, |x| x.total() as u16);
            put_le(&mut t4, u64::from(x), 2);
        }
    } else {
        for &s in &ds {
            put_le(&mut t4, u64::from(d(s).total()), 2);
        }
    }
    t.t4 = t4;
    let multi = variable && v.n_alleles > 2;
    let b = if multi { ceil_log2(v.n_alleles - 2) } else { 0 };
    if multi {
        let e = u64::from(n) << b;
        let mut idx = Vec::new();
        let mut vals = Vec::new();
        for &s in &ds {
            for a in 2..v.n_alleles {
                let u = d(s).per_allele[(a - 1) as usize];
                if u > 0 {
                    idx.push((s as u64) << b | u64::from(a - 2));
                    put_le(&mut vals, u64::from(u), 2);
                }
            }
        }
        t.t5 = deltalist64(&idx, e);
        t.t6 = vals;
    }
    let explicit: Vec<usize> = ds
        .iter()
        .copied()
        .filter(|&s| d(s).dphase.is_some())
        .collect();
    if explicit.is_empty() && !force_bit7 {
        return Some(t);
    }
    // §2.3.8: in the full layout -32768 means "missing dosage", so every sample with a
    // dosage must carry an explicit dosage-phase there.
    if lay == Lay::Full && ds.iter().any(|&s| d(s).dphase.is_none()) {
        return None;
    }
    t.type_bits |= 0x80;
    let dp = |s: usize| &d(s).dphase.as_ref().unwrap()[..];
    if lay == Lay::Full {
        for (s, x) in dos.iter().enumerate() {
            let x: i16 = match x {
                Some(x) if x.dphase.is_some() => dp(s)[0],
                _ => -32768,
            };
            put_le(&mut t.t8, x as u16 as u64, 2);
        }
    } else {
        t.t7 = bitarray(ds.len(), |j| d(ds[j]).dphase.is_some());
        for &s in &explicit {
            put_le(&mut t.t8, dp(s)[0] as u16 as u64, 2);
        }
    }
    if multi {
        let mut idx = Vec::new();
        let mut vals = Vec::new();
        for &s in &explicit {
            for a in 2..v.n_alleles {
                let x = dp(s)[(a - 1) as usize];
                if x != 0 {
                    idx.push((s as u64) << b | u64::from(a - 2));
                    put_le(&mut vals, x as u16 as u64, 2);
                }
            }
        }
        t.t9 = deltalist64(&idx, u64::from(n) << b);
        t.t10 = vals;
    }
    Some(t)
}

pub(crate) fn dosage_tracks(
    n: u32,
    v: &ModelVariant,
    layout: DosageLayout,
    variable: bool,
    force_bit7: bool,
    fallbacks: &mut Vec<String>,
) -> Tracks {
    let order = [Lay::Difflist, Lay::Bitarray, Lay::Full];
    let forced = match layout {
        DosageLayout::Auto => None,
        DosageLayout::Difflist => Some(Lay::Difflist),
        DosageLayout::Bitarray => Some(Lay::Bitarray),
        DosageLayout::Full => Some(Lay::Full),
    };
    if let Some(l) = forced {
        if let Some(t) = tracks_for(n, v, l, variable, force_bit7) {
            return t;
        }
        fallbacks.push("dosage layout not valid for variant; used Auto".into());
    }
    order
        .iter()
        .filter_map(|&l| tracks_for(n, v, l, variable, force_bit7))
        .min_by_key(|t| t.concat().len())
        .expect("bitarray layout is always valid")
}

// ---------------------------------------------------------------- model validation

/// Generalised dosage/hard-call consistency rule (§2.3.7; §2.3.6 when A == 2).
pub(crate) fn consistent((a, b): (u32, u32), per_allele: &[u16]) -> bool {
    let tot: i64 = per_allele.iter().map(|&u| i64::from(u)).sum();
    let h0 = i64::from(a == 0) + i64::from(b == 0);
    let mut sum = (16384 * h0 - (32768 - tot)).abs();
    for (i, &u) in per_allele.iter().enumerate() {
        let i = i as u32 + 1;
        let h = i64::from(a == i) + i64::from(b == i);
        sum += (16384 * h - i64::from(u)).abs();
    }
    sum <= 16384
}

/// Panics unless `v` obeys every consistency rule of the spec (§2.3.4-2.3.9).
fn check_variant(n: u32, v: &ModelVariant, counts_alt: bool) {
    let n = n as usize;
    assert!(v.n_alleles >= 2, "need at least 2 alleles");
    assert!(v.gts.len() == n && v.phase.len() == n, "per-sample length");
    for s in 0..n {
        if let Some((a, b)) = v.gts[s] {
            assert!(a <= b && b < v.n_alleles, "bad genotype ({a},{b})");
        }
        if v.phase[s].is_some() {
            assert!(
                in_h(v.gts[s], counts_alt),
                "phase on a call that is not an H-heterozygote (sample {s})"
            );
        }
    }
    let Some(dos) = &v.dosage else { return };
    assert_eq!(dos.len(), n);
    let na = (v.n_alleles - 1) as usize;
    for (s, d) in dos.iter().enumerate() {
        let Some(d) = d else {
            continue;
        };
        assert_eq!(d.per_allele.len(), na);
        assert!(
            d.per_allele.iter().skip(1).filter(|&&u| u > 0).count() <= 255,
            "more than 255 rare-ALT pairs for sample {s}"
        );
        let tot = d.total() as i64;
        assert!(tot <= 32768, "dosage total above 2^15");
        if let Some(g) = v.gts[s] {
            assert!(
                consistent(g, &d.per_allele),
                "dosage/hard-call inconsistent at sample {s}"
            );
        }
        if let Some(dp) = &d.dphase {
            assert_eq!(dp.len(), na);
            assert!(
                dp.iter().skip(1).filter(|&&x| x != 0).count() <= 255,
                "more than 255 dosage-phase pairs for sample {s}"
            );
            let delta = i64::from(dp[0]);
            assert!(delta.abs() <= tot.min(32768 - tot), "|δ| too large");
            let (mut plus, mut minus) = (0i64, 0i64);
            for (u, x) in d.per_allele[1..].iter().zip(&dp[1..]) {
                let (u, x) = (i64::from(*u), i64::from(*x));
                assert!(x.abs() <= u, "|δa| > ua");
                plus += u + x;
                minus += u - x;
            }
            assert!(
                plus <= tot + delta && minus <= tot - delta,
                "negative haplotype share"
            );
        } else if v.n_alleles > 2 && v.phase[s].is_some() {
            panic!("multiallelic phased het with dosage needs explicit dphase (sample {s})");
        }
    }
}

// ---------------------------------------------------------------- records

struct Rec {
    rtype: u8,
    bytes: Vec<u8>,
    a: u32,
}

fn encode_variable_records(
    n: u32,
    vars: &[ModelVariant],
    opts: &EncodeOpts,
    fb: &mut Vec<String>,
) -> Vec<Rec> {
    let mut recs = Vec::with_capacity(vars.len());
    let mut anchor: Option<Vec<u8>> = None;
    for (i, v) in vars.iter().enumerate() {
        check_variant(n, v, opts.phase_counts_alt_hets);
        let cats = v.cats();
        // LD is forbidden at a block start (§2.3.3).
        let ld_ok = i % BLOCK != 0;
        let cands = main_candidates(n, &cats, anchor.as_deref().filter(|_| ld_ok));
        let auto = || {
            cands
                .iter()
                .filter(|(t, _)| opts.use_ld || !matches!(t, 2 | 3))
                .min_by_key(|(t, b)| (b.len(), *t))
                .unwrap()
        };
        let (mt, mb) = match opts.main_choice {
            MainChoice::Auto => auto(),
            MainChoice::ForceType(t) => cands.iter().find(|(c, _)| *c == t).unwrap_or_else(|| {
                fb.push(format!("variant {i}: main type {t} invalid; used Auto"));
                auto()
            }),
        };
        if !matches!(mt, 2 | 3) {
            anchor = Some(cats.clone());
        }
        let mut rtype = *mt;
        let mut bytes = mb.clone();
        if let Some(t1) = multiallelic_track(n, v, &cats) {
            rtype |= 0x08;
            bytes.extend(t1);
        }
        if let Some(t2) = phase_track(v, opts.phase_counts_alt_hets) {
            rtype |= 0x10;
            bytes.extend(t2);
        }
        if v.dosage.is_some() {
            let t = dosage_tracks(n, v, opts.dosage_layout, true, false, fb);
            rtype |= t.type_bits;
            bytes.extend(t.concat());
        }
        recs.push(Rec {
            rtype,
            bytes,
            a: v.n_alleles,
        });
    }
    recs
}

// ---------------------------------------------------------------- header

/// Deterministic provisional-REF flags used when `prov_ref == 3` (set = provisional).
pub fn prov_flag(i: u32) -> bool {
    i % 3 != 1
}

fn fused_bits(fmt: u8) -> u32 {
    match fmt {
        8 => 1,
        9 | 10 | 12 => 2,
        _ => 4,
    }
}

/// Fused header entry for a record (§2.2.3), if the record is expressible.
fn fused_entry(fmt: u8, n: u32, rtype: u8, len: u64) -> Option<u8> {
    if matches!(fmt, 12 | 14) && n != 1 {
        return None; // formats 12 and 14 require N == 1
    }
    let w = u64::from(n.div_ceil(4));
    if rtype == 5 && len == 0 {
        return Some(0);
    }
    if rtype == 0 && len == w {
        return Some(1);
    }
    let d = len.checked_sub(w);
    match (fmt, rtype) {
        (9, 0x08) => d.filter(|d| (2..=3).contains(d)).map(|d| d as u8),
        (10, 0x10) => d.filter(|d| (1..=2).contains(d)).map(|d| d as u8 + 1),
        (11, 0x08) => d.filter(|d| (2..=7).contains(d)).map(|d| d as u8),
        (11, 0x10) => d.filter(|&d| d == 1).map(|_| 9),
        (11, 0x18) => d.filter(|d| (3..=8).contains(d)).map(|d| d as u8 + 7),
        (12, 0x45) if n == 1 && len == 2 => Some(2),
        (12, 0x40) if n == 1 && len == 3 => Some(3),
        (14, 0x10) if n == 1 && len == 2 => Some(3),
        (14, 0x45) if n == 1 && len == 2 => Some(4),
        (14, 0x40) if n == 1 && len == 3 => Some(5),
        (14, 0xc5) if n == 1 && len == 4 => Some(12),
        (14, 0xc0) if n == 1 && len == 5 => Some(13),
        (14, 0xe0) if n == 1 && len == 7 => Some(15),
        _ => None,
    }
}

/// Resolves the header format, falling back to the smallest of 0..=7 when the request is
/// `HEADER_AUTO` or cannot represent the records.
fn choose_fmt(n: u32, recs: &[Rec], req: u8, fb: &mut Vec<String>) -> u8 {
    let max_len = recs.iter().map(|r| r.bytes.len() as u64).max().unwrap_or(0);
    let lw = width_for(max_len);
    assert!(lw <= 4, "record longer than 2^32 bytes");
    let nib = recs.iter().all(|r| r.rtype < 16);
    let auto = if nib { 0 } else { 4 } + (lw as u8 - 1);
    let ok = match req {
        HEADER_AUTO => return auto,
        0..=3 => nib && lw <= usize::from(req) + 1,
        4..=7 => lw <= usize::from(req - 4) + 1,
        8..=12 | 14 => recs
            .iter()
            .all(|r| fused_entry(req, n, r.rtype, r.bytes.len() as u64).is_some()),
        _ => false,
    };
    if ok {
        req
    } else {
        fb.push(format!(
            "header_fmt {req} cannot represent records; used {auto}"
        ));
        auto
    }
}

fn allele_count_bytes(recs: &[Rec], store: bool) -> usize {
    // SPEC-AMBIGUITY: §2.2.3 bits 4-5 "how many bytes are used to store each allele count"
    // is read literally: field value == byte width (1..=3), smallest width that fits.
    if !store {
        return 0;
    }
    let w = width_for(u64::from(recs.iter().map(|r| r.a).max().unwrap_or(2)));
    assert!(w <= 3, "allele count needs more than 3 bytes");
    w
}

fn header_body(fmt: u8, n: u32, recs: &[Rec], cw: usize, prov: bool, base: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for (bi, blk) in recs.chunks(BLOCK).enumerate() {
        if fmt >= 8 {
            let mut b = Bits::default();
            for r in blk {
                let e = fused_entry(fmt, n, r.rtype, r.bytes.len() as u64).unwrap();
                b.push(u64::from(e), fused_bits(fmt));
            }
            out.extend(b.finish());
        } else {
            let mut b = Bits::default();
            for r in blk {
                b.push(u64::from(r.rtype), if fmt < 4 { 4 } else { 8 });
            }
            out.extend(b.finish());
            let w = usize::from(fmt % 4) + 1;
            for r in blk {
                put_le(&mut out, r.bytes.len() as u64, w);
            }
        }
        for r in blk {
            put_le(&mut out, u64::from(r.a), cw);
        }
        if prov {
            out.extend(bitarray(blk.len(), |j| {
                prov_flag((base + bi * BLOCK + j) as u32)
            }));
        }
    }
    out
}

fn assemble(n: u32, recs: Vec<Rec>, opts: &EncodeOpts, mut fb: Vec<String>) -> Encoded {
    let m = recs.len();
    let fmt = choose_fmt(n, &recs, opts.header_fmt, &mut fb);
    let cw = allele_count_bytes(&recs, opts.store_allele_counts);
    assert!(opts.prov_ref <= 3);
    let fmtbyte = fmt | (cw as u8) << 4 | opts.prov_ref << 6;
    let body = header_body(fmt, n, &recs, cw, opts.prov_ref == 3, 0);
    let ext_mode = matches!(opts.mode, 0x11 | 0x21);
    let ext_on = ext_mode && opts.extensions;
    let ext_split = matches!(opts.mode, 0x20 | 0x21);
    let n_blocks = m.div_ceil(BLOCK);

    let hdr_fixed = 3 + 8 + 1 + 8 * n_blocks + body.len();
    // Extension block (§2.2.6) size does not depend on offsets: footer offset is fixed-width.
    let (hdr_ext_len, build_ext): (usize, Box<dyn Fn(u64) -> Vec<u8>>) = if !ext_mode {
        (0, Box::new(|_| Vec::new()))
    } else if !ext_on {
        (2, Box::new(|_| vec![0, 0]))
    } else {
        let f = |off: u64| {
            let mut e = Vec::new();
            varint(&mut e, 0x7); // developer 0x1, writer id 0x2, padding 0x4
            varint(&mut e, 0x1); // developer footer extension
            put_le(&mut e, off, 8);
            let bodies: [&[u8]; 3] = [b"dev", b"genoray-testenc", &[0, 0, 0, 0, 0]];
            for b in bodies {
                varint(&mut e, b.len() as u64);
            }
            for b in bodies {
                e.extend(b);
            }
            e
        };
        (f(0).len(), Box::new(f))
    };
    let first_rec = if ext_split {
        3
    } else {
        hdr_fixed + hdr_ext_len
    } as u64;
    let rec_total: u64 = recs.iter().map(|r| r.bytes.len() as u64).sum();
    let footer_off = first_rec + rec_total;

    let mut head = vec![
        0x6c,
        0x1b,
        if ext_split {
            opts.mode + 0x10
        } else {
            opts.mode
        },
    ];
    head.extend((m as u32).to_le_bytes());
    head.extend(n.to_le_bytes());
    head.push(fmtbyte);
    let mut pos = first_rec;
    for blk in recs.chunks(BLOCK) {
        head.extend(pos.to_le_bytes());
        pos += blk.iter().map(|r| r.bytes.len() as u64).sum::<u64>();
    }
    head.extend(body);
    head.extend(build_ext(footer_off));

    let mut records: Vec<u8> = Vec::new();
    for r in &recs {
        records.extend(&r.bytes);
    }
    let mut footer = Vec::new();
    if ext_on {
        varint(&mut footer, 3);
        footer.extend(b"ftr");
    }
    let types = recs.iter().map(|r| r.rtype).collect();
    let (pgen, index) = if ext_split {
        let mut p = vec![0x6c, 0x1b, opts.mode];
        p.extend(records);
        p.extend(footer);
        (p, Some(head))
    } else {
        head.extend(records);
        head.extend(footer);
        (head, None)
    };
    Encoded {
        pgen,
        index,
        types,
        header_fmt: fmt,
        fallbacks: fb,
    }
}

// ---------------------------------------------------------------- public entry points

/// Encodes `vars` (all with `n_samples` samples) in `opts.mode`.
///
/// Panics when the data violates a spec rule or cannot be represented by the mode.
pub fn encode(n_samples: u32, vars: &[ModelVariant], opts: &EncodeOpts) -> Encoded {
    let n = n_samples;
    match opts.mode {
        0x01 => {
            let mut pgen = vec![0x6c, 0x1b, 0x01];
            for v in vars {
                check_variant(n, v, opts.phase_counts_alt_hets);
                assert!(
                    v.n_alleles == 2 && v.dosage.is_none() && v.phase.iter().all(Option::is_none)
                );
                // PLINK 1 coding: 0 = double-ALT, 1 = missing, 2 = het, 3 = hom-REF.
                let c: Vec<u8> = v.cats().iter().map(|&c| [3, 2, 0, 1][c as usize]).collect();
                pgen.extend(pack2(&c));
            }
            Encoded {
                pgen,
                ..Default::default()
            }
        }
        0x02..=0x04 => {
            let mut pgen = vec![0x6c, 0x1b, opts.mode];
            pgen.extend((vars.len() as u32).to_le_bytes());
            pgen.extend(n.to_le_bytes());
            pgen.push(opts.prov_ref << 6);
            if opts.prov_ref == 3 {
                pgen.extend(bitarray(vars.len(), |i| prov_flag(i as u32)));
            }
            let mut fb = Vec::new();
            for v in vars {
                check_variant(n, v, opts.phase_counts_alt_hets);
                assert!(v.n_alleles == 2 && v.phase.iter().all(Option::is_none));
                pgen.extend(pack2(&v.cats()));
                match opts.mode {
                    0x02 => assert!(v.dosage.is_none()),
                    m => {
                        assert!(v.dosage.is_some(), "fixed dosage mode needs dosage");
                        if m == 0x04 {
                            assert!(
                                v.dosage
                                    .iter()
                                    .flatten()
                                    .flatten()
                                    .all(|d| d.dphase.is_some()),
                                "mode 0x04: every sample with a dosage needs explicit dphase"
                            );
                        }
                        let t = dosage_tracks(n, v, DosageLayout::Full, false, m == 0x04, &mut fb);
                        assert_eq!(
                            t.type_bits,
                            if m == 0x03 { 0x40 } else { 0xc0 },
                            "unrepresentable"
                        );
                        pgen.extend(t.concat());
                    }
                }
            }
            Encoded {
                pgen,
                fallbacks: fb,
                ..Default::default()
            }
        }
        0x10 | 0x11 | 0x20 | 0x21 => {
            let mut fb = Vec::new();
            let recs = encode_variable_records(n, vars, opts, &mut fb);
            assemble(n, recs, opts, fb)
        }
        m => panic!("unsupported mode {m:#x}"),
    }
}

/// Encodes biallelic, unphased, dosage-free variants given only their non-REF entries
/// `(sample, category 1..=3)` as type 4 (type 5 when empty) records, without ever
/// materialising an N-length vector. For huge-N tests.
pub fn encode_sparse(n_samples: u32, vars: &[Vec<(u32, u8)>], opts: &EncodeOpts) -> Encoded {
    assert!(matches!(opts.mode, 0x10 | 0x11 | 0x20 | 0x21));
    let recs = vars
        .iter()
        .map(|v| {
            let ids: Vec<u32> = v.iter().map(|e| e.0).collect();
            let cats: Vec<u8> = v.iter().map(|e| e.1).collect();
            assert!(cats.iter().all(|&c| (1..=3).contains(&c)));
            if ids.is_empty() {
                Rec {
                    rtype: 5,
                    bytes: vec![],
                    a: 2,
                }
            } else {
                Rec {
                    rtype: 4,
                    bytes: difflist(&ids, Some(&cats), n_samples),
                    a: 2,
                }
            }
        })
        .collect();
    assemble(n_samples, recs, opts, Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testenc::{arb_dataset, arb_dataset_with};
    use proptest::prelude::*;

    fn dos(per: Vec<u16>) -> Option<ModelDosage> {
        Some(ModelDosage {
            per_allele: per,
            dphase: None,
        })
    }

    // §2.3.1 worked example.
    #[test]
    fn spec_difflist_example() {
        let n = 488_377;
        let ids: Vec<u32> = (1..=79).map(|k| k * 5000).collect();
        let cats = vec![1u8; 79];
        let d = difflist(&ids, Some(&cats), n);
        assert_eq!(&d[..8], &[0x4f, 0x88, 0x13, 0x00, 0x88, 0xf5, 0x04, 0x3f]);
        assert_eq!(&d[8..27], &[0x55; 19]);
        assert_eq!(d[27], 0x15);
        assert_eq!(d.len(), 1 + 6 + 1 + 20 + 154);
        assert!(d[28..].chunks(2).all(|c| c == [0x88, 0x27]));
    }

    // §2.3.7 worked example (tracks #5 and #6).
    #[test]
    fn spec_multiallelic_dosage_example() {
        let n = 1000u32;
        let mut gts = vec![Some((0, 0)); n as usize];
        gts[5] = Some((0, 0));
        let mut d = vec![None; n as usize];
        d[5] = dos(vec![0, 4096, 0]);
        d[7] = dos(vec![0, 0, 8192]);
        let v = ModelVariant {
            n_alleles: 4,
            gts,
            phase: vec![None; n as usize],
            dosage: Some(d),
        };
        check_variant(n, &v, true);
        let t = dosage_tracks(n, &v, DosageLayout::Auto, true, false, &mut vec![]);
        assert_eq!(t.t5, [0x02, 0x0a, 0x00, 0x05]);
        assert_eq!(t.t6, [0x00, 0x10, 0x00, 0x20]);
    }

    // §2.3.6 worked example (bitarray existence + values).
    #[test]
    fn spec_dosage_bitarray_example() {
        let n = 488_377u32;
        let nn = n as usize;
        let mut v = ModelVariant::from_cats(&vec![0; nn]);
        let mut d = vec![None; nn];
        for s in (0..nn).step_by(2) {
            v.gts[s] = Some((0, 1));
            d[s] = dos(vec![if s == 10000 { 24576 } else { 12288 }]);
        }
        v.dosage = Some(d);
        check_variant(n, &v, true);
        let t = dosage_tracks(n, &v, DosageLayout::Auto, true, false, &mut vec![]);
        assert_eq!(t.type_bits, 0x60);
        assert_eq!(t.t3.len(), 61048);
        assert!(t.t3[..61047].iter().all(|&b| b == 0x55) && t.t3[61047] == 0x01);
        assert_eq!(&t.t4[..4], &[0x00, 0x30, 0x00, 0x30]);
        assert_eq!(&t.t4[9_998..10_004], &[0x00, 0x30, 0x00, 0x60, 0x00, 0x30]);
        assert_eq!(t.t4.len(), 2 * 244_189);
    }

    // §2.2.7: byte 11 == 0x81 and record #0 starts right after offsets/types/lengths.
    #[test]
    fn header_example_layout() {
        let n = 1092;
        let vars: Vec<_> = (0..3)
            .map(|_| ModelVariant::from_cats(&vec![1; n]))
            .collect();
        let o = EncodeOpts {
            header_fmt: 1,
            prov_ref: 2,
            store_allele_counts: false,
            main_choice: MainChoice::ForceType(0),
            ..Default::default()
        };
        let e = encode(n as u32, &vars, &o);
        let p = &e.pgen;
        assert_eq!(&p[..3], &[0x6c, 0x1b, 0x10]);
        assert_eq!(&p[3..7], &3u32.to_le_bytes());
        assert_eq!(&p[7..11], &1092u32.to_le_bytes());
        assert_eq!(p[11], 0x81);
        let start = 12 + 8 + 2 + 2 * 3;
        assert_eq!(&p[12..20], &(start as u64).to_le_bytes());
        assert_eq!(p.len(), start + 3 * 273);
    }

    fn pat() -> Vec<u8> {
        let mut c = vec![0u8; 128];
        c[3] = 1;
        c[50] = 1;
        c[70] = 3;
        c
    }

    #[test]
    fn every_main_type_can_be_emitted() {
        let base = pat();
        let inv: Vec<u8> = base.iter().map(|&c| invert(c)).collect();
        let mapped = |from: u8| -> Vec<u8> {
            base.iter()
                .map(|&c| if c == 0 { from } else { c })
                .collect()
        };
        for t in 0..8u8 {
            let cols: Vec<Vec<u8>> = match t {
                5 => vec![vec![0; 128]; 2],
                6 => vec![mapped(2); 2],
                7 => vec![mapped(3); 2],
                2 | 3 => {
                    let mut second = if t == 3 { inv.clone() } else { base.clone() };
                    second[9] = 1;
                    vec![base.clone(), second]
                }
                _ => vec![base.clone(); 2],
            };
            let vars: Vec<_> = cols.iter().map(|c| ModelVariant::from_cats(c)).collect();
            let o = EncodeOpts {
                main_choice: MainChoice::ForceType(t),
                ..Default::default()
            };
            let e = encode(128, &vars, &o);
            assert_eq!(e.types[1] & 7, t, "type {t}");
            if !(2..=3).contains(&t) {
                assert!(e.fallbacks.is_empty(), "type {t}: {:?}", e.fallbacks);
            } else {
                assert_eq!(e.fallbacks.len(), 1, "only the first record falls back");
            }
        }
    }

    #[test]
    fn ld_never_at_block_start() {
        let c = pat();
        let vars: Vec<_> = (0..BLOCK + 2)
            .map(|_| ModelVariant::from_cats(&c))
            .collect();
        let e = encode(128, &vars, &EncodeOpts::default());
        assert!(matches!(e.types[1] & 7, 2 | 3));
        assert!(!matches!(e.types[BLOCK] & 7, 2 | 3));
        assert!(matches!(e.types[BLOCK + 1] & 7, 2 | 3));
        // two blocks → two offsets
        assert!(e.pgen.len() > 3 + 8 + 1 + 16);
    }

    #[test]
    fn phase_track_bytes() {
        let mut v = ModelVariant::from_cats(&[1, 1, 1, 0]);
        v.phase = vec![Some(false), Some(true), None, None];
        assert_eq!(phase_track(&v, true).unwrap(), [0x07, 0x02]);
        v.phase[2] = Some(false);
        assert_eq!(phase_track(&v, true).unwrap(), [0b0000_0100]);
        v.phase = vec![None; 4];
        assert!(phase_track(&v, true).is_none());
    }

    #[test]
    fn patch_formats_and_widths() {
        // Format 0 for category 1, format 15 for category 2.
        let mut v = ModelVariant::from_cats(&[1, 1, 0, 1]);
        v.n_alleles = 300;
        v.gts[1] = Some((0, 299));
        let c = v.cats();
        let t = multiallelic_track(4, &v, &c).unwrap();
        assert_eq!(t[0], 0xf0);
        // bitarray 0b010 then one 16-bit value 297
        assert_eq!(&t[1..], &[0b010, 0x29, 0x01]);
        // Format 1 wins on a long, sparse patch set.
        let n = 4000usize;
        let mut v = ModelVariant::from_cats(&vec![1; n]);
        v.n_alleles = 3;
        v.gts[17] = Some((0, 2));
        v.gts[3000] = Some((0, 2));
        let t = multiallelic_track(n as u32, &v, &v.cats()).unwrap();
        assert_eq!(t[0] & 0xf, 1);
        // Category-2 pairs for A=4 (3 ALTs): ALT1-ALT3 -> 4-bit value 8.
        let mut v = ModelVariant::from_cats(&[2, 2]);
        v.n_alleles = 4;
        v.gts = vec![Some((1, 3)), Some((1, 1))];
        let t = multiallelic_track(2, &v, &v.cats()).unwrap();
        assert_eq!(t, [0x0f, 0b01, 0x08]);
        // All first-ALT calls: bit 3 must be clear (byte 0xff forbidden).
        let mut v = ModelVariant::from_cats(&[1, 2]);
        v.n_alleles = 3;
        assert!(multiallelic_track(2, &v, &v.cats()).is_none());
    }

    #[test]
    fn fused_12_14_require_single_sample() {
        let vars = vec![ModelVariant::from_cats(&[0, 0])];
        for fmt in [12, 14] {
            let o = EncodeOpts {
                header_fmt: fmt,
                ..Default::default()
            };
            let e = encode(2, &vars, &o);
            assert!(e.header_fmt < 8 && e.fallbacks.len() == 1, "fmt {fmt}");
        }
        let vars = vec![ModelVariant::from_cats(&[0])];
        let o = EncodeOpts {
            header_fmt: 12,
            ..Default::default()
        };
        assert_eq!(encode(1, &vars, &o).header_fmt, 12);
    }

    #[test]
    fn wide_patch_widths_24_bit() {
        let mut v = ModelVariant::from_cats(&[1, 1, 2]);
        v.n_alleles = 65_539; // 65538 ALT alleles
        v.gts = vec![Some((0, 65_538)), Some((0, 1)), Some((1, 65_538))];
        let t = multiallelic_track(3, &v, &v.cats()).unwrap();
        assert_eq!(
            t,
            [
                0x00, 0x01, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01
            ]
        );
    }

    #[test]
    fn full_layout_dphase_sentinel() {
        let mut v = ModelVariant::from_cats(&[1, 1]);
        v.dosage = Some(vec![
            Some(ModelDosage {
                per_allele: vec![16384],
                dphase: Some(vec![0]),
            }),
            dos(vec![16384]),
        ]);
        let mut fb = vec![];
        let t = dosage_tracks(2, &v, DosageLayout::Full, true, false, &mut fb);
        assert_eq!(fb.len(), 1);
        assert_ne!(t.type_bits & 0x20, 0, "fell back to a non-full layout");
    }

    #[test]
    fn sparse_widths() {
        let o = EncodeOpts::default();
        let e = encode_sparse(70_000, &[vec![(69_999, 1)]], &o);
        assert!(e.pgen.ends_with(&[1, 0x6f, 0x11, 0x01, 1]));
        let e = encode_sparse(70_000, &[vec![]], &o);
        assert_eq!(e.types, [5]);
        let n = (1u32 << 24) + 3;
        let e = encode_sparse(n, &[vec![(n - 1, 2)], vec![(5, 3), (n - 2, 1)]], &o);
        assert!(e.pgen.windows(6).any(|w| w == [1, 0x02, 0, 0, 1, 0x02]));
        assert_eq!(e.types, [4, 4]);
    }

    #[test]
    fn dosage_layouts_each_valid() {
        let n = 64usize;
        let mut v = ModelVariant::from_cats(&vec![1; n]);
        v.dosage = Some(
            (0..n)
                .map(|s| if s < 3 { dos(vec![16384]) } else { None })
                .collect(),
        );
        for (lay, bits) in [
            (DosageLayout::Difflist, 0x20),
            (DosageLayout::Bitarray, 0x60),
        ] {
            let t = dosage_tracks(64, &v, lay, true, false, &mut vec![]);
            assert_eq!(t.type_bits, bits);
        }
        let mut fb = vec![];
        dosage_tracks(64, &v, DosageLayout::Full, true, false, &mut fb);
        assert_eq!(
            fb.len(),
            1,
            "Full is invalid when non-dosage samples are called"
        );
        v.gts.iter_mut().skip(3).for_each(|g| *g = None);
        let t = dosage_tracks(64, &v, DosageLayout::Full, true, false, &mut vec![]);
        assert_eq!(t.type_bits, 0x40);
        assert_eq!(&t.t4[6..8], &[0xff, 0xff]);
    }

    fn check_modes(n: u32, vars: &[ModelVariant], o: &EncodeOpts) {
        let e = encode(n, vars, o);
        assert_eq!(&e.pgen[..2], &[0x6c, 0x1b]);
        assert_eq!(e.pgen[2], o.mode, "{o:?}");
        match o.mode {
            0x20 | 0x21 => {
                let ix = e.index.as_ref().expect("index");
                assert_eq!(&ix[..3], &[0x6c, 0x1b, o.mode + 0x10]);
                assert_eq!(&ix[3..7], &(vars.len() as u32).to_le_bytes());
                assert_eq!(&ix[7..11], &n.to_le_bytes());
            }
            0x10 | 0x11 => {
                assert!(e.index.is_none());
                assert_eq!(&e.pgen[3..7], &(vars.len() as u32).to_le_bytes());
                assert_eq!(&e.pgen[7..11], &n.to_le_bytes());
                let first = u64::from_le_bytes(e.pgen[12..20].try_into().unwrap());
                assert!(first as usize <= e.pgen.len());
            }
            0x01 => {
                assert_eq!(e.pgen.len(), 3 + vars.len() * (n as usize).div_ceil(4));
            }
            _ => {}
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(1500))]
        #[test]
        fn arb_dataset_encodes_with_matching_header((n, vars, o) in arb_dataset()) {
            check_modes(n, &vars, &o);
        }
        #[test]
        fn arb_dataset_without_alt_het_phase((n, vars, o) in arb_dataset_with(false)) {
            check_modes(n, &vars, &o);
        }
    }

    #[test]
    fn strategy_covers_features() {
        use proptest::strategy::{Strategy, ValueTree};
        use proptest::test_runner::TestRunner;
        let mut r = TestRunner::deterministic();
        let s = arb_dataset();
        let (mut fused, mut ld, mut multi, mut phase, mut dosage, mut ext, mut types) =
            (0, 0, 0, 0, 0, 0, 0u16);
        let mut modes = std::collections::BTreeSet::new();
        let mut req = std::collections::BTreeMap::new();
        for _ in 0..3000 {
            let (n, vars, o) = s.new_tree(&mut r).unwrap().current();
            let e = encode(n, &vars, &o);
            modes.insert(o.mode);
            fused += usize::from(e.header_fmt >= 8);
            if o.header_fmt != HEADER_AUTO && o.header_fmt >= 8 {
                *req.entry((o.header_fmt, e.header_fmt >= 8)).or_insert(0) += 1;
            }
            ext += usize::from(o.extensions);
            for &t in &e.types {
                ld += usize::from(matches!(t & 7, 2 | 3));
                multi += usize::from(t & 8 != 0);
                phase += usize::from(t & 0x10 != 0);
                dosage += usize::from(t & 0x60 != 0);
                types |= 1 << (t & 7);
            }
        }
        eprintln!(
            "fused={fused} ld={ld} multi={multi} phase={phase} dosage={dosage} ext={ext} types={types:#x} modes={modes:?}"
        );
        assert_eq!(modes.len(), 8);
        assert_eq!(types, 0xff, "every main type must occur");
        for f in [8, 9, 10, 11, 12, 14] {
            assert!(
                req.get(&(f, true)).copied().unwrap_or(0) > 0,
                "fused fmt {f} never used: {req:?}"
            );
        }
        assert!(fused > 40 && ld > 20 && multi > 20 && phase > 20 && dosage > 20 && ext > 20);
    }
}
