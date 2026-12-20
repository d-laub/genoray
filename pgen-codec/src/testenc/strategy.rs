//! proptest strategy producing small, spec-valid datasets biased toward sparse and
//! LD-friendly columns. Data is derived deterministically from a seed so failures replay.
use proptest::prelude::*;

use super::encode::{HEADER_AUTO, consistent};
use super::model::{
    DosageLayout, EncodeOpts, MainChoice, ModelDosage, ModelVariant, normalize_phase,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in `[0, n)`; `n > 0`.
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, p: f64) -> bool {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p && p > 0.0
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u64) as usize]
    }
}

#[derive(Clone, Copy)]
struct Knobs {
    p_alt: f64,
    p_miss: f64,
    biallelic_only: bool,
    p_dosage_variant: f64,
    p_phase: f64,
    phase_ok: bool,
}

fn fresh_gt(rng: &mut Rng, a: u32, k: &Knobs) -> Option<(u32, u32)> {
    if rng.chance(k.p_miss) {
        return None;
    }
    let allele = |rng: &mut Rng| {
        if rng.chance(k.p_alt) {
            if a == 2 || rng.chance(0.6) {
                1
            } else {
                1 + rng.below(u64::from(a - 1)) as u32
            }
        } else {
            0
        }
    };
    let (x, y) = (allele(rng), allele(rng));
    Some((x.min(y), x.max(y)))
}

fn gen_gts(
    rng: &mut Rng,
    n: usize,
    a: u32,
    k: &Knobs,
    prev: Option<&ModelVariant>,
) -> Vec<Option<(u32, u32)>> {
    if let Some(p) = prev.filter(|p| p.n_alleles == a && rng.chance(0.55)) {
        let rate = rng.pick(&[0.0, 0.01, 0.03, 0.1]);
        let flip = rng.chance(0.3);
        let sw = |x: u32| {
            if flip {
                [1, 0].get(x as usize).copied().unwrap_or(x)
            } else {
                x
            }
        };
        return p
            .gts
            .iter()
            .map(|g| {
                if rng.chance(rate) {
                    fresh_gt(rng, a, k)
                } else {
                    g.map(|(x, y)| (sw(x).min(sw(y)), sw(x).max(sw(y))))
                }
            })
            .collect();
    }
    (0..n).map(|_| fresh_gt(rng, a, k)).collect()
}

fn gen_phase(
    rng: &mut Rng,
    gts: &[Option<(u32, u32)>],
    pp: f64,
    counts_alt: bool,
) -> Vec<Option<bool>> {
    gts.iter()
        .map(|g| match g {
            Some((x, y)) if x != y && (counts_alt || *x == 0) && rng.chance(pp) => {
                Some(rng.chance(0.5))
            }
            _ => None,
        })
        .collect()
}

fn gen_per_allele(rng: &mut Rng, a: u32, gt: Option<(u32, u32)>) -> Vec<u16> {
    let na = (a - 1) as usize;
    match gt {
        Some((x, y)) => {
            let mut exact = vec![0i64; na];
            for g in [x, y] {
                if g > 0 {
                    exact[(g - 1) as usize] += 16384;
                }
            }
            let amp = rng.pick(&[0i64, 0, 300, 3000, 8000]);
            for _ in 0..4 {
                let cand: Vec<i64> = exact
                    .iter()
                    .map(|&e| {
                        let noise = if amp == 0 {
                            0
                        } else {
                            rng.below(2 * amp as u64 + 1) as i64 - amp
                        };
                        (e + noise).clamp(0, 32768)
                    })
                    .collect();
                if cand.iter().sum::<i64>() <= 32768 {
                    let c16: Vec<u16> = cand.iter().map(|&c| c as u16).collect();
                    if consistent((x, y), &c16) {
                        return c16;
                    }
                }
            }
            exact.iter().map(|&e| e as u16).collect()
        }
        None => {
            let r = rng.below(32769);
            let total = rng.pick(&[0u64, 1, 4096, 16384, 32768, r]);
            let mut left = total;
            (0..na)
                .map(|i| {
                    let take = if i + 1 == na {
                        left
                    } else {
                        rng.below(left + 1)
                    };
                    left -= take;
                    take as u16
                })
                .collect()
        }
    }
}

fn gen_dphase(rng: &mut Rng, per: &[u16]) -> Vec<i16> {
    let v: i64 = per.iter().map(|&u| i64::from(u)).sum();
    let lim = v.min(32768 - v);
    for _ in 0..8 {
        let delta = if lim == 0 {
            0
        } else {
            rng.below(2 * lim as u64 + 1) as i64 - lim
        };
        let rares: Vec<i64> = per[1..]
            .iter()
            .map(|&u| {
                if rng.chance(0.5) {
                    0
                } else {
                    rng.below(2 * u64::from(u) + 1) as i64 - i64::from(u)
                }
            })
            .collect();
        let plus: i64 = per[1..]
            .iter()
            .zip(&rares)
            .map(|(&u, &x)| i64::from(u) + x)
            .sum();
        let minus: i64 = per[1..]
            .iter()
            .zip(&rares)
            .map(|(&u, &x)| i64::from(u) - x)
            .sum();
        if plus <= v + delta && minus <= v - delta {
            let mut out = vec![delta as i16];
            out.extend(rares.iter().map(|&x| x as i16));
            return out;
        }
    }
    vec![0; per.len()]
}

fn gen_dosage(
    rng: &mut Rng,
    v: &ModelVariant,
    full_coverage: bool,
    allow_dphase: bool,
    all_dphase: bool,
) -> Vec<Option<ModelDosage>> {
    let pd = rng.pick(&[1.0, 0.5, 0.1, 0.02]);
    let p_expl = rng.pick(&[0.0, 0.5, 1.0]);
    v.gts
        .iter()
        .zip(&v.phase)
        .map(|(g, ph)| {
            let has = if full_coverage {
                g.is_some() || rng.chance(0.5)
            } else {
                rng.chance(pd)
            };
            if !has {
                return None;
            }
            let per = gen_per_allele(rng, v.n_alleles, *g);
            let need = allow_dphase && v.n_alleles > 2 && ph.is_some();
            let dphase = (allow_dphase && (need || all_dphase || rng.chance(p_expl * 0.5)))
                .then(|| gen_dphase(rng, &per));
            Some(ModelDosage {
                per_allele: per,
                dphase,
            })
        })
        .collect()
}

fn gen_alleles(rng: &mut Rng, biallelic_only: bool) -> u32 {
    if biallelic_only || rng.chance(0.6) {
        2
    } else if rng.chance(0.93) {
        3 + rng.below(6) as u32
    } else {
        9 + rng.below(12) as u32
    }
}

fn build(seed: u64, n: u32, m: usize, counts_alt: bool) -> (u32, Vec<ModelVariant>, EncodeOpts) {
    let mut rng = Rng(seed);
    let mode = {
        let r = rng.below(100);
        match r {
            0..=7 => 0x01,
            8..=12 => 0x02,
            13..=17 => 0x03,
            18..=22 => 0x04,
            23..=47 => 0x10,
            48..=69 => 0x11,
            70..=84 => 0x20,
            _ => 0x21,
        }
    };
    let variable = mode >= 0x10;
    let fused_class = variable && n <= 6 && rng.chance(0.7);
    let k = Knobs {
        p_alt: rng.pick(&[0.0, 0.01, 0.03, 0.1, 0.4, 0.85]),
        p_miss: rng.pick(&[0.0, 0.0, 0.03, 0.2]),
        biallelic_only: !variable || (fused_class && rng.chance(0.5)),
        p_dosage_variant: if variable {
            rng.pick(&[0.0, 0.0, 0.3, 1.0])
        } else {
            0.0
        },
        p_phase: rng.pick(&[0.0, 0.5, 1.0]),
        phase_ok: variable,
    };
    let mut vars: Vec<ModelVariant> = Vec::with_capacity(m);
    for _ in 0..m {
        let force_bi = k.biallelic_only || (fused_class && rng.chance(0.7));
        let a = gen_alleles(&mut rng, force_bi);
        let a = if fused_class { a.min(3) } else { a };
        let gts = gen_gts(&mut rng, n as usize, a, &k, vars.last());
        let pp = if k.phase_ok {
            rng.pick(&[0.0, k.p_phase, 1.0])
        } else {
            0.0
        };
        let phase = gen_phase(&mut rng, &gts, pp, counts_alt);
        let mut v = ModelVariant {
            n_alleles: a,
            gts,
            phase,
            dosage: None,
        };
        if mode == 0x03 || mode == 0x04 {
            v.dosage = Some(gen_dosage(&mut rng, &v, true, mode == 0x04, mode == 0x04));
        } else if rng.chance(k.p_dosage_variant) {
            v.dosage = Some(gen_dosage(&mut rng, &v, false, true, false));
        }
        vars.push(v);
    }
    normalize_phase(&mut vars, counts_alt);
    let any_multi = vars.iter().any(|v| v.n_alleles > 2);
    let fixed_or_bed = !variable;
    let header_fmt = if fused_class {
        let mut fs = vec![8u8, 9, 10, 11];
        if n == 1 {
            fs.extend([12, 14]);
        }
        rng.pick(&fs)
    } else if !variable || rng.chance(0.4) {
        HEADER_AUTO
    } else {
        rng.below(8) as u8
    };
    let opts = EncodeOpts {
        mode,
        header_fmt,
        store_allele_counts: !fixed_or_bed && (any_multi || rng.chance(0.5)),
        prov_ref: rng.below(4) as u8,
        main_choice: if fused_class && rng.chance(0.7) {
            MainChoice::ForceType(0)
        } else if rng.chance(0.6) {
            MainChoice::Auto
        } else {
            MainChoice::ForceType(rng.below(8) as u8)
        },
        use_ld: rng.chance(0.7),
        extensions: matches!(mode, 0x11 | 0x21) && rng.chance(0.7),
        dosage_layout: rng.pick(&[
            DosageLayout::Auto,
            DosageLayout::Auto,
            DosageLayout::Difflist,
            DosageLayout::Bitarray,
            DosageLayout::Full,
        ]),
        phase_counts_alt_hets: counts_alt,
    };
    (n, vars, opts)
}

/// Datasets with `phase_counts_alt_hets` fixed to the given value (phased ALTx/ALTy hets
/// are only generated when it is `true`).
pub fn arb_dataset_with(
    phase_counts_alt_hets: bool,
) -> impl Strategy<Value = (u32, Vec<ModelVariant>, EncodeOpts)> {
    let n = prop_oneof![3 => 1u32..=8, 3 => 9u32..=64, 4 => 65u32..=300];
    (any::<u64>(), n, 1usize..=40)
        .prop_map(move |(seed, n, m)| build(seed, n, m, phase_counts_alt_hets))
}

/// Small spec-valid datasets (N <= 300, <= 40 variants) with randomised `EncodeOpts`.
pub fn arb_dataset() -> impl Strategy<Value = (u32, Vec<ModelVariant>, EncodeOpts)> {
    arb_dataset_with(true)
}
