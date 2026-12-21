//! Record-type histogram of a PGEN: `cargo run --release --example rtype_hist -- X.pgen N_SAMPLES`.
use pgen_codec::reader::PgenFile;
use std::collections::BTreeMap;
use std::path::Path;

fn main() -> pgen_codec::Result<()> {
    let mut a = std::env::args().skip(1);
    let path = a.next().expect("pgen path");
    let n: u32 = a.next().expect("n_samples").parse().expect("n_samples");
    let f = PgenFile::open(Path::new(&path), None, n)?;
    let h = f.header();
    let mut recs = Vec::new();
    h.records(0, h.n_variants(), &mut recs)?;
    let mut hist: BTreeMap<u8, (u64, u64)> = BTreeMap::new();
    for r in &recs {
        let e = hist.entry(r.rtype).or_default();
        e.0 += 1;
        e.1 += u64::from(r.len);
    }
    println!("mode={:?} n_variants={}", h.mode(), h.n_variants());
    for (t, (c, b)) in hist {
        println!(
            "rtype {t:#04x}: {c:>8} variants ({:5.2}%)  {b:>12} bytes",
            100.0 * c as f64 / recs.len() as f64
        );
    }
    Ok(())
}
