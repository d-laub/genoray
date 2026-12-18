//! First bulk pass of a fresh SVAR3 reader over one contig: the cold tier's
//! gate-3 workload (cold design §2, goal 3), with no Python in the loop so
//! callgrind counts only the read path.
//!
//! `cargo run --release --no-default-features --example svar3_first_pass --
//! <store> <contig> [open|pass]`: `open` only opens the reader; `pass` (the
//! default) also decodes every hap over 1 Mb regions tiling `[0, 60 Mb)`
//! (`Overlap::Pos`), as `SparseVar3.decode` does. Subtract an `open` run
//! from a `pass` run to isolate the pass.

use std::path::Path;
use std::time::Instant;

use genoray_core::svar3::meta::Meta3;
use genoray_core::svar3::reader::{ContigReader3, OpenOptions3, Overlap};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(3).map_or("pass", String::as_str);
    if !(3..=4).contains(&args.len()) || !matches!(mode, "open" | "pass") {
        eprintln!("usage: svar3_first_pass <store> <contig> [open|pass]");
        std::process::exit(2);
    }
    let (store, contig) = (Path::new(&args[1]), &args[2]);
    let pass = mode == "pass";
    let t = Instant::now();
    let meta = Meta3::load(store).expect("meta.json");
    let r = ContigReader3::open_with(store, contig, &meta, OpenOptions3::default())
        .expect("open contig");
    let t_open = t.elapsed();
    if !pass {
        println!("open {t_open:?}");
        return;
    }
    let regions: Vec<(u32, u32)> = (0..60u32)
        .map(|i| (i * 1_000_000, (i + 1) * 1_000_000))
        .collect();
    let n_haps = r.n_haps();
    let cells: Vec<(u32, u32)> = (0..regions.len() as u32)
        .flat_map(|i| (0..n_haps).map(move |h| (i, h)))
        .collect();
    let (t, ru) = (Instant::now(), rusage());
    let out = r
        .query_batch_overlap(&cells, &regions, false, &[], Overlap::Pos)
        .expect("query");
    let t_pass = t.elapsed();
    let ru2 = rusage();
    println!(
        "open {t_open:?} pass {t_pass:?} user {:.3}s sys {:.3}s minflt {} calls {}",
        ru2.0 - ru.0,
        ru2.1 - ru.1,
        ru2.2 - ru.2,
        out.calls.pos.len()
    );
}

/// (user s, sys s, minor faults) of this process so far.
fn rusage() -> (f64, f64, i64) {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `u` is a valid out-pointer for getrusage.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let s = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    (s(u.ru_utime), s(u.ru_stime), u.ru_minflt)
}
