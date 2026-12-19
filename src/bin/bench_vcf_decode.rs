//! Reader CPU per record: raw `VcfRecordSource` decode, and decode + the
//! `ChunkAssembler` packing that follows it, on a real VCF/BCF.
//!
//! Reports per-thread CPU time (`CLOCK_THREAD_CPUTIME_ID`, immune to host load
//! unlike wall-clock) with and without the fast GT route, plus a digest of the
//! packed output: the two routes must print the SAME digest.
//!
//!   cargo run --release --no-default-features --features conversion \
//!     --bin bench_vcf_decode -- FILE CHROM [--records N] [--stage source|chunk] \
//!     [--decode auto|htslib] [--chunk 64] [--threads 0]

use genoray_core::chunk_assembler::ChunkAssembler;
use genoray_core::normalize::CheckRef;
use genoray_core::record_source::RecordSource;
use genoray_core::svar2_view::OverlapMode;
use genoray_core::vcf_gt_fast::set_force_htslib;
use genoray_core::vcf_reader::VcfRecordSource;

fn thread_cpu() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid out-pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, chrom) = (args[0].clone(), args[1].clone());
    let flag = |name: &str, default: &str| -> String {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
            .unwrap_or_else(|| default.to_string())
    };
    let records: usize = flag("--records", "200").parse().unwrap();
    let stage = flag("--stage", "source");
    let decode = flag("--decode", "auto");
    let chunk: usize = flag("--chunk", "64").parse().unwrap();
    let threads: usize = flag("--threads", "0").parse().unwrap();
    let track_missing = flag("--track-missing", "0") == "1";
    set_force_htslib(decode == "htslib");

    let n_header = {
        use rust_htslib::bcf::{IndexedReader, Read};
        IndexedReader::from_path(&path)
            .unwrap()
            .header()
            .sample_count() as usize
    };
    let idx: Vec<usize> = (0..n_header).collect();
    let src = VcfRecordSource::with_sample_indices(
        &path,
        &chrom,
        idx,
        threads,
        2,
        &[],
        Vec::new(),
        OverlapMode::Pos,
    )
    .unwrap();

    let mut digest = 0u32;
    let mut carriers = 0u64;
    let mut n = 0usize;
    let t0 = thread_cpu();
    let wall = std::time::Instant::now();
    if stage == "lines" || stage == "scan" {
        use genoray_core::vcf_gt_fast::{Line, TextReader};
        let (mut r, _h) = TextReader::open(&path, &chrom, threads).unwrap();
        r.seek(0).unwrap();
        let mut evs = Vec::new();
        while n < records {
            match r.next_line() {
                Line::Ok => {}
                _ => break,
            }
            if stage == "scan" {
                let line = r.line();
                let mut t = 0;
                for _ in 0..8 {
                    t += line[t..].iter().position(|&b| b == b'\t').unwrap() + 1;
                }
                let t9 = t + line[t..].iter().position(|&b| b == b'\t').unwrap() + 1;
                assert!(genoray_core::vcf_gt_fast::scan_text(
                    &line[t9..],
                    n_header,
                    &mut evs
                ));
                carriers += evs.len() as u64;
            }
            n += 1;
        }
    } else if stage == "source" {
        let mut src = src;
        while n < records {
            let Some(r) = src.next_record().unwrap() else {
                break;
            };
            carriers += r.calls.n_non_ref() as u64;
            n += 1;
        }
    } else {
        let mut asm = ChunkAssembler::new(
            Box::new(src),
            n_header,
            2,
            None,
            &chrom,
            false,
            CheckRef::Error,
            &[],
            track_missing,
        )
        .unwrap();
        while n < records {
            let Some(c) = asm.read_next_chunk(chunk, 0, None).unwrap() else {
                break;
            };
            n += c.pos.len();
            digest = crc32fast::hash(bytemuck::cast_slice(&c.genos.words)) ^ digest.rotate_left(1);
            if track_missing {
                digest ^= crc32fast::hash(bytemuck::cast_slice(&c.missing.words));
            }
        }
    }
    let cpu = thread_cpu() - t0;
    println!(
        "file={path} stage={stage} decode={decode} records={n} samples={n_header} \
         cpu_ms_per_record={:.3} wall_ms_per_record={:.3} carriers={carriers} digest={digest:08x}",
        cpu * 1e3 / n.max(1) as f64,
        wall.elapsed().as_secs_f64() * 1e3 / n.max(1) as f64,
    );
}
