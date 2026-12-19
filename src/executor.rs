use crate::dense::DenseMap;
use crate::nrvk::LongAlleleTableWriter;
use crate::rvk::dense2sparse_vk;
use crate::types::{DenseChunk, SparseChunk};
use crossbeam_channel::{Receiver, Sender};

/// Phase-1 outputs consumed by the merge stage.
pub struct Phase1Output {
    /// How many `DenseChunk`s this stage consumed. The var_key ledgers used to
    /// supply this incidentally (`ledgers.get(tag).len()`); they now live on
    /// disk (see [`crate::layout::ledger`]), so the count is returned directly.
    pub num_chunks: usize,
    /// One scalar per chunk (n_dense_variants), per dense class. Rectangular:
    /// every hap contributes the same count, so no per-column matrix.
    ///
    /// Unlike the var_key ledgers this stays in RAM: it is `O(chunks)`, not
    /// `O(chunks x columns)` -- a few KB per contig rather than tens of GB.
    pub dense_ledgers: DenseMap<Vec<u32>>,
    pub long_allele_offsets: Vec<u64>,
    /// Total kept (emitted) variants across every `DenseChunk` this stage
    /// consumed -- `chunk.pos.len()` summed. This is the single choke point
    /// EVERY `DenseChunk` passes through regardless of source (single-reader,
    /// sharded VCF/PGEN, VcfList, Svar1), so it's the simplest place to
    /// accumulate a cohort-wide "kept" count for `EventSink::contig_done`.
    pub kept_total: u64,
}

/// Everything [`run_compute_engine`] needs beyond its channels and its bank.
///
/// Grouped rather than passed positionally purely to stay under clippy's
/// `too_many_arguments` limit: the encoding arguments alone are already at 7.
pub struct ExecutorParams<'a> {
    pub sidecar_bits_enabled: bool,
    pub fields: &'a [crate::field::FieldSpec],
    pub chrom: &'a str,
    pub sink: &'a crate::logging::EventSink,
    /// Registry this thread pushes its OS TID into so `monitor.rs` can report
    /// `cpu_exec`. See [`crate::monitor::TidRegistry`].
    pub exec_tids: &'a crate::monitor::TidRegistry,
}

// Pulls raw chunks, encodes/splits, manages the bank, streams to the writer.
// Returns Phase1Output — the chunk count, a scalar ledger per dense class, and
// the long-allele bank offsets.
//
// The per-column var_key ledgers are NOT here: this used to clone each stream's
// `sample_lengths` per chunk and hold every row for the whole contig, which is
// `2 streams x columns x 4 B` per chunk -- ~19 GB by the end of a chr12-sized
// contig at 535,662 diploid samples (#183). The writer spills those rows to
// each stream's `ledger.bin` instead, and the merge reads them back in tiles.
pub fn run_compute_engine(
    rx_dense: Receiver<DenseChunk>,
    tx_sparse: Sender<SparseChunk>,
    mut bank: LongAlleleTableWriter,
    params: ExecutorParams<'_>,
) -> Phase1Output {
    let ExecutorParams {
        sidecar_bits_enabled,
        fields,
        chrom,
        sink,
        exec_tids,
    } = params;

    // Register with the sampler by TID rather than letting it resolve
    // `exec-{chrom}` by name. There is only one executor thread again, so a
    // name lookup would now work -- but `monitor.rs` reads `cpu_exec` from this
    // registry (see `TidRegistry`), and leaving it empty reports 0% while the
    // executor is busy. Same idiom as `shard_exec`'s worker pool. The `let _`
    // keeps the binding used on platforms without `/proc`, where the sampler's
    // CPU columns print `n/a` anyway.
    let _ = exec_tids;
    #[cfg(target_os = "linux")]
    exec_tids
        .lock()
        .unwrap()
        .push(crate::monitor::current_tid());

    let mut dense_ledgers: DenseMap<Vec<u32>> = DenseMap::from_fn(|_| Vec::with_capacity(10_000));
    let mut kept_total: u64 = 0;
    let mut num_chunks: usize = 0;

    while let Ok(chunk) = rx_dense.recv() {
        let n = chunk.pos.len() as u64;
        let sparse_chunk = dense2sparse_vk(&chunk, &mut bank, sidecar_bits_enabled, fields);

        num_chunks += 1;
        for (class, sub) in sparse_chunk.dense.iter() {
            dense_ledgers
                .get_mut(class)
                .push(sub.n_dense_variants as u32);
        }

        tx_sparse
            .send(sparse_chunk)
            .expect("Failed to send SparseChunk to Writer");

        sink.tick(chrom, n);
        kept_total += n;
    }

    tracing::debug!(
        chrom = %chrom,
        "Executor: VCF fully processed. Flushing remaining long alleles..."
    );
    let long_allele_offsets: Vec<u64> = bank.finalize();

    Phase1Output {
        num_chunks,
        dense_ledgers,
        long_allele_offsets,
        kept_total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::DenseClass;
    use crate::types::BitGrid3;
    use crate::types::DenseChunk;
    use crossbeam_channel::bounded;

    fn one_snp_chunk() -> DenseChunk {
        // 1 variant, 1 sample, 2 ploidy, both haps carry it (SNP A→C).
        let mut genos = BitGrid3::zeros(1, 1, 2);
        genos.or_bit(0, true);
        genos.or_bit(1, true);
        DenseChunk {
            chunk_id: 0,
            pos: vec![100],
            global_idx: vec![-1],
            ilens: vec![0],
            alt: b"C".to_vec(),
            alt_offsets: vec![0, 1],
            genos,
            missing: BitGrid3::zeros(0, 0, 0),
            sparse: None,
            info_staged: Vec::new(),
            format_staged: Vec::new(),
            carriers: None,
            format_by_carrier: None,
        }
    }

    #[test]
    fn test_phase1_output_shapes() {
        let (tx_d, rx_d) = bounded(4);
        let (tx_s, rx_s) = bounded(4);
        let (tx_l, _rx_l) = bounded(4);
        tx_d.send(one_snp_chunk()).unwrap();
        drop(tx_d);

        let bank = crate::nrvk::LongAlleleTableWriter::new(tx_l, 1 << 16);
        let sink = crate::logging::EventSink::disabled();
        let tids: crate::monitor::TidRegistry =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let out = run_compute_engine(
            rx_d,
            tx_s,
            bank,
            ExecutorParams {
                sidecar_bits_enabled: false,
                fields: &[],
                chrom: "chrTest",
                sink: &sink,
                exec_tids: &tids,
            },
        );

        // one chunk processed → one ledger row per stream and per dense class
        assert_eq!(out.num_chunks, 1);
        assert_eq!(out.dense_ledgers.get(DenseClass::Snp).len(), 1);
        assert_eq!(out.dense_ledgers.get(DenseClass::Indel).len(), 1);
        assert_eq!(out.kept_total, 1);
        // drain sparse so the channel doesn't leak
        while rx_s.recv().is_ok() {}
    }
}
