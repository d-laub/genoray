#!/bin/bash
#SBATCH --job-name=svar3-sweep
#SBATCH --partition=carter-compute
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
# Pinned: node speed on this cluster varies by up to 2.08x (see
# scripts/bench_svar2/README.md), so an unpinned sweep cannot support any
# cross-point comparison.
#SBATCH --nodelist=carter-cn-04
#SBATCH --time=24:00:00
# Not the submission directory (the git worktree) and not $CLAUDE_JOB_DIR/tmp
# (node-local to the SUBMITTING host, so it dangles here).
#SBATCH --output=/carter/users/dlaub/scratch/svar3-sweep/logs/%x_%j.log
#
# SVAR3 tile/block default sweep (spec §9, plan Task 15):
#   T in {256_000, 1_000_000, 4_000_000} x B in {256, 1024, 4096}
# on (1) a real 1kGP 3,202-sample VCF and (2) the biobank-width synthetic from
# scripts/bench_svar2/scale_corpus.py, each against one SVAR2 store of the same
# input. Per point: conversion wall/peak RSS (convert.py), size breakdown
# (size_report.py), page model (page_model.py) and the read benchmark at
# region lengths 1 kb / 10 kb / 100 kb, batch 1024 (read_bench.py).
#
# Inputs (override with env vars):
#   KGP_VCF   real 1kGP VCF (bgzipped + indexed, biallelic-split, no symbolic
#             ALTs: SparseVar3.from_vcf has no skip_out_of_scope yet)
#   BB_SAMPLES / BB_VARIANTS  biobank synthetic shape
#
# Corpora, stores and results are never committed.

set -euo pipefail

WT=${WT:-/carter/users/dlaub/projects/genoray/.claude/worktrees/svar3-plan}
cd "$WT"
PX="pixi run --manifest-path $WT/pixi.toml"
echo "=== commit $(git rev-parse HEAD) ==="

# /tmp in a Slurm job is a private slurmtmpfs; /local/$USER is node-local disk.
unset CLAUDE_JOB_DIR
SCRATCH=${SCRATCH:-/local/$USER/svar3-sweep}
mkdir -p "$SCRATCH"/{corpora,stores,results}
RES="$SCRATCH/results"

KGP_VCF=${KGP_VCF:?set KGP_VCF to the 1kGP VCF (bgzipped, indexed)}
KGP_CONTIG=${KGP_CONTIG:-chr22}
BB_SAMPLES=${BB_SAMPLES:-500000}
BB_VARIANTS=${BB_VARIANTS:-20000}
TILES=(256000 1000000 4000000)
BLOCKS=(256 1024 4096)
REGION_LENS=(1000 10000 100000)

# Timing must not be rebuilt-stale: build the release extension first.
$PX maturin develop --release

BB_VCF="$SCRATCH/corpora/bb_s${BB_SAMPLES}_v${BB_VARIANTS}.vcf.gz"
if [[ ! -s "$BB_VCF" ]]; then
  $PX python -m scripts.bench_svar2.scale_corpus --out "$BB_VCF" \
    --samples "$BB_SAMPLES" --variants "$BB_VARIANTS" --contigs chr22 \
    --seed 1 --procs "$SLURM_CPUS_PER_TASK"
fi

run_corpus() {
  local name=$1 vcf=$2 contig=$3
  local sv2="$SCRATCH/stores/${name}.svar2"
  $PX python -m scripts.bench_svar3.convert --vcf "$vcf" --out "$sv2" \
    --format svar2 >> "$RES/convert.ndjson"
  for T in "${TILES[@]}"; do
    for B in "${BLOCKS[@]}"; do
      local sv3="$SCRATCH/stores/${name}_T${T}_B${B}.svar3"
      $PX python -m scripts.bench_svar3.convert --vcf "$vcf" --out "$sv3" \
        --format svar3 --tile-size "$T" --block-size "$B" >> "$RES/convert.ndjson"
      $PX python -m scripts.bench_svar3.size_report "$sv3" --svar2 "$sv2" \
        > "$RES/size_${name}_T${T}_B${B}.json"
      for L in "${REGION_LENS[@]}"; do
        $PX python -m scripts.bench_svar3.page_model "$sv3" --contig "$contig" \
          --region-len "$L" --n 256 > "$RES/pagemodel_${name}_T${T}_B${B}_L${L}.json"
        # SVAR2 is timed once per corpus (T=1 Mb, B=1024 point); elsewhere
        # only SVAR3 is timed.
        local mode=none
        [[ $T == 1000000 && $B == 1024 ]] && mode=best
        $PX python -m scripts.bench_svar3.read_bench --svar2 "$sv2" --svar3 "$sv3" \
          --contig "$contig" --region-len "$L" --batch 1024 --n-batches 16 \
          --svar2-n-batches 2 --svar2-max-pairs 512 --svar2-mode "$mode" \
          --page-samples 32 --seed 1 --cpus "$SLURM_CPUS_PER_TASK" \
          --out "$RES/read_${name}_T${T}_B${B}_L${L}.json" > /dev/null
      done
    done
  done
}

run_corpus kgp "$KGP_VCF" "$KGP_CONTIG"
run_corpus bb "$BB_VCF" chr22
echo "=== done: $RES ==="
