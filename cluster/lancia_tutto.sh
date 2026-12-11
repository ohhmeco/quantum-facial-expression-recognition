#!/bin/bash
# invia tutti gli esperimenti
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs risultati_cluster
count() { grep -cv '^\s*\(#\|$\)' "$1"; }

IMG=$(sbatch --parsable --job-name=tesi-immagini --array=1-$(count cluster/jobs_immagini.txt) \
      cluster/run_array.sbatch cluster/jobs_immagini.txt)
echo "immagini: job array $IMG ($(count cluster/jobs_immagini.txt) task)"

TXT1=$(sbatch --parsable --job-name=sst2-cache --array=1 cluster/run_array.sbatch cluster/jobs_testo.txt)
TXT2=$(sbatch --parsable --job-name=sst2 --dependency=afterok:${TXT1} --array=2-$(count cluster/jobs_testo.txt) \
       cluster/run_array.sbatch cluster/jobs_testo.txt)
echo "testo: cache BERT $TXT1, poi $TXT2"

FIG=$(sbatch --parsable --job-name=tesi-figure --dependency=afterany:${IMG}:${TXT2} \
      --cpus-per-task=1 --mem=4G --time=00:30:00 --output=logs/%x_%j.out \
      --wrap "source .venv/bin/activate && python figure_tesi.py auto --root risultati_cluster --output-dir figure")
echo "figure: $FIG (parte quando tutto il resto e' finito)"
echo "controlla con: squeue -u \$USER"
