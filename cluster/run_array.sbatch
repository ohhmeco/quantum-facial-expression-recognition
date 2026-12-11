#!/bin/bash
# job array generico: ogni riga del file jobs
#SBATCH --job-name=tesi-qram
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
##SBATCH --partition=NOME_PARTIZIONE
##SBATCH --account=NOME_ACCOUNT
set -euo pipefail
JOBS=${1:?file con i comandi}
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
CMD=$(grep -v '^#' "$JOBS" | grep -v '^\s*$' | sed -n "${SLURM_ARRAY_TASK_ID}p")
echo "[$(date)] task ${SLURM_ARRAY_TASK_ID}: $CMD"
eval "$CMD"
echo "[$(date)] fine"
