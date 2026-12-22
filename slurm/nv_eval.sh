#!/bin/bash
# Tables of the NV replication (branch nv-replication), computed on the HPC.
#   sbatch slurm/nv_eval.sh                      -> results/analysis/nv_replication/*.csv
#   sbatch --export=ALL,BASE=/projects/<lab>/<you> slurm/nv_eval.sh
#SBATCH --job-name=nv-eval
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
BASE=${BASE:-/courses/CS7150.202710/students/yin.na1}
OUT=${OUT:-$BASE/nutriscan-research}
export BASE OUT
module load anaconda3/2024.06
source activate "${ENV:-$BASE/envs/nutri}"
bash slurm/worker.sh --status nvcore nvckpt nvhead nvfew5 nvabl nvdino nvda nvmlf nvmlfctrl nvrecog nvkfold
if ls "$OUT"/nvrecog/*/features.npz >/dev/null 2>&1; then
    python src/recognition_probe.py --runs "$OUT/nvrecog" --manifest "$OUT/nv_train/index.csv" \
        --out results/analysis/nv_replication
fi
python src/nv_research_eval.py --root "$OUT" --out results/analysis/nv_replication
echo ALL_DONE
