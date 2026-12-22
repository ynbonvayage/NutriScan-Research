#!/bin/bash
# NutritionVerse-Synth, one pack at a time: download zip -> convert to 256px per-scene files
# -> delete the zip. Peak disk use is one pack (<= ~56 GB). Depth packs go first, because
# RGB is only converted for scenes that have depth.
#   sbatch slurm/nv_pipeline.sh
#   sbatch slurm/nv_pipeline.sh nutritionverse-synth-depth-images-3   # add more packs later
#SBATCH --job-name=nv-pipe
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
BASE=${BASE:-/courses/CS7150.202710/students/yin.na1}   # override for another account
RAW=$BASE/nutriscan-research/nv_raw
OUT=$BASE/nutriscan-research/nv_proc
PACKS=("$@")
[ ${#PACKS[@]} -eq 0 ] && PACKS=(nutritionverse-synth-depth-images-1
                                nutritionverse-synth-depth-images-2
                                nutritionverse-synth-images-1)
module load explorer >/dev/null 2>&1 || true
module load anaconda3/2024.06
mkdir -p "$RAW" "$OUT"

source activate "${ENV:-$BASE/envs/nutri}"
if [ ! -f "$OUT/labels.csv" ]; then
    python src/nv_prep.py labels --out "$OUT" \
        --meta "$RAW/nutritionverse-synth-masks-and-metadata/metadata/metadata" \
        --models "$RAW/nv3d/nutritionverse-3d-dataset/individual-model-metadata.csv"
fi
conda deactivate || true

for ds in "${PACKS[@]}"; do
    case "$ds" in *depth*) kind=depth ;; *) kind=rgb ;; esac
    if grep -qs "$ds.zip" "$OUT/views.csv"; then echo "== $ds already converted"; continue; fi
    echo "== $(date +%T) download $ds"
    source "${KAGGLE_ENV:-$BASE/envs/kaggle}/bin/activate"
    kaggle datasets download -d "nutritionverse/$ds" -p "$RAW" -q
    deactivate
    zip=$RAW/$ds.zip
    ls -la "$zip"
    echo "== $(date +%T) convert $ds ($kind)"
    source activate "${ENV:-$BASE/envs/nutri}"
    python src/nv_prep.py "$kind" --zip "$zip" --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}"
    conda deactivate || true
    rm -f "$zip"
    echo "== $(date +%T) removed $zip"
    du -sh "$OUT"
done
echo "done $(date +%T)"
