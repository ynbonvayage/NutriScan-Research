#!/bin/bash
# NutritionVerse per-scene files -> training format + splits/nv (run after nv_pipeline.sh).
#SBATCH --job-name=nv-build
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
BASE=${BASE:-/courses/CS7150.202710/students/yin.na1}   # override for another account
module load anaconda3/2024.06
source activate "${ENV:-$BASE/envs/nutri}"
python src/nv_build.py --proc "$BASE/nutriscan-research/nv_proc" \
    --out "$BASE/nutriscan-research/nv_train" --splits splits/nv
