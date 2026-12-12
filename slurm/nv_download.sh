#!/bin/bash
# Download NutritionVerse parts from Kaggle into the research folder (temporary: delete the
# raw parts after preprocessing; /scratch/$USER is not writable for this course account).
# Needs ~/.kaggle/access_token (or kaggle.json) on the cluster, and the kaggle env.
#   sbatch slurm/nv_download.sh nutritionverse-synth-masks-and-metadata
#   sbatch slurm/nv_download.sh nutritionverse-synth-images-1 nutritionverse-synth-depth-images-1
#SBATCH --job-name=nv-dl
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
BASE=/courses/CS7150.202710/students/yin.na1
DEST=$BASE/nutriscan-research/nv_raw
module load explorer >/dev/null 2>&1 || true
source "$BASE/envs/kaggle/bin/activate"
mkdir -p "$DEST"
for ds in "$@"; do
    echo "== $(date +%T) $ds"
    kaggle datasets download -d "nutritionverse/$ds" -p "$DEST/$ds" --unzip
    du -sh "$DEST/$ds"
done
echo "done"
