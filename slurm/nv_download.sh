#!/bin/bash
# Download NutritionVerse parts from Kaggle into the research folder (temporary: delete the
# raw parts after preprocessing; /scratch/$USER is not writable for this course account).
# Needs ~/.kaggle/access_token (or kaggle.json) on the cluster, and the kaggle env.
#   sbatch slurm/nv_download.sh nutritionverse-synth-masks-and-metadata
#   sbatch slurm/nv_download.sh nutritionverse-synth-images-1 nutritionverse-synth-depth-images-1
#   sbatch slurm/nv_download.sh nv3d-metadata
#     (only individual-model-metadata.csv of NutritionVerse-3D, Kaggle amytai/nutritionverse-3d,
#      saved where nv_pipeline.sh expects it; the 3D models themselves are not needed)
#SBATCH --job-name=nv-dl
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
BASE=${BASE:-/courses/CS7150.202710/students/yin.na1}   # override for another account
DEST=$BASE/nutriscan-research/nv_raw
module load explorer >/dev/null 2>&1 || true
source "${KAGGLE_ENV:-$BASE/envs/kaggle}/bin/activate"
mkdir -p "$DEST"
NV3D=$DEST/nv3d/nutritionverse-3d-dataset
for ds in "$@"; do
    echo "== $(date +%T) $ds"
    if [ "$ds" = nv3d-metadata ]; then
        mkdir -p "$NV3D"
        f=$(kaggle datasets files amytai/nutritionverse-3d --page-size 200 \
            | awk '{print $1}' | grep -m1 'individual-model-metadata\.csv$' || true)
        if [ -z "$f" ]; then
            echo "individual-model-metadata.csv not found in the file list of amytai/nutritionverse-3d:"
            kaggle datasets files amytai/nutritionverse-3d --page-size 200 | head -40
            exit 1
        fi
        kaggle datasets download -d amytai/nutritionverse-3d -f "$f" -p "$NV3D" --force
        if [ -f "$NV3D/individual-model-metadata.csv.zip" ]; then
            (cd "$NV3D" && unzip -o individual-model-metadata.csv.zip && rm individual-model-metadata.csv.zip)
        fi
        head -3 "$NV3D/individual-model-metadata.csv"
        continue
    fi
    kaggle datasets download -d "nutritionverse/$ds" -p "$DEST/$ds" --unzip
    du -sh "$DEST/$ds"
done
echo "done"
