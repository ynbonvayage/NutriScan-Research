#!/bin/bash
# Inputs that some runs need, and the VLM answers. Submit after setup_vlm_env.sh finished.
#
#   sbatch -p short --gres= --cpus-per-task=16 --mem=32G --time=02:00:00 slurm/prep_and_vlm.sh height
#   sbatch -p gpu-short --gres=gpu:h200:1 --time=02:00:00 slurm/prep_and_vlm.sh da      # before the "da" runs
#   sbatch -p gpu-short --gres=gpu:h200:1 --time=02:00:00 --array=0-6 slurm/prep_and_vlm.sh vlm
#
#SBATCH --job-name=nutri-prep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
BASE=/courses/CS7150.202710/students/yin.na1
DATA=$BASE/nutriscan-research/processed   # links to nutriscan/processed + height/da files
RAW=$BASE/nutriscan/raw
OUT=$BASE/nutriscan-research
export HF_HOME=$OUT/hf
module load anaconda3/2024.06
case "$1" in
    height)
        source activate "$BASE/envs/nutri"
        python src/make_depth_variants.py --data "$DATA" --workers "${SLURM_CPUS_PER_TASK:-4}" ;;
    da)
        source "$BASE/envs/vlm/bin/activate"
        python src/make_da_depth.py --data "$DATA" ;;
    vlm)
        source "$BASE/envs/vlm/bin/activate"
        python src/vlm_infer.py --data "$DATA" --raw "$RAW" --out "$OUT/vlm" \
            --shard "${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}" ;;
    *) echo "usage: $0 height|da|vlm"; exit 1 ;;
esac
