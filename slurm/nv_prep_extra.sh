#!/bin/bash
# Inputs of the NV replication that are not in nv_train yet (branch nv-replication):
#   splits  p2/p3 partitions and 4-fold CV splits (CPU, minutes)
#   height  height map + volume for B+H (CPU)
#   da      Depth Anything V2 depth for B+DA (GPU, vlm env with transformers)
#
#   sbatch -p short --gres= --cpus-per-task=4 --mem=16G --time=00:30:00 slurm/nv_prep_extra.sh splits
#   sbatch -p short --gres= --cpus-per-task=16 --mem=48G --time=04:00:00 slurm/nv_prep_extra.sh height
#   sbatch -p gpu-short --gres=gpu:1 --time=02:00:00 slurm/nv_prep_extra.sh da
# Set BASE (and OUT) when running outside the course allocation, e.g.
#   sbatch --export=ALL,BASE=/projects/<lab>/<you> ... slurm/nv_prep_extra.sh splits
#SBATCH --job-name=nv-prep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
BASE=${BASE:-/courses/CS7150.202710/students/yin.na1}
OUT=${OUT:-$BASE/nutriscan-research}
export BASE OUT
NV=$OUT/nv_train
export HF_HOME=$OUT/hf
module load anaconda3/2024.06
mkdir -p logs
case "${1:-}" in
    splits)
        source activate "${ENV:-$BASE/envs/nutri}"
        python src/nv_research_splits.py --index "$NV/index.csv" --splits splits/nv ;;
    height)
        source activate "${ENV:-$BASE/envs/nutri}"
        # NV depth is rendered: fit the table on every finite depth, allow taller items
        python src/make_depth_variants.py --data "$NV" --workers "${SLURM_CPUS_PER_TASK:-4}" \
            --auto-range --max-height 0.5 ;;
    da)
        source "${VLM_ENV:-$BASE/envs/vlm}/bin/activate"
        python src/make_da_depth.py --data "$NV" ;;
    *) echo "usage: $0 splits|height|da"; exit 1 ;;
esac
