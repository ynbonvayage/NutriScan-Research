#!/bin/bash
# Experiment 3 (frozen backbones): Afrozen (ImageNet ResNet-50) and Dino (DINOv2 ViT-B/14),
# both frozen with a trained MLP head, RGB only. 2 models x 2 settings x 3 seeds = 12 runs.
#
# Once, on the login node (compute nodes may not reach GitHub), cache the DINOv2 code and weights:
#     module load anaconda3/2024.06; source activate <env>
#     TORCH_HOME=/courses/CS7150.202710/students/yin.na1/.cache/torch \
#         python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')"
# Submit from the repo root, after `mkdir -p logs`:
#     sbatch --array=0-7 slurm/run_foundation.sh
#     sbatch --array=8-11 slurm/run_foundation.sh   # after the first batch (max 8 jobs submitted)
#     sbatch --export=ALL,CATEGORY=egg --array=0-7 slurm/run_foundation.sh
# Runs go to runs_foundation, so evaluate.py on the main runs is unaffected.
#
# Task id -> (model, setting, seed):  id = model_idx*6 + setting_idx*3 + seed
#   models Afrozen=0 Dino=1, settings unseen=0 seen=1, seeds 0..2
#SBATCH --job-name=nutri-fm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-11%4
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail

BASE=/courses/CS7150.202710/students/yin.na1
ENV=$BASE/envs/nutri
DATA=$BASE/nutriscan/processed
OUT=$BASE/nutriscan-research/runs_foundation
CATEGORY=${CATEGORY:-fruit}
SPLIT=splits/$CATEGORY.json
export TORCH_HOME=$BASE/.cache/torch

MODELS=(Afrozen Dino)
SETTINGS=(unseen seen)
ID=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${MODELS[$((ID / 6))]}
SETTING=${SETTINGS[$(((ID / 3) % 2))]}
SEED=$((ID % 3))

module load anaconda3/2024.06 cuda/12.1.1
source activate "$ENV"

echo "task $ID: category=$CATEGORY model=$MODEL setting=$SETTING seed=$SEED  host=$(hostname)"
nvidia-smi -L

# Only the head is trained, so a larger learning rate than for full fine-tuning (1e-4).
python src/train.py --model "$MODEL" --setting "$SETTING" --seed "$SEED" --lr 1e-3 \
    --split "$SPLIT" --data "$DATA" --out "$OUT"
