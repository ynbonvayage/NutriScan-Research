#!/bin/bash
# Phase 1: 3 models x 2 settings x 3 seeds = 18 training runs as one job array.
#
# Submit from the repo root, after `mkdir -p logs`:
#     sbatch slurm/run_phase1.sh
# Run only some tasks, e.g. the first smoke test:
#     sbatch --array=0 slurm/run_phase1.sh
# Another held-out food (uses splits/<category>.json, runs are named <category>_...):
#     sbatch --export=ALL,CATEGORY=egg --array=0-7 slurm/run_phase1.sh
#
# Task id -> (model, setting, seed):
#   id = model_idx*6 + setting_idx*3 + seed
#   models A=0 B=1 Bplus=2, settings unseen=0 seen=1, seeds 0..2
#SBATCH --job-name=nutri-p1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1              # any free GPU (H200 queue was long); add --gres=gpu:h200:1 on the command line to insist
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-17%4
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail

BASE=/courses/CS7150.202710/students/yin.na1
ENV=$BASE/envs/nutri
DATA=$BASE/nutriscan/processed
OUT=$BASE/nutriscan-research/runs
CATEGORY=${CATEGORY:-fruit}
SPLIT=splits/$CATEGORY.json
export TORCH_HOME=$BASE/.cache/torch          # pretrained weights, kept out of /home

MODELS=(A B Bplus)
SETTINGS=(unseen seen)
ID=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${MODELS[$((ID / 6))]}
SETTING=${SETTINGS[$(((ID / 3) % 2))]}
SEED=$((ID % 3))

module load anaconda3/2024.06 cuda/12.1.1
source activate "$ENV"

echo "task $ID: category=$CATEGORY model=$MODEL setting=$SETTING seed=$SEED  host=$(hostname)"
nvidia-smi -L

python src/train.py --model "$MODEL" --setting "$SETTING" --seed "$SEED" \
    --split "$SPLIT" --data "$DATA" --out "$OUT"
