#!/bin/bash
# Experiment 2 (few-shot): seen setting with 10%, 25% or 50% of Half 1, models A and B+.
# 3 fractions x 2 models x 3 seeds = 18 runs per category.
#
# First make the splits (once, on any machine): python src/make_fewshot_splits.py --category fruit
# Submit from the repo root, after `mkdir -p logs`:
#     sbatch --array=0-7 slurm/run_fewshot.sh
#     sbatch --array=8-17 slurm/run_fewshot.sh      # after the first batch (max 8 jobs submitted)
#     sbatch --export=ALL,CATEGORY=egg --array=0-7 slurm/run_fewshot.sh
# Runs go to a separate folder (runs_fewshot) so evaluate.py on the main runs is unaffected.
#
# Task id -> (fraction, model, seed):  id = frac_idx*6 + model_idx*3 + seed
#   fractions 10=0 25=1 50=2, models A=0 Bplus=1, seeds 0..2
#SBATCH --job-name=nutri-fs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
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
OUT=$BASE/nutriscan-research/runs_fewshot
CATEGORY=${CATEGORY:-fruit}
export TORCH_HOME=$BASE/.cache/torch

FRACS=(10 25 50)
MODELS=(A Bplus)
ID=${SLURM_ARRAY_TASK_ID:-0}
FRAC=${FRACS[$((ID / 6))]}
MODEL=${MODELS[$(((ID / 3) % 2))]}
SEED=$((ID % 3))
SPLIT=splits/${CATEGORY}_f${FRAC}.json

module load anaconda3/2024.06 cuda/12.1.1
source activate "$ENV"

echo "task $ID: split=$SPLIT model=$MODEL seed=$SEED  host=$(hostname)"
nvidia-smi -L

python src/train.py --model "$MODEL" --setting seen --seed "$SEED" \
    --split "$SPLIT" --data "$DATA" --out "$OUT"
