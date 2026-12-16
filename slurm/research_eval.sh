#!/bin/bash
# Aggregate all research runs on the HPC (no need to copy ~130 MB of predictions anywhere).
#   sbatch slurm/research_eval.sh      -> results/analysis/research/*.csv + log
#SBATCH --job-name=nutri-eval
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
BASE=/courses/CS7150.202710/students/yin.na1
module load anaconda3/2024.06
source activate "$BASE/envs/nutri"
python src/research_eval.py --root "$BASE/nutriscan-research" --out results/analysis/research
