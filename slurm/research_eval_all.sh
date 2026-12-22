#!/bin/bash
# Final aggregation after the review runs (recog, mlfctrl, kfold): recognition probe + all tables.
# Submitted with --dependency on the training workers, so it runs without anyone watching.
#   sbatch --dependency=afterany:<worker job ids> slurm/research_eval_all.sh
#SBATCH --job-name=nutri-evalall
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
BASE=/courses/CS7150.202710/students/yin.na1
module load anaconda3/2024.06
source activate "$BASE/envs/nutri"
# Not finished yet (workers resubmit themselves, so a job dependency cannot tell): check again in an hour.
status=$(bash slurm/worker.sh --status recog mlfctrl kfold xattn)
echo "$status"
if echo "$status" | awk -F'[ /]' '{ if ($2 != $3) bad=1 } END { exit !bad }'; then
    n=${EVAL_ATTEMPT:-0}
    if (( n < 36 )); then
        sbatch --begin=now+60minutes --export=ALL,EVAL_ATTEMPT=$((n + 1)) slurm/research_eval_all.sh
        echo "runs not finished; resubmitted (attempt $((n + 1)))"
        exit 0
    fi
    echo "giving up waiting after $n attempts; aggregating what is there"
fi
python src/recognition_probe.py --runs "$BASE/nutriscan-research/recog" --out results/analysis/research
python src/research_eval.py --root "$BASE/nutriscan-research" --out results/analysis/research
echo ALL_DONE
