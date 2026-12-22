#!/bin/bash
# Work-queue worker for the research runs (src/experiments.py writes slurm/tasks/*.txt).
#
# Every worker walks the task files in the order given and runs each line that is
# neither finished (train.py skips those) nor claimed by another worker. A claim is a
# directory $OUT/.claims/<hash of the line>, made atomically with mkdir. A worker stops
# starting new runs when less than STOP_MIN minutes of its time limit are left, so it
# never gets killed in the middle of a run. Submit as many workers as the partition
# allows, and submit again until everything is done:
#
#   sbatch --array=0-3 slurm/worker.sh core ablation fewshot groups headonly
#   sbatch -p courses-gpu --array=0-1 slurm/worker.sh core ablation
#   bash slurm/worker.sh --status core ablation ...       # progress, on a login node
#   bash slurm/worker.sh --release core ...               # drop claims of unfinished runs
#
# A worker that stops because its time is up submits a copy of itself (same partition,
# memory, array index and groups), at most MAX_RESUB times, so the queue drains without
# anyone watching. A worker that runs out of work does not resubmit.
#
#SBATCH --job-name=nutri-res
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out

BASE=${BASE:-/courses/CS7150.202710/students/yin.na1}   # override for a research allocation
ENV=${ENV:-$BASE/envs/nutri}
DATA=${DATA:-$BASE/nutriscan-research/processed}   # links to nutriscan/processed + height/da files
OUT=${OUT:-$BASE/nutriscan-research}
STOP_MIN=${STOP_MIN:-25}
export TORCH_HOME=$BASE/.cache/torch
CLAIMS=$OUT/.claims

run_dir() {   # run folder of a task line (mirrors train.py's naming)
    local line="$1" model tag setting seed split out
    model=$(sed -E 's/.*--model ([^ ]+).*/\1/' <<<"$line")
    tag=$(grep -oE -- '--tag [^ ]+' <<<"$line" | cut -d' ' -f2)
    setting=$(sed -E 's/.*--setting ([^ ]+).*/\1/' <<<"$line")
    seed=$(sed -E 's/.*--seed ([^ ]+).*/\1/' <<<"$line")
    split=$(sed -E 's/.*--split ([^ ]+).*/\1/' <<<"$line"); split=$(basename "$split" .json)
    out=$(sed -E 's/.*--out ([^ ]+).*/\1/' <<<"$line"); out=${out//\$OUT/$OUT}
    echo "$out/${split}_${tag:-$model}_${setting}_s${seed}"
}

if [[ "${1:-}" == "--status" || "${1:-}" == "--release" ]]; then
    mode=$1; shift
    for g in "$@"; do
        n=0; fin=0; cl=0
        while IFS= read -r line; do
            [[ -z "$line" ]] && continue
            n=$((n + 1)); d=$(run_dir "$line"); key=$(printf '%s' "$line" | md5sum | cut -c1-16)
            if [[ -f "$d/result.json" ]]; then fin=$((fin + 1))
            elif [[ -d "$CLAIMS/$key" ]]; then
                cl=$((cl + 1))
                [[ $mode == --release ]] && rmdir "$CLAIMS/$key"
            fi
        done < "slurm/tasks/$g.txt"
        echo "$g: $fin/$n finished, $cl claimed but unfinished$([[ $mode == --release ]] && echo ' (released)')"
    done
    exit 0
fi

set -uo pipefail
mkdir -p "$CLAIMS" logs
module load anaconda3/2024.06 cuda/12.1.1
source activate "$ENV"
echo "worker ${SLURM_ARRAY_TASK_ID:-0} on $(hostname), groups: $*"
nvidia-smi -L

end=$(( $(date +%s) + $(squeue -h -j "${SLURM_JOB_ID}" -o %L | head -1 | awk -F'[-:]' '{
    if (NF==4) s=$1*86400+$2*3600+$3*60+$4; else if (NF==3) s=$1*3600+$2*60+$3; else s=$1*60+$2; print s}') ))

RESUB=${RESUB:-0}
MAX_RESUB=${MAX_RESUB:-20}
resubmit() {
    if (( RESUB < MAX_RESUB )); then
        sbatch -p "$SLURM_JOB_PARTITION" --mem="${SLURM_MEM_PER_NODE}M" --array="${SLURM_ARRAY_TASK_ID:-0}" \
            --export=ALL,RESUB=$((RESUB + 1)) slurm/worker.sh "$@"
    fi
}

for g in "$@"; do
    while IFS= read -r line; do
        [[ -z "$line" ]] && continue
        if (( end - $(date +%s) < STOP_MIN * 60 )); then
            echo "time budget used up; resubmitting (round $((RESUB + 1)))"
            resubmit "$@"
            exit 0
        fi
        d=$(run_dir "$line")
        [[ -f "$d/result.json" ]] && continue
        key=$(printf '%s' "$line" | md5sum | cut -c1-16)
        mkdir "$CLAIMS/$key" 2>/dev/null || continue
        echo "== $(date +%T) $g: $line"
        if ! eval "python src/train.py $line"; then
            echo "FAILED: $line"
            rmdir "$CLAIMS/$key"                 # let a later worker try again
        fi
    done < "slurm/tasks/$g.txt"
done
echo "no more work"
