# Full replication on NutritionVerse-Synth (branch `nv-replication`)

Goal: repeat **every** Nutrition5k experiment of the paper on NutritionVerse-Synth (NV), whose depth
is rendered without noise or misalignment, and check claim by claim whether the findings hold.

## What was already run on NV, and what this branch adds

| Experiment | Nutrition5k | NV before | NV on this branch |
|---|---|---|---|
| Core gap, A / B / B+ | 4 partitions x 5 seeds | p0, p1 x 3 seeds (144 runs) | **p0-p3 x 5 seeds** (`nvcore`, reuses the 144) |
| Depth shuffle / mean probe | yes | yes (B, B+) | all depth models |
| Oracle: true kcal/g vs true mass | yes | no | **yes** (`nv_oracle`, post hoc) |
| Structured heads A_S / B+_S (clean oracle) | yes | no | **yes** (`nvabl`) |
| Capacity controls A+gray / A+zero, B0 | yes | no | **yes** (`nvabl`) |
| Height map + volume (B+H) | yes | no | **yes** (`nvabl`, needs `height`) |
| Depth Anything V2 depth (B+DA) | yes | no | **yes** (`nvda`, needs `da`) |
| Multi-level fusion MLF + MLFgray / MLFzero | yes | no | **yes** (`nvmlf`, `nvmlfctrl`) |
| Fine-tuned DINOv2 (RGB, RGB + depth) | yes | no | **yes** (`nvdino`) |
| Few-shot 5-50% of Half 1, A and B+ | 5 seeds | 3 seeds | **5 seeds** (`nvfew5`, reuses the 96) |
| Head-only few-shot, constant kcal/g shift | yes | no | **yes** (`nvckpt` -> `nvhead`; shift from `pred_half1.csv`) |
| Recognition probe on saved features | yes | no | **yes** (`nvrecog`) |
| 4-fold plate (scene) cross-validation | yes | no | **yes** (`nvkfold`) |
| Holm correction over the effect tests | yes | NV part only | NV family with every depth model |
| VLM energy density (Qwen2.5-VL) | yes | no | **not repeated**: its ingredient list and kcal/g table are Nutrition5k's |

Fruit has a very small gap on NV (1.2 points; only three fruit models with fixed weights, see
RESEARCH_PLAN.md), so the expensive groups use **pork, sushi and bread**; fruit stays in the core
runs, the few-shot runs and the oracle, as before.

## New and changed files

- `src/nv_research_splits.py` (new): p2/p3 partitions and 4-fold scene CV for NV. Rebuilds p0/p1 in
  memory and stops if they differ from the files the existing runs used; every split must pass the
  14 checks of `make_splits.check_split` before anything is written.
- `src/experiments.py`: new task groups `nvcore nvckpt nvhead nvfew5 nvabl nvdino nvda nvmlf
  nvmlfctrl nvrecog nvkfold` (function `nv_replication()`). The existing task files are unchanged.
- `src/make_depth_variants.py`: optional `--min-depth/--max-depth/--max-height/--focal-px/--auto-range`
  for rendered depth. The defaults are the old Nutrition5k values, so `height.npy` for Nutrition5k
  does not change.
- `src/nv_research_eval.py` (new): all NV tables plus `nv_claims.csv`, one row per paper claim with
  the NV number, the rule used and whether it holds.
- `slurm/nv_prep_extra.sh` (new): `splits`, `height`, `da` inputs. `slurm/nv_eval.sh` (new): tables.
- `slurm/worker.sh`: `BASE` and `ENV` can be overridden from the environment (for a research
  allocation after the course account ends). Default unchanged.

## Run counts and rough cost

New runs only (finished runs are skipped by `train.py`). GPU time is a rough guess from the course
runs (B+ on 2.1k training scans: about 6 s per epoch, 40 epochs) scaled to NV's 2.2k-5.9k
training views; check the first finished runs' `history.csv` (`sec` column) and rescale.

| Tier | Groups | New runs | Rough GPU hours |
|---|---|---|---|
| 1: main claims | `nvcore` (336 new), `nvfew5` (64 new), `nvckpt` (20), `nvhead` (100) | 520 | ~75 |
| 2: controls and variants | `nvabl` (360), `nvda` (60), `nvmlf` (120), `nvmlfctrl` (120) | 660 | ~120 |
| 3: robustness | `nvkfold` (225), `nvrecog` (72), `nvdino` (120) | 417 | ~110 |
| | | **1,597** | **~300** |

Tier 1 alone already answers claims 1, 2, 4, 5 and 6 below; tiers 2 and 3 add the controls.

## Starting from scratch (another account, no access to the existing nv_train)

NutritionVerse is public on Kaggle, so the data can be rebuilt from nothing with the same code.
The existing NV runs live in the first account's folder, so in a new account `nvcore` and `nvfew5`
retrain them too (240 more runs). `nv_research_splits.py` compares the rebuilt p0/p1 with the split
files in the repo and stops if they differ, which checks that the rebuilt data is identical.

```bash
export BASE=/courses/CS7150.202710/students/<username>
export ENV=/courses/CS7150.202710/shared/env/cs7150       # course env: torch, pandas, pillow
export KAGGLE_ENV=$BASE/envs/kaggle
# once, on a compute node: Kaggle CLI and token (Kaggle > Settings > API > Create New Token)
module load anaconda3/2024.06 && python -m venv $KAGGLE_ENV && $KAGGLE_ENV/bin/pip install kaggle
mkdir -p ~/.kaggle && mv ~/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
mkdir -p logs
# labels and 3D-model metadata, then depth + RGB packs one at a time (about a day, peak ~56 GB)
sbatch --export=ALL slurm/nv_download.sh nutritionverse-synth-masks-and-metadata nv3d-metadata
sbatch --export=ALL slurm/nv_pipeline.sh            # after the download job finished
sbatch --export=ALL slurm/nv_build.sh               # -> $BASE/nutriscan-research/nv_train
git status --short splits/nv                        # nv_build.sh rewrote p0/p1: must print nothing
python src/nv_fewshot_splits.py --index $BASE/nutriscan-research/nv_train/index.csv   # compute node
git status --short splits/nv                        # again nothing: same data, same splits
```

Then continue below with step 1. Delete `$BASE/nutriscan-research/nv_raw` when the build is done.

## Steps on the HPC

Paths: the scripts default to the course folders (`BASE=/courses/CS7150.202710/students/yin.na1`).
On a research allocation, export `BASE` (and `OUT` if the runs live elsewhere) for every job, and
copy or link `nv_train/` and the conda envs there first.

```bash
git fetch origin && git checkout nv-replication
export BASE=/courses/CS7150.202710/students/yin.na1     # or your research folder
mkdir -p logs

# 0. task files (already committed; rerun only if experiments.py changes)
python src/experiments.py

# 1. inputs: new splits (minutes), height map (CPU), Depth Anything depth (GPU)
sbatch -p short --gres= --cpus-per-task=4 --mem=16G --time=00:30:00 --export=ALL slurm/nv_prep_extra.sh splits
sbatch -p short --gres= --cpus-per-task=16 --mem=48G --time=04:00:00 --export=ALL slurm/nv_prep_extra.sh height
sbatch -p gpu-short --gres=gpu:1 --time=02:00:00 --export=ALL slurm/nv_prep_extra.sh da
#    check the logs: the splits job must end without FAIL, and the height job prints
#    corr(log volume, log mass); on NV it should be clearly positive

# 2. tier 1 (nvckpt before nvhead: nvhead starts from its checkpoints)
sbatch --array=0-3 --export=ALL slurm/worker.sh nvcore nvckpt nvfew5 nvhead
bash slurm/worker.sh --status nvcore nvckpt nvfew5 nvhead

# 3. tiers 2 and 3 (any time; workers resubmit themselves until the queue is empty)
sbatch --array=0-3 --export=ALL slurm/worker.sh nvabl nvda nvmlf nvmlfctrl
sbatch --array=0-3 --export=ALL slurm/worker.sh nvkfold nvrecog nvdino

# 4. tables (can be run at any point; missing groups are skipped)
sbatch --export=ALL slurm/nv_eval.sh
#    -> results/analysis/nv_replication/*.csv, start with nv_claims.csv
```

If a `nvhead` run starts before its `nvckpt` run finished, it fails (no `best.pt`) and releases its
claim; a later worker picks it up again.

## Claims checked in `nv_claims.csv`

| # | Claim (Nutrition5k) | Rule on NV |
|---|---|---|
| 1 | Unseen food is harder | gap of A > 0, CI above 0, in every partition |
| 2 | Depth does not narrow the gap | no pooled effect with CI above 0; no Holm-significant positive effect |
| 3 | Not a capacity artefact | A+gray / A+zero change A's gap by at most 2 points |
| 4 | Depth is used and improves accuracy | shuffled depth raises B+ error by > 2 points; B+ beats A in both settings |
| 5 | The gap is an energy-density error | the true kcal/g shrinks the gap more than the true mass |
| 6 | Data closes the gap | A with 25% of Half 1 recovers >= 50% of the gap; A with 10% beats B+ without it |

Expected caveat (RESEARCH_PLAN.md, NV results): on NV, unseen fruit and bread also have a large
mass gap because every 3D model has one fixed weight, so claim 5 may hold only partly there.
Report whatever `nv_claims.csv` says; a claim that fails on NV is a result too.

## Tested before pushing

The whole chain was run on CPU on a small fake NV-like dataset (160 scenes x 4 views, random
images, `--no-pretrained --epochs 2 --max-batches 2`): split building and checks, height map,
every new task group (seed 0, pork and fruit; 145 runs), head-only from checkpoints, the
recognition probe and `nv_research_eval.py`, which filled every table including `nv_claims.csv`.
Not tested locally: DINOv2-FT / DINOv2-FT+ (`nvdino`), because the sandbox could not download
the DINOv2 code from torch.hub; the model code is unchanged from the Nutrition5k runs. This checks that the code runs end to end, not
any number: the real results come only from the HPC runs.
