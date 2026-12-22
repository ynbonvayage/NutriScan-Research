## Current plan (updated 2026-12-22)

Goal: submit the paper (target venues with deadlines in early January, to be decided with Prof. Ilmi Yoon).
The draft is in [`paper/main.tex`](paper/main.tex). The work below follows her review of the term project (2026-12-20).

| Reviewer suggestion | What we do | Status |
|---|---|---|
| Multiple independent data splits | 4 partitions x 5 seeds per food; plus 4-fold plate-level cross-validation (four disjoint test sets per food, 225 runs) | Partitions done; k-fold runs queued |
| Parameter-matched baselines | A+gray / A+zero (B+ architecture without depth); capacity controls for the multi-level fusion model, MLFgray / MLFzero (120 runs); parameter-count table in the paper | A+ controls done; MLF controls queued |
| Additional food categories | 9 held-out groups on Nutrition5k, 4 on NutritionVerse-Synth (noise-free depth) | Done |
| Explicit food recognition experiments | Linear probes on saved features of A and B+ (72 runs): is the held-out food recognisable, and are its kcal/g and mass readable, from RGB vs depth features? (`src/recognition_probe.py`) | Queued |
| Related work: OOD generalization, multimodal learning | Domain generalization, open-set recognition, shortcut learning, modality imbalance in multimodal training | Writing |
| Ethical considerations | Consequences of inaccurate estimates (diabetes and insulin dosing, eating disorders), confident errors on unseen foods, single-cafeteria data | Writing |

Next steps: run the 417 new training runs and the chained aggregation on Explorer
(`slurm/research_eval_all.sh`), add the results, related work and ethics section to the paper,
then compile in Overleaf and agree on the venue. Before the course storage is removed, request
research HPC access (supervisor: Prof. Yoon) and move the run outputs.

> **Research fork.** This repo continues the CS7150 project toward a paper. It was cloned from the
> course repo at commit `fa091bb` into its own private repository, so nothing here changes the course
> submission. HPC runs write to `nutriscan-research/`, not `nutriscan/`. See [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md).

## Paper

*Depth Tells How Much, Not What: RGB-D Nutrition Estimation on Unseen Foods* (draft)

- Paper (LaTeX, IEEE conference format): https://github.com/ynbonvayage/NutriScan-Research/blob/main/paper/main.tex
- Figures: https://github.com/ynbonvayage/NutriScan-Research/tree/main/paper/figs
- Result tables: https://github.com/ynbonvayage/NutriScan-Research/tree/main/results/analysis/research

# NutriScan: Does Depth Help Nutrition Estimation Generalize to Unseen Foods?

CS7150 Deep Learning term project · Na Yin, Xing Zhou

We predict calories, mass, fat, carbs and protein from one overhead photo of a dish, and test whether depth helps a model on foods it never saw in training (held-out foods: fruit and egg; a third, chicken, is on the `exp4-categories` branch).

- Proposal: [`Proposal_Depth_Unseen_Foods - Na & Xing.pdf`](Proposal_Depth_Unseen_Foods%20-%20Na%20&%20Xing.pdf)
- Results: [`report/Results_EN.docx`](report/Results_EN.docx)

## Result

Depth helps the model estimate *how much* food is on the plate, but not *what* the food is. On unseen food the extra error comes from what it is, so depth does not close the gap. A few photos of the new food do.

| Model | Calorie error, seen → unseen |
|---|---|
| A: photo | 18.4% → 27.4% |
| B: photo + depth (4th channel) | 18.3% → 29.0% |
| B+: photo + depth (two-branch fusion) | 16.6% → 26.4% |

Held-out fruit, seed-averaged. Egg and chicken give the same answer on the gap.

## Project structure

```
src/            code (see below)
slurm/          job scripts for the HPC (main, few-shot, foundation)
splits/         seen/unseen splits (fruit, egg) and few-shot splits
results/        training outputs and analysis (runs, runs_fewshot, runs_foundation)
report/         results report
```

| Script | What it does |
|---|---|
| `make_splits.py` | Build the seen/unseen split |
| `download_n5k.py` | Download Nutrition5k photos and depth images |
| `preprocess.py` | Resize images and clean depth |
| `train.py` | Train one model (with `dataset.py`, `models.py`) |
| `evaluate.py` | Compute errors, gaps and confidence intervals |
| `plots.py`, `case_study.py` | Make the report figures |
| `oracle.py` | Exp 1: oracle test (true portion or true food type swapped in) |
| `make_fewshot_splits.py`, `fewshot.py` | Exp 2: few-shot splits and analysis |
| `foundation.py` | Exp 3: frozen-backbone (ResNet-50, DINOv2) analysis |

## How to run

On the Explorer HPC, from the repo root, on a compute node:

```bash
# 1. Environment
module load anaconda3/2024.06
conda create --prefix=<env path> python=3.11 -y
source activate <env path>
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 2. Data
python src/download_n5k.py --out ../nutriscan/raw
python src/preprocess.py --raw ../nutriscan/raw --out ../nutriscan/processed

# 3. Train (set BASE in slurm/run_phase1.sh first)
mkdir -p logs
sbatch --array=0-7 slurm/run_phase1.sh
sbatch --array=8-17 slurm/run_phase1.sh   # after the first batch, max 8 jobs submitted

# 4. Analyse
python src/evaluate.py --runs ../nutriscan/runs
python src/plots.py --runs ../nutriscan/runs
```

## Current Stage

### 1. How We Did It
- **Data:** Nutrition5k, about 3,500 cafeteria dishes. Each has an overhead photo, a depth image and weighed nutrition labels. We cleaned the data first: fixed depth units, removed broken files and zero labels, and grouped repeated scans of the same plate.
- **Split:** We held out fruit. The *unseen* model never sees fruit in training; the *seen* model sees half of the fruit dishes. Both training sets are the same size, and both are tested on the same other half (286 scans). We split by plate, so no plate is in both training and testing.
- **Models:** All three use an ImageNet-pretrained network to predict calories, mass, fat, carbs and protein.
  - A: photo only
  - B: photo + depth as a 4th input channel
  - B+: separate photo and depth branches, merged at the end
- **Training:** 3 models × 2 settings × 3 seeds = 18 runs on the HPC, for each held-out food (fruit, then egg).
- **Evaluation:** We measure how much worse each model gets on unseen fruit (the "gap") and whether depth makes the gap smaller. We also split the calorie error into portion (mass) and food type (calories per gram). All results have 95% confidence intervals.

### 2. Findings
**Depth helps estimate how much food there is, but not what it is, and on unseen food the problem is what it is.**
1. **Unseen food is harder.** Without fruit in training, calorie error rises by about 9 to 11 points for every model (photo only: 18.4% → 27.4%).
2. **Depth does not close the gap (RQ1).** Models with depth lose about the same accuracy on unseen fruit as the photo-only model.
3. **The gap comes from food type (RQ2).** On new food, the model mainly fails to tell calories per gram. This error is about twice the portion error, and depth cannot fix it.
4. **Depth helps portion size, if fused well.** B+ lowers mass error by about 2 to 3 points on seen and unseen fruit, but this does not reliably lower calorie error. B (depth as a 4th channel) hurts food recognition instead.
5. **Phase 2 is not needed.** If real depth does not help on unseen food, depth estimated from a photo is unlikely to.
6. **The findings hold for other foods.** Repeating the experiment with egg gives the same conclusions (see below), and so does chicken (`exp4-categories` branch).
7. **Seeing the new food helps most.** Adding just 10% of the held-out dishes to training closes 39–55% of the gap, more than depth does (see Follow-up Experiments).

### 3. Fruit vs. Egg
Both use the same code and the same calculation. Errors are compared in percent, because egg dishes have about twice the calories of fruit dishes (353 vs. 167 kcal on average).

| | Fruit | Egg |
|---|---|---|
| Test set | 286 scans, 165 plates | 160 scans, 73 plates |
| Calorie gap, A (unseen - seen) | +8.9 pts | +14.4 pts |
| Depth effect, A vs. B+ (calorie gap) | -0.9 [-3.3, 1.8] | +1.1 [-0.9, 3.0] |
| Food-type gap / portion gap, A | 0.16 / 0.07 | 0.21 / 0.09 |
| B+ vs. A, mass error on unseen food | 2.2 pts better | 4.2 pts better |

**Same in both:**
- Unseen food is clearly harder.
- Depth does not shrink the gap.
- The gap comes mostly from food type (calories per gram).
- B+ improves portion estimates and beats B.

**Different:**
- **Egg is harder.** Most egg dishes are breakfast plates with bacon and sausage. Holding out egg also removes most of these foods from training, so "unseen" covers more than egg alone.
- **Depth helps portion more on egg** (4.2 vs. 2.2 points for B+), and even B helps here.
- **Depth hurts food recognition more on egg.** Both B and B+ are significantly worse than A at calories per gram on unseen egg, which cancels their gain in mass.
- **Egg has a smaller test set** (73 vs. 165 plates), so its confidence intervals are wider.

### 4. Follow-up Experiments
The gap comes from food type, so three follow-up experiments test that directly and ask what *does* help on unseen food. Each was developed on its own branch and writes to its own output folder (`results/runs`, `results/runs_fewshot`, `results/runs_foundation`).

**`exp1-oracle`: Oracle test (done).** Using the existing predictions, with no retraining, we replace one part of the calorie prediction with the truth: true mass × predicted kcal/g (portion made perfect), or predicted mass × true kcal/g (food type made perfect).
- With food type made perfect, unseen calorie error drops by about 10 points and the gap shrinks by 30–50%.
- With portion made perfect, the error gets *worse*. On unseen food the model's portion and food-type errors partly cancel, so fixing only the portion exposes the food-type error.
- So the problem is recognizing the food, which depth (a portion cue) cannot fix.
- Files: `src/oracle.py`, `oracle.csv` and `fig7_oracle.png` for fruit and egg.

**`exp2-fewshot`: Few-shot (done).** If depth does not help, do a few photos of the new food? The seen training set gets 0%, 10%, 25%, 50% or 100% of Half 1, with the same training size and test set. 0% and 100% are the existing unseen and seen runs, so only 10/25/50% are trained, for models A and B+ (18 runs per food).
- Just 10% of Half 1 (28 fruit scans, 16 plates; 16 egg scans, 7 plates) closes about 40–55% of the calorie gap, and 50% closes 84–91%.
- With 10% of fruit, the photo-only model A is already more accurate on unseen fruit than B+ with depth and no fruit (22.4% vs. 26.4%, significant); the same holds for egg.
- So a few examples of the new food help far more than depth.
- Files: `src/make_fewshot_splits.py`, `splits/*_f10/25/50.json`, `slurm/run_fewshot.sh`, `src/fewshot.py` (fig8).

**`exp3-foundation`: Foundation model (done).** Does a backbone pretrained on far more images recognize unseen food better? RGB only, with a frozen backbone and a trained MLP head:
- `Afrozen`: frozen ImageNet ResNet-50 (control)
- `Dino`: frozen DINOv2 ViT-B/14

The key comparison is Dino vs. Afrozen: same training, only the pretrained features differ. 12 runs per food.
- Frozen DINOv2 is far better than frozen ResNet-50 (unseen fruit calorie error 26.5% vs. 38.9%) and about as good as fine-tuned A, without any fine-tuning.
- Its gap is smaller than A's: 6.6 vs. 8.9 pts on fruit (difference not significant) and 8.1 vs. 14.4 pts on egg (significant). Part of this is because it fits the seen food a little less well.
- Broader pretraining helps somewhat, but much less than a few photos of the new food (exp 2).
- Files: new models in `src/models.py` and `src/train.py` (checkpoints keep only the head), `slurm/run_foundation.sh`, `src/foundation.py` (fig9).

**The story:** the gap comes from food type (exp 1) → depth does not help (main result) → a few new examples help most (exp 2); broader pretraining helps somewhat (exp 3).

### 5. Next Steps
1. Write the final report.
2. Prepare the presentation with our figures.
