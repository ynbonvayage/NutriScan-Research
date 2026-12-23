## Current progress (updated 2026-12-23)

The draft is in [`paper/main.tex`](paper/main.tex) and on [Overleaf](https://www.overleaf.com/project/6b2c3f7a9e9be270535695a8). **To be updated:** it was last revised on 2026-12-16, before the new runs and Prof. Yoon's revision suggestions.

All 537 new runs on Explorer finished and were evaluated on 2026-12-23.

### Plan

1. Prof. Yoon will review the new results in this repo and decide which results go into this paper and which go into the next one (or all into the next one).
2. In parallel, revise the class project paper based on our meeting with Prof. Yoon on 2026-12-23.
3. Discuss the full draft with Prof. Yoon around December 30.

Status: ✅ done · 🔄 running on Explorer · ⏳ code ready, queued · ✍️ to write in the paper

### 1. Prof. Yoon's suggestions (2026-12-20) and what we did

From her email: *"investigate parameter-matched baselines, additional food categories, multiple independent
data splits, and explicit food recognition experiments. These would help establish the underlying reasons
for the observed limitations of depth-based generalization. Please also strengthen the related work in
out-of-distribution generalization and multimodal learning, and include ethical considerations concerning
the potential consequences of inaccurate nutrition estimates."*

| # | Suggestion | What we did | Why it answers the question | Status |
|---|---|---|---|---|
| 1 | Parameter-matched baselines | A+gray / A+zero: the B+ architecture with the depth branch fed grayscale or zeros | Same architecture and parameter count as B+, but no depth information. If B+ beats them, the gain comes from depth, not from extra parameters. | ✅ (before her email) |
| | | MLFgray / MLFzero: the same controls for the multi-level fusion model (120 runs) | MLF's larger egg gap is our only significant effect; this tells whether depth or extra capacity causes it. | ✅ runs done |
| | | DinoXAgray: the same control for the Transformer fusion model (part of the 120 xattn runs) | The same check for the attention-based fusion model. | ✅ runs done |
| | | Parameter-count table in the paper (counts below) | Lets readers verify that the compared models are of similar size. | ✍️ |
| 2 | Additional food categories | 6 more held-out groups on Nutrition5k (potato, crucifer, pizza, meat, greens, grains) and 4 on NutritionVerse-Synth (fruit, pork, sushi, bread): 13 groups in total | A result seen only on fruit, egg and chicken could be chance; 13 groups on two datasets show whether it holds in general. | ✅ (before her email) |
| 3 | Multiple independent data splits | 4 partitions (p0–p3) × 5 seeds per food | A result that holds across 4 partitions and 5 training seeds does not depend on one lucky split. | ✅ (before her email) |
| | | 4-fold plate-level cross-validation: every plate is tested exactly once (225 runs) | Every plate is in the test set once, so the result does not depend on which plates were held out. | ✅ runs done |
| 4 | Explicit food recognition experiments | Linear probes on saved features of A and B+ (RGB and depth parts of B+ separately): is the held-out food detectable (AUC), and are its kcal/g and mass readable? (`src/recognition_probe.py`, 72 runs) | We had inferred "the model cannot recognise the unseen food" from its errors; the probes measure it directly. If the title is right, the RGB part recognises the food and reads kcal/g, while the depth part reads mass only. | ✅ runs done, probe evaluated |
| 5 | Related work: OOD generalization, multimodal learning | Domain generalization, open-set recognition, shortcut learning, WILDS, multimodal survey, modality imbalance, OOD detection (citations checked) | Places the unseen-food gap within OOD generalization, and the weak use of depth within modality imbalance. | ✍️ |
| 6 | Ethical considerations | Diet tracking and eating disorders, carbohydrate-counting errors in diabetes; unseen foods give larger, confident errors; not for medical decisions (citations checked) | Calorie errors on unseen foods are larger and given with confidence, which matters for insulin dosing and for users with eating disorders. | ✍️ |

### 2. Added on our own (not among her suggestions)

We added these ourselves, before Prof. Yoon's email (2026-12-11 to 12-16; DinoXA on 12-22).
Their purpose is to test, one by one, whether each conclusion of the course project holds up.
The weaknesses each one targets are listed in
[`RESEARCH_PLAN.md`](RESEARCH_PLAN.md).

| Addition | Question it answers | Why it answers the question | Status |
|---|---|---|---|
| 5 seeds + hierarchical bootstrap (seed × plate) | Do the intervals include training randomness? | Resampling both seeds and test plates puts both sources of variance into the interval. | ✅ |
| Equivalence test (TOST, ±2 pp) | Can "not significant" be read as "no effect"? | Showing the effect lies within ±2 pp supports "depth does not help" rather than "too little data". | ✅ |
| Holm correction over 23 tests | False positives across many comparisons | Controls the chance that one of 23 tests is significant by luck. | ✅ |
| Depth shuffled at test time | Does the model actually use depth? | If the error rises when the depth comes from another plate, the model relies on depth. | ✅ |
| B0: early fusion with zero-initialised depth filter | Is B worse only because of its initialisation? | B0 starts exactly as the RGB-only model, so any loss comes from depth, not from the initial weights. | ✅ |
| Height map (B+H), Depth Anything depth (B+DA) | Is the depth input too weak? | Height above the table is closer to food volume; estimated depth is a different depth source. | ✅ |
| MLF: multi-level gated fusion | Does a stronger CNN fusion close the gap? | Fuses depth at all 4 stages instead of only before the head. | ✅ |
| Structured head (mass × kcal/g) | A clean version of the oracle test | Replacing predicted mass or kcal/g with the true value shows which part causes the calorie error. | ✅ |
| Fine-tuned DINOv2 (DinoFT, DinoFT+) | Does a stronger backbone help? | A much stronger RGB backbone tests whether the gap is a capacity problem. | ✅ |
| Constant calibration, head-only fine-tuning | Is the few-shot gain only recalibration? | If the few-shot gain were only a shift of the predictions, these simpler fixes would match it. | ✅ |
| Dose–response (held-out mass share vs gap) | Does the gap grow with the share of unseen food? | If the gap grows with the unseen food's share of the plate, the gap is caused by that food. | ✅ |
| VLM (Qwen2.5-VL) kcal/g estimates | Can a large model's recognition fix it? | A vision–language model names foods well; we test whether its kcal/g estimate beats the model's own. | ✅ |
| Second dataset, NutritionVerse-Synth (noise-free depth) | Is the result caused by noisy sensor depth? | Synthetic depth has no sensor noise, so a remaining gap cannot be blamed on noise. | ✅ |
| **DinoXA: Transformer cross-attention fusion** (DINOv2 RGB tokens attend to depth tokens; zero-initialised, so it starts exactly as DinoFT) | Does a modern attention-based fusion let depth help? | Every RGB patch can query the depth; with zero initialisation, depth is used only if it lowers the loss. | ✅ runs done |

Parameter counts: A 23.5 M · B 23.5 M · B+ 36.0 M · MLF 39.2 M · DinoFT 87.4 M · DinoFT+ 98.8 M · DinoXA 113.2 M (DinoXAgray identical).

### 3. Runs on Explorer (finished 2026-12-23)

| Group | Source | Finished / total |
|---|---|---|
| `recog` recognition probe | Suggestion 4 | ✅ 72 / 72 |
| `mlfctrl` MLF capacity controls | Suggestion 1 | ✅ 120 / 120 |
| `kfold` 4-fold plate cross-validation | Suggestion 3 | ✅ 225 / 225 |
| `xattn` Transformer fusion | Our own | ✅ 120 / 120 |

Back up the run outputs before the course storage is removed.

### 4. New results (2026-12-23)

Tables are in [`results/analysis/research/`](results/analysis/research/) (`recognition*`, `mlf_control*`, `kfold*`, `xattn*`).
Calorie error is PMAE; the **gap** is unseen − seen error in percentage points (pp); an effect `X−Y` is gap(X) − gap(Y).
Intervals are 95% hierarchical bootstrap (seed × plate, 1000 draws, so the smallest reportable p is < 0.002).

**Overall: the new runs support all five conclusions and reverse none. The earlier tables were regenerated and are identical to the 2026-12-16 versions.**

**1. Recognition probe (suggestion 4): depth carries "how much", not "what".** Linear probes on the penultimate features (2 partitions × 3 seeds per cell):

| | Fruit | Egg | Chicken |
|---|---|---|---|
| Detect the held-out food, AUC (A, trained without it) | 0.979 | 0.990 | 0.949 |
| Same, depth part of B+ only | 0.822 | 0.857 | 0.781 |
| kcal/g read-out error on unseen food, log (A → B+) | 0.318 → 0.323 | 0.422 → 0.461 | 0.320 → 0.339 |
| Mass read-out error on the new food, log (A → B+) | 0.208 → 0.153 | 0.168 → 0.117 | 0.228 → 0.168 |

- The RGB features recognise a food never seen in training almost perfectly; the depth part adds no identity information.
- Adding depth does not improve the kcal/g read-out on unseen foods, but it makes mass more readable.
- A read-out fitted on the new food's own scans recovers its kcal/g (egg: 0.175 vs. 0.407 for predicting the mean). The information is present; the read-out learned without the food does not transfer. This is consistent with the few-shot result.

**2. Parameter-matched controls for MLF (suggestion 1): the larger egg gap is caused by depth, not capacity.**

| Egg | Seen | Unseen | Gap |
|---|---|---|---|
| A (RGB) | 14.3 | 27.7 | 13.4 |
| MLF (real depth) | 12.4 | 30.3 | 17.9 |
| MLFgray (same model, constant depth) | 14.3 | 26.8 | 12.4 |
| MLFzero (same model, zero depth) | 14.5 | 28.6 | 14.1 |

- MLFgray − MLF = −5.5 pp [−7.5, −3.5], p < 0.002; MLFzero − MLF = −3.8 pp [−5.9, −1.5], p < 0.002.
- The controls have the same parameters and do not widen the gap. With real depth, MLF is more accurate on seen egg but less accurate on unseen egg.
- Fruit and chicken: no significant difference from A.
- Context: most egg dishes are breakfast plates, so holding out egg also removes bacon, sausage and similar foods from training (see Previous findings). The egg result is therefore about unseen breakfast plates rather than egg alone. The course paper already found that on egg, B+ widens the kcal/g gap; the MLF and DinoXA controls now show that it is depth, not extra parameters, that widens the egg gap.

**3. 4-fold plate-level cross-validation (suggestion 3): the main results replicate on independent splits.**
- The gap of A is significant in 4/4 folds for fruit (mean 7.7 pp) and egg (12.1 pp), and in 2/4 folds for chicken (mean 7.6 pp).
- Depth does not narrow the gap: A−B+ is +1.3 pp (fruit, n.s.), −1.5 pp (egg, n.s.) and −0.3 pp (chicken, equivalent within ±2 pp).
- B+ still lowers the absolute error in both settings (for example chicken: seen 22.7 → 19.1, unseen 30.3 → 27.0).
- Change from the partition protocol: fruit A−B+ is no longer within the ±2 pp equivalence margin, so we report it as "no significant difference".

**4. Transformer cross-attention fusion (DinoXA): depth does not help a strong backbone either.**
- DinoFT − DinoXA: −0.2 pp (fruit, equivalent), −1.7 pp (egg, n.s.), −0.9 pp (chicken, n.s.).
- DinoXA has the lowest seen error on all three foods, but not the lowest unseen error.
- On egg, real depth again widens the gap relative to its constant-depth control (DinoXAgray − DinoXA = −2.7 pp [−4.7, −0.8], p = 0.002), the same direction as MLF.

**Points for discussion**
- Whether to report the egg result (depth widens the gap in two fusion designs, not explained by capacity) in the paper, and with what scope. Because the egg hold-out also removes other breakfast foods, we would state it for the egg (breakfast) hold-out only.
- The new tests are not yet in the Holm family of 23 tests. Adding them would require more bootstrap draws (for example 10,000) for the smallest p-values to stay significant.

> **Research fork.** This repo continues the CS7150 project toward a paper. It was cloned from the
> course repo at commit `fa091bb` into its own private repository, so nothing here changes the course
> submission. HPC runs write to `nutriscan-research/`, not `nutriscan/`. See [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md).

## Paper

*Depth Tells How Much, Not What: RGB-D Nutrition Estimation on Unseen Foods* (draft of 2026-12-16, **to be updated** with the new results and revisions)

- Paper (LaTeX): https://github.com/ynbonvayage/NutriScan-Research/blob/main/paper/main.tex
- Paper (Overleaf): https://www.overleaf.com/project/6b2c3f7a9e9be270535695a8
- Figures: https://github.com/ynbonvayage/NutriScan-Research/tree/main/paper/figs
- Result tables: https://github.com/ynbonvayage/NutriScan-Research/tree/main/results/analysis/research

## Previous findings

### NutriScan: Does Depth Help Nutrition Estimation Generalize to Unseen Foods?

CS7150 Deep Learning term project · Na Yin, Xing Zhou

We predict calories, mass, fat, carbs and protein from one overhead photo of a dish, and test whether depth helps a model on foods it never saw in training (held-out foods: fruit and egg; a third, chicken, is on the `exp4-categories` branch).

- Proposal: [`Proposal_Depth_Unseen_Foods - Na & Xing.pdf`](Proposal_Depth_Unseen_Foods%20-%20Na%20&%20Xing.pdf)
- Results: [`report/Results_EN.docx`](report/Results_EN.docx)

#### Summary

Depth helps the model estimate *how much* food is on the plate, but not *what* the food is. On unseen food the extra error comes from what it is, so depth does not close the gap. A few photos of the new food do.

| Model | Calorie error, seen → unseen |
|---|---|
| A: photo | 18.4% → 27.4% |
| B: photo + depth (4th channel) | 18.3% → 29.0% |
| B+: photo + depth (two-branch fusion) | 16.6% → 26.4% |

Held-out fruit, seed-averaged. Egg and chicken give the same answer on the gap.

#### Project structure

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

#### How to run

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

#### Current Stage

##### 1. How We Did It
- **Data:** Nutrition5k, about 3,500 cafeteria dishes. Each has an overhead photo, a depth image and weighed nutrition labels. We cleaned the data first: fixed depth units, removed broken files and zero labels, and grouped repeated scans of the same plate.
- **Split:** We held out fruit. The *unseen* model never sees fruit in training; the *seen* model sees half of the fruit dishes. Both training sets are the same size, and both are tested on the same other half (286 scans). We split by plate, so no plate is in both training and testing.
- **Models:** All three use an ImageNet-pretrained network to predict calories, mass, fat, carbs and protein.
  - A: photo only
  - B: photo + depth as a 4th input channel
  - B+: separate photo and depth branches, merged at the end
- **Training:** 3 models × 2 settings × 3 seeds = 18 runs on the HPC, for each held-out food (fruit, then egg).
- **Evaluation:** We measure how much worse each model gets on unseen fruit (the "gap") and whether depth makes the gap smaller. We also split the calorie error into portion (mass) and food type (calories per gram). All results have 95% confidence intervals.

##### 2. Previous findings
**Depth helps estimate how much food there is, but not what it is, and on unseen food the problem is what it is.**
1. **Unseen food is harder.** Without fruit in training, calorie error rises by about 9 to 11 points for every model (photo only: 18.4% → 27.4%).
2. **Depth does not close the gap (RQ1).** Models with depth lose about the same accuracy on unseen fruit as the photo-only model.
3. **The gap comes from food type (RQ2).** On new food, the model mainly fails to tell calories per gram. This error is about twice the portion error, and depth cannot fix it.
4. **Depth helps portion size, if fused well.** B+ lowers mass error by about 2 to 3 points on seen and unseen fruit, but this does not reliably lower calorie error. B (depth as a 4th channel) hurts food recognition instead.
5. **Phase 2 is not needed.** If real depth does not help on unseen food, depth estimated from a photo is unlikely to.
6. **The findings hold for other foods.** Repeating the experiment with egg gives the same conclusions (see below), and so does chicken (`exp4-categories` branch).
7. **Seeing the new food helps most.** Adding just 10% of the held-out dishes to training closes 39–55% of the gap, more than depth does (see Follow-up Experiments).

##### 3. Fruit vs. Egg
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

##### 4. Follow-up Experiments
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

##### 5. Next Steps
1. Write the final report.
2. Prepare the presentation with our figures.
