# Research plan: from course project to paper

This repo starts from the CS7150 final project at commit `fa091bb`
(school repo: `../NutriScan`, remote `xing-z10/NutriScan`). Nothing here
writes back to that repo or to its HPC output folders.

- Code, splits and the 3-seed predictions in `results/` are copied as the baseline.
- New HPC runs write to `$BASE/nutriscan-research/...`. The preprocessed data
  in `$BASE/nutriscan/processed` is only read.
- `report/paper/` is the paper draft as it stood at the fork.

## Current claims (from the course project)

1. Unseen food is harder (gap of +6 to +14 points calorie error).
2. Depth does not shrink the gap (RQ1), with either early or late fusion.
3. The gap comes from food type (kcal/g), not portion (RQ2, oracle test).
4. Depth helps portion when fused well (B+); a 4th channel (B) hurts recognition.
5. A few labelled photos of the new food help more than depth.

## Weaknesses to address

| # | Weakness | Threatens claim |
|---|----------|-----------------|
| 1 | The "food-type" error may be label-prior shift (unseen model never saw low-kcal/g food), not a failure to recognise the food; few-shot gains may be recalibration | 3, 5 |
| 2 | The oracle split relies on post-hoc kcal/g = cal/mass; mass and kcal/g errors cancel, which makes "true mass" increase the gap | 3 |
| 3 | B+ gain is not separated from extra capacity | 4 |
| 4 | B's depth filter starts as the mean of the RGB filters, which perturbs pretrained features; zero-init is the standard control | 4 |
| 5 | Depth is used weakly: camera distance, global z-score, no height map or volume; 256→224 random crop can cut food | 2 |
| 6 | Bootstrap CIs resample plates only; seed variance is not included | 2 |
| 7 | "CI includes 0" is not "no effect"; needs equivalence testing against the 2-pt margin set in advance | 2 |
| 8 | Many metrics × foods × models; the protein result is likely a false positive | — |
| 9 | One Half1/Half2 split per food; 3 seeds | all |
| 10 | Test plates are 30–100% held-out food; no dose–response analysis | 1, 3 |
| 11 | Only 3 hand-picked categories | all |
| 12 | ResNet-50 at 224 px; DINOv2 only frozen | all |
| 13 | One dataset, one cafeteria, one camera rig | all |

## Experiments

### P0 — must have (mostly re-analysis)
- [x] **P0.1** (course runs done; Half-1 calibration needs the new runs) Split kcal/g error into signed bias and spread; add a constant-bias
      calibration baseline from k labelled examples; few-shot with a frozen backbone (head only). *(1)*
- [x] **P0.2** Dose–response: gap and depth effect against held-out mass fraction. *(10)*
- [x] **P0.3** (course runs; repeat on the 5-seed research runs) Hierarchical bootstrap (seed × plate); TOST equivalence test with the 2-pt margin;
      Holm correction across metrics. *(6, 7, 8)*
- [ ] **P0.4** Depth shuffled across test dishes at test time; A+ control (B+ architecture,
      depth branch fed grayscale or zeros). *(3)*
- [ ] **P0.5** B with the depth filter initialised to zero. *(4)*
- [ ] **P0.6** Swap halves plus 2 more random partitions; 5 seeds. *(9)*

### P1 — make the claims robust
- [ ] **P1.1** Structured head: predict log mass and log kcal/g, cal = mass × kcal/g; clean oracle. *(2)*
- [ ] **P1.2** Best-effort depth: table-plane height map (RANSAC), volume scalar, centre crop at test. *(5)*
- [ ] **P1.3** Fine-tuned DINOv2 / ConvNeXt versions of A and B+. *(12)*
- [ ] **P1.4** More held-out groups: lower threshold or leave-one-cluster-out by kcal/g or visual clusters. *(11)*

### P2 — turn the negative result into a method
- [ ] **P2.1** Open-vocabulary pipeline: name the food (CLIP zero-shot over USDA names, or a VLM),
      look up kcal/g, multiply by the B+ / volume mass estimate. Compare with A, B+ and few-shot on unseen food.
- [ ] **P2.2** VLM direct-calorie baseline.
- [ ] **P2.3** RQ3 with Depth Anything V2 depth (appendix).
- [ ] **P2.4** Second dataset with depth or 3D (check MetaFood3D, NutritionVerse for labels and size). *(13)*

## Order

P0.1–P0.3 need no training and P0.1 may change how claim 3 is worded, so do them first.
Then P0.4–P0.6 and P1 on the HPC. Target: workshop (CVPR MetaFood, ACM MM MADiMa) with P0;
main venue or journal with P1 + P2.1.

## Open items
- The chicken split and runs live on branch `exp4-categories` (copied from the school repo,
  branched before the oracle/few-shot/foundation merges). Port its split and predictions onto `main`
  before the re-analysis.
- The course storage under `/courses/CS7150.202710` may be removed after the semester;
  move the processed data and runs to personal storage before then.

## Results so far (course predictions, `results/analysis/course/`)

**P0.1: the food-type error is mostly dish-specific, not a constant shift.**
- On unseen food, kcal/g is biased in a direction set by the food: fruit is over-estimated
  (mean log error +0.26 for A), egg under-estimated (−0.20), chicken under (−0.14). This is
  the pull toward the training mean; seen models have almost no bias.
- The bias explains only 15–33% of the squared log error; the rest is spread across dishes.
- Removing the bias with the true test mean (an upper bound for any constant calibration)
  removes 15% (fruit), 38% (egg) and 63% (chicken) of A's calorie gap. So for fruit and egg
  most of the gap is not a prior shift; for chicken much of it is.
- Unseen models also under-estimate mass (log bias −0.07 to −0.14).

**P0.2: the gap grows with the share of held-out food in the dish** (A, calorie % gap):
fruit 3.8 → 11.1 → 15.0, egg 9.7 → 13.8 → 31.5, chicken 1.6 → 10.3 → 25.8
for 30–50%, 50–80%, 80–100% held-out mass. On nearly pure fruit dishes, B+ has a
*larger* gap than A (depth effect −6.0 [−10.3, −1.1]).

**P0.3: with seed variance included, the intervals are about twice as wide.**
Fruit A − B+: −0.9 [−4.5, 4.1] (plate-only bootstrap gave [−3.3, 1.8]). With 3 seeds no
depth effect is shown equivalent to zero within ±2 points, and nothing survives Holm.
More seeds and partitions (queued) are needed before a null claim.

**P1.2 note: depth tracks portion within a plate but not across tableware.**
Within one plate (repeated scans as food is added), mean depth correlates −0.9 with mass.
Across plates, hand-made volumes (above the table, plate or a fitted plate plane) do not
track mass (r between −0.34 and +0.19): bowls, boards and plate sizes dominate.
The height model therefore gets the full height map above the table plus its total volume.

## Second dataset (P2.4) survey, 2026-12-11
- **NutritionVerse-Synth**: about 85k rendered images, rendered depth, calories/mass/macros,
  45 food types. It is synthetic, the depth parts list their license as "Unknown" on Kaggle,
  and the full set is about 370 GB. This is the best match.
- **MetaFood3D**: real data, 743 single food items, sensor depth and meshes, weights.
  Single items rather than dishes; access unconfirmed (the site's TLS certificate had expired).
- **NutritionVerse-Real**: real images but no depth; usable only as an RGB test set.
- No other public real-dish dataset has sensor depth and weighed labels.
Decision pending: NV-Synth as a controlled second domain (confirm the depth license with
the authors first), or MetaFood3D for per-item portion only.

## HPC runs
- Code: `$BASE/NutriScan-research` (rsync from this repo). Data: `$BASE/nutriscan-research/processed`
  (links to the course data + height.npy, volume.csv, da.npy). Runs: `$BASE/nutriscan-research/<group>/`.
- Workers: `sbatch --array=0-3 slurm/worker.sh core ablation fewshot groups headonly da`;
  progress: `bash slurm/worker.sh --status core ablation fewshot groups headonly da`.
- The Explorer account is the course account (cs7150.202710); it and `/courses` end with the course.
