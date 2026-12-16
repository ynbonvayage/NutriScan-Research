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

## Results, Nutrition5k research runs (2026-12-16, `results/analysis/research/`)

All 1,167 Nutrition5k runs finished (core 360, ablation 480, few-shot 120, head-only 75,
six new groups 72, Depth Anything 60). Tables made on the HPC by `slurm/research_eval.sh`.
VLM rows now cover 97-100% of test dishes (all 7 shards finished 2026-12-16).
Numbers are calorie % error; gap = unseen - seen; effect = gap(A) - gap(model), positive = smaller gap.

1. **The gap is real but depends on the partition.** A's gap is above zero in all 12
   food x partition cells (95% hierarchical CI). Fruit: 10.3, 10.5, 6.0, 5.5 on p0-p3; egg
   11.2-14.0; chicken 4.1-8.2. A single split (the course setup) can over- or under-state it by ~2x.
2. **Depth does not shrink the gap.** Pooled over 4 partitions, A - B+: fruit +0.3 [-1.3, 2.2],
   egg -0.8 [-2.5, 1.0], chicken -0.2 [-1.5, 1.1]; fruit and chicken are *equivalent* within
   +-2 points (TOST). Early fusion B is, if anything, worse (egg -1.8 [-3.5, 0.0]). Six new held-out
   groups: no group shows a depth benefit (effects -4.6 to +1.8, all CIs cross 0).
3. **The depth models do use depth, for both seen and unseen food.** Shuffling depth at test time
   raises B+'s error from 18.5 to 34.7 (fruit, seen) and from 26.4 to 37.8 (unseen); mean depth is
   worse still. Depth lowers absolute error a little in both settings, so it helps accuracy, not
   generalisation.
4. **Not a capacity artefact.** A+gray / A+zero (same two-branch model, no depth) and B0 (zero-init
   depth weights) have the same gaps as A, B and B+ (all effects within about +-2).
5. **Height above the table and Depth Anything depth change nothing.** B+H and B+DA: effects -2.4 to +1.9,
   all CIs cross 0. Estimated depth is as good (or as useless) as sensor depth for the gap.
6. **The gap is energy density, not portion.** With the true kcal/g, the B+ mass prediction gives
   14.6 / 17.2 / 15.0 % on unseen fruit / egg / chicken (B+ alone: 25.7 / 25.8 / 25.7). In the
   structured models, the true portion leaves the gap as large or larger (fruit 14.1-14.9), the true
   kcal/g cuts it to 1.9-9.2. Egg also has a portion gap (mass % gap 12) that depth does not fix.
7. **Better RGB features help fruit only.** DINOv2 fine-tuning halves the fruit gap (10.4 -> 4.7,
   effect +5.7 [1.6, 10.5]) but not egg (+0.6) and makes chicken worse (-3.9 [-8.1, 0.1]).
8. **A structured head is not a fix.** A_S / B+_S: fruit +3.1 / +2.4 (n.s.), egg -4.1 / -6.5
   (B+_S significantly worse), chicken -3.5 / -0.9.
9. **Data fixes it, calibration does not.** Adding 25-50% of Half 1 to training closes most of the
   gap (fruit A 28.1 -> 20.6 / 19.4, seen 17.8). Training only the head on all of Half 1 recovers
   less (20.6 fruit, 18.1 egg, 24.7 chicken), and a constant kcal/g shift from 10 Half-1 plates
   barely helps (fruit 26.7, egg 25.6, chicken 26.0) and hurts with 1-2 plates.
10. **VLM does not supply the missing kcal/g.** With full coverage, Qwen2.5-VL kcal/g times B+ mass is
    worse than B+ alone on 8 of 9 groups (fruit 42.9 vs 25.7, egg 34.7 vs 25.8, chicken 31.3 vs 25.7);
    the ingredient route (VLM names -> USDA kcal/g) only wins on greens (48.9 vs 59.0), and direct VLM
    kcal is worse everywhere but meat (31.0 vs 31.2). The oracle (true kcal/g) shows the headroom.

Paper storyline these support: *depth is used and improves accuracy, but it does not narrow the
gap to unseen foods, because that gap is an energy-density (food identity) error, which geometry
cannot see; only data from the new food closes it.* NutritionVerse (below) confirms point 2 on a
second dataset with perfect synthetic depth.

## Results, NutritionVerse-Synth (2026-12-16, `nv_by_partition.csv`, `nv_pooled.csv`)

2,196 scenes x 4 near-overhead views, rendered (noise-free) depth; held-out groups fruit, pork,
sushi, bread; 2 partitions x 3 seeds x A / B / B+ (144 runs). Bootstrap resamples scenes.

1. **The gap replicates.** A's gap is > 0 in all 8 group x partition cells: fruit 1.2 / 3.0,
   pork 9.8 / 9.4, sushi 9.2 / 8.1, bread 49.4 / 39.0 (seen error 3-11%).
2. **Perfect depth still does not narrow it.** Pooled effect on the gap (positive = depth helps):
   fruit A-B -0.6 [-1.4, 0.3], A-B+ -0.6 [-1.6, 0.3] (both equivalent within +-2); pork -0.0 / -1.3;
   sushi +1.1 / +0.0; bread -0.9 / +1.3 (wide CIs). No effect is significant.
3. **B+ uses depth, B mostly ignores it.** Shuffling depth raises B+'s seen calorie error (fruit 5.6 -> 9.5,
   sushi 10.7 -> 16.7) but barely moves B (5.3 -> 5.6). Either way the unseen error stays put.
4. **Here the gap is partly portion too.** Unseen fruit and bread have a large mass % gap (30 / 30-37)
   even with perfect depth.
5. **Fruit labels checked (2026-12-16): correct, but the fruit group is a weak test.** Recomputing every
   scene's kcal from its model IDs reproduces labels.csv exactly. NV has only 3 fruit models (red apple
   145 g, 0.59 kcal/g; asian pear 217 g, 0.42; red-yellow apple 84 g, 0.57), each with one fixed weight.
   In fruit test scenes fruit is 50% of the mass but only 23% of the kcal. The unseen-fruit A model
   misses most of the fruit grams (mass error -34% signed, correlation with fruit grams -0.95; seen
   -0.6 to -2.3%), but its calorie head stays right (+0.6 to +1.2% signed), so its implied kcal/g
   rises to 1.9 vs true 1.2. Missing a low-energy item costs little in kcal: the small calorie gap is
   real, not a label error. In the paper, report NV fruit with its mass gap, and lean on pork, sushi
   and bread for the calorie claim. Note also that NV portions vary only by item count (every 3D model
   has one weight).

Net: the main claim (depth does not close the unseen-food gap) holds on a second dataset with ideal
depth. The "it is only energy density" explanation is Nutrition5k-specific and should be stated that way.


## Results, completeness additions (2026-12-16, `robustness.csv`, `holm.csv`, `nv_fewshot.csv`)

1. **Multi-level fusion (MLF, 120 runs) does not narrow the gap either.** Pooled over p0-p3, A-MLF
   effect: fruit +1.09 [-0.50, 2.87], chicken +0.23 [-1.17, 1.59] (equivalent), egg -4.36
   [-6.28, -2.45]: MLF *widens* the egg gap (seen egg 1.6 better than A, unseen egg 2.7 worse).
   MLF lowers seen error on all three foods (1.4 / 1.6 / 3.5 points, CIs exclude 0).
2. **Holm over 23 pooled effect tests:** only MLF-egg survives (p<0.001, against depth). Egg A-B
   (raw p 0.046) does not. No test shows depth narrowing the gap.
3. **B+ accuracy gains have CIs:** seen/unseen fruit 2.2 [1.4, 3.3] / 2.5 [1.2, 4.3]; egg 2.0
   [1.1, 2.8] / 1.2 [-0.4, 2.8]; chicken 3.4 [2.4, 4.4] / 3.2 [2.2, 4.3].
4. **p0+p1-only pooling** widens intervals but changes no conclusion; B+ fruit loses equivalence
   (+0.8 [-1.9, 3.9]), chicken keeps it.
5. **NV few-shot (96 runs):** share of gap recovered by A at 10% / 25% of Half 1: pork 62/75%,
   sushi 68/83%, bread 36/79%. B+ with rendered depth tracks A (pork 64%, sushi 81%, bread 37% at
   10%). Fruit gap (1.2 pp) is too small to measure.

All `\TODO{}` result placeholders in `paper/main.tex` are filled; figures regenerated with MLF in
`fig_effects` and a new `fig_nv_fewshot`. Remaining for submission: author list, bib checks for
NutritionVerse and Qwen2.5-VL, compiling the PDF.
