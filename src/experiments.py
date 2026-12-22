"""The registry of every research training run. Writes one task file per group.

Each line of slurm/tasks/<group>.txt is the argument list of one `python src/train.py`
call, with $DATA and $OUT left for slurm/run_tasks.sh to fill in. train.py skips runs
that already finished, so a task file can be submitted again until everything is done.

    python src/experiments.py          # writes slurm/tasks/*.txt and prints the counts

Groups (see RESEARCH_PLAN.md):
  core      A, B, B+  x fruit/egg/chicken x partitions p0-p3 x seen/unseen x 5 seeds   (P0.6)
  ablation  B0, A+gray, A+zero, structured A and B+, B+height, DINOv2-FT, DINOv2-FT+
            x 3 foods x p0, p1 x seen/unseen x 5 seeds                         (P0.4, P0.5, P1.1-1.3)
  fewshot   A, B+ x 3 foods x 5/10/25/50% of Half 1 x 5 seeds                  (P0.1)
  headonly  A from the unseen p0 run, only the head trained on 5-100% of Half 1 (P0.1)
            (needs core first: it reads the unseen A runs' best.pt)
  groups    A, B+ x 6 new held-out groups x seen/unseen x 3 seeds             (P1.4)
  da        B+ on Depth Anything depth x 3 foods x p0, p1 x seen/unseen x 5 seeds (P2.3)
            (needs da.npy from make_da_depth.py first)
  nv        A, B, B+ on NutritionVerse-Synth x fruit/pork/sushi/bread x p0, p1 x seen/unseen
            x 3 seeds (second dataset; needs $OUT/nv_train and splits/nv from nv_build.py)
  mlf       MLF (multi-level RGB-D fusion) x fruit/egg/chicken x p0-p3 x seen/unseen x 5 seeds
            (stronger-fusion check; compared with the core A runs)
  nvfew     A, B+ on NutritionVerse x 4 groups x 5/10/25/50% of Half 1 x 3 seeds
            (needs splits/nv/<g>_p0_f<k>.json from nv_fewshot_splits.py)
  recog     A, B+ x 3 foods x p0, p1 x seen/unseen x 3 seeds, saving penultimate features
            (input of src/recognition_probe.py: is the food recognisable from RGB vs depth features?)
  mlfctrl   MLFgray, MLFzero x 3 foods x p0, p1 x seen/unseen x 5 seeds (capacity controls for MLF)
  xattn     DinoXA (transformer cross-attention RGB-D fusion) and its control DinoXAgray
            x 3 foods x p0, p1 x seen/unseen x 5 seeds; compared with DinoFT and A
  kfold     A, B, B+ x 3 foods x 4-fold plate CV x 5 seeds: seen on each fold, unseen once on
            <food>_kfall (its training set is the same for every fold), evaluated per fold
"""
from pathlib import Path

FOODS = ["fruit", "egg", "chicken"]
GROUPS = ["potato", "crucifer", "pizza", "meat", "greens", "grains"]
SEEDS = range(5)
SETTINGS = ["unseen", "seen"]
SPLITS = "splits/research"


NV_GROUPS = ["fruit", "pork", "sushi", "bread"]      # src/nv_build.py


def run(model, split, setting, seed, out, tag=None, extra="", splits=SPLITS, data="$DATA"):
    t = f" --tag {tag}" if tag else ""
    return (f"--model {model}{t} --setting {setting} --seed {seed} --split {splits}/{split}.json "
            f"--data {data} --out $OUT/{out}{(' ' + extra) if extra else ''}")


def build():
    g = {k: [] for k in ("core", "ablation", "fewshot", "headonly", "groups", "da")}
    for food in FOODS:
        for p in ("p0", "p1", "p2", "p3"):
            for m in ("A", "B", "Bplus"):
                for st in SETTINGS:
                    for s in SEEDS:
                        keep = "--keep-ckpt" if (m == "A" and p == "p0" and st == "unseen") else ""
                        g["core"].append(run(m, f"{food}_{p}", st, s, "core", extra=keep))
        for p in ("p0", "p1"):
            for st in SETTINGS:
                for s in SEEDS:
                    for m, tag, extra in [
                        ("B0", None, ""), ("AplusGray", None, ""), ("AplusZero", None, ""),
                        ("A", "A_S", "--label-transform structured"),
                        ("Bplus", "Bplus_S", "--label-transform structured"),
                        ("BplusH", None, ""),
                        ("DinoFT", None, "--lr 1e-4 --backbone-lr-mult 0.1"),
                        ("DinoFTplus", None, "--lr 1e-4 --backbone-lr-mult 0.1"),
                    ]:
                        g["ablation"].append(run(m, f"{food}_{p}", st, s, "ablation", tag, extra))
                    g["da"].append(run("BplusDA", f"{food}_{p}", st, s, "da"))
        for f in (5, 10, 25, 50):
            for s in SEEDS:
                for m in ("A", "Bplus"):
                    g["fewshot"].append(run(m, f"{food}_p0_f{f}", "seen", s, "fewshot"))
        for f in (5, 10, 25, 50, 100):
            split = f"{food}_p0" if f == 100 else f"{food}_p0_f{f}"
            for s in SEEDS:
                init = f"$OUT/core/{food}_p0_A_unseen_s{s}"
                g["headonly"].append(run("A", split, "seen", s, f"headonly_f{f}", "Ahead",
                                         f"--init-from {init} --head-only --lr 1e-3 --epochs 20"))
    for grp in GROUPS:
        for st in SETTINGS:
            for s in range(3):
                for m in ("A", "Bplus"):
                    g["groups"].append(run(m, f"{grp}_p0", st, s, "groups"))
    g["nv"] = []                                       # second dataset: NutritionVerse-Synth
    for s in range(3):
        for grp in NV_GROUPS:
            for p in ("p0", "p1"):
                for st in SETTINGS:
                    for m in ("A", "B", "Bplus"):
                        g["nv"].append(run(m, f"{grp}_{p}", st, s, "nv", splits="splits/nv",
                                           data="$OUT/nv_train"))
    g["mlf"] = [run("MLF", f"{food}_{p}", st, s, "mlf")
                for food in FOODS for p in ("p0", "p1", "p2", "p3") for st in SETTINGS for s in SEEDS]
    g["nvfew"] = [run(m, f"{grp}_p0_f{f}", "seen", s, "nvfew", splits="splits/nv", data="$OUT/nv_train")
                  for s in range(3) for grp in NV_GROUPS for f in (5, 10, 25, 50) for m in ("A", "Bplus")]
    # professor's review (2026-12-20): recognition probe, MLF capacity control, independent splits
    g["recog"] = [run(m, f"{food}_{p}", st, s, "recog", extra="--save-features")
                  for food in FOODS for p in ("p0", "p1") for st in SETTINGS for s in range(3)
                  for m in ("A", "Bplus")]
    g["mlfctrl"] = [run(m, f"{food}_{p}", st, s, "mlfctrl")
                    for food in FOODS for p in ("p0", "p1") for st in SETTINGS for s in SEEDS
                    for m in ("MLFgray", "MLFzero")]
    g["kfold"] = ([run(m, f"{food}_kf{k}", "seen", s, "kfold")
                   for food in FOODS for k in range(4) for s in SEEDS for m in ("A", "B", "Bplus")] +
                  [run(m, f"{food}_kfall", "unseen", s, "kfold")
                   for food in FOODS for s in SEEDS for m in ("A", "B", "Bplus")])
    g["xattn"] = [run(m, f"{food}_{p}", st, s, "xattn", extra="--lr 1e-4 --backbone-lr-mult 0.1")
                  for food in FOODS for p in ("p0", "p1") for st in SETTINGS for s in SEEDS
                  for m in ("DinoXA", "DinoXAgray")]
    return g


def main():
    out = Path("slurm/tasks")
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, lines in build().items():
        (out / f"{name}.txt").write_text("\n".join(lines) + "\n")
        print(f"{name:9s} {len(lines):5d} runs -> {out / name}.txt")
        total += len(lines)
    print(f"total     {total:5d} runs")


if __name__ == "__main__":
    main()
