"""Write every split used by the research runs into splits/research/.

  <food>_p0.json   the course-project split (seed 42); checked to be identical to splits/<food>.json
  <food>_p1.json   same plates, halves swapped: the old Half 1 is the test set     (P0.6)
  <food>_p2.json   new random partition (seed 1)                                   (P0.6)
  <food>_p3.json   new random partition (seed 2)                                   (P0.6)
      for food in fruit, egg, chicken
  <group>_p0.json  leave-one-group-out for the new groups (seed 42)                (P1.4)
  <food>_p0_f<k>.json  few-shot: k% of Half 1 in seen training, same size          (P0.1 / few-shot)
  <food>_kf<k>.json    4-fold plate cross-validation (seed 7): fold k is the test set, the
                       other three folds join seen training; four disjoint test sets per food

    python src/make_research_splits.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_fewshot_splits import take_plates
from make_splits import build_split, check_split, merge_repeat_scans, read_bad_scans

OUT = Path("splits/research")
FOODS = ["fruit", "egg", "chicken"]
GROUPS = ["potato", "crucifer", "pizza", "meat", "greens", "grains"]
PARTITIONS = {"p0": (42, False), "p1": (42, True), "p2": (1, False), "p3": (2, False)}
FRACTIONS = [0.05, 0.1, 0.25, 0.5]
KFOLD_SEED = 7


def load_manifest():
    df = pd.read_csv("dish_manifest_groups.csv").set_index("dish_id")
    df = df[df.has_depth & (df.mass > 0)]
    df, _ = merge_repeat_scans(df)
    return df


def make(df, cat, seed, swap, bad, fold=None):
    for attempt in range(20):                     # an exact scan-count match can fail for one seed
        try:
            split = build_split(df, cat, 0.3, 0.2, seed + 1000 * attempt, bad, swap=swap, fold=fold)
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError(f"no valid split for {cat}")
    split["meta"]["manifest"] = "dish_manifest_groups.csv"
    split["meta"]["counts"] = {k: {"scans": len(v), "plates": int(df.loc[v, "plate_group"].nunique())}
                               for k, v in split["sets"].items()}
    if not check_split(df, split):
        raise SystemExit(f"{cat}: split failed a check")
    return split


def fewshot(split, df, f, seed=42):
    s = split["sets"]
    plate = df.plate_group
    rng = np.random.default_rng(seed)
    others = sorted(set(s["train_unseen"]) - set(s["seen_removed"]))
    add = take_plates(s["half1"], plate, max(1, round(f * len(s["half1"]))), rng)
    drop = take_plates(s["seen_removed"], plate, len(add), rng)
    assert len(drop) == len(add), "could not match the scan count with whole plates"
    train = sorted(set(others) | (set(s["seen_removed"]) - set(drop)) | set(add))
    assert len(train) == len(s["train_unseen"])
    assert not set(plate.loc[train]) & set(plate.loc[s["test"]])
    out = json.loads(json.dumps(split))
    out["sets"]["train_seen"] = train
    out["sets"]["half1_used"] = sorted(add)
    out["meta"]["fewshot"] = {"fraction": f, "seed": seed,
                              "half1_used": {"scans": len(add), "plates": int(plate.loc[add].nunique())}}
    return out


def save(split, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(split, indent=1))
    c = split["meta"]["counts"]
    print(f"{name:18s} train {c['train_unseen']['scans']:5d}  half1 {c['half1']['scans']:4d}  "
          f"test {c['test']['scans']:4d} scans / {c['test']['plates']:3d} plates")


def main():
    df = load_manifest()
    bad = read_bad_scans("splits/bad_scans.txt")
    for food in FOODS:
        for p, (seed, swap) in PARTITIONS.items():
            split = make(df, food, seed, swap, bad)
            if p == "p0":                          # must be the course-project split
                old = json.loads(Path(f"splits/{food}.json").read_text())["sets"]
                for k in ("train_seen", "train_unseen", "val", "test", "half1"):
                    assert sorted(old[k]) == sorted(split["sets"][k]), f"{food} p0 differs in {k}"
            save(split, f"{food}_{p}")
            if p == "p0":
                for f in FRACTIONS:
                    fs = fewshot(split, df, f)
                    fs["meta"]["counts"]["train_seen"] = {"scans": len(fs["sets"]["train_seen"]), "plates": 0}
                    save(fs, f"{food}_p0_f{round(100 * f)}")
    for g in GROUPS:
        save(make(df, g, 42, False, bad), f"{g}_p0")
    for food in FOODS:                              # independent test sets: 4-fold plate CV
        folds = [make(df, food, KFOLD_SEED, False, bad, fold=(k, 4, KFOLD_SEED)) for k in range(4)]
        tests = [set(f["sets"]["test"]) for f in folds]
        plate = df.plate_group
        for i in range(4):
            for j in range(i + 1, 4):
                assert not tests[i] & tests[j]
                assert not set(plate.loc[sorted(tests[i])]) & set(plate.loc[sorted(tests[j])])
        for k, f in enumerate(folds):
            save(f, f"{food}_kf{k}")
        # The unseen training set is the same for every fold (no held-out plate is in it), so the
        # unseen model is trained once and tested on all held-out scans; eval splits by fold.
        assert all(f["sets"]["train_unseen"] == folds[0]["sets"]["train_unseen"] and
                   f["sets"]["val"] == folds[0]["sets"]["val"] for f in folds)
        allf = json.loads(json.dumps(folds[0]))
        allf["sets"]["test"] = sorted(set().union(*tests))
        allf["meta"]["fold"] = "all (unseen runs only)"
        allf["meta"]["fold_tests"] = [sorted(t) for t in tests]
        allf["meta"]["counts"]["test"] = {"scans": len(allf["sets"]["test"]),
                                          "plates": int(plate.loc[allf["sets"]["test"]].nunique())}
        save(allf, f"{food}_kfall")


if __name__ == "__main__":
    main()
