"""Extra NutritionVerse-Synth splits for the full replication (branch nv-replication).

nv_build.py already wrote <group>_p0/p1.json and nv_fewshot_splits.py the p0 few-shot splits.
This script adds, with the same rules as make_research_splits.py on Nutrition5k:

  <group>_p2.json, <group>_p3.json   two more random partitions (seeds 1 and 2)
  <group>_kf<k>.json, <group>_kfall.json   4-fold scene-level cross-validation (seed 7):
                                     fold k is the test set, the other folds join seen training;
                                     the unseen model is trained once on <group>_kfall

It reads only <nv_train>/index.csv. p0 and p1 are rebuilt in memory and compared with the files
on disk, so a changed index is caught before any new run starts. Every split must pass the same
14 checks as the Nutrition5k splits (make_splits.check_split), or nothing is written.

    python src/nv_research_splits.py --index $OUT/nv_train/index.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from make_splits import build_split, check_split

ALL_GROUPS = ["fruit", "pork", "sushi", "bread"]
MAIN_GROUPS = ["pork", "sushi", "bread"]        # fruit is a weak calorie test on NV (RESEARCH_PLAN.md)
PARTITIONS = {"p0": (42, False), "p1": (42, True), "p2": (1, False), "p3": (2, False)}
KFOLD_SEED = 7
THRESHOLD, VAL_FRAC = 0.3, 0.2


def make(df, g, seed, swap, fold=None):
    for attempt in range(20):                   # an exact scan-count match can fail for one seed
        try:
            split = build_split(df, g, THRESHOLD, VAL_FRAC, seed + 1000 * attempt, swap=swap, fold=fold)
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError(f"no valid split for {g}")
    split["meta"]["dataset"] = "NutritionVerse-Synth"
    split["meta"]["unit"] = "dish_id = <scene>_v<viewport>; all splits are made by scene (plate_group)"
    split["meta"]["counts"] = {k: {"scans": len(v), "plates": int(df.loc[v, "plate_group"].nunique())}
                               for k, v in split["sets"].items()}
    return split


def checked(df, split, name):
    print(name)
    if not check_split(df, split):
        raise SystemExit(f"{name}: split failed a check; nothing more is written")
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--splits", default="splits/nv")
    ap.add_argument("--kfold-groups", nargs="+", default=MAIN_GROUPS)
    a = ap.parse_args()
    df = pd.read_csv(a.index).set_index("dish_id")
    sdir = Path(a.splits)
    sdir.mkdir(parents=True, exist_ok=True)
    out = {}
    for g in ALL_GROUPS:
        for p, (seed, swap) in PARTITIONS.items():
            split = checked(df, make(df, g, seed, swap), f"{g}_{p}")
            old = sdir / f"{g}_{p}.json"
            if p in ("p0", "p1"):                 # must reproduce what the existing NV runs used
                if not old.exists():
                    raise SystemExit(f"{old} is missing: run nv_build.py first")
                prev = json.loads(old.read_text())["sets"]
                for k in ("train_seen", "train_unseen", "val", "test", "half1"):
                    if sorted(prev[k]) != sorted(split["sets"][k]):
                        raise SystemExit(f"{g}_{p} differs from {old} in {k}: the index changed")
                continue
            out[f"{g}_{p}"] = split
    for g in a.kfold_groups:
        folds = [checked(df, make(df, g, KFOLD_SEED, False, fold=(k, 4, KFOLD_SEED)), f"{g}_kf{k}")
                 for k in range(4)]
        tests = [set(f["sets"]["test"]) for f in folds]
        plate = df.plate_group
        for i in range(4):
            for j in range(i + 1, 4):
                assert not tests[i] & tests[j]
                assert not set(plate.loc[sorted(tests[i])]) & set(plate.loc[sorted(tests[j])])
        assert all(f["sets"]["train_unseen"] == folds[0]["sets"]["train_unseen"] and
                   f["sets"]["val"] == folds[0]["sets"]["val"] for f in folds)
        for k, f in enumerate(folds):
            out[f"{g}_kf{k}"] = f
        allf = json.loads(json.dumps(folds[0]))
        allf["sets"]["test"] = sorted(set().union(*tests))
        allf["meta"]["fold"] = "all (unseen runs only)"
        allf["meta"]["fold_tests"] = [sorted(t) for t in tests]
        allf["meta"]["counts"]["test"] = {"scans": len(allf["sets"]["test"]),
                                          "plates": int(plate.loc[allf["sets"]["test"]].nunique())}
        out[f"{g}_kfall"] = allf
    for name, split in out.items():                # write only after every check passed
        (sdir / f"{name}.json").write_text(json.dumps(split, indent=1))
        c = split["meta"]["counts"]
        print(f"{name:14s} train {c['train_unseen']['scans']:5d}  half1 {c['half1']['scans']:4d}  "
              f"test {c['test']['scans']:4d} scans / {c['test']['plates']:3d} scenes")


if __name__ == "__main__":
    main()
