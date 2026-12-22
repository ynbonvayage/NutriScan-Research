"""Build the seen / unseen split for one held-out food category.

Everything is split by plate (plate_group), never by dish_id, so that the
incremental scans of one plate never end up in two different sets.

Usage:
    python src/make_splits.py --category fruit
    python src/make_splits.py --category egg --out splits/egg.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def merge_repeat_scans(df, gap_sec=600):
    """Put repeated scans of an unchanged plate into the same plate_group.

    The audit heuristic only joins a scan to the previous one when mass grows,
    so a plate scanned twice with nothing added (identical mass, calories and
    ingredient count, seconds apart) was split into two groups. Those groups
    could land on opposite sides of a split, which leaks the test set.
    """
    df = df.copy()
    rows = df.sort_values(["cafe", "ts"])
    parent = {}

    def root(g):
        while g in parent:
            g = parent[g]
        return g

    merged = 0
    for _, sub in rows.groupby("cafe"):
        prev = None
        for r in sub.itertuples():
            if prev is not None:
                same = (r.ts - prev.ts < gap_sec and abs(r.mass - prev.mass) <= 2
                        and abs(r.cal - prev.cal) <= max(0.5, 0.01 * prev.cal) and r.n_ingr == prev.n_ingr)
                a, b = root(prev.plate_group), root(r.plate_group)
                if same and a != b:
                    parent[b] = a
                    merged += 1
            prev = r
    df["plate_group"] = df.plate_group.map(root)
    return df, merged


def plates_to_dishes(df, plates):
    return sorted(df.loc[df.plate_group.isin(plates)].index)


def pick_plates_with_scan_count(sizes, plates, target, rng):
    """Randomly pick whole plates whose scan counts add up to exactly `target`."""
    order = list(rng.permutation(plates))
    chosen, total = [], 0
    for p in order:
        if total + sizes[p] <= target:
            chosen.append(p)
            total += sizes[p]
        if total == target:
            break
    if total != target:
        raise RuntimeError(f"Could only match {total} of {target} scans; try another seed.")
    return chosen


def read_bad_scans(path):
    p = Path(path)
    if not p.exists():
        return set()
    return {line.split("#")[0].strip() for line in p.read_text().splitlines()} - {""}


def build_split(df, category, threshold, val_frac, seed, bad_scans=(), swap=False, fold=None):
    rng = np.random.default_rng(seed)
    frac = df[f"frac_{category}"]
    sizes = df.groupby("plate_group").size()

    # 1. Any plate where the category appears in any scan leaves the base pool.
    #    This uses every scan, including ones dropped below for bad labels.
    cat_plates = set(df.loc[frac > 0, "plate_group"])

    # Scans without valid nutrition labels cannot be trained or tested on.
    # Scans whose image files are broken are dropped the same way.
    bad = df.index.isin(list(bad_scans))
    invalid = df[(df.cal <= 0) & ~bad]
    bad_file = df[bad]
    df = df[(df.cal > 0) & ~bad]
    frac = frac.loc[df.index]
    sizes = df.groupby("plate_group").size()
    base = df[~df.plate_group.isin(cat_plates)]

    # 2. From those plates keep only scans where the category is a major part.
    held = df[df.plate_group.isin(cat_plates) & (frac >= threshold)]
    discarded = df[df.plate_group.isin(cat_plates) & (frac < threshold)]

    # 3. Held-out plates -> Half 1 (joins Seen training) and Half 2 (test set).
    held_plates = rng.permutation(sorted(held.plate_group.unique()))
    half1_plates = held_plates[: len(held_plates) // 2]
    half2_plates = held_plates[len(held_plates) // 2:]
    if swap:                                     # the other half becomes the test set
        half1_plates, half2_plates = half2_plates, half1_plates
    if fold is not None:                         # k-fold: fold k is the test set, the rest is "Half 1"
        k, n_folds, fold_seed = fold             # own RNG: the folds stay fixed across retries
        perm = np.random.default_rng(fold_seed).permutation(sorted(held.plate_group.unique()))
        chunks = np.array_split(perm, n_folds)
        half2_plates = chunks[k]
        half1_plates = np.concatenate([c for i, c in enumerate(chunks) if i != k])

    # 4. Base pool plates -> base train and validation (validation has no category food).
    base_plates = rng.permutation(sorted(base.plate_group.unique()))
    n_val = int(round(len(base_plates) * val_frac))
    val_plates = base_plates[:n_val]
    train_plates = base_plates[n_val:]

    half1 = sorted(held.loc[held.plate_group.isin(half1_plates)].index)
    half2 = sorted(held.loc[held.plate_group.isin(half2_plates)].index)
    base_train = plates_to_dishes(base, train_plates)
    val = plates_to_dishes(base, val_plates)

    # 5. Seen setting: drop whole base plates with as many scans as Half 1, then add Half 1.
    removed_plates = pick_plates_with_scan_count(sizes, sorted(train_plates), len(half1), rng)
    removed = plates_to_dishes(base, removed_plates)
    train_seen = sorted(set(base_train) - set(removed) | set(half1))

    return {
        "meta": {
            "category": category,
            "threshold": threshold,
            "val_frac": val_frac,
            "seed": seed,
            "swap": swap,
            "fold": list(fold) if fold is not None else None,
            "unit": "dish_id (one overhead scan); all splits are made by plate_group",
            "plate_group_fix": "repeat scans (mass within 2 g, cal within 1%, same n_ingr, < 600 s apart) merged",
            "label_filter": "scans with cal <= 0 excluded (all cafe2 scans have zero labels)",
            "bad_file_filter": "scans listed in splits/bad_scans.txt excluded (broken image files)",
        },
        "sets": {
            "train_unseen": base_train,
            "train_seen": train_seen,
            "val": val,
            "test": half2,
            "half1": half1,
            "seen_removed": removed,
            "discarded": sorted(discarded.index),
            "invalid_label": sorted(invalid.index),
            "bad_file": sorted(bad_file.index),
        },
    }


def check_split(df, split):
    s = {k: set(v) for k, v in split["sets"].items()}
    cat = split["meta"]["category"]
    plate = df.plate_group
    frac = df[f"frac_{cat}"]

    def plates(ids):
        return set(plate.loc[list(ids)])

    checks = {
        "train sets have the same size": len(s["train_seen"]) == len(s["train_unseen"]),
        "no category food in train_unseen": (frac.loc[list(s["train_unseen"])] == 0).all(),
        "no category food in val": (frac.loc[list(s["val"])] == 0).all(),
        "test is all held-out food (>= threshold)":
            (frac.loc[list(s["test"])] >= split["meta"]["threshold"]).all(),
        "train_seen = train_unseen - removed + half1":
            s["train_seen"] == (s["train_unseen"] - s["seen_removed"]) | s["half1"],
        "test shares no plate with train_seen": not plates(s["test"]) & plates(s["train_seen"]),
        "test shares no plate with train_unseen": not plates(s["test"]) & plates(s["train_unseen"]),
        "test shares no plate with val": not plates(s["test"]) & plates(s["val"]),
        "val shares no plate with any train set":
            not plates(s["val"]) & (plates(s["train_seen"]) | plates(s["train_unseen"])),
        "half1 and test share no plate": not plates(s["half1"]) & plates(s["test"]),
        "removed scans are whole plates":
            plates(s["seen_removed"]).isdisjoint(plates(s["train_unseen"] - s["seen_removed"])),
        "every scan used or discarded exactly once":
            len(s["train_unseen"]) + len(s["val"]) + len(s["half1"]) + len(s["test"])
            + len(s["discarded"]) + len(s["invalid_label"]) + len(s["bad_file"]) == len(df),
        "no bad-file scans in train/val/test":
            not s["bad_file"] & (s["train_seen"] | s["train_unseen"] | s["val"] | s["test"]),
        "no zero-calorie labels in train/val/test":
            (df.loc[list(s["train_seen"] | s["train_unseen"] | s["val"] | s["test"]), "cal"] > 0).all(),
    }
    for name, ok in checks.items():
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    return all(checks.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="dish_manifest_draft.csv")
    ap.add_argument("--category", default="fruit")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bad-scans", default="splits/bad_scans.txt")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest).set_index("dish_id")
    df = df[df.has_depth & (df.mass > 0)]
    df, n_merged = merge_repeat_scans(df)
    print(f"Merged {n_merged} repeat-scan plate groups -> {df.plate_group.nunique()} plates")

    split = build_split(df, args.category, args.threshold, args.val_frac, args.seed,
                        read_bad_scans(args.bad_scans))
    sets = split["sets"]
    split["meta"]["counts"] = {
        k: {"scans": len(v), "plates": int(df.loc[v, "plate_group"].nunique())}
        for k, v in sets.items()
    }

    print(f"Split for '{args.category}' (threshold {args.threshold}, seed {args.seed}):")
    for k, c in split["meta"]["counts"].items():
        print(f"  {k:13s} {c['scans']:5d} scans  {c['plates']:4d} plates")
    print("Checks:")
    if not check_split(df, split):
        raise SystemExit("Split failed a check; not saving.")

    out = Path(args.out or f"splits/{args.category}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
