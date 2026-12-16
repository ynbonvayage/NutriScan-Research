"""NutritionVerse-Synth -> the training format of Nutrition5k (index.csv, rgb.npy, depth.npy)
plus held-out splits made with the same rule as make_splits.build_split.

One sample = one rendered view. One "plate" = one scene, so every view of a scene stays in
the same set. Only the 4 views closest to overhead are used (viewports 2, 10, 7, 12: the
smallest top-to-bottom depth change; checked on 40 scenes). Depth is stored like
Nutrition5k: uint16, 10000 = 1 m.

Held-out groups (mass share of the group's foods >= 0.3). Chicken is not used: it appears in
1,745 of the 2,196 scenes, which leaves too few chicken-free scenes for the base pool.

  python src/nv_build.py --proc .../nv_proc --out .../nv_train --splits splits/nv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_splits import build_split

VIEWS = [2, 10, 7, 12]
LABELS = ["cal", "mass", "fat", "carb", "protein"]
GROUPS = {
    "fruit": ["asian_pear", "red_apple", "red_yellow_apple"],
    "pork": ["rib", "crispy_pork_rib", "pork_feet"],
    "sushi": ["costco_salad_sushi_roll", "costco_shrimp_sushi_roll", "costco_california_sushi_roll",
              "costco_cucumber_sushi_roll", "shrimp_salad_roll", "half_shrimp_salad_roll"],
    "bread": ["plain_toast", "toast_with_strawberry_jam", "half_bread_loaf", "chicken_sandwich",
              "hamburger"],
}
PARTITIONS = {"p0": dict(seed=42, swap=False), "p1": dict(seed=42, swap=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="splits/nv")
    a = ap.parse_args()
    proc, out, sdir = Path(a.proc), Path(a.out), Path(a.splits)
    out.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)

    lab = pd.read_csv(proc / "labels.csv").set_index("scene")
    views = pd.read_csv(proc / "views.csv")
    have = views.pivot_table(index="scene", columns="kind", values="views", aggfunc="first").dropna()
    scenes = sorted(have.index)
    for s in scenes:
        assert all(str(v) in have.loc[s, "rgb"].split() for v in VIEWS), s
        assert have.loc[s, "rgb"] == have.loc[s, "depth"], s
    order = {int(v): i for i, v in enumerate(have.loc[scenes[0], "rgb"].split())}
    pick = [order[v] for v in VIEWS]

    n = len(scenes) * len(VIEWS)
    rgb = np.lib.format.open_memmap(out / "rgb.npy", "w+", np.uint8, (n, 256, 256, 3))
    dep = np.lib.format.open_memmap(out / "depth.npy", "w+", np.uint16, (n, 256, 256))
    rows = []
    for i, s in enumerate(scenes):
        r = np.load(proc / "rgb" / f"{s}.npy")
        z = np.load(proc / "depth" / f"{s}.npy").astype(np.float32)
        for j, (v, k) in enumerate(zip(VIEWS, pick)):
            row = i * len(VIEWS) + j
            rgb[row] = r[k]
            dep[row] = np.clip(np.round(z[k] * 10000), 0, 65535).astype(np.uint16)
            rows.append({"row": row, "dish_id": f"{s}_v{v}", "cafe": "nv",
                         "plate_group": int(s.split("_")[1]), "view": v,
                         **{c: float(lab.loc[s, c]) for c in LABELS}})
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(scenes)}", flush=True)
    rgb.flush()
    dep.flush()
    index = pd.DataFrame(rows)
    for g, foods in GROUPS.items():
        cols = [f"frac_{f}" for f in foods if f"frac_{f}" in lab.columns]
        frac = lab[cols].sum(axis=1)
        index[f"frac_{g}"] = index.dish_id.str.rsplit("_v", n=1).str[0].map(frac).to_numpy()
    index.to_csv(out / "index.csv", index=False)
    print(f"{len(scenes)} scenes x {len(VIEWS)} views = {n} samples -> {out}")

    df = index.set_index("dish_id")
    for g in GROUPS:
        for p, kw in PARTITIONS.items():
            split = build_split(df, g, 0.3, 0.2, kw["seed"], swap=kw["swap"])
            split["meta"]["dataset"] = "NutritionVerse-Synth, views " + ",".join(map(str, VIEWS))
            split["meta"]["unit"] = "dish_id = <scene>_v<viewport>; all splits are made by scene (plate_group)"
            split["meta"]["counts"] = {k: {"scans": len(v), "plates": int(df.loc[v, "plate_group"].nunique())}
                                       for k, v in split["sets"].items()}
            (sdir / f"{g}_{p}.json").write_text(json.dumps(split, indent=1))
            c = split["meta"]["counts"]
            print(f"{g}_{p}: " + ", ".join(f"{k} {v['plates']}" for k, v in c.items() if v["scans"]))


if __name__ == "__main__":
    main()
