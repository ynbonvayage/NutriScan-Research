"""Rebuild the dish manifest with more held-out food groups (P1.4).

Reads the Nutrition5k metadata (meta/, a few MB, public:
https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/metadata/<file>)
and the original manifest, and adds frac_<group> = grams of the group / dish mass for
every group in GROUPS. The four original groups use the same ingredient lists as the
course project (DataProcess.ipynb), and the script checks that it reproduces their
frac columns.

Also writes meta/dish_ingredients.csv (one row per dish x ingredient, with
grams and the ingredient's kcal/g), used by the open-vocabulary pipeline.

    python src/build_manifest.py            # writes dish_manifest_groups.csv
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from make_splits import merge_repeat_scans

META = Path("meta")

GROUPS = {
    # course-project groups (unchanged)
    "seafood": ["cod", "fish", "salmon", "shrimp", "tuna", "tuna salad"],
    "chicken": ["chicken", "chicken breast", "chicken thighs", "grilled chicken", "chicken salad"],
    "egg": ["egg whites", "eggs", "poached eggs", "scrambled eggs"],
    "fruit": ["apple", "berries", "blueberries", "cantaloupe", "grapes", "honeydew melons", "pears",
              "pineapple", "strawberries", "watermelon"],
    # new groups for leave-one-group-out
    "potato": ["potatoes", "roasted potatoes", "sweet potato", "yam", "hash browns", "mashed potatoes",
               "red potatoes", "baked potatoes", "french fries"],
    "crucifer": ["cauliflower", "broccoli", "brussels sprouts"],
    "pizza": ["cheese pizza", "pizza", "pepperoni pizza"],
    "meat": ["pork", "beef", "steak", "sausage", "bacon", "ground beef", "brisket", "ham", "lamb",
             "roast beef", "ribs", "pork chops", "roast pork"],
    "greens": ["caesar salad", "mixed greens", "arugula", "spinach (raw)", "lettuce", "garden salad",
               "kale", "bok choy", "salads", "spinach (cooked)", "chard", "collards"],
    "grains": ["white rice", "brown rice", "quinoa", "wheat berry", "wild rice", "rice", "country rice",
               "fried rice", "couscous", "bulgur", "barley", "millet"],
}


def parse(path):
    rows = []
    with open(path) as f:
        for r in csv.reader(f):
            if not r or not r[0].startswith("dish_"):
                continue
            rest = r[6:]
            for i in range(0, len(rest) - len(rest) % 7, 7):
                rows.append(dict(dish_id=r[0], ingr_id=rest[i], name=rest[i + 1].strip().lower(),
                                 grams=float(rest[i + 2]), ingr_cal=float(rest[i + 3]),
                                 ingr_fat=float(rest[i + 4]), ingr_carb=float(rest[i + 5]),
                                 ingr_protein=float(rest[i + 6])))
    return rows


def main():
    man = pd.read_csv("dish_manifest_draft.csv").set_index("dish_id")
    ing = pd.DataFrame(parse(META / "dish_metadata_cafe1.csv") + parse(META / "dish_metadata_cafe2.csv"))
    ing = ing.drop_duplicates(["dish_id", "ingr_id", "grams"])
    ing = ing[ing.dish_id.isin(man.index)]
    kpg = pd.read_csv(META / "ingredients_metadata.csv")
    kpg["name"] = kpg.ingr.str.strip().str.lower()
    ing["kcal_per_g"] = ing.name.map(kpg.drop_duplicates("name").set_index("name")["cal/g"])
    ing.to_csv(META / "dish_ingredients.csv", index=False)

    mass = ing.dish_id.map(man.mass)
    ing["frac"] = ing.grams / mass
    for g, names in GROUPS.items():
        unknown = set(names) - set(ing.name)
        if unknown:
            print(f"  note: {g}: no dish uses {sorted(unknown)}")
        f = ing[ing.name.isin(names)].groupby("dish_id").frac.sum()
        col = man.index.map(f).fillna(0.0).astype(float)
        if f"frac_{g}" in man:
            diff = np.abs(man[f"frac_{g}"].to_numpy() - col.to_numpy()).max()
            assert diff < 1e-4, f"{g}: rebuilt fractions differ from the original manifest by {diff}"
        man[f"frac_{g}"] = np.round(col, 6)

    # group statistics on the scans that can be used (same filters as make_splits.py)
    df = man.reset_index()
    df = df[df.has_depth & (df.mass > 0)]
    df, _ = merge_repeat_scans(df.set_index("dish_id"))
    df = df[df.cal > 0]
    print(f"{'group':9s} {'scans>=30%':>10s} {'plates>=30%':>11s} {'plates any':>10s} {'base scans':>10s}")
    for g in GROUPS:
        fr = df[f"frac_{g}"]
        any_p = set(df.plate_group[fr > 0])
        print(f"{g:9s} {(fr >= 0.3).sum():10d} {df.plate_group[fr >= 0.3].nunique():11d} "
              f"{len(any_p):10d} {(~df.plate_group.isin(any_p)).sum():10d}")
    man.reset_index().to_csv("dish_manifest_groups.csv", index=False)
    print("Saved dish_manifest_groups.csv and meta/dish_ingredients.csv")


if __name__ == "__main__":
    main()
