"""Few-shot splits for NutritionVerse-Synth (second-dataset check of "data closes the gap").

For each group's p0 split, the seen training set gets k% of Half 1 (whole scenes), and the
same number of non-held-out scans is removed so the training size stays fixed; the test
set is unchanged. Same rule as make_research_splits.fewshot.

    python src/nv_fewshot_splits.py --index $OUT/nv_train/index.csv
writes splits/nv/<group>_p0_f<k>.json for k in 5, 10, 25, 50.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from make_research_splits import FRACTIONS, fewshot

GROUPS = ["fruit", "pork", "sushi", "bread"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--splits", default="splits/nv")
    a = ap.parse_args()
    df = pd.read_csv(a.index).set_index("dish_id")
    sdir = Path(a.splits)
    for g in GROUPS:
        split = json.loads((sdir / f"{g}_p0.json").read_text())
        for f in FRACTIONS:
            out = fewshot(split, df, f)
            name = f"{g}_p0_f{round(100 * f)}"
            (sdir / f"{name}.json").write_text(json.dumps(out, indent=1))
            print(name, out["meta"]["fewshot"]["half1_used"], "train", len(out["sets"]["train_seen"]))


if __name__ == "__main__":
    main()
