"""Explicit food-recognition probe on the penultimate features of the `recog` runs.

Question: does the representation know WHAT the held-out food is (identity, calories per gram),
and does depth add to that, or only to HOW MUCH (mass)? For every run with features.npz
(A and B+, seen and unseen) and every feature part (A: all; B+: rgb, depth, all):

  presence_auc     linear probe (logistic regression), held-out-food scans (test) vs. scans
                   without the food (val); out-of-fold AUC, 5-fold cross-validation grouped by plate
  kpg_fit_err      ridge regression from features to log kcal/g fitted on the run's own TRAINING
                   scans, applied to the test scans: what a linear read-out learned without the
                   new food gives (mean absolute log error, as in the paper)
  kpg_cv_err       the same read-out fitted on the test scans themselves (plate-grouped 5-fold
                   CV): is calories-per-gram information about the new food linearly present?
  mass_fit_err, mass_cv_err   the same two for log mass
  kpg_const_err, mass_const_err   predicting the test mean (reference for the *_cv_err columns)

    python src/recognition_probe.py --runs $OUT/recog --manifest dish_manifest_groups.csv \
        --out results/analysis/research
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RUN = re.compile(r"^(?P<food>[a-z]+)_(?P<part>p\d)_(?P<model>[A-Za-z]+)_(?P<setting>seen|unseen)_s(?P<seed>\d+)$")
ALPHAS = np.logspace(-1, 4, 11)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def cv_predict(X, y, groups, make, proba=False, k=5):
    out = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        m = make().fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1] if proba else m.predict(X[te])
    return out


def probe(f, lab):
    """All metrics for one feature matrix set (train/val/test parts of one run)."""
    tr, va, te = (f[f"{k}_ids"] for k in ("train", "val", "test"))
    r = {}
    # presence: test (food present) vs val (food absent), grouped by plate
    X = np.vstack([f["X_test"], f["X_val"]]).astype(np.float32)
    y = np.r_[np.ones(len(te)), np.zeros(len(va))]
    g = np.r_[lab.loc[te, "plate_group"].to_numpy(), lab.loc[va, "plate_group"].to_numpy()]
    logit = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    r["presence_auc"] = roc_auc_score(y, cv_predict(X, y, g, logit, proba=True))
    for name, col in (("kpg", "log_kpg"), ("mass", "log_mass")):
        ytr, yte = lab.loc[tr, col].to_numpy(), lab.loc[te, col].to_numpy()
        Xtr, Xte = f["X_train"].astype(np.float32), f["X_test"].astype(np.float32)
        r[f"{name}_fit_err"] = np.abs(ridge().fit(Xtr, ytr).predict(Xte) - yte).mean()
        gte = lab.loc[te, "plate_group"].to_numpy()
        r[f"{name}_cv_err"] = np.abs(cv_predict(Xte, yte, gte, ridge) - yte).mean()
        r[f"{name}_const_err"] = np.abs(yte - yte.mean()).mean()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--manifest", default="dish_manifest_groups.csv")
    ap.add_argument("--out", default="results/analysis/research")
    a = ap.parse_args()

    lab = pd.read_csv(a.manifest).set_index("dish_id")
    lab = lab[(lab.cal > 0) & (lab.mass > 0)]
    lab["log_kpg"] = np.log(lab.cal / lab.mass)
    lab["log_mass"] = np.log(lab.mass)

    rows = []
    for fp in sorted(Path(a.runs).glob("*/features.npz")):
        m = RUN.match(fp.parent.name)
        if not m:
            continue
        z = np.load(fp, allow_pickle=True)
        parts = sorted({k.split("_", 1)[1] for k in z.files if k.startswith("test_") and k != "test_ids"})
        for part in parts:
            f = {f"{s}_ids": z[f"{s}_ids"].astype(str) for s in ("train", "val", "test")}
            f.update({f"X_{s}": z[f"{s}_{part}"] for s in ("train", "val", "test")})
            rows.append({**m.groupdict(), "features": part, **probe(f, lab)})
            print(fp.parent.name, part, {k: round(v, 3) for k, v in rows[-1].items()
                                         if isinstance(v, float)}, flush=True)
    df = pd.DataFrame(rows)
    df["seed"] = df["seed"].astype(int)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "recognition_runs.csv", index=False)
    num = [c for c in df.columns if c.endswith(("_auc", "_err"))]
    summ = df.groupby(["food", "model", "features", "setting"])[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ["n_runs"] = df.groupby(["food", "model", "features", "setting"]).size().to_numpy()
    summ.to_csv(out / "recognition.csv", index=False)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
