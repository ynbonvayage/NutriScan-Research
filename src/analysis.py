"""Research analyses on saved predictions (no training). Works on the course runs
(results/runs) and on the research runs (results/research/<group>).

  P0.1  bias vs spread of the food-type (log kcal/g) and portion (log mass) errors;
        how much of the gap a constant correction removes (oracle on the test set, and
        a fair one estimated from k plates of Half 1 when pred_half1.csv exists)
  P0.2  dose-response: gap and depth effect by share of the held-out food in the dish
  P0.3  hierarchical bootstrap (seeds x plates); TOST equivalence with the 2-point
        margin set in the proposal; Holm correction across foods and metrics

    python src/analysis.py --runs results/runs --foods fruit egg chicken --out results/analysis/course
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import LABELS, merged_plates

EPS = 1.0
MARGIN = 2.0                     # smallest calorie-% effect that matters (proposal, Phase 2 rule)


# ---------- loading ----------
def load(runs, prefix, file="pred_test.csv"):
    """{(tag, setting): [DataFrame per seed]} for runs whose split/category is `prefix`."""
    out = {}
    for d in sorted(Path(runs).glob(f"{prefix}_*_s*")):
        f = d / file
        if not f.exists():
            continue
        rj = d / "result.json"
        meta = json.loads(rj.read_text()) if rj.exists() else {}
        if "tag" in meta:
            if Path(meta["split"]).stem != prefix:
                continue
            tag, setting = meta["tag"], meta["setting"]
        else:
            rest = d.name[len(prefix) + 1:]
            parts = rest.rsplit("_", 2)
            if len(parts) != 3:
                continue
            tag, setting = parts[0], parts[1]
        out.setdefault((tag, setting), []).append(pd.read_csv(f).set_index("dish_id"))
    return out


def logerr(df):
    """Signed log errors per dish: portion (mass) and food type (kcal/g)."""
    mp, cp = df.mass_pred.clip(lower=EPS), df.cal_pred.clip(lower=EPS)
    return pd.DataFrame({
        "mass": np.log(mp) - np.log(df.mass_true),
        "kpg": np.log(cp / mp) - np.log(df.cal_true / df.mass_true),
    })


def avg(preds, dishes, idx=None):
    """Seed-averaged predictions (optionally of a resampled list of seeds)."""
    sel = preds if idx is None else [preds[i] for i in idx]
    a = sel[0].loc[dishes].copy()
    for k in LABELS:
        a[f"{k}_pred"] = np.mean([p.loc[dishes, f"{k}_pred"].to_numpy() for p in sel], axis=0)
    return a


def cal_pct(df, w=None):
    w = np.ones(len(df)) if w is None else w
    return 100 * (w * (df.cal_pred - df.cal_true).abs().to_numpy()).sum() / (w * df.cal_true.to_numpy()).sum()


def plate_weights(plates, n, rng):
    u, inv = np.unique(plates, return_inverse=True)
    c = np.zeros((n, len(u)))
    d = rng.integers(0, len(u), (n, len(u)))
    np.add.at(c, (np.repeat(np.arange(n), len(u)), d.ravel()), 1)
    return c[:, inv]


# ---------- P0.1 ----------
def bias_spread(runs, dishes, food):
    rows = []
    for (tag, st), preds in sorted(runs.items()):
        e = logerr(avg(preds, dishes))
        for part in ("mass", "kpg"):
            x = e[part]
            rows.append(dict(food=food, model=tag, setting=st, part=part, mean_abs=x.abs().mean(),
                             bias=x.mean(), sd=x.std(), rmse=np.sqrt((x ** 2).mean()),
                             bias_share_of_mse=x.mean() ** 2 / (x ** 2).mean()))
    return rows


def corrected(df, shift):
    """Apply a constant log-kcal/g correction (portion left as predicted)."""
    out = df.copy()
    out["cal_pred"] = df.cal_pred * np.exp(-shift)
    return out


def calibration(runs, dishes, food, half1=None, ks=(1, 2, 5, 10), n_rep=200, seed=0):
    """Gap left after a constant kcal/g correction of the unseen model.
    oracle: the shift is the mean test error (upper bound).
    k plates: the shift is the mean error on k random Half 1 plates (needs pred_half1)."""
    rng = np.random.default_rng(seed)
    rows = []
    for tag in sorted({t for t, _ in runs}):
        if (tag, "seen") not in runs or (tag, "unseen") not in runs:
            continue
        seen, unseen = avg(runs[(tag, "seen")], dishes), avg(runs[(tag, "unseen")], dishes)
        gap = cal_pct(unseen) - cal_pct(seen)
        shift = logerr(unseen).kpg.mean()
        rows.append(dict(food=food, model=tag, method="none", k=0, gap=gap, removed=0.0))
        g = cal_pct(corrected(unseen, shift)) - cal_pct(seen)
        rows.append(dict(food=food, model=tag, method="oracle_shift", k=0, gap=g, removed=1 - g / gap))
        if half1 is not None and (tag, "unseen") in half1:
            h = half1[(tag, "unseen")]
            hd = sorted(set.intersection(*(set(p.index) for p in h)))
            ha = avg(h, hd)
            he = logerr(ha).kpg
            hp = ha.plate_group.to_numpy()
            plates = np.unique(hp)
            for k in ks:
                gs = []
                for _ in range(n_rep):
                    pick = rng.choice(plates, min(k, len(plates)), replace=False)
                    s = he[np.isin(hp, pick)].mean()
                    gs.append(cal_pct(corrected(unseen, s)) - cal_pct(seen))
                g = float(np.mean(gs))
                rows.append(dict(food=food, model=tag, method="half1_shift", k=k, gap=g, removed=1 - g / gap))
    return rows


# ---------- P0.2 ----------
def dose_response(runs, dishes, food, frac, plates, n_boot=1000, seed=0):
    bins = [(0.3, 0.5), (0.5, 0.8), (0.8, 1.01)]
    rng = np.random.default_rng(seed)
    rows = []
    f = frac.loc[dishes].to_numpy()
    cache = {k: avg(v, dishes) for k, v in runs.items()}
    for lo, hi in bins:
        m = (f >= lo) & (f < hi)
        if m.sum() < 10:
            continue
        sub = [d for d, keep in zip(dishes, m) if keep]
        W = plate_weights(plates[m], n_boot, rng)
        res = {}
        for tag in sorted({t for t, _ in runs}):
            if (tag, "seen") in cache and (tag, "unseen") in cache:
                s, u = cache[(tag, "seen")].loc[sub], cache[(tag, "unseen")].loc[sub]
                res[tag] = (cal_pct(u) - cal_pct(s), np.array([cal_pct(u, w) - cal_pct(s, w) for w in W]))
        for tag, (g, b) in res.items():
            row = dict(food=food, bin=f"{lo:.1f}-{min(hi, 1):.1f}", n_scans=int(m.sum()),
                       n_plates=int(len(np.unique(plates[m]))), model=tag, gap=g,
                       gap_lo=np.percentile(b, 2.5), gap_hi=np.percentile(b, 97.5))
            if tag != "A" and "A" in res:
                e = res["A"][1] - b
                row.update(depth_effect=res["A"][0] - g, eff_lo=np.percentile(e, 2.5), eff_hi=np.percentile(e, 97.5))
            rows.append(row)
    return rows


# ---------- P0.3 ----------
def hierarchical(runs, dishes, food, plates, n_boot=2000, seed=0):
    """Depth effect on the calorie-% gap, resampling seeds and plates together."""
    rng = np.random.default_rng(seed)
    W = plate_weights(plates, n_boot, rng)
    tags = sorted({t for t, s in runs if (t, "seen") in runs and (t, "unseen") in runs})
    errs = {k: [ (p.loc[dishes, "cal_pred"].to_numpy(), ) for p in v] for k, v in runs.items()}
    truth = runs[(tags[0], "seen")][0].loc[dishes, "cal_true"].to_numpy()

    def gap_draw(tag, w, rs):
        out = []
        for st in ("unseen", "seen"):
            pr = errs[(tag, st)]
            idx = rs.integers(0, len(pr), len(pr))
            p = np.mean([pr[i][0] for i in idx], axis=0)
            out.append(100 * (w * np.abs(p - truth)).sum() / (w * truth).sum())
        return out[0] - out[1]

    def gap_point(tag):
        g = []
        for st in ("unseen", "seen"):
            p = np.mean([x[0] for x in errs[(tag, st)]], axis=0)
            g.append(100 * np.abs(p - truth).sum() / truth.sum())
        return g[0] - g[1]

    rows = []
    boots = {t: np.array([gap_draw(t, W[b], rng) for b in range(n_boot)]) for t in tags}
    for t in tags:
        if t == "A":
            continue
        if "A" not in boots:
            break
        e = boots["A"] - boots[t]
        pt = gap_point("A") - gap_point(t)
        p_two = 2 * min((e <= 0).mean(), (e >= 0).mean())
        lo90, hi90 = np.percentile(e, [5, 95])
        rows.append(dict(food=food, compare=f"A - {t}", metric="cal_pct", depth_effect=pt,
                         ci95_lo=np.percentile(e, 2.5), ci95_hi=np.percentile(e, 97.5),
                         ci90_lo=lo90, ci90_hi=hi90, p_boot=p_two,
                         equivalent_within_2pts=bool(lo90 > -MARGIN and hi90 < MARGIN),
                         n_seeds=len(runs[(t, "seen")])))
    return rows


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--foods", nargs="+", default=["fruit", "egg", "chicken"])
    ap.add_argument("--prefix-suffix", default="", help="e.g. _p0 for research splits")
    ap.add_argument("--manifest", default="dish_manifest_groups.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    man = pd.read_csv(args.manifest).set_index("dish_id")
    plate_of = merged_plates(args.manifest)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bs, cal, dose, hier = [], [], [], []
    for food in args.foods:
        prefix = food + args.prefix_suffix
        runs = load(args.runs, prefix)
        runs = {k: v for k, v in runs.items() if k[0] in ("A", "B", "Bplus")} or runs
        if not runs:
            print(f"{food}: no runs under {args.runs}")
            continue
        half1 = load(args.runs, prefix, "pred_half1.csv") or None
        dishes = sorted(set.intersection(*(set(p.index) for v in runs.values() for p in v)))
        plates = plate_of.loc[dishes].to_numpy()
        print(f"{food}: {len(dishes)} test scans, {len(np.unique(plates))} plates, runs "
              + ", ".join(f"{t}/{s}x{len(v)}" for (t, s), v in sorted(runs.items())))
        bs += bias_spread(runs, dishes, food)
        cal += calibration(runs, dishes, food, half1)
        dose += dose_response(runs, dishes, food, man[f"frac_{food}"], plates)
        hier += hierarchical(runs, dishes, food, plates, args.n_boot)

    bs, cal, dose, hier = map(pd.DataFrame, (bs, cal, dose, hier))
    if len(hier):
        hier["p_holm"] = holm(hier.p_boot)
    for name, df in [("bias_spread", bs), ("calibration", cal), ("dose_response", dose), ("hierarchical", hier)]:
        df.to_csv(out / f"{name}.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n== P0.1 signed log errors (bias = mean, sd = spread) ==")
    print(bs[bs.part == "kpg"].round(3).to_string(index=False))
    print(bs[bs.part == "mass"].round(3).to_string(index=False))
    print("\n== P0.1 gap after a constant kcal/g correction of the unseen model ==")
    print(cal.round(3).to_string(index=False))
    print("\n== P0.2 dose-response (calorie % gap by held-out share) ==")
    print(dose.round(2).to_string(index=False))
    print("\n== P0.3 depth effect, hierarchical bootstrap (seeds x plates), TOST margin 2 pts, Holm ==")
    print(hier.round(3).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
