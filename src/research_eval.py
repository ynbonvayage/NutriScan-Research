"""Aggregate the research runs into tables (after pulling them from the HPC).

    rsync -a --exclude '*.pt' <hpc>:$BASE/nutriscan-research/{core,ablation,fewshot,headonly_f*,groups,da,vlm} results/research/
    python src/research_eval.py --root results/research --out results/analysis/research

Tables (CSV in --out, summary printed):
  core_by_partition   per food x partition: gap of A, B, B+ and the depth effects
  core_pooled         per food: depth effect averaged over partitions, hierarchical CI, TOST
  ablation            every variant vs A on p0+p1: seen/unseen error, gap, effect on the gap
  depth_probe         depth models: error with real, shuffled and mean depth (does it use depth?)
  structured_oracle   structured-head models: gap left with true mass / true kcal/g
  fewshot             calorie % on unseen food vs share of Half 1, for A, B+, head-only A,
                      and constant calibration from k Half-1 plates
  groups              gap and depth effect for the six new held-out groups
  vlm                 open-vocabulary pipeline and direct VLM answers on each food's test set
  nv_by_partition     NutritionVerse-Synth (perfect synthetic depth): gap and depth effects per group x partition
  nv_pooled           NutritionVerse-Synth: depth effect averaged over partitions, hierarchical CI, TOST
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import MARGIN, avg, calibration, cal_pct, load, logerr, plate_weights
from evaluate import LABELS, merged_plates

FOODS = ["fruit", "egg", "chicken"]
GROUPS = ["potato", "crucifer", "pizza", "meat", "greens", "grains"]
NV_GROUPS = ["fruit", "pork", "sushi", "bread"]


def common(runs):
    return sorted(set.intersection(*(set(p.index) for v in runs.values() for p in v)))


def metric(df, w=None, kind="cal_pct"):
    w = np.ones(len(df)) if w is None else w
    if kind == "cal_pct":
        return cal_pct(df, w)
    if kind == "mass_pct":
        return 100 * (w * (df.mass_pred - df.mass_true).abs().to_numpy()).sum() / (w * df.mass_true.to_numpy()).sum()
    if kind == "kpg_log":
        return (w * logerr(df).kpg.abs().to_numpy()).sum() / w.sum()
    raise ValueError(kind)


def gap_boot(runs, tag, dishes, W, rng, kind="cal_pct"):
    """Point gap and hierarchical bootstrap draws (seeds and plates resampled)."""
    pt = metric(avg(runs[(tag, "unseen")], dishes), kind=kind) - metric(avg(runs[(tag, "seen")], dishes), kind=kind)
    draws = []
    for w in W:
        g = []
        for st in ("unseen", "seen"):
            pr = runs[(tag, st)]
            g.append(metric(avg(pr, dishes, rng.integers(0, len(pr), len(pr))), w, kind))
        draws.append(g[0] - g[1])
    return pt, np.array(draws)


def summarise(name, pt, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    lo90, hi90 = np.percentile(draws, [5, 95])
    return {f"{name}": pt, f"{name}_lo": lo, f"{name}_hi": hi,
            f"{name}_equiv2": bool(lo90 > -MARGIN and hi90 < MARGIN),
            f"{name}_p": 2 * min((draws <= 0).mean(), (draws >= 0).mean())}


def core(root, plate_of, n_boot, rng, grp="core", foods=FOODS, parts=("p0", "p1", "p2", "p3")):
    by_part, pooled = [], []
    for food in foods:
        eff = {}
        for p in parts:
            runs = load(root / grp, f"{food}_{p}")
            if not all((m, s) in runs for m in ("A", "B", "Bplus") for s in ("seen", "unseen")):
                continue
            dishes = common(runs)
            plates = (plate_of.loc[dishes] if plate_of is not None
                      else runs[("A", "seen")][0].loc[dishes, "plate_group"])
            W = plate_weights(plates.to_numpy(), n_boot, rng)
            g = {m: gap_boot(runs, m, dishes, W, rng) for m in ("A", "B", "Bplus")}
            row = dict(food=food, partition=p, n_test=len(dishes), n_seeds=len(runs[("A", "seen")]))
            for m in g:
                row.update(summarise(f"gap_{m}", *g[m]))
            for m in ("A", "Bplus"):
                for st in ("seen", "unseen"):
                    row[f"{st}_{m}"] = metric(avg(runs[(m, st)], dishes))
            for k in ("mass_pct", "kpg_log"):             # point values only: keep the rng stream unchanged
                row[f"gap_A_{k}"] = (metric(avg(runs[("A", "unseen")], dishes), kind=k)
                                     - metric(avg(runs[("A", "seen")], dishes), kind=k))
            for m in ("B", "Bplus"):
                d = g["A"][1] - g[m][1]
                row.update(summarise(f"effect_A-{m}", g["A"][0] - g[m][0], d))
                eff.setdefault(m, []).append((g["A"][0] - g[m][0], d))
            by_part.append(row)
        for m, lst in eff.items():                    # partitions are independent test sets: average
            pt = np.mean([x[0] for x in lst])
            draws = np.mean([x[1] for x in lst], axis=0)
            pooled.append(dict(food=food, compare=f"A-{m}", n_partitions=len(lst), **summarise("effect", pt, draws)))
    return pd.DataFrame(by_part), pd.DataFrame(pooled)


def ablation(root, plate_of, n_boot, rng):
    rows = []
    for food in FOODS:
        for p in ("p0", "p1"):
            runs = {**load(root / "core", f"{food}_{p}"), **load(root / "ablation", f"{food}_{p}"),
                    **load(root / "da", f"{food}_{p}")}
            if ("A", "seen") not in runs:
                continue
            tags = sorted({t for t, s in runs if (t, "seen") in runs and (t, "unseen") in runs})
            dishes = common({k: v for k, v in runs.items() if k[0] in tags})
            W = plate_weights(plate_of.loc[dishes].to_numpy(), n_boot, rng)
            base = {k: gap_boot(runs, "A", dishes, W, rng, k) for k in ("cal_pct", "mass_pct", "kpg_log")}
            for t in tags:
                row = dict(food=food, partition=p, model=t, n_seeds=len(runs[(t, "seen")]))
                for k in ("cal_pct", "mass_pct", "kpg_log"):
                    row[f"seen_{k}"] = metric(avg(runs[(t, "seen")], dishes), kind=k)
                    row[f"unseen_{k}"] = metric(avg(runs[(t, "unseen")], dishes), kind=k)
                    pt, dr = gap_boot(runs, t, dishes, W, rng, k) if t != "A" else base[k]
                    row[f"gap_{k}"] = pt
                    if t != "A":
                        row.update(summarise(f"effect_on_gap_{k}", base[k][0] - pt, base[k][1] - dr))
                rows.append(row)
    return pd.DataFrame(rows)


def depth_probe(root):
    rows = []
    for grp in ("core", "ablation", "da", "nv"):
        for d in sorted((root / grp).glob("*")):
            if not (d / "pred_test_depthshuf.csv").exists():
                continue
            r = json.loads((d / "result.json").read_text())
            split = Path(r["split"]).stem
            row = dict(run=d.name, model=r["tag"], split=("nv-" + split) if grp == "nv" else split,
                       setting=r["setting"])
            for name, f in [("real", "pred_test.csv"), ("shuffled", "pred_test_depthshuf.csv"),
                            ("mean", "pred_test_depthmean.csv")]:
                df = pd.read_csv(d / f)
                row[f"mass_pct_{name}"] = metric(df, kind="mass_pct")
                row[f"cal_pct_{name}"] = metric(df, kind="cal_pct")
            rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["food"] = df.split.str.split("_").str[0]
        df = (df.groupby(["food", "model", "setting"])
              [[c for c in df.columns if c.endswith(("_real", "_shuffled", "_mean"))]].mean().reset_index())
    return df


def structured_oracle(root):
    rows = []
    for food in FOODS:
        for p in ("p0", "p1"):
            runs = load(root / "ablation", f"{food}_{p}")
            for t in ("A_S", "Bplus_S"):
                if (t, "seen") not in runs or (t, "unseen") not in runs:
                    continue
                dishes = common({k: v for k, v in runs.items() if k[0] == t})
                res = {}
                for st in ("seen", "unseen"):
                    a = avg(runs[(t, st)], dishes)
                    kpg_pred = a.cal_pred.clip(lower=1) / a.mass_pred.clip(lower=1)
                    tm = a.copy(); tm["cal_pred"] = a.mass_true * kpg_pred          # true portion
                    tk = a.copy(); tk["cal_pred"] = a.mass_pred * a.cal_true / a.mass_true  # true kcal/g
                    res[st] = (cal_pct(a), cal_pct(tm), cal_pct(tk))
                rows.append(dict(food=food, partition=p, model=t,
                                 gap=res["unseen"][0] - res["seen"][0],
                                 gap_true_portion=res["unseen"][1] - res["seen"][1],
                                 gap_true_kcalpg=res["unseen"][2] - res["seen"][2]))
    return pd.DataFrame(rows)


def fewshot(root):
    rows = []
    for food in FOODS:
        core_runs = load(root / "core", f"{food}_p0")
        if ("A", "unseen") not in core_runs:
            continue
        dishes = common({k: v for k, v in core_runs.items() if k[0] in ("A", "Bplus")})
        for m in ("A", "Bplus"):
            if (m, "unseen") in core_runs:
                rows.append(dict(food=food, model=m, share=0, cal_pct=cal_pct(avg(core_runs[(m, "unseen")], dishes))))
                rows.append(dict(food=food, model=m, share=100, cal_pct=cal_pct(avg(core_runs[(m, "seen")], dishes))))
        for f in (5, 10, 25, 50):
            fs = load(root / "fewshot", f"{food}_p0_f{f}")
            for m in ("A", "Bplus"):
                if (m, "seen") in fs:
                    rows.append(dict(food=food, model=m, share=f, cal_pct=cal_pct(avg(fs[(m, "seen")], dishes))))
        for f in (5, 10, 25, 50, 100):
            prefix = f"{food}_p0" if f == 100 else f"{food}_p0_f{f}"
            ho = load(root / f"headonly_f{f}", prefix)
            if ("Ahead", "seen") in ho:
                rows.append(dict(food=food, model="A head-only", share=f,
                                 cal_pct=cal_pct(avg(ho[("Ahead", "seen")], dishes))))
        half1 = load(root / "core", f"{food}_p0", "pred_half1.csv")
        for r in calibration({k: v for k, v in core_runs.items() if k[0] == "A"}, dishes, food, half1):
            if r["method"] == "half1_shift":
                seen = cal_pct(avg(core_runs[("A", "seen")], dishes))
                rows.append(dict(food=food, model=f"A + shift from {r['k']} Half-1 plates", share=np.nan,
                                 cal_pct=seen + r["gap"]))
    return pd.DataFrame(rows)


def groups(root, plate_of, n_boot, rng):
    rows = []
    for g in GROUPS:
        runs = load(root / "groups", f"{g}_p0")
        if not all((m, s) in runs for m in ("A", "Bplus") for s in ("seen", "unseen")):
            continue
        dishes = common(runs)
        W = plate_weights(plate_of.loc[dishes].to_numpy(), n_boot, rng)
        ga, gb = gap_boot(runs, "A", dishes, W, rng), gap_boot(runs, "Bplus", dishes, W, rng)
        row = dict(group=g, n_test=len(dishes))
        row.update(summarise("gap_A", *ga))
        row.update(summarise("gap_Bplus", *gb))
        row.update(summarise("effect_A-Bplus", ga[0] - gb[0], ga[1] - gb[1]))
        for k in ("mass_pct", "kpg_log"):
            row[f"gap_A_{k}"] = gap_boot(runs, "A", dishes, W[:1], rng, k)[0]
        rows.append(row)
    return pd.DataFrame(rows)


def vlm(root):
    files = sorted((root / "vlm").glob("vlm_*.jsonl"))
    if not files:
        return pd.DataFrame()
    recs = [json.loads(l) for f in files for l in f.read_text().splitlines() if l.strip()]
    kpg = pd.read_csv("meta/ingredients_metadata.csv")
    kpg = kpg.assign(name=kpg.ingr.str.strip().str.lower()).drop_duplicates("name").set_index("name")["cal/g"]
    ing, direct = {}, {}
    for r in recs:
        p = r.get("parsed") or {}
        if r["task"] == "ingredients":
            items = [i for i in p.get("items", []) if isinstance(i, dict) and str(i.get("name", "")).lower() in kpg.index]
            share = np.array([float(i.get("mass_share", 0) or 0) for i in items])
            if len(items) and share.sum() > 0:
                share = share / share.sum()
                ing[r["dish_id"]] = float((share * np.array([kpg[i["name"].lower()] for i in items])).sum())
        else:
            try:
                direct[r["dish_id"]] = {k: float(p[k]) for k in ("mass_g", "kcal", "kcal_per_g")}
            except (KeyError, TypeError, ValueError):
                pass
    rows = []
    for food in FOODS + GROUPS:
        runs = load(root / ("core" if food in FOODS else "groups"), f"{food}_p0")
        if ("Bplus", "unseen") not in runs:
            continue
        dishes = common({k: v for k, v in runs.items() if k[0] in ("A", "Bplus")})
        b = avg(runs[("Bplus", "unseen")], dishes)
        a = avg(runs[("A", "unseen")], dishes)
        rows.append(dict(food=food, method="A unseen", cal_pct=cal_pct(a), coverage=1.0))
        rows.append(dict(food=food, method="B+ unseen", cal_pct=cal_pct(b), coverage=1.0))
        rows.append(dict(food=food, method="A seen", cal_pct=cal_pct(avg(runs[("A", "seen")], dishes)), coverage=1.0))
        for name, kp in [("B+ mass x VLM ingredients kcal/g", {d: ing.get(d) for d in dishes}),
                         ("B+ mass x VLM kcal/g", {d: direct.get(d, {}).get("kcal_per_g") for d in dishes}),
                         ("B+ mass x true kcal/g (oracle)", {d: b.cal_true[d] / b.mass_true[d] for d in dishes})]:
            ok = [d for d in dishes if kp[d] is not None and np.isfinite(kp[d]) and kp[d] > 0]
            if not ok:
                continue
            x = b.loc[ok].copy()
            x["cal_pred"] = x.mass_pred * np.array([kp[d] for d in ok])
            rows.append(dict(food=food, method=name, cal_pct=cal_pct(x), coverage=len(ok) / len(dishes),
                             B_plus_same_dishes=cal_pct(b.loc[ok])))
        ok = [d for d in dishes if d in direct]
        if ok:
            x = b.loc[ok].copy()
            x["cal_pred"] = [direct[d]["kcal"] for d in ok]
            x["mass_pred"] = [direct[d]["mass_g"] for d in ok]
            rows.append(dict(food=food, method="VLM direct kcal", cal_pct=cal_pct(x), coverage=len(ok) / len(dishes),
                             B_plus_same_dishes=cal_pct(b.loc[ok])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/research")
    ap.add_argument("--out", default="results/analysis/research")
    ap.add_argument("--manifest", default="dish_manifest_groups.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    plate_of = merged_plates(args.manifest)
    tables = {}
    tables["core_by_partition"], tables["core_pooled"] = core(root, plate_of, args.n_boot, rng)
    tables["ablation"] = ablation(root, plate_of, args.n_boot, rng)
    tables["depth_probe"] = depth_probe(root)
    tables["structured_oracle"] = structured_oracle(root)
    tables["fewshot"] = fewshot(root)
    tables["groups"] = groups(root, plate_of, args.n_boot, rng)
    tables["vlm"] = vlm(root)
    tables["nv_by_partition"], tables["nv_pooled"] = core(root, None, args.n_boot, rng, "nv", NV_GROUPS, ("p0", "p1"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name} ==")
        print(df.round(3).to_string(index=False) if len(df) else "(no runs yet)")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
