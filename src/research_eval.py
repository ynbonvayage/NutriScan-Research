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
  robustness          per model vs A, pooled over partitions: error difference in each setting
                      (does depth improve accuracy?) and effect on the gap; also pooled over the
                      disjoint halves p0+p1 only, and the multi-level fusion model MLF
  holm                Holm-adjusted p-values over the family of pooled depth-effect tests
  nv_fewshot          NutritionVerse: calorie % on unseen group vs share of Half 1, A and B+
  mlf_control         MLF vs A and vs its capacity controls MLFgray / MLFzero (p0+p1): gaps and
                      effects gap(control) - gap(MLF), i.e. what depth adds beyond capacity
  kfold_by_fold       4-fold plate cross-validation (four disjoint test sets): errors and gaps per fold
  kfold_pooled        depth effects A-B, A-B+ averaged over the four folds
  xattn               transformer fusion DinoXA vs A, vs DinoFT (same backbone, RGB only) and vs its
                      capacity control DinoXAgray (p0+p1)
  The robustness, mlf_control and kfold tables use their own random streams, so they leave the
  older tables unchanged.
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


def setting_draws(runs, models, dishes, W, rng):
    """{(model, setting): (point error, bootstrap draws)} with seeds and plates resampled."""
    out = {}
    for m in models:
        for st in ("seen", "unseen"):
            pr = runs[(m, st)]
            pt = metric(avg(pr, dishes))
            dr = np.array([metric(avg(pr, dishes, rng.integers(0, len(pr), len(pr))), w) for w in W])
            out[(m, st)] = (pt, dr)
    return out


def robustness(root, plate_of, n_boot):
    """Accuracy and gap effects of each depth model vs A, pooled over partitions."""
    rng = np.random.default_rng(1)
    specs = [("n5k", f, ("core", "mlf"), ("p0", "p1", "p2", "p3"), plate_of, ("B", "Bplus", "MLF"))
             for f in FOODS]
    specs += [("n5k", g, ("groups",), ("p0",), plate_of, ("Bplus",)) for g in GROUPS]
    specs += [("nv", g, ("nv",), ("p0", "p1"), None, ("B", "Bplus")) for g in NV_GROUPS]
    rows = []
    for ds, food, grps, parts, plates_map, models in specs:
        per = {}
        for p in parts:
            runs = {}
            for g in grps:
                runs.update(load(root / g, f"{food}_{p}"))
            have = [m for m in models if (m, "seen") in runs and (m, "unseen") in runs]
            if ("A", "seen") not in runs or not have:
                continue
            dishes = common({k: v for k, v in runs.items() if k[0] in ["A"] + have})
            pl = (plates_map.loc[dishes] if plates_map is not None
                  else runs[("A", "seen")][0].loc[dishes, "plate_group"])
            W = plate_weights(pl.to_numpy(), n_boot, rng)
            d = setting_draws(runs, ["A"] + have, dishes, W, rng)
            for m in have:
                per.setdefault(m, []).append((p, d))
        for m, lst in per.items():
            for pool, sel in (("all", lst), ("p0p1", [x for x in lst if x[0] in ("p0", "p1")])):
                if not sel or (pool == "p0p1" and len(sel) == len(lst)):
                    continue
                row = dict(dataset=ds, food=food, model=m, pool=pool, n_partitions=len(sel))
                for st in ("seen", "unseen"):
                    row[f"A_{st}"] = np.mean([x[1][("A", st)][0] for x in sel])
                    row[f"m_{st}"] = np.mean([x[1][(m, st)][0] for x in sel])
                    pt = row[f"A_{st}"] - row[f"m_{st}"]
                    dr = np.mean([x[1][("A", st)][1] - x[1][(m, st)][1] for x in sel], axis=0)
                    row.update(summarise(f"better_{st}", pt, dr))      # > 0: model beats A
                g = lambda x, t: x[1][(t, "unseen")][1] - x[1][(t, "seen")][1]
                gp = lambda x, t: x[1][(t, "unseen")][0] - x[1][(t, "seen")][0]
                row.update(summarise("effect", np.mean([gp(x, "A") - gp(x, m) for x in sel]),
                                     np.mean([g(x, "A") - g(x, m) for x in sel], axis=0)))
                rows.append(row)
    return pd.DataFrame(rows)


def holm(rob):
    """Holm step-down over the pooled gap-effect tests (one per dataset x food x model)."""
    f = rob[rob["pool"] == "all"][["dataset", "food", "model", "effect", "effect_p"]].copy()
    f = f.sort_values("effect_p").reset_index(drop=True)
    n = len(f)
    adj = np.minimum(1, np.maximum.accumulate([(n - i) * p for i, p in enumerate(f.effect_p)]))
    f["p_holm"] = adj
    f["significant_holm"] = f.p_holm < 0.05
    return f


def nv_fewshot(root):
    rows = []
    for g in NV_GROUPS:
        base = load(root / "nv", f"{g}_p0")
        if ("A", "unseen") not in base:
            continue
        dishes = common({k: v for k, v in base.items() if k[0] in ("A", "Bplus")})
        for m in ("A", "Bplus"):
            rows.append(dict(group=g, model=m, share=0, cal_pct=cal_pct(avg(base[(m, "unseen")], dishes)),
                             mass_pct=metric(avg(base[(m, "unseen")], dishes), kind="mass_pct")))
            rows.append(dict(group=g, model=m, share=100, cal_pct=cal_pct(avg(base[(m, "seen")], dishes)),
                             mass_pct=metric(avg(base[(m, "seen")], dishes), kind="mass_pct")))
        for f in (5, 10, 25, 50):
            fs = load(root / "nvfew", f"{g}_p0_f{f}")
            for m in ("A", "Bplus"):
                if (m, "seen") in fs:
                    d = avg(fs[(m, "seen")], dishes)
                    rows.append(dict(group=g, model=m, share=f, cal_pct=cal_pct(d), mass_pct=metric(d, kind="mass_pct")))
    df = pd.DataFrame(rows)
    return df.sort_values(["group", "model", "share"]) if len(df) else df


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
    for grp in ("core", "ablation", "da", "nv", "mlf"):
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


def pooled_gaps(parts, models, n_boot, rng):
    """parts: list of (name, runs, dishes, plates). Per part and pooled (mean of parts):
    seen/unseen error, gap per model, and effects gap(A) - gap(m) and gap(ref) - gap(m)."""
    by, keep = [], {}
    for name, runs, dishes, plates in parts:
        W = plate_weights(plates.to_numpy(), n_boot, rng)
        d = setting_draws(runs, models, dishes, W, rng)
        keep[name] = d
        for m in models:
            gp = d[(m, "unseen")][0] - d[(m, "seen")][0]
            gd = d[(m, "unseen")][1] - d[(m, "seen")][1]
            row = dict(part=name, model=m, n_test=len(dishes), n_seeds=len(runs[(m, "seen")]),
                       seen=d[(m, "seen")][0], unseen=d[(m, "unseen")][0])
            row.update(summarise("gap", gp, gd))
            by.append(row)
    return pd.DataFrame(by), keep


def effect_rows(keep, models, ref, label):
    """Pooled (mean over parts) effect gap(ref) - gap(m) for every m != ref."""
    rows = []
    g = lambda d, t: (d[(t, "unseen")][0] - d[(t, "seen")][0], d[(t, "unseen")][1] - d[(t, "seen")][1])
    for m in models:
        if m == ref:
            continue
        pts = [g(d, ref)[0] - g(d, m)[0] for d in keep.values()]
        drs = [g(d, ref)[1] - g(d, m)[1] for d in keep.values()]
        rows.append(dict(compare=f"{ref}-{m}", n_parts=len(pts), **label,
                         **summarise("effect", np.mean(pts), np.mean(drs, axis=0))))
    return rows


def mlf_control(root, plate_of, n_boot, seed=2, models=("A", "MLF", "MLFgray", "MLFzero"),
                groups=("core", "mlf", "mlfctrl"), refs=("A", "MLFgray", "MLFzero"), target="MLF"):
    """A fusion model against A and its capacity controls (same network, second branch fed gray or
    zeros), p0+p1. Also used for the transformer fusion DinoXA (refs A, DinoFT, DinoXAgray)."""
    rng = np.random.default_rng(seed)
    models = list(models)
    by, pooled = [], []
    for food in FOODS:
        parts = []
        for p in ("p0", "p1"):
            runs = {}
            for g in groups:
                runs.update(load(root / g, f"{food}_{p}"))
            if not all((m, s) in runs for m in models for s in ("seen", "unseen")):
                continue
            dishes = common({k: v for k, v in runs.items() if k[0] in models})
            parts.append((p, runs, dishes, plate_of.loc[dishes]))
        if not parts:
            continue
        df, keep = pooled_gaps(parts, models, n_boot, rng)
        df.insert(0, "food", food)
        by.append(df)
        for ref in refs:
            pooled += [r for r in effect_rows(keep, models, ref, {"food": food})
                       if ref == "A" or r["compare"].endswith(f"-{target}")]
    return (pd.concat(by, ignore_index=True) if by else pd.DataFrame()), pd.DataFrame(pooled)


def kfold(root, plate_of, n_boot):
    """4-fold plate cross-validation: four disjoint test sets per food. Seen models are trained per
    fold; the unseen model (same training set for every fold) is trained once and scored per fold."""
    rng = np.random.default_rng(3)
    models = ["A", "B", "Bplus"]
    by, pooled = [], []
    for food in FOODS:
        unseen = load(root / "kfold", f"{food}_kfall")
        parts = []
        for k in range(4):
            runs = {key: v for key, v in load(root / "kfold", f"{food}_kf{k}").items() if key[1] == "seen"}
            runs.update({key: v for key, v in unseen.items() if key[1] == "unseen"})
            if not all((m, s) in runs for m in models for s in ("seen", "unseen")):
                continue
            seen_ids = set.intersection(*(set(df.index) for m in models for df in runs[(m, "seen")]))
            dishes = sorted(set(common(runs)) & seen_ids)
            parts.append((f"kf{k}", runs, dishes, plate_of.loc[dishes]))
        if not parts:
            continue
        df, keep = pooled_gaps(parts, models, n_boot, rng)
        df.insert(0, "food", food)
        by.append(df)
        pooled += effect_rows(keep, models, "A", {"food": food})
    return (pd.concat(by, ignore_index=True) if by else pd.DataFrame()), pd.DataFrame(pooled)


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
    tables["robustness"] = robustness(root, plate_of, args.n_boot)
    tables["holm"] = holm(tables["robustness"])
    tables["nv_fewshot"] = nv_fewshot(root)
    tables["mlf_control_by_partition"], tables["mlf_control"] = mlf_control(root, plate_of, args.n_boot)
    tables["kfold_by_fold"], tables["kfold_pooled"] = kfold(root, plate_of, args.n_boot)
    tables["xattn_by_partition"], tables["xattn"] = mlf_control(
        root, plate_of, args.n_boot, seed=4, models=("A", "DinoFT", "DinoXA", "DinoXAgray"),
        groups=("core", "ablation", "xattn"), refs=("A", "DinoFT", "DinoXAgray"), target="DinoXA")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name} ==")
        print(df.round(3).to_string(index=False) if len(df) else "(no runs yet)")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
