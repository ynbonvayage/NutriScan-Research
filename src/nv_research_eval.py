"""Tables for the full NutritionVerse-Synth replication (branch nv-replication).

Every Nutrition5k analysis in research_eval.py, computed the same way on the NV runs, plus a
claim-by-claim check (nv_claims) that says whether each paper claim replicates on NV.

    python src/nv_research_eval.py --root $OUT --out results/analysis/nv_replication

Run folders read under --root (see src/experiments.py, nv_replication()):
  nv        A, B, B+ on p0-p3 (the old 144 runs are part of it)
  nvabl     B0, A+gray, A+zero, A_S, B+_S, B+H, DINOv2-FT, DINOv2-FT+ (p0, p1)
  nvda      B+ on Depth Anything V2 depth (p0, p1)
  nvmlf     MLF (p0-p3);  nvmlfctrl  MLFgray, MLFzero (p0, p1)
  nvfew     A, B+ with 5-50% of Half 1;  nvhead_f<k>  head-only A from nvckpt
  nvkfold   4-fold scene cross-validation
Tables (CSV in --out):
  nv_core_by_partition, nv_core_pooled   gap of A, B, B+ and depth effects; pooled = mean over
                                         p0-p3 (pool=all) and over the disjoint halves p0+p1
  nv_ablation          every variant vs A on p0+p1: errors, gaps, effect on the gap (cal %, mass %, kcal/g)
  nv_robustness        each depth model vs A pooled over partitions: accuracy in each setting and
                       effect on the gap;  nv_holm  Holm correction over that family
  nv_depth_probe       depth models with real, shuffled and mean depth
  nv_oracle            A, B, B+: gap as predicted, with the true kcal/g and with the true mass;
                       nv_structured_oracle  the same for the structured-head models
  nv_fewshot           unseen error vs share of Half 1 (A, B+, head-only A, constant kcal/g shift
                       from k Half-1 scenes) and the share of the gap recovered
  nv_mlf_control       MLF vs A and vs MLFgray / MLFzero (p0+p1)
  nv_kfold_by_fold, nv_kfold_pooled   4-fold scene cross-validation
  nv_claims            one row per paper claim: the NV number, the rule and whether it holds
Missing run groups are skipped, so the script can be run while runs are still in the queue.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import avg, cal_pct, calibration, load, logerr, plate_weights
from research_eval import common, core, effect_rows, gap_boot, metric, pooled_gaps, setting_draws, summarise

GROUPS = ["fruit", "pork", "sushi", "bread"]
MAIN = ["pork", "sushi", "bread"]
PARTS = ("p0", "p1", "p2", "p3")
KINDS = ("cal_pct", "mass_pct", "kpg_log")


def plates(runs, dishes):
    """Scene id of each test view, read from the prediction files (no index.csv needed)."""
    first = next(v[0] for v in runs.values())
    return first.loc[dishes, "plate_group"]


def gather(root, dirs, prefix):
    runs = {}
    for d in dirs:
        runs.update(load(root / d, prefix))
    return runs


def complete(runs, models):
    return all((m, s) in runs for m in models for s in ("seen", "unseen"))


def core_tables(root, n_boot):
    """Gap and depth effects per partition; pooled over all four and over p0+p1 only."""
    rng = np.random.default_rng(0)
    by, pooled = core(root, None, n_boot, rng, "nv", GROUPS, PARTS)
    if not len(by):
        return by, pooled
    pooled.insert(1, "pool", "all")
    rng = np.random.default_rng(10)
    _, p01 = core(root, None, n_boot, rng, "nv", GROUPS, ("p0", "p1"))
    if len(p01):
        p01.insert(1, "pool", "p0p1")
        pooled = pd.concat([pooled, p01], ignore_index=True)
    return by, pooled


def ablation(root, n_boot):
    rng = np.random.default_rng(4)
    rows = []
    for grp in MAIN:
        for p in ("p0", "p1"):
            runs = gather(root, ("nv", "nvabl", "nvda", "nvmlf"), f"{grp}_{p}")
            if ("A", "seen") not in runs:
                continue
            tags = sorted({t for t, s in runs if (t, "seen") in runs and (t, "unseen") in runs})
            dishes = common({k: v for k, v in runs.items() if k[0] in tags})
            W = plate_weights(plates(runs, dishes).to_numpy(), n_boot, rng)
            base = {k: gap_boot(runs, "A", dishes, W, rng, k) for k in KINDS}
            for t in tags:
                row = dict(group=grp, partition=p, model=t, n_seeds=len(runs[(t, "seen")]))
                for k in KINDS:
                    row[f"seen_{k}"] = metric(avg(runs[(t, "seen")], dishes), kind=k)
                    row[f"unseen_{k}"] = metric(avg(runs[(t, "unseen")], dishes), kind=k)
                    pt, dr = base[k] if t == "A" else gap_boot(runs, t, dishes, W, rng, k)
                    row[f"gap_{k}"] = pt
                    if t != "A":
                        row.update(summarise(f"effect_on_gap_{k}", base[k][0] - pt, base[k][1] - dr))
                rows.append(row)
    df = pd.DataFrame(rows)
    if not len(df):
        return df, df
    num = [c for c in df.columns if c.startswith(("seen_", "unseen_", "gap_", "effect_on_gap_"))
           and not c.endswith(("_equiv2", "_p", "_lo", "_hi"))]
    mean = df.groupby(["group", "model"])[num].mean().reset_index()       # paper table: mean of p0 and p1
    return df, mean


def robustness(root, n_boot):
    """Each depth model vs A, pooled over the partitions it has: accuracy and gap effect."""
    rng = np.random.default_rng(1)
    specs = [(g, ("nv", "nvmlf"), PARTS, ("B", "Bplus", "MLF")) for g in GROUPS]
    specs += [(g, ("nv", "nvabl", "nvda"), ("p0", "p1"), ("B0", "BplusH", "BplusDA", "DinoFTplus")) for g in MAIN]
    rows = []
    for grp, dirs, parts, models in specs:
        per = {}
        for p in parts:
            runs = gather(root, dirs, f"{grp}_{p}")
            have = [m for m in models if complete(runs, [m])]
            if not complete(runs, ["A"]) or not have:
                continue
            dishes = common({k: v for k, v in runs.items() if k[0] in ["A"] + have})
            W = plate_weights(plates(runs, dishes).to_numpy(), n_boot, rng)
            d = setting_draws(runs, ["A"] + have, dishes, W, rng)
            for m in have:
                per.setdefault(m, []).append((p, d))
        for m, lst in per.items():
            for pool, sel in (("all", lst), ("p0p1", [x for x in lst if x[0] in ("p0", "p1")])):
                if not sel or (pool == "p0p1" and len(sel) == len(lst)):
                    continue
                row = dict(dataset="nv", group=grp, model=m, pool=pool, n_partitions=len(sel))
                for st in ("seen", "unseen"):
                    row[f"A_{st}"] = np.mean([x[1][("A", st)][0] for x in sel])
                    row[f"m_{st}"] = np.mean([x[1][(m, st)][0] for x in sel])
                    dr = np.mean([x[1][("A", st)][1] - x[1][(m, st)][1] for x in sel], axis=0)
                    row.update(summarise(f"better_{st}", row[f"A_{st}"] - row[f"m_{st}"], dr))
                g = lambda x, t: x[1][(t, "unseen")][1] - x[1][(t, "seen")][1]
                gp = lambda x, t: x[1][(t, "unseen")][0] - x[1][(t, "seen")][0]
                row.update(summarise("effect", np.mean([gp(x, "A") - gp(x, m) for x in sel]),
                                     np.mean([g(x, "A") - g(x, m) for x in sel], axis=0)))
                rows.append(row)
    return pd.DataFrame(rows)


def holm(rob):
    if not len(rob):
        return rob
    f = rob[rob["pool"] == "all"][["dataset", "group", "model", "effect", "effect_p"]].copy()
    f = f.sort_values("effect_p").reset_index(drop=True)
    n = len(f)
    f["p_holm"] = np.minimum(1, np.maximum.accumulate([(n - i) * p for i, p in enumerate(f.effect_p)]))
    f["significant_holm"] = f.p_holm < 0.05
    return f


def depth_probe(root):
    rows = []
    for grp in ("nv", "nvabl", "nvda", "nvmlf"):
        for d in sorted((root / grp).glob("*")):
            if not (d / "pred_test_depthshuf.csv").exists() or not (d / "result.json").exists():
                continue
            name = d.name
            group = name.split("_")[0]
            tag, setting = name.rsplit("_", 2)[0].split("_", 2)[-1], name.rsplit("_", 2)[1]
            row = dict(group=group, model=tag, setting=setting, run=name)
            for k, f in (("real", "pred_test.csv"), ("shuffled", "pred_test_depthshuf.csv"),
                         ("mean", "pred_test_depthmean.csv")):
                df = pd.read_csv(d / f)
                row[f"cal_pct_{k}"] = metric(df, kind="cal_pct")
                row[f"mass_pct_{k}"] = metric(df, kind="mass_pct")
            rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        num = [c for c in df.columns if c.endswith(("_real", "_shuffled", "_mean"))]
        df = df.groupby(["group", "model", "setting"])[num].mean().reset_index()
        df["n_runs"] = pd.DataFrame(rows).groupby(["group", "model", "setting"]).size().to_numpy()
    return df


def swap(df, what):
    """Predicted calories with one factor replaced by the truth."""
    x = df.copy()
    kpg_pred = df.cal_pred.clip(lower=1e-3) / df.mass_pred.clip(lower=1e-3)
    if what == "true_kcalpg":                                            # food type made perfect
        x["cal_pred"] = df.mass_pred * df.cal_true / df.mass_true
    elif what == "true_mass":                                            # portion made perfect
        x["cal_pred"] = df.mass_true * kpg_pred
    return x


def oracle(root):
    rows, srows = [], []
    for grp in GROUPS:
        for p in PARTS:
            runs = gather(root, ("nv",), f"{grp}_{p}")
            for m in ("A", "B", "Bplus"):
                if not complete(runs, [m]):
                    continue
                dishes = common({k: v for k, v in runs.items() if k[0] == m})
                row = dict(group=grp, partition=p, model=m)
                for what in ("predicted", "true_kcalpg", "true_mass"):
                    e = {st: cal_pct(swap(avg(runs[(m, st)], dishes), what)) for st in ("seen", "unseen")}
                    row[f"seen_{what}"], row[f"unseen_{what}"] = e["seen"], e["unseen"]
                    row[f"gap_{what}"] = e["unseen"] - e["seen"]
                lu = logerr(avg(runs[(m, "unseen")], dishes))
                row["unseen_mean_log_kpg_err"], row["unseen_mean_log_mass_err"] = lu.kpg.mean(), lu.mass.mean()
                row["gap_removed_by_true_kcalpg"] = 1 - row["gap_true_kcalpg"] / row["gap_predicted"]
                rows.append(row)
            if p not in ("p0", "p1"):
                continue
            sruns = gather(root, ("nvabl",), f"{grp}_{p}")
            for t in ("A_S", "Bplus_S"):
                if not complete(sruns, [t]):
                    continue
                dishes = common({k: v for k, v in sruns.items() if k[0] == t})
                res = {st: [cal_pct(swap(avg(sruns[(t, st)], dishes), w))
                            for w in ("predicted", "true_mass", "true_kcalpg")] for st in ("seen", "unseen")}
                srows.append(dict(group=grp, partition=p, model=t,
                                  gap=res["unseen"][0] - res["seen"][0],
                                  gap_true_portion=res["unseen"][1] - res["seen"][1],
                                  gap_true_kcalpg=res["unseen"][2] - res["seen"][2]))
    return pd.DataFrame(rows), pd.DataFrame(srows)


def fewshot(root):
    rows = []
    for grp in GROUPS:
        base = gather(root, ("nv",), f"{grp}_p0")
        if not complete(base, ["A"]):
            continue
        dishes = common({k: v for k, v in base.items() if k[0] in ("A", "Bplus")})
        ref = {st: cal_pct(avg(base[("A", st)], dishes)) for st in ("seen", "unseen")}

        def add(model, share, df):
            e = cal_pct(df)
            rows.append(dict(group=grp, model=model, share=share, cal_pct=e,
                             mass_pct=metric(df, kind="mass_pct"),
                             gap_recovered=(ref["unseen"] - e) / (ref["unseen"] - ref["seen"])))
        for m in ("A", "Bplus"):
            if complete(base, [m]):
                add(m, 0, avg(base[(m, "unseen")], dishes))
                add(m, 100, avg(base[(m, "seen")], dishes))
        for f in (5, 10, 25, 50):
            fs = load(root / "nvfew", f"{grp}_p0_f{f}")
            for m in ("A", "Bplus"):
                if (m, "seen") in fs:
                    add(m, f, avg(fs[(m, "seen")], dishes))
        for f in (5, 10, 25, 50, 100):
            ho = load(root / f"nvhead_f{f}", f"{grp}_p0" if f == 100 else f"{grp}_p0_f{f}")
            if ("Ahead", "seen") in ho:
                add("A head-only", f, avg(ho[("Ahead", "seen")], dishes))
        half1 = load(root / "nv", f"{grp}_p0", "pred_half1.csv")
        if ("A", "unseen") in half1:
            for r in calibration({k: v for k, v in base.items() if k[0] == "A"}, dishes, grp, half1):
                if r["method"] == "half1_shift":
                    e = ref["seen"] + r["gap"]
                    rows.append(dict(group=grp, model=f"A + shift from {r['k']} Half-1 scenes", share=np.nan,
                                     cal_pct=e, gap_recovered=(ref["unseen"] - e) / (ref["unseen"] - ref["seen"])))
    df = pd.DataFrame(rows)
    return df.sort_values(["group", "model", "share"]) if len(df) else df


def mlf_control(root, n_boot):
    rng = np.random.default_rng(2)
    models = ["A", "MLF", "MLFgray", "MLFzero"]
    by, pooled = [], []
    for grp in MAIN:
        parts = []
        for p in ("p0", "p1"):
            runs = gather(root, ("nv", "nvmlf", "nvmlfctrl"), f"{grp}_{p}")
            if not complete(runs, models):
                continue
            dishes = common({k: v for k, v in runs.items() if k[0] in models})
            parts.append((p, runs, dishes, plates(runs, dishes)))
        if not parts:
            continue
        df, keep = pooled_gaps(parts, models, n_boot, rng)
        df.insert(0, "group", grp)
        by.append(df)
        for ref in ("A", "MLFgray", "MLFzero"):
            pooled += [r for r in effect_rows(keep, models, ref, {"group": grp})
                       if ref == "A" or r["compare"].endswith("-MLF")]
    return (pd.concat(by, ignore_index=True) if by else pd.DataFrame()), pd.DataFrame(pooled)


def kfold(root, n_boot):
    rng = np.random.default_rng(3)
    models = ["A", "B", "Bplus"]
    by, pooled = [], []
    for grp in MAIN:
        unseen = load(root / "nvkfold", f"{grp}_kfall")
        parts = []
        for k in range(4):
            runs = {key: v for key, v in load(root / "nvkfold", f"{grp}_kf{k}").items() if key[1] == "seen"}
            runs.update({key: v for key, v in unseen.items() if key[1] == "unseen"})
            if not complete(runs, models):
                continue
            seen_ids = set.intersection(*(set(df.index) for m in models for df in runs[(m, "seen")]))
            dishes = sorted(set(common(runs)) & seen_ids)
            parts.append((f"kf{k}", runs, dishes, plates(runs, dishes)))
        if not parts:
            continue
        df, keep = pooled_gaps(parts, models, n_boot, rng)
        df.insert(0, "group", grp)
        by.append(df)
        pooled += effect_rows(keep, models, "A", {"group": grp})
    return (pd.concat(by, ignore_index=True) if by else pd.DataFrame()), pd.DataFrame(pooled)


def claims(t):
    """One row per paper claim, checked on NV with the same rule as on Nutrition5k."""
    rows = []

    def add(claim, group, value, rule, holds):
        rows.append(dict(claim=claim, group=group, value=value, rule=rule, holds=bool(holds)))
    by = t["nv_core_by_partition"]
    for grp, d in (by.groupby("food") if len(by) else []):
        add("1 unseen food is harder", grp, f"A gap {d.gap_A.min():.1f} to {d.gap_A.max():.1f} pts "
            f"({len(d)} partitions)", "gap of A > 0 with 95% CI above 0 in every partition",
            (d.gap_A_lo > 0).all())
    pooled = t["nv_core_pooled"]
    for _, r in (pooled[pooled["pool"] == "all"].iterrows() if len(pooled) else []):
        add("2 depth does not narrow the gap", f"{r['food']} {r['compare']}",
            f"{r.effect:+.1f} [{r.effect_lo:+.1f}, {r.effect_hi:+.1f}]",
            "no CI above 0 (equivalence within +-2 reported separately)", r.effect_lo <= 0)
    h = t["nv_holm"]
    if len(h):
        narrowing = h[h.significant_holm & (h.effect > 0)]
        add("2 depth does not narrow the gap", "all (Holm)", f"{len(narrowing)} of {len(h)} tests narrow it",
            "no Holm-significant positive effect", len(narrowing) == 0)
    ab = t["nv_ablation_mean"]
    for grp, d in (ab[ab.model.isin(["AplusGray", "AplusZero"])].groupby("group") if len(ab) else []):
        v = d["effect_on_gap_cal_pct"].abs().max()
        add("3 not a capacity artefact", grp, f"|effect| of A+gray/A+zero <= {v:.1f}", "within +-2 points", v <= 2)
    dp = t["nv_depth_probe"]
    for _, r in (dp[dp.model == "Bplus"].iterrows() if len(dp) else []):
        add("4 depth is used", f"{r.group} {r.setting}",
            f"B+ {r.cal_pct_real:.1f} -> {r.cal_pct_shuffled:.1f} % with shuffled depth",
            "shuffled depth raises error by > 2 points", r.cal_pct_shuffled - r.cal_pct_real > 2)
    rob = t["nv_robustness"]
    for _, r in (rob[(rob.model == "Bplus") & (rob["pool"] == "all")].iterrows() if len(rob) else []):
        add("4 depth improves accuracy", r.group,
            f"B+ better than A by {r.better_seen:+.1f} seen / {r.better_unseen:+.1f} unseen",
            "B+ better than A in both settings (CI above 0)", r.better_seen_lo > 0 and r.better_unseen_lo > 0)
    orc = t["nv_oracle"]
    for grp, d in (orc[orc.model == "A"].groupby("group") if len(orc) else []):
        add("5 gap is an energy-density error", grp,
            f"gap {d.gap_predicted.mean():.1f} -> {d.gap_true_kcalpg.mean():.1f} (true kcal/g), "
            f"{d.gap_true_mass.mean():.1f} (true mass)",
            "true kcal/g shrinks the gap more than the true mass",
            d.gap_true_kcalpg.mean() < d.gap_true_mass.mean())
    fs = t["nv_fewshot"]
    for grp, d in (fs.groupby("group") if len(fs) else []):
        a25 = d[(d.model == "A") & (d.share == 25)]
        b0 = d[(d.model == "Bplus") & (d.share == 0)]
        a10 = d[(d.model == "A") & (d.share == 10)]
        if len(a25):
            add("6 data closes the gap", grp, f"A with 25% of Half 1 recovers {100 * a25.gap_recovered.iloc[0]:.0f}%",
                "recovers at least half of the gap", a25.gap_recovered.iloc[0] >= 0.5)
        if len(a10) and len(b0):
            add("6 data beats depth", grp, f"A+10%: {a10.cal_pct.iloc[0]:.1f} vs B+ unseen: {b0.cal_pct.iloc[0]:.1f}",
                "A with 10% of Half 1 beats B+ without it", a10.cal_pct.iloc[0] < b0.cal_pct.iloc[0])
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/analysis/nv_replication")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = {}
    t["nv_core_by_partition"], t["nv_core_pooled"] = core_tables(root, a.n_boot)
    t["nv_ablation"], t["nv_ablation_mean"] = ablation(root, a.n_boot)
    t["nv_robustness"] = robustness(root, a.n_boot)
    t["nv_holm"] = holm(t["nv_robustness"])
    t["nv_depth_probe"] = depth_probe(root)
    t["nv_oracle"], t["nv_structured_oracle"] = oracle(root)
    t["nv_fewshot"] = fewshot(root)
    t["nv_mlf_control_by_partition"], t["nv_mlf_control"] = mlf_control(root, a.n_boot)
    t["nv_kfold_by_fold"], t["nv_kfold_pooled"] = kfold(root, a.n_boot)
    t["nv_claims"] = claims(t)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for name, df in t.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name} ==")
        print(df.round(3).to_string(index=False) if len(df) else "(no runs yet)")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
