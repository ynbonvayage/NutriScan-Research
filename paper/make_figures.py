"""Build the paper figures from results/analysis/research/*.csv.

Usage: python3 paper/make_figures.py [--png-dir DIR]
Writes vector PDFs to paper/figs/ (and optional 200-dpi PNG copies).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "analysis" / "research"
OUT = ROOT / "paper" / "figs"

EQUIV = 2.0  # equivalence margin, percentage points
COL_W = 3.5  # IEEE single column, inches
FULL_W = 7.0  # IEEE figure*

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermillion": "#D55E00", "sky": "#56B4E9", "purple": "#CC79A7",
    "yellow": "#F0E442", "black": "#000000", "grey": "#999999",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def label_model(m):
    return str(m).replace("Bplus", "B+")


def save(fig, name, png_dir):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    if png_dir:
        Path(png_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(png_dir) / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# --------------------------------------------------------------------------
# 1. forest plot of depth effect on the calorie gap
# --------------------------------------------------------------------------
def fig_effects(png_dir):
    core = pd.read_csv(DATA / "core_pooled.csv")
    nv = pd.read_csv(DATA / "nv_pooled.csv")
    grp = pd.read_csv(DATA / "groups.csv")
    grp = grp.rename(columns={
        "group": "food", "effect_A-Bplus": "effect",
        "effect_A-Bplus_lo": "effect_lo", "effect_A-Bplus_hi": "effect_hi"})
    grp["compare"] = "A-Bplus"
    # multi-level fusion: pooled over four partitions, from robustness.csv
    rob = pd.read_csv(DATA / "robustness.csv")
    mlf = rob[(rob["dataset"] == "n5k") & (rob["model"] == "MLF")
              & (rob["pool"] == "all")][["food", "effect", "effect_lo",
                                          "effect_hi"]].copy()
    mlf["compare"] = "A-MLF"
    core = pd.concat([core, mlf], ignore_index=True)

    blocks = [
        ("Nutrition5k: core foods", core),
        ("Nutrition5k: extra groups", grp),
        ("NutritionVerse", nv),
    ]
    style = {
        "A-B": dict(color=OI["blue"], marker="s", label="A$-$B (early fusion)"),
        "A-Bplus": dict(color=OI["vermillion"], marker="o",
                        label="A$-$B+ (late fusion)"),
        "A-MLF": dict(color=OI["green"], marker="D",
                      label="A$-$MLF (multi-level fusion)"),
    }
    lo = min(d["effect_lo"].min() for _, d in blocks)
    hi = max(d["effect_hi"].max() for _, d in blocks)
    xlim = (np.floor(lo) - 0.5, np.ceil(hi) + 0.5)

    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.6), sharex=True)
    for ax, (title, d) in zip(axes, blocks):
        foods = list(dict.fromkeys(d["food"]))
        comps = [c for c in ("A-B", "A-Bplus", "A-MLF")
                 if c in set(d["compare"])]
        step = 0.0 if len(comps) == 1 else 0.44 / (len(comps) - 1)
        off = {c: -0.22 * (len(comps) > 1) + i * step
               for i, c in enumerate(comps)}
        ax.axvspan(-EQUIV, EQUIV, color=OI["grey"], alpha=0.18, lw=0, zorder=0)
        ax.axvline(0, color="black", lw=0.6, zorder=1)
        for c in comps:
            s = d[d["compare"] == c].set_index("food").loc[foods]
            y = np.arange(len(foods)) + off[c]
            st = style[c]
            ax.errorbar(s["effect"], y,
                        xerr=[s["effect"] - s["effect_lo"],
                              s["effect_hi"] - s["effect"]],
                        fmt=st["marker"], color=st["color"], ms=3.5,
                        elinewidth=0.9, capsize=1.8, capthick=0.8, zorder=3)
        ax.set_yticks(np.arange(len(foods)))
        ax.set_yticklabels(foods)
        ax.set_ylim(len(foods) - 0.5, -0.5)
        ax.set_xlim(*xlim)
        ax.tick_params(axis="y", length=0)
        ax.text(0.5, 1.02, title, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=8, fontweight="bold")
        ax.set_xlabel("depth effect on gap (pp)")
    handles = [plt.Line2D([], [], color=v["color"], marker=v["marker"], ls="-",
                          ms=3.5, label=v["label"]) for v in style.values()]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=OI["grey"], alpha=0.3,
                                 label=f"$\\pm${EQUIV:g} pp equivalence"))
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    save(fig, "fig_effects", png_dir)


# --------------------------------------------------------------------------
# 2. A's gap per food x partition
# --------------------------------------------------------------------------
def fig_gap_partitions(png_dir):
    d = pd.read_csv(DATA / "core_by_partition.csv")
    foods = list(dict.fromkeys(d["food"]))
    parts = sorted(d["partition"].unique())
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    xs, labels = [], []
    x = 0
    for fi, f in enumerate(foods):
        for p in parts:
            r = d[(d["food"] == f) & (d["partition"] == p)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar(x - 0.13, r["gap_A"],
                        yerr=[[r["gap_A"] - r["gap_A_lo"]],
                              [r["gap_A_hi"] - r["gap_A"]]],
                        fmt="o", color=OI["blue"], ms=3.5, elinewidth=0.9,
                        capsize=1.8)
            ax.errorbar(x + 0.13, r["gap_Bplus"],
                        yerr=[[r["gap_Bplus"] - r["gap_Bplus_lo"]],
                              [r["gap_Bplus_hi"] - r["gap_Bplus"]]],
                        fmt="^", color=OI["vermillion"], ms=3.5,
                        elinewidth=0.9, capsize=1.8, mfc="white")
            xs.append(x)
            labels.append(p)
            x += 1
        if fi < len(foods) - 1:
            ax.axvline(x - 0.5 + 0.25, color=OI["grey"], lw=0.5, ls=":")
            x += 0.5
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    # food names under partition labels
    start = 0
    for f in foods:
        n = (d["food"] == f).sum()
        ax.text(np.mean(xs[start:start + n]), -0.2, f,
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8)
        start += n
    ax.set_ylabel("calorie gap, unseen $-$ seen (pp)")
    ax.set_ylim(bottom=-1)
    ax.legend(handles=[
        plt.Line2D([], [], color=OI["blue"], marker="o", ls="", ms=3.5,
                   label="A (RGB)"),
        plt.Line2D([], [], color=OI["vermillion"], marker="^", ls="", ms=3.5,
                   mfc="white", label="B+ (late fusion)")],
        loc="upper right", ncol=2)
    ax.set_ylim(top=max(d["gap_A_hi"].max(), d["gap_Bplus_hi"].max()) + 4)
    fig.tight_layout()
    save(fig, "fig_gap_partitions", png_dir)


# --------------------------------------------------------------------------
# 3. depth probe: real / shuffled / mean depth
# --------------------------------------------------------------------------
def fig_depth_probe(png_dir):
    d = pd.read_csv(DATA / "depth_probe.csv")
    d = d[(~d["food"].str.startswith("nv-")) & (d["model"] == "Bplus")]
    foods = [f for f in ("fruit", "egg", "chicken") if f in set(d["food"])]
    conds = [("cal_pct_real", "real depth", OI["blue"]),
             ("cal_pct_shuffled", "shuffled depth", OI["orange"]),
             ("cal_pct_mean", "mean depth", OI["grey"])]
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    w = 0.26
    xs, labels = [], []
    x = 0
    for f in foods:
        for s in ("seen", "unseen"):
            r = d[(d["food"] == f) & (d["setting"] == s)]
            if r.empty:
                continue
            r = r.iloc[0]
            for k, (c, lab, col) in enumerate(conds):
                ax.bar(x + (k - 1) * w, r[c], w, color=col,
                       label=lab if not xs else None,
                       hatch="///" if s == "unseen" else None,
                       edgecolor="white", lw=0.4)
            xs.append(x)
            labels.append(s)
            x += 1
        x += 0.4
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    for i, f in enumerate(foods):
        ax.text(np.mean(xs[2 * i:2 * i + 2]), -0.17, f,
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("B+ calorie error (%)")
    ax.set_ylim(0, d[[c for c, _, _ in conds]].to_numpy().max() * 1.3)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03),
              handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig_depth_probe", png_dir)


# --------------------------------------------------------------------------
# 4. oracle / VLM decomposition
# --------------------------------------------------------------------------
def fig_oracle(png_dir):
    d = pd.read_csv(DATA / "vlm.csv")
    foods = ["fruit", "egg", "chicken"]
    methods = [
        ("B+ unseen", "B+ unseen", OI["vermillion"]),
        ("B+ mass x true kcal/g (oracle)", "B+ mass $\\times$ true kcal/g",
         OI["green"]),
        ("B+ mass x VLM kcal/g", "B+ mass $\\times$ VLM kcal/g", OI["sky"]),
        ("VLM direct kcal", "VLM direct kcal", OI["purple"]),
    ]
    piv = d.pivot_table(index="food", columns="method", values="cal_pct")
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    n = len(methods)
    w = 0.8 / n
    x = np.arange(len(foods))
    for k, (m, lab, col) in enumerate(methods):
        ax.bar(x + (k - (n - 1) / 2) * w, piv.loc[foods, m], w, color=col,
               label=lab, edgecolor="white", lw=0.4)
    for i, f in enumerate(foods):
        y = piv.loc[f, "A seen"]
        ax.hlines(y, i - 0.45, i + 0.45, color="black", lw=1.0, ls="--",
                  label="A seen (reference)" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels(foods)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("calorie error on unseen dishes (%)")
    ax.set_ylim(0, piv.loc[foods, [m for m, _, _ in methods]].to_numpy().max()
                * 1.45)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04),
              handlelength=1.3, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "fig_oracle", png_dir)


# --------------------------------------------------------------------------
# 5. few-shot curves
# --------------------------------------------------------------------------
def fig_fewshot(png_dir):
    d = pd.read_csv(DATA / "fewshot.csv")
    print("fewshot models:", list(d["model"].unique()))
    # rows without a share (A + mean-shift calibration from k plates) do not
    # sit on the share axis; they are left out of this figure.
    dropped = d[d["share"].isna()]
    if len(dropped):
        print("fewshot: omitting rows without share:",
              sorted(dropped["model"].unique()))
    d = d.dropna(subset=["share"])
    models = [
        ("A", "A (RGB), full fine-tune", OI["blue"], "o", "-"),
        ("A head-only", "A, head-only fine-tune", OI["sky"], "s", "--"),
        ("Bplus", "B+ (late fusion), full fine-tune", OI["vermillion"], "^",
         "-"),
    ]
    foods = [f for f in ("fruit", "egg", "chicken") if f in set(d["food"])]
    shares = sorted(d["share"].unique())
    pos = {s: i for i, s in enumerate(shares)}
    fig, axes = plt.subplots(1, len(foods), figsize=(COL_W, 2.0), sharey=True)
    for ax, f in zip(axes, foods):
        for m, lab, col, mk, ls in models:
            s = d[(d["food"] == f) & (d["model"] == m)].sort_values("share")
            if s.empty:
                continue
            ax.plot([pos[v] for v in s["share"]], s["cal_pct"], color=col,
                    marker=mk, ms=2.8, ls=ls, lw=0.9, label=lab)
        ax.set_xticks(range(len(shares)))
        ax.set_xticklabels([f"{v:g}" for v in shares], fontsize=6.5)
        ax.set_xlim(-0.3, len(shares) - 0.7)
        ax.text(0.06, 0.05, f, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=8)
    axes[0].set_ylabel("calorie error (%)")
    axes[len(axes) // 2].set_xlabel("share of Half 1 in training (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.0, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.4)
    save(fig, "fig_fewshot", png_dir)


# --------------------------------------------------------------------------
# 6. NutritionVerse few-shot curves
# --------------------------------------------------------------------------
def fig_nv_fewshot(png_dir):
    d = pd.read_csv(DATA / "nv_fewshot.csv")
    models = [("A", "A (RGB)", OI["blue"], "o"),
              ("Bplus", "B+ (late fusion, rendered depth)", OI["vermillion"],
               "^")]
    groups = [g for g in ("fruit", "pork", "sushi", "bread")
              if g in set(d["group"])]
    shares = sorted(d["share"].unique())
    pos = {s: i for i, s in enumerate(shares)}
    fig, axes = plt.subplots(1, len(groups), figsize=(COL_W, 1.9))
    for ax, g in zip(axes, groups):
        for m, lab, col, mk in models:
            s = d[(d["group"] == g) & (d["model"] == m)].sort_values("share")
            ax.plot([pos[v] for v in s["share"]], s["cal_pct"], color=col,
                    marker=mk, ms=2.6, lw=0.9, label=lab)
        ax.set_xticks(range(len(shares)))
        ax.set_xticklabels([f"{v:g}" if v in (0, 10, 50, 100) else ""
                            for v in shares], fontsize=6)
        ax.set_ylim(bottom=0)
        ax.set_title(g, fontsize=8, pad=2)
        ax.tick_params(axis="y", labelsize=6.5)
    axes[0].set_ylabel("calorie error (%)")
    fig.text(0.5, 0.17, "share of Half 1 in training (%)", ha="center",
             fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.0, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.3)
    save(fig, "fig_nv_fewshot", png_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png-dir", default=None,
                    help="also save 200-dpi PNG copies here")
    a = ap.parse_args()
    fig_effects(a.png_dir)
    fig_gap_partitions(a.png_dir)
    fig_depth_probe(a.png_dir)
    fig_oracle(a.png_dir)
    fig_fewshot(a.png_dir)
    fig_nv_fewshot(a.png_dir)


if __name__ == "__main__":
    main()
