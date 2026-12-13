"""NutritionVerse-Synth preprocessing. Reads the Kaggle zips directly (no unzip, so a pack
needs its own size on disk once, not twice) and writes one small file per scene.

  labels : scene labels from metadata/<scene>/<n>_metadata.json + NutritionVerse-3D
           individual-model-metadata.csv  ->  OUT/labels.csv
  depth  : depth zip  -> OUT/depth/scene_XXXX.npy  float16 [V, S, S]  (raw units, see info)
  rgb    : images zip -> OUT/rgb/scene_XXXX.npy    uint8   [V, S, S, 3] (only scenes with depth)

Views are stored in viewport order 1..12; missing views are dropped and listed in views.csv.
"""
import argparse
import io
import json
import re
import zipfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

NAME = re.compile(r"(scene_\d+)/\d+_viewport_(\d+)\.(npy|png)$")
LABELS = ["cal", "mass", "fat", "carb", "protein"]


def labels(meta_dir, model_csv, out):
    models = pd.read_csv(model_csv).dropna(subset=["id"])
    models["id"] = models["id"].astype(int)
    m = models.set_index("id")
    rows = []
    for scene_dir in sorted(Path(meta_dir).glob("scene_*")):
        files = list(scene_dir.glob("*_metadata.json"))
        if not files:
            continue
        meta = json.load(open(files[0]))
        tot = dict.fromkeys(LABELS, 0.0)
        per_class = defaultdict(float)
        items = []
        for key, v in meta.items():
            mm = re.match(r"id_(\d+)_", v.get("model_label", ""))
            if not mm:
                continue                                  # plate, UNLABELLED
            r = m.loc[int(mm.group(1))]
            g = float(r["food_weight_g"])
            tot["mass"] += g
            tot["cal"] += float(r["calories (kCal)"])
            tot["fat"] += float(r["fat (g)"])
            tot["carb"] += float(r["carbohydrates (g)"])
            tot["protein"] += float(r["protein (g)"])
            per_class[v["class"]] += g
            items.append(int(mm.group(1)))
        if not items:
            continue
        row = {"scene": scene_dir.name, **tot, "n_items": len(items),
               "items": " ".join(map(str, sorted(items)))}
        row.update({f"g_{c}": g for c, g in per_class.items()})
        rows.append(row)
    df = pd.DataFrame(rows).fillna(0.0)
    gcols = [c for c in df.columns if c.startswith("g_")]
    for c in gcols:
        df["frac_" + c[2:]] = df[c] / df["mass"]
    df.to_csv(out / "labels.csv", index=False)
    print(f"labels: {len(df)} scenes, {len(gcols)} classes, "
          f"kcal median {df.cal.median():.0f}, mass median {df.mass.median():.0f} g")


def _group(zpath, ext):
    groups = defaultdict(dict)
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            mm = NAME.search(n)
            if mm and mm.group(3) == ext:
                groups[mm.group(1)][int(mm.group(2))] = n
    return groups


def _depth_scene(job):
    zpath, scene, names, size, out = job
    vs, arrs = [], []
    with zipfile.ZipFile(zpath) as z:
        for v in sorted(names):
            a = np.load(io.BytesIO(z.read(names[v]))).astype(np.float32)
            a = np.squeeze(a)
            fin = np.isfinite(a)
            if not fin.any():
                continue
            a[~fin] = a[fin].max()
            a = np.asarray(Image.fromarray(a).resize((size, size), Image.BOX))
            vs.append(v)
            arrs.append(a)
    if not arrs:
        return scene, [], None
    st = np.stack(arrs)
    np.save(out / "depth" / f"{scene}.npy", st.astype(np.float16))
    return scene, vs, (float(st.min()), float(np.median(st)), float(st.max()))


def _rgb_scene(job):
    zpath, scene, names, size, out = job
    vs, arrs = [], []
    with zipfile.ZipFile(zpath) as z:
        for v in sorted(names):
            img = Image.open(io.BytesIO(z.read(names[v]))).convert("RGB")
            arrs.append(np.asarray(img.resize((size, size), Image.BILINEAR)))
            vs.append(v)
    np.save(out / "rgb" / f"{scene}.npy", np.stack(arrs))
    return scene, vs, None


def convert(kind, zpath, out, size, workers, limit):
    (out / kind).mkdir(parents=True, exist_ok=True)
    groups = _group(zpath, "npy" if kind == "depth" else "png")
    scenes = sorted(groups)
    if kind == "rgb":                                      # only scenes that have depth
        have = {p.stem for p in (out / "depth").glob("scene_*.npy")}
        scenes = [s for s in scenes if s in have]
    scenes = [s for s in scenes if not (out / kind / f"{s}.npy").exists()][:limit]
    print(f"{kind}: {len(groups)} scenes in {Path(zpath).name}, {len(scenes)} to do", flush=True)
    jobs = [(zpath, s, groups[s], size, out) for s in scenes]
    recs, stats = [], []
    fn = _depth_scene if kind == "depth" else _rgb_scene
    with Pool(workers) as pool:
        for k, (s, vs, st) in enumerate(pool.imap_unordered(fn, jobs, chunksize=4), 1):
            recs.append({"scene": s, "kind": kind, "views": " ".join(map(str, vs)),
                         "pack": Path(zpath).name})
            if st:
                stats.append(st)
            if k % 100 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}", flush=True)
    vfile = out / "views.csv"
    new = pd.DataFrame(recs)
    if vfile.exists():
        new = pd.concat([pd.read_csv(vfile), new], ignore_index=True)
    new.to_csv(vfile, index=False)
    if stats:
        s = np.array(stats)
        info = {"pack": Path(zpath).name, "depth_min": float(s[:, 0].min()),
                "depth_median": float(np.median(s[:, 1])), "depth_max": float(s[:, 2].max())}
        print(json.dumps(info))
        with open(out / "depth_info.jsonl", "a") as f:
            f.write(json.dumps(info) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["labels", "depth", "rgb"])
    ap.add_argument("--zip")
    ap.add_argument("--meta")
    ap.add_argument("--models")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.kind == "labels":
        labels(a.meta, a.models, out)
    else:
        convert(a.kind, a.zip, out, a.size, a.workers, a.limit)


if __name__ == "__main__":
    main()
