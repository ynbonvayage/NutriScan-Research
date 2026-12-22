"""Height map and volume from the sensor depth (P1.2). CPU only.

For every scan in <data>/depth.npy (camera distance, 0.1 mm units, 256x256):
  1. fit the table plane with RANSAC on the farthest 40% of valid pixels (depth as a
     linear function of pixel position): the table is the farthest large surface;
  2. height = plane - depth, clipped to 0..25 cm. This removes differences in camera
     height and tilt between scans. Plate, bowl and the scale under them are included:
     fitting the plate surface instead failed (the centre of the frame is often food or
     a wooden board), and a hand-made food volume did not track mass across plates
     (see RESEARCH_PLAN.md, P1.2 notes), so the network gets the full height map;
  3. volume = sum over pixels with height > 5 mm of height x pixel footprint,
     footprint = (Z / f)^2 with f the focal length after the 480 -> 256 resize.

The focal length is an assumption (RealSense D415-class, ~615 px at 640x480); a wrong
value scales every volume by the same factor, which standardisation removes.

Writes <data>/height.npy (uint16, 0.1 mm) and <data>/volume.csv (dish_id, volume_ml,
plane_inlier_frac).

    python src/make_depth_variants.py --data <.../processed>

Other datasets (NutritionVerse-Synth, branch nv-replication): the defaults are for the
Nutrition5k rig. --min-depth/--max-depth set the depth range (metres) searched for the
table, --max-height the clip, and --focal-px the focal length at 256x256. --auto-range
uses every finite, positive depth for the table fit instead of a fixed range.

    python src/make_depth_variants.py --data $OUT/nv_train --auto-range --max-height 0.5
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

F_PX = 615.0 * 256 / 480          # focal length in pixels at 256x256
MIN_H = 0.005                     # 5 mm: above this a pixel counts as food/plate
MAX_H = 0.25


RANGE = (0.1, 0.5)                # depth range (m) searched for the table; --min/--max-depth


def table_plane(d, rng, iters=200, tol=0.004, n=4000):
    """RANSAC plane z = a*u + b*v + c on (u, v, depth in metres)."""
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    ok = (d > RANGE[0]) & (d < RANGE[1]) & np.isfinite(d)
    ok &= d >= np.percentile(d[ok], 60) if ok.sum() > 100 else ok
    pts = np.stack([u[ok], v[ok], d[ok]], 1).astype(np.float64)
    if len(pts) < 100:
        return np.full_like(d, np.median(d)), 0.0
    sub = pts[rng.choice(len(pts), min(n, len(pts)), replace=False)]
    A = np.c_[sub[:, :2], np.ones(len(sub))]
    trip = np.stack([rng.choice(len(sub), 3, replace=False) for _ in range(iters)])   # all hypotheses at once
    M, z = A[trip], sub[trip, 2]                                                      # iters,3,3 / iters,3
    good = np.abs(np.linalg.det(M)) > 1e-9
    coefs = np.linalg.solve(M[good], z[good][..., None])[..., 0]                      # k,3
    inl = np.abs(coefs @ A.T - sub[:, 2]) < tol                                       # k,n
    best = inl[inl.sum(1).argmax()]
    best_in = best.sum()
    coef, *_ = np.linalg.lstsq(A[best], sub[best, 2], rcond=None)      # refit on inliers
    plane = coef[0] * u + coef[1] * v + coef[2]
    return plane, best_in / len(sub)


def one(args):
    i, d_raw = args
    rng = np.random.default_rng(i)
    d = d_raw.astype(np.float64) / 10000.0
    plane, frac = table_plane(d, rng)
    hgt = np.clip(plane - d, 0, MAX_H)
    food = hgt > MIN_H
    vol_ml = float((hgt[food] * (d[food] / F_PX) ** 2).sum() * 1e6)
    return np.round(hgt * 10000).astype(np.uint16), vol_ml, float(frac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-depth", type=float, default=0.1)
    ap.add_argument("--max-depth", type=float, default=0.5)
    ap.add_argument("--max-height", type=float, default=0.25)
    ap.add_argument("--focal-px", type=float, default=615.0 * 256 / 480)
    ap.add_argument("--auto-range", action="store_true", help="table fit on every positive depth")
    args = ap.parse_args()
    global RANGE, MAX_H, F_PX                   # module constants; Pool workers inherit them on fork
    RANGE = (1e-6, np.inf) if args.auto_range else (args.min_depth, args.max_depth)
    MAX_H, F_PX = args.max_height, args.focal_px
    d = Path(args.data)
    index = pd.read_csv(d / "index.csv")
    depth = np.load(d / "depth.npy", mmap_mode="r")
    n = len(index) if args.limit is None else args.limit
    out = np.zeros((len(index),) + depth.shape[1:], np.uint16)
    vols, fracs = np.zeros(len(index)), np.zeros(len(index))
    jobs = ((i, np.asarray(depth[i])) for i in range(n))
    pool = Pool(args.workers) if args.workers > 1 else None
    results = pool.imap(one, jobs, chunksize=16) if pool else map(one, jobs)
    for i, (h, v, f) in enumerate(results):
        out[i], vols[i], fracs[i] = h, v, f
        if i % 500 == 0:
            print(f"{i}/{n}  volume {v:.0f} ml  plane inliers {f:.2f}", flush=True)
    if pool:
        pool.close()
    np.save(d / "height.npy", out)
    pd.DataFrame({"dish_id": index.dish_id, "volume_ml": vols.round(2), "plane_inlier_frac": fracs.round(3)}
                 ).to_csv(d / "volume.csv", index=False)
    r = np.corrcoef(np.log1p(vols[:n]), np.log(index["mass"].to_numpy()[:n].clip(1)))[0, 1] if "mass" in index else np.nan
    print(f"saved height.npy and volume.csv; corr(log volume, log mass) = {r:.3f}")


if __name__ == "__main__":
    main()
