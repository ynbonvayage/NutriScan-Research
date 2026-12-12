"""Depth estimated from the photo with Depth Anything V2 (P2.3, the skipped RQ3). GPU.

Reads <data>/rgb.npy (256x256), predicts relative inverse depth with
depth-anything/Depth-Anything-V2-Base-hf, resizes it to 256x256 and stores a
depth-like map per scan: 1 - (disparity scaled to 0..1 within the image), times 10000,
as uint16 in <data>/da.npy. Monocular depth has no metric scale, so this per-image
normalisation is what a phone app without a depth sensor would have.

Needs the vlm environment (transformers). Run on a GPU node:
    python src/make_da_depth.py --data <.../processed>
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL = "depth-anything/Depth-Anything-V2-Base-hf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    d = Path(args.data)
    rgb = np.load(d / "rgb.npy", mmap_mode="r")
    n = len(rgb) if args.limit is None else args.limit
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL).to(dev).eval()
    out = np.zeros((len(rgb),) + rgb.shape[1:3], np.uint16)
    for s in range(0, n, args.batch_size):
        imgs = [Image.fromarray(np.asarray(rgb[i])) for i in range(s, min(n, s + args.batch_size))]
        inp = proc(images=imgs, return_tensors="pt").to(dev)
        with torch.no_grad():
            disp = model(**inp).predicted_depth                       # B,h,w  relative inverse depth
        disp = F.interpolate(disp[:, None], size=rgb.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
        lo = disp.amin(dim=(1, 2), keepdim=True)
        hi = disp.amax(dim=(1, 2), keepdim=True)
        depth_like = 1 - (disp - lo) / (hi - lo + 1e-6)                # far = 1, near = 0
        out[s:s + len(imgs)] = (depth_like * 10000).round().cpu().numpy().astype(np.uint16)
        if s % (20 * args.batch_size) == 0:
            print(f"{s}/{n}", flush=True)
    np.save(d / "da.npy", out)
    print(f"saved {d / 'da.npy'}")


if __name__ == "__main__":
    main()
