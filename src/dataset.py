"""Data loading for the seen / unseen experiments.

The whole preprocessed dataset is small (~1.1 GB for all 3,260 scans, less for
one split), so each set is kept as tensors on the GPU and batched there. No
DataLoader workers: that keeps CPU RAM low (courses-gpu caps it at 12 GB) and
the GPU busy (IdleBot cancels jobs with low GPU use).

Inputs per sample
  A      RGB                 -> 3 channels
  B, B+  RGB + sensor depth  -> 3 + 1 channels
RGB uses ImageNet mean/std. Depth (metres) is standardised with ONE global
mean/std from the training set, so absolute distance (the depth camera's
advantage) is kept. Labels are standardised per column with training-set stats.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LABELS = ["cal", "mass", "fat", "carb", "protein"]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


DEPTH_FILES = {"sensor": "depth.npy",     # preprocess.py, camera distance in 0.1 mm
               "height": "height.npy",    # make_depth_variants.py, height above the table, 0.1 mm
               "da": "da.npy"}            # make_da_depth.py, Depth Anything V2, per-image 0..1 x 10000


def load_processed(data_dir, depth_source="sensor"):
    d = Path(data_dir)
    index = pd.read_csv(d / "index.csv")
    rgb = np.load(d / "rgb.npy", mmap_mode="r")
    depth = np.load(d / DEPTH_FILES[depth_source], mmap_mode="r")
    if depth_source == "height":                       # per-scan volume from the height map
        vol = pd.read_csv(d / "volume.csv").set_index("dish_id").volume_ml
        index["log_volume"] = np.log1p(index.dish_id.map(vol).fillna(0).clip(lower=0).to_numpy())
    return index, rgb, depth


class LabelTransform:
    """What the network regresses.

    direct      the 5 labels as they are (course project)
    structured  log mass, log kcal/g, and fat/carb/protein per gram (P1.1); the
                5 labels are rebuilt as mass, mass*kcal/g, mass*fat/g, ...
    """

    def __init__(self, kind="direct"):
        assert kind in ("direct", "structured")
        self.kind = kind

    def forward(self, y):                              # [N, 5] in LABELS order -> regression targets
        if self.kind == "direct":
            return y
        cal, mass = y[:, 0], np.maximum(y[:, 1], 1e-3)
        return np.stack([np.log(mass), np.log(np.maximum(cal, 1e-3) / mass),
                         y[:, 2] / mass, y[:, 3] / mass, y[:, 4] / mass], 1).astype(np.float32)

    def inverse(self, t):                              # regression outputs -> 5 labels
        if self.kind == "direct":
            return t
        mass = np.exp(np.clip(t[:, 0], -5, 9))
        cal = mass * np.exp(np.clip(t[:, 1], -6, 3))
        per_g = np.clip(t[:, 2:5], 0, None)
        return np.concatenate([cal[:, None], mass[:, None], mass[:, None] * per_g], 1).astype(np.float32)


def rows_for(index, dish_ids):
    pos = dict(zip(index.dish_id, index.row))
    missing = [d for d in dish_ids if d not in pos]
    if missing:
        raise KeyError(f"{len(missing)} split dishes not in processed data, e.g. {missing[:3]}")
    return np.array([pos[d] for d in dish_ids])


class Stats:
    """Normalisation constants, always computed on the training set only."""

    def __init__(self, label_mean, label_std, depth_mean, depth_std, transform=None,
                 scalar_mean=None, scalar_std=None):
        self.label_mean = np.asarray(label_mean, dtype=np.float32)    # of the regression targets
        self.label_std = np.asarray(label_std, dtype=np.float32)
        self.depth_mean = float(depth_mean)
        self.depth_std = float(depth_std)
        self.transform = transform or LabelTransform("direct")
        self.scalar_mean = scalar_mean
        self.scalar_std = scalar_std

    @classmethod
    def from_train(cls, index, depth, rows, transform=None, scalars=()):
        transform = transform or LabelTransform("direct")
        y = transform.forward(index.loc[rows, LABELS].to_numpy(np.float32))
        dm = depth[np.sort(rows)].astype(np.float32) / 10000.0
        sm = ss = None
        if scalars:
            v = index.loc[rows, list(scalars)].to_numpy(np.float32)
            sm, ss = v.mean(0), v.std(0) + 1e-6
        return cls(y.mean(0), y.std(0), dm.mean(), dm.std(), transform, sm, ss)

    def standardise(self, y_raw):
        """5 labels in original units -> standardised regression targets."""
        return (self.transform.forward(y_raw) - self.label_mean) / self.label_std

    def unstandardise(self, z):
        """Network outputs -> 5 labels in original units."""
        return self.transform.inverse(z * self.label_std + self.label_mean)

    def to_dict(self):
        return {"label_mean": self.label_mean.tolist(), "label_std": self.label_std.tolist(),
                "depth_mean": self.depth_mean, "depth_std": self.depth_std, "labels": LABELS,
                "label_transform": self.transform.kind,
                "scalar_mean": None if self.scalar_mean is None else self.scalar_mean.tolist(),
                "scalar_std": None if self.scalar_std is None else self.scalar_std.tolist()}


class GpuSet:
    """One split held on the device; yields normalised, augmented batches."""

    def __init__(self, index, rgb, depth, rows, stats, use_depth, device, scalars=()):
        order = np.argsort(rows)                       # sorted reads are faster on a memmap
        rows = rows[order]
        self.dish_ids = index.loc[rows, "dish_id"].tolist()
        self.plate_group = index.loc[rows, "plate_group"].to_numpy()
        self.y_raw = index.loc[rows, LABELS].to_numpy(np.float32)
        y = stats.standardise(self.y_raw)
        self.y = torch.from_numpy(y.astype(np.float32)).to(device)
        self.scalars = None
        if scalars:                                    # standardised, one value per scan
            v = (index.loc[rows, list(scalars)].to_numpy(np.float32) - stats.scalar_mean) / stats.scalar_std
            self.scalars = torch.from_numpy(v.astype(np.float32)).to(device)
        self.depth_mode = "real"                       # "real", "shuffled" or "mean" (test-time probes)
        self.depth_perm = None
        self.rgb = torch.from_numpy(np.ascontiguousarray(rgb[rows])).to(device)       # N,H,W,3 uint8
        self.use_depth = use_depth
        self.depth = (torch.from_numpy(np.ascontiguousarray(depth[rows]).astype(np.int32))
                      .to(device) if use_depth else None)                                # N,H,W
        self.stats = stats
        self.device = device

    def __len__(self):
        return len(self.dish_ids)

    def _inputs(self, idx, train, crop):
        x = self.rgb[idx].permute(0, 3, 1, 2).float() / 255.0                      # B,3,H,W
        if train:                                                                  # colour jitter, RGB only
            b = x.shape[0]
            bright = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4
            contrast = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - mean) * contrast + mean) * bright
            x = x.clamp(0, 1)
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        if self.use_depth:
            src = idx if self.depth_perm is None or self.depth_mode != "shuffled" else self.depth_perm[idx]
            d = self.depth[src].float().unsqueeze(1) / 10000.0
            d = (d - self.stats.depth_mean) / self.stats.depth_std
            if self.depth_mode == "mean":                                          # no depth information
                d = torch.zeros_like(d)
            x = torch.cat([x, d], dim=1)                                           # B,4,H,W
        if self.scalars is not None:                                               # constant extra channels
            s = self.scalars[idx][:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
            if self.use_depth and self.depth_mode == "mean":
                s = torch.zeros_like(s)
            elif self.use_depth and self.depth_mode == "shuffled":
                s = self.scalars[self.depth_perm[idx]][:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
            x = torch.cat([x, s], dim=1)
        return _geometry(x, train, crop)

    def set_depth_mode(self, mode, seed=0):
        """Test-time probes for depth models: real depth, depth of another random test
        scan (shuffled), or the training mean everywhere (mean)."""
        self.depth_mode = mode
        if mode == "shuffled":
            g = torch.Generator().manual_seed(seed)
            self.depth_perm = torch.randperm(len(self), generator=g).to(self.device)

    def batches(self, batch_size, train, crop, generator=None):
        n = len(self)
        order = (torch.randperm(n, generator=generator).to(self.device) if train
                 else torch.arange(n, device=self.device))
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            yield self._inputs(idx, train, crop), self.y[idx], idx


def _geometry(x, train, crop):
    """Same geometric transform for every channel (RGB and depth stay aligned)."""
    _, _, h, w = x.shape
    if not train:
        t, l = (h - crop) // 2, (w - crop) // 2
        return x[:, :, t:t + crop, l:l + crop]
    t = int(torch.randint(0, h - crop + 1, (1,)))
    l = int(torch.randint(0, w - crop + 1, (1,)))
    x = x[:, :, t:t + crop, l:l + crop]
    b = x.shape[0]
    flip_h = torch.rand(b, device=x.device) < 0.5
    flip_v = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip_h.view(b, 1, 1, 1), x.flip(3), x)
    x = torch.where(flip_v.view(b, 1, 1, 1), x.flip(2), x)
    k = torch.randint(0, 4, (b,), device=x.device)          # overhead view: any 90-degree turn is valid
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, dims=(2, 3))
    return out


def load_split(path, setting):
    """Return dish_id lists (train, val, test) for 'seen' or 'unseen'."""
    sets = json.loads(Path(path).read_text())["sets"]
    return sets[f"train_{setting}"], sets["val"], sets["test"]
