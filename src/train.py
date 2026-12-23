"""Train one model in one setting with one seed, then predict the test set.

    python src/train.py --model A --setting unseen --seed 0 \
        --data <.../nutriscan/processed> --out <.../nutriscan/runs>

Run name: <category>_<model>_<setting>_s<seed>. In <out>/<run>/:
  last.pt          checkpoint after every epoch (used to resume)
  best.pt          weights from the epoch with the lowest validation loss
  history.csv      train loss, val loss and val MAE per epoch
  pred_test.csv    test predictions vs. truth in original units (from best.pt)
  pred_val.csv     same for validation
  result.json      settings, best epoch, test/val MAE per label
Re-running the same command resumes from last.pt; a finished run is skipped.

Research additions:
  --tag NAME              run name becomes <split>_<tag>_<setting>_s<seed> (default: the model)
  --label-transform structured   regress log mass, log kcal/g, macros per gram (P1.1)
  --depth-source sensor|height|da   which depth file to read (BplusH -> height, BplusDA -> da)
  --init-from DIR --head-only      start from another run's best.pt and train only the head
  --backbone-lr-mult      learning-rate factor for a fine-tuned DINOv2 backbone (default 0.1)
  --keep-ckpt             keep best.pt (otherwise deleted after predicting, to save space)
Extra outputs:
  pred_half1.csv          predictions on Half 1 of the held-out food (for bias calibration, P0.1)
  pred_test_depthshuf.csv depth models only: each test scan gets another scan's depth (P0.4)
  pred_test_depthmean.csv depth models only: depth replaced by the training mean (P0.4)
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import LABELS, GpuSet, Stats, load_processed, load_split, rows_for
from dataset import LabelTransform
from models import SPECS, backbone_params, build_model, head_module, head_only_state, n_scalar, uses_depth


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(SPECS))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--label-transform", default="direct", choices=["direct", "structured"])
    ap.add_argument("--depth-source", default=None, choices=["sensor", "height", "da"])
    ap.add_argument("--init-from", default=None, help="run folder whose best.pt initialises the model")
    ap.add_argument("--head-only", action="store_true", help="train only the final head")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1)
    ap.add_argument("--keep-ckpt", action="store_true")
    ap.add_argument("--save-features", action="store_true",
                    help="write features.npz: penultimate features of train/val/test/half1 (recognition probe)")
    ap.add_argument("--setting", required=True, choices=["seen", "unseen"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="splits/fruit.json")
    ap.add_argument("--data", required=True, help="folder written by preprocess.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--crop", type=int, default=224)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests only)")
    ap.add_argument("--max-batches", type=int, default=None, help="cap batches per epoch (smoke tests)")
    return ap.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, data, args, amp):
    model.eval()
    out = []
    for x, _, _ in data.batches(args.batch_size, train=False, crop=args.crop):
        with torch.autocast(data.device.type, enabled=amp):
            out.append(model(x).float())
    p = torch.cat(out).cpu().numpy()
    return data.stats.unstandardise(p)                                # back to original units


@torch.no_grad()
def extract_features(model, data, args, amp):
    """Penultimate features (the head's input), one row per scan, as float16 parts."""
    from models import feature_parts
    mod, parts = feature_parts(model)
    got = []
    h = mod.register_forward_hook(lambda m, inp, out: got.append(inp[0].float().cpu()))
    model.eval()
    for x, _, _ in data.batches(args.batch_size, train=False, crop=args.crop):
        with torch.autocast(data.device.type, enabled=amp):
            model(x)
    h.remove()
    f = torch.cat(got).numpy()
    return {k: f[:, sl].astype(np.float16) for k, sl in parts.items()}


def load_weights(model, state):
    """Load a checkpoint; frozen-backbone models store only their head."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    prefix = getattr(model, "frozen_prefix", "")
    bad = [k for k in missing if not (prefix and k.startswith(prefix))] + list(unexpected)
    if bad:
        raise RuntimeError(f"checkpoint does not match the model: {bad[:5]}")


def mae(pred, data):
    return np.abs(pred - data.y_raw).mean(0)


def save_predictions(path, pred, data):
    df = pd.DataFrame({"dish_id": data.dish_ids, "plate_group": data.plate_group})
    for j, k in enumerate(LABELS):
        df[f"{k}_true"] = data.y_raw[:, j]
        df[f"{k}_pred"] = pred[:, j]
    df.to_csv(path, index=False)


def main():
    args = parse_args()
    category = Path(args.split).stem
    run = f"{category}_{args.tag or args.model}_{args.setting}_s{args.seed}"
    if args.depth_source is None:
        args.depth_source = {"BplusH": "height", "BplusDA": "da"}.get(args.model, "sensor")
    out = Path(args.out) / run
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        print(f"{run} already finished; skipping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    set_seed(args.seed)
    print(f"{run} on {device}" + (f" ({torch.cuda.get_device_name()})" if device.type == "cuda" else ""))

    index, rgb, depth = load_processed(args.data, args.depth_source)
    train_ids, val_ids, test_ids = load_split(args.split, args.setting)
    half1_ids = json.loads(Path(args.split).read_text())["sets"]["half1"]
    tr, va, te, h1 = (rows_for(index, ids) for ids in (train_ids, val_ids, test_ids, half1_ids))
    scalars = ["log_volume"] if n_scalar(args.model) else []
    stats = Stats.from_train(index, depth, tr, LabelTransform(args.label_transform), scalars)
    use_d = uses_depth(args.model)
    mk = lambda rows: GpuSet(index, rgb, depth, rows, stats, use_d, device, scalars)
    train, val, test, half1 = mk(tr), mk(va), mk(te), mk(h1)
    print(f"train {len(train)}  val {len(val)}  test {len(test)}  half1 {len(half1)}  depth={use_d}"
          f" ({args.depth_source})  labels={args.label_transform}")

    model = build_model(args.model, n_out=len(LABELS), pretrained=not args.no_pretrained).to(device)
    if args.init_from:                                                 # e.g. the unseen run, for head-only few-shot
        ck0 = torch.load(Path(args.init_from) / "best.pt", map_location=device, weights_only=False)
        load_weights(model, ck0["model"])
        print(f"initialised from {args.init_from}")
    if args.head_only:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in head_module(model).parameters():
            p.requires_grad_(True)
    slow = {id(p) for p in backbone_params(model)}
    groups = [{"params": [p for p in model.parameters() if p.requires_grad and id(p) not in slow]}]
    if slow:
        groups.append({"params": [p for p in model.parameters() if p.requires_grad and id(p) in slow],
                       "lr": args.lr * args.backbone_lr_mult})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    loss_fn = torch.nn.L1Loss()
    gen = torch.Generator().manual_seed(args.seed)

    start, best = 0, float("inf")
    ck = None
    if (out / "last.pt").exists():                                   # resume after a cut-off job
        try:
            ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)  # RNG states must stay on CPU
        except Exception as e:                                       # truncated by a node failure
            print(f"unreadable last.pt ({type(e).__name__}); starting from scratch")
            (out / "last.pt").unlink()
    if ck is not None:
        load_weights(model, ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        gen.set_state(ck["gen"]); torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed at epoch {start}")

    hist_path = out / "history.csv"
    if start == 0:
        with open(hist_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", *[f"val_mae_{k}" for k in LABELS], "lr", "sec"])

    for epoch in range(start, args.epochs):
        t0 = time.time()
        model.train()
        if args.head_only:                                            # keep BatchNorm statistics fixed
            model.eval()
            head_module(model).train()
        total, n = 0.0, 0
        for b, (x, y, _) in enumerate(train.batches(args.batch_size, train=True, crop=args.crop, generator=gen)):
            if args.max_batches and b >= args.max_batches:
                break
            with torch.autocast(device.type, enabled=amp):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y); n += len(y)
        sched.step()

        pv = predict(model, val, args, amp)
        val_loss = float(np.abs(stats.standardise(pv) - val.y.cpu().numpy()).mean())  # same scale as the train loss
        val_mae = mae(pv, val)
        if val_loss < best:
            best = val_loss
            torch.save({"model": head_only_state(model), "epoch": epoch, "val_loss": val_loss}, out / "best.pt.tmp")
            (out / "best.pt.tmp").replace(out / "best.pt")             # atomic: never leave a half-written file
        torch.save({"model": head_only_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "gen": gen.get_state(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "epoch": epoch, "best": best}, out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(out / "last.pt")
        sec = time.time() - t0
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(total / max(n, 1), 5), round(val_loss, 5),
                                    *np.round(val_mae, 3), f"{sched.get_last_lr()[0]:.2e}", round(sec, 1)])
        print(f"epoch {epoch:2d}  train {total / max(n, 1):.4f}  val {val_loss:.4f}  "
              f"val MAE cal {val_mae[0]:.1f} mass {val_mae[1]:.1f}  ({sec:.0f}s)", flush=True)

    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    load_weights(model, ck["model"])
    pt, pv = predict(model, test, args, amp), predict(model, val, args, amp)
    save_predictions(out / "pred_test.csv", pt, test)
    save_predictions(out / "pred_val.csv", pv, val)
    save_predictions(out / "pred_half1.csv", predict(model, half1, args, amp), half1)
    if use_d:                                                         # how much does the model use depth?
        for mode in ("shuffled", "mean"):
            test.set_depth_mode(mode, seed=args.seed)
            save_predictions(out / f"pred_test_depth{mode[:4]}.csv", predict(model, test, args, amp), test)
        test.set_depth_mode("real")
    if args.save_features:                                            # recognition probe input
        arrays = {}
        for name, ds in (("train", train), ("val", val), ("test", test), ("half1", half1)):
            arrays[f"{name}_ids"] = np.asarray(ds.dish_ids)
            for part, f in extract_features(model, ds, args, amp).items():
                arrays[f"{name}_{part}"] = f
        np.savez_compressed(out / "features.npz", **arrays)
    result = {
        "run": run, "args": vars(args), "best_epoch": ck["epoch"], "best_val_loss": ck["val_loss"],
        "model": args.model, "tag": args.tag or args.model, "split": args.split, "setting": args.setting,
        "seed": args.seed,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "test_mae": dict(zip(LABELS, mae(pt, test).round(3).tolist())),
        "val_mae": dict(zip(LABELS, mae(pv, val).round(3).tolist())),
        "stats": stats.to_dict(),
    }
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "last.pt").unlink(missing_ok=True)                        # free space
    if not args.keep_ckpt:
        (out / "best.pt").unlink(missing_ok=True)
    print(json.dumps(result["test_mae"]))


if __name__ == "__main__":
    main()
