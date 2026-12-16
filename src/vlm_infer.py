"""Ask a vision-language model about every overhead photo (P2.1, P2.2). GPU.

Model: Qwen2.5-VL-7B-Instruct (open weights, runs on the cluster; no image leaves it).
It was never trained on our splits, so it is "open vocabulary" with respect to every
held-out food.

Two prompts per scan:
  ingredients  pick the foods on the plate from the Nutrition5k ingredient list and give
               each one's share of the plate's mass  -> kcal/g = sum share x kcal/g (lookup)
  direct       estimate mass, calories, fat, carbs, protein and calories per gram directly

Writes one JSON line per (scan, prompt) to <out>/vlm_<task>.jsonl. Resumable: scans
already in the file are skipped. Shard the scans over a job array with --shard k/n.

    python src/vlm_infer.py --data <.../processed> --raw <.../raw> --out <dir> --shard 0/4
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
SKIP = {"deprecated", "plate only", "water", "salt", "pepper"}


def vocabulary(meta="meta/dish_ingredients.csv"):
    ing = pd.read_csv(meta)
    names = sorted(set(ing.name.dropna().astype(str).str.strip()) - SKIP - {""})
    return names


def prompts(vocab):
    return {
        "ingredients": (
            "This is an overhead photo of a cafeteria plate or bowl. Identify every food on it. "
            "Use only names from this list: " + "; ".join(vocab) + ". "
            "For each food, estimate its share of the total food mass (shares sum to 1). "
            'Answer with JSON only, like {"items": [{"name": "white rice", "mass_share": 0.6}, '
            '{"name": "broccoli", "mass_share": 0.4}]}.'),
        "direct": (
            "This is an overhead photo of a cafeteria plate or bowl, taken about 36 cm above the table. "
            "Estimate the food on it (not the plate). "
            'Answer with JSON only: {"mass_g": number, "kcal": number, "fat_g": number, "carb_g": number, '
            '"protein_g": number, "kcal_per_g": number}.'),
    }


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def load_image(dish, raw, rgb, row):
    p = Path(raw) / dish / "rgb.png" if raw else None
    if p is not None and p.exists():
        return Image.open(p).convert("RGB")
    return Image.fromarray(np.asarray(rgb[row]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--raw", default=None, help="folder with <dish>/rgb.png at full resolution")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--tasks", nargs="+", default=["ingredients", "direct"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    k, n = map(int, args.shard.split("/"))
    index = pd.read_csv(Path(args.data) / "index.csv")
    rgb = np.load(Path(args.data) / "rgb.npy", mmap_mode="r")
    rows = [r for r in range(len(index)) if r % n == k][: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto").eval()
    proc = AutoProcessor.from_pretrained(MODEL, min_pixels=256 * 28 * 28, max_pixels=640 * 28 * 28)
    P = prompts(vocabulary())

    for task in args.tasks:
        path = out / f"vlm_{task}_shard{k}of{n}.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(l)["dish_id"] for l in path.read_text().splitlines() if l.strip()}
        with open(path, "a") as f:
            for i, r in enumerate(rows):
                dish = index.dish_id[r]
                if dish in done:
                    continue
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": P[task]}]}]
                text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = proc(text=[text], images=[load_image(dish, args.raw, rgb, r)], return_tensors="pt").to(model.device)
                with torch.no_grad():
                    gen = model.generate(**inp, max_new_tokens=300, do_sample=False)
                answer = proc.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
                f.write(json.dumps({"dish_id": dish, "task": task, "answer": answer,
                                    "parsed": parse_json(answer)}) + "\n")
                f.flush()
                if i % 50 == 0:
                    print(f"{task} {i}/{len(rows)} {dish}: {answer[:120]!r}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
