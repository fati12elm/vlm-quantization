"""Préparation du sous-ensemble Flickr8k (500 images, 5 légendes chacune).

Usage : python -m src.data [--n 500]
"""
import argparse
import random

import pandas as pd

from .utils import ROOT, SUBSET, load_config

SEP = " ||| "


def prepare_subset(n=500, seed=42, size=512, split="test"):
    from datasets import load_dataset

    ds = load_dataset("jxie/flickr8k", split=split)
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    (SUBSET / "images").mkdir(parents=True, exist_ok=True)

    rows = []
    for k, i in enumerate(idx):
        ex = ds[i]
        img = ex["image"].convert("RGB")
        img.thumbnail((size, size))
        rel = f"images/{k:04d}.jpg"
        img.save(SUBSET / rel, quality=92)
        refs = [ex[f"caption_{j}"] for j in range(5) if f"caption_{j}" in ex]
        rows.append({"image_id": k, "path": rel, "refs": SEP.join(refs)})
    df = pd.DataFrame(rows)
    df.to_csv(SUBSET / "manifest.csv", index=False)
    print(f"{len(df)} images enregistrées dans {SUBSET}")
    return df


def load_manifest():
    df = pd.read_csv(SUBSET / "manifest.csv")
    df["refs"] = df["refs"].apply(lambda s: s.split(SEP))
    return df


if __name__ == "__main__":
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg["n_images"])
    a = ap.parse_args()
    prepare_subset(a.n, cfg["seed"], cfg["image_size"])
