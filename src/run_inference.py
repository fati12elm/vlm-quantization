"""Lance UNE configuration (modèle x précision) sur le sous-ensemble.

Usage :
  python -m src.run_inference --backend mlx --model smolvlm --precision 4bit --task caption
  python -m src.run_inference --backend hf  --model qwen2vl --precision 8bit --task judge

Un processus par configuration : la mémoire de pointe mesurée est ainsi propre.
"""
import argparse
import re
import time

import pandas as pd
from tqdm import tqdm

from .backends import make_backend
from .data import load_manifest
from .utils import RESULTS, SUBSET, default_backend, load_config

JUDGE_PROMPT = (
    'Caption: "{caption}"\n'
    "On a scale from 1 (does not match the image at all) to 5 (describes the image "
    "perfectly), how well does this caption describe the image? "
    "Answer with a single digit."
)


def parse_score(text):
    m = re.search(r"[1-5]", text)
    return int(m.group()) if m else float("nan")


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=default_backend(), choices=["mlx", "hf"])
    ap.add_argument("--model", required=True, choices=list(cfg["models"]))
    ap.add_argument("--precision", required=True, choices=cfg["precisions"])
    ap.add_argument("--task", default="caption", choices=["caption", "judge"])
    ap.add_argument("--n", type=int, default=None, help="limiter le nombre d'images/items")
    a = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    be = make_backend(a.backend, cfg, a.model, a.precision)
    load_s = time.time() - t0

    if a.task == "caption":
        df = load_manifest()
        if a.n:
            df = df.head(a.n)
        items = [(r.image_id, SUBSET / r.path, cfg["caption_prompt"]) for r in df.itertuples()]
        extra = None
    else:
        df = pd.read_csv(SUBSET / "judge_set.csv")
        if a.n:
            df = df.head(a.n)
        items = [(r.item_id, SUBSET / r.path,
                  JUDGE_PROMPT.format(caption=r.caption)) for r in df.itertuples()]
        extra = df

    be.generate(items[0][1], items[0][2], cfg["max_tokens"])  # échauffement (non chronométré)

    rows = []
    for item_id, path, prompt in tqdm(items, desc=f"{a.model}-{a.precision}"):
        t = time.time()
        out = be.generate(path, prompt, 8 if a.task == "judge" else cfg["max_tokens"])
        rows.append({"item_id": item_id, "output": out, "seconds": time.time() - t})
    pred = pd.DataFrame(rows)
    if a.task == "judge":
        pred["score"] = pred["output"].apply(parse_score)
        pred["kind"] = extra["kind"].values[: len(pred)]

    name = f"preds_{a.task}_{a.backend}_{a.model}_{a.precision}.csv"
    pred.to_csv(RESULTS / name, index=False)

    meta = pd.DataFrame([{
        "backend": a.backend, "model": a.model, "precision": a.precision, "task": a.task,
        "n": len(pred), "load_s": round(load_s, 2),
        "s_per_item": round(pred["seconds"].mean(), 3),
        "peak_mem_gb": round(be.peak_memory_gb(), 2),
    }])
    meta_path = RESULTS / "runs_meta.csv"
    meta.to_csv(meta_path, mode="a", header=not meta_path.exists(), index=False)
    print(meta.to_string(index=False))
    print("->", RESULTS / name)


if __name__ == "__main__":
    main()
