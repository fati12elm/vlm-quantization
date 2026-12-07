"""Option A (extension) : légender un dossier d'images pour entraîner une LoRA.

Usage : python -m src.caption_folder --folder data/mes_images --model smolvlm --precision 4bit
Écrit metadata.csv (file_name, text) dans le dossier, format attendu par les scripts LoRA.
"""
import argparse
from pathlib import Path

import pandas as pd

from .backends import make_backend
from .utils import default_backend, load_config

ap = argparse.ArgumentParser()
ap.add_argument("--folder", required=True)
ap.add_argument("--model", default="smolvlm")
ap.add_argument("--precision", default="4bit")
ap.add_argument("--backend", default=default_backend())
ap.add_argument("--prompt", default="Describe this image in one short, factual sentence.")
a = ap.parse_args()

cfg = load_config()
be = make_backend(a.backend, cfg, a.model, a.precision)
rows = []
for p in sorted(Path(a.folder).glob("*")):
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        rows.append({"file_name": p.name, "text": be.generate(p, a.prompt, cfg["max_tokens"])})
        print(rows[-1])
pd.DataFrame(rows).to_csv(Path(a.folder) / "metadata.csv", index=False)
