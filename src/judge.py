"""Option B : le VLM comme juge de légendes.

  python -m src.judge build     -> crée data/subset/judge_set.csv + results/human_scores_template.csv
Le jeu contient, pour chaque image, une BONNE légende (référence) et une MAUVAISE légende
(celle d'une autre image). Les humains notent de 1 à 5 (outil : python demo/rate_app.py).
"""
import random
import sys

import pandas as pd

from .data import load_manifest
from .utils import RESULTS, SUBSET, load_config


def build():
    cfg = load_config()
    rng = random.Random(cfg["seed"])
    df = load_manifest().head(cfg["n_judge_images"])
    n = len(df)
    rows = []
    for i, r in enumerate(df.itertuples()):
        j = rng.choice([k for k in range(n) if k != i])
        rows.append({"image_id": r.image_id, "path": r.path, "caption": r.refs[0], "kind": "good"})
        rows.append({"image_id": r.image_id, "path": r.path,
                     "caption": df.iloc[j].refs[0], "kind": "bad"})
    js = pd.DataFrame(rows).sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)
    js.insert(0, "item_id", range(len(js)))
    js.to_csv(SUBSET / "judge_set.csv", index=False)
    RESULTS.mkdir(exist_ok=True)
    js[["item_id", "path", "caption"]].assign(human_score="").to_csv(
        RESULTS / "human_scores_template.csv", index=False)
    print(f"{len(js)} items -> {SUBSET / 'judge_set.csv'}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build()
    else:
        print(__doc__)
