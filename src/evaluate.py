"""Calcule les tableaux de résultats à partir de results/preds_*.csv.

Usage : python -m src.evaluate
Sorties : results/summary_caption.csv, results/summary_judge.csv
"""
import glob

import pandas as pd

from .data import load_manifest
from .metrics import caption_metrics, spearman
from .utils import RESULTS


def _meta():
    p = RESULTS / "runs_meta.csv"
    if not p.exists():
        return pd.DataFrame()
    m = pd.read_csv(p)
    return m.drop_duplicates(["backend", "model", "precision", "task"], keep="last")


def human_scores():
    files = glob.glob(str(RESULTS / "human_scores*.csv"))
    files = [f for f in files if not f.endswith("template.csv")]
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files])
    df["human_score"] = pd.to_numeric(df["human_score"], errors="coerce")
    return df.groupby("item_id")["human_score"].mean()


def parse_name(path):
    # preds_{task}_{backend}_{model}_{precision}.csv
    parts = path.split("/")[-1][:-4].split("_")
    return parts[1], parts[2], parts[3], parts[4]


def eval_caption():
    man = load_manifest()
    meta = _meta()
    rows = []
    for f in sorted(glob.glob(str(RESULTS / "preds_caption_*.csv"))):
        _, backend, model, prec = parse_name(f)
        p = pd.read_csv(f)
        refs = [man.loc[man.image_id == i, "refs"].iloc[0] for i in p["item_id"]]
        row = {"backend": backend, "model": model, "precision": prec, "n": len(p)}
        row.update({k: round(v, 4) for k, v in
                    caption_metrics(p["output"].fillna("").tolist(), refs).items()})
        if not meta.empty:
            m = meta[(meta.backend == backend) & (meta.model == model)
                     & (meta.precision == prec) & (meta.task == "caption")]
            if len(m):
                row.update({"s_per_item": m.s_per_item.iloc[0],
                            "peak_mem_gb": m.peak_mem_gb.iloc[0]})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "summary_caption.csv", index=False)
    return out


def eval_judge():
    hs = human_scores()
    rows = []
    for f in sorted(glob.glob(str(RESULTS / "preds_judge_*.csv"))):
        _, backend, model, prec = parse_name(f)
        p = pd.read_csv(f)
        good = p[p.kind == "good"].score.mean()
        bad = p[p.kind == "bad"].score.mean()
        row = {"backend": backend, "model": model, "precision": prec,
               "score_moyen_bonne": round(good, 2), "score_moyen_mauvaise": round(bad, 2),
               "ecart": round(good - bad, 2),
               "parse_ok": round(p.score.notna().mean(), 3)}
        if hs is not None:
            h = hs.reindex(p["item_id"]).values
            row["spearman_humains"] = round(spearman(p["score"].values, h), 3)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "summary_judge.csv", index=False)
    return out


if __name__ == "__main__":
    c = eval_caption()
    print("\n=== Légendage ===\n", c.to_string(index=False) if len(c) else "(aucun résultat)")
    j = eval_judge()
    print("\n=== VLM juge (option B) ===\n", j.to_string(index=False) if len(j) else "(aucun résultat)")
