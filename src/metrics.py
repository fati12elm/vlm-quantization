"""Métriques de légendage (BLEU-4, ROUGE-L, CIDEr) et corrélation."""
import re

import numpy as np
from scipy.stats import spearmanr


def _norm(s):
    return " ".join(re.findall(r"[a-z0-9']+", str(s).lower()))


def caption_metrics(preds, refs):
    """preds : liste de str ; refs : liste de listes de str (même ordre)."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    res = {i: [_norm(p)] for i, p in enumerate(preds)}
    gts = {i: [_norm(r) for r in rs] for i, rs in enumerate(refs)}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    rouge, _ = Rouge().compute_score(gts, res)
    cider, _ = Cider().compute_score(gts, res)
    return {"BLEU-4": bleu[3], "ROUGE-L": rouge, "CIDEr": cider}


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3:
        return float("nan")
    return spearmanr(a[ok], b[ok]).correlation
