"""Fonctions utilitaires communes."""
import platform
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUBSET = ROOT / "data" / "subset"
MLX_DIR = ROOT / "models_mlx"


def load_config():
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def default_backend():
    """'mlx' sur Mac Apple Silicon, sinon 'hf' (transformers + bitsandbytes)."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mlx"
    return "hf"


def mlx_precisions():
    # Côté MLX la "précision normale" est celle du modèle d'origine (bf16/fp16).
    return ["fp16", "8bit", "4bit"]


def mlx_model_path(cfg, model_key, precision):
    """Chemin du modèle MLX : modèle HF d'origine pour fp16, dossier converti sinon."""
    if precision == "fp16":
        return cfg["models"][model_key]["hf_id"]
    return str(MLX_DIR / f"{model_key}-{precision}")


def run_module(module, *args):
    """Lance 'python -m module args' dans un processus séparé (mesure mémoire propre)."""
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print(">>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
