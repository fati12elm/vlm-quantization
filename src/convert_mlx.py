"""Convertit les modèles en 8 bits et 4 bits au format MLX (Mac).

Usage : python -m src.convert_mlx
Les modèles convertis sont enregistrés dans models_mlx/ (ignoré par Git).
"""
import subprocess
import sys

from .utils import MLX_DIR, load_config


def convert_all():
    cfg = load_config()
    MLX_DIR.mkdir(exist_ok=True)
    for key, m in cfg["models"].items():
        for prec, bits in (("8bit", 8), ("4bit", 4)):
            out = MLX_DIR / f"{key}-{prec}"
            if out.exists():
                print("déjà converti :", out)
                continue
            cmd = [sys.executable, "-m", "mlx_vlm.convert", "--hf-path", m["hf_id"],
                   "--mlx-path", str(out), "-q", "--q-bits", str(bits)]
            print(">>", " ".join(cmd))
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    convert_all()
