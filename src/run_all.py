"""Lance toutes les configurations (2 modèles x 3 précisions x 2 tâches).

Usage : python -m src.run_all [--backend mlx|hf] [--n 50]
Astuce : commence par --n 20 pour vérifier que tout marche, puis lance sans --n.
"""
import argparse

from .utils import default_backend, load_config, run_module


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=default_backend(), choices=["mlx", "hf"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--tasks", nargs="+", default=["caption", "judge"])
    a = ap.parse_args()

    if a.backend == "mlx":
        run_module("src.convert_mlx")
    for model in cfg["models"]:
        for prec in cfg["precisions"]:
            for task in a.tasks:
                args = ["--backend", a.backend, "--model", model,
                        "--precision", prec, "--task", task]
                if a.n:
                    args += ["--n", a.n]
                run_module("src.run_inference", *args)
    run_module("src.evaluate")


if __name__ == "__main__":
    main()
