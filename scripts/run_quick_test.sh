#!/usr/bin/env bash
# Test rapide de bout en bout sur 20 images (à lancer avant les vrais runs).
set -e
python -m src.data --n 100
python -m src.judge build
python -m src.run_all --n 20
