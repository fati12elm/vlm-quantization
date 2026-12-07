#!/usr/bin/env bash
# Installation sur Mac (Apple Silicon). Usage : bash scripts/setup_mac.sh
set -e
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install pycocoevalcap --no-deps
python -m ipykernel install --user --name vlm-quantization
echo "OK. Active l'environnement avec : source .venv/bin/activate"
