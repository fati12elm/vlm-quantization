"""Outil de notation humaine (option B) : chaque membre note les légendes de 1 à 5.

Lancer :  python demo/rate_app.py --name alice
Écrit results/human_scores_alice.csv (une ligne par item noté). Faire noter 100 à 200 items
par au moins 2 personnes, puis relancer `python -m src.evaluate` pour la corrélation.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils import RESULTS, SUBSET  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
a = ap.parse_args()

js = pd.read_csv(SUBSET / "judge_set.csv")
out_path = RESULTS / f"human_scores_{a.name}.csv"
done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame(columns=["item_id", "human_score"])
state = {"i": len(done)}


def show():
    if state["i"] >= len(js):
        return None, "Terminé, merci !", f"{len(js)}/{len(js)}"
    r = js.iloc[state["i"]]
    return str(SUBSET / r.path), r.caption, f"{state['i']}/{len(js)}"


def save(score):
    global done
    if state["i"] < len(js):
        done = pd.concat([done, pd.DataFrame([{"item_id": int(js.iloc[state["i"]].item_id),
                                               "human_score": int(score)}])])
        done.to_csv(out_path, index=False)
        state["i"] += 1
    return show()


with gr.Blocks(title="Notation humaine") as app:
    gr.Markdown("Note de 1 (ne correspond pas du tout) à 5 (décrit parfaitement l'image).")
    img = gr.Image(type="filepath", interactive=False)
    cap = gr.Textbox(label="Légende", interactive=False)
    prog = gr.Textbox(label="Progression", interactive=False)
    score = gr.Slider(1, 5, value=3, step=1, label="Note")
    gr.Button("Valider et suivant").click(save, score, [img, cap, prog])
    app.load(show, None, [img, cap, prog])

app.launch()
