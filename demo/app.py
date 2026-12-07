"""Démo Gradio : légende ou score d'une image, avec choix du modèle et de la quantification.

Lancer :  python demo/app.py     puis ouvrir http://127.0.0.1:7860
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402

from src.backends import make_backend  # noqa: E402
from src.run_inference import JUDGE_PROMPT, parse_score  # noqa: E402
from src.utils import MLX_DIR, default_backend, load_config  # noqa: E402

CFG = load_config()
BACKEND = default_backend()
_cache = {}


def get_backend(model, precision):
    key = (model, precision)
    if key not in _cache:
        _cache.clear()  # un seul modèle en mémoire à la fois
        _cache[key] = make_backend(BACKEND, CFG, model, precision)
    return _cache[key]


def run(image_path, task, model, precision, caption):
    if image_path is None:
        return "Charge d'abord une image.", ""
    if BACKEND == "mlx" and precision != "fp16" and not (MLX_DIR / f"{model}-{precision}").exists():
        return "Modèle non converti : lance d'abord `python -m src.convert_mlx`.", ""
    try:
        be = get_backend(model, precision)
        t = time.time()
        if task == "Légende":
            out = be.generate(image_path, CFG["caption_prompt"], CFG["max_tokens"])
        else:
            raw = be.generate(image_path, JUDGE_PROMPT.format(caption=caption), 8)
            out = f"Score : {parse_score(raw)} / 5   (réponse brute : {raw!r})"
        return out, f"{time.time() - t:.2f} s  |  {model} / {precision} / backend {BACKEND}"
    except Exception as e:  # affichage lisible dans l'interface
        return f"Erreur : {e}", ""


with gr.Blocks(title="VLM léger - légende ou juge") as demo:
    gr.Markdown("# VLM léger : légender ou juger une image\n"
                "Compare les niveaux de quantification (fp16 / 8 bits / 4 bits).")
    with gr.Row():
        with gr.Column():
            img = gr.Image(type="filepath", label="Image")
            task = gr.Radio(["Légende", "Score d'une légende"], value="Légende", label="Tâche")
            caption = gr.Textbox(label="Légende à noter (en anglais, pour la tâche Score)")
            model = gr.Dropdown(list(CFG["models"]), value=list(CFG["models"])[0], label="Modèle")
            prec = gr.Dropdown(CFG["precisions"], value="4bit", label="Quantification")
            btn = gr.Button("Lancer")
        with gr.Column():
            out = gr.Textbox(label="Résultat", lines=4)
            info = gr.Textbox(label="Temps / configuration")
    btn.click(run, [img, task, model, prec, caption], [out, info])

if __name__ == "__main__":
    demo.launch()
