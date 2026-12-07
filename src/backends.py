"""Deux backends d'inférence : MLX (Mac) et Hugging Face + bitsandbytes (GPU NVIDIA)."""
from PIL import Image


class MLXBackend:
    """Inférence sur Mac Apple Silicon avec mlx-vlm."""

    def __init__(self, model_path):
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        self.model_path = model_path
        self.model, self.processor = load(model_path)
        self.config = load_config(model_path)

    def generate(self, image_path, prompt, max_tokens=60):
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        formatted = apply_chat_template(self.processor, self.config, prompt, num_images=1)
        out = generate(self.model, self.processor, formatted, [str(image_path)],
                       max_tokens=max_tokens, verbose=False)
        if hasattr(out, "text"):
            out = out.text
        elif isinstance(out, tuple):
            out = out[0]
        return str(out).strip()

    def peak_memory_gb(self):
        import mlx.core as mx

        fn = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
        return fn() / 1e9


class HFBackend:
    """Inférence sur GPU NVIDIA (Colab/Kaggle) avec transformers + bitsandbytes."""

    def __init__(self, hf_id, precision="fp16"):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLM

        kwargs = {"device_map": "auto"}
        if precision == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4")
        elif precision == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kwargs["torch_dtype"] = torch.float16

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(hf_id)
        self.model = AutoVLM.from_pretrained(hf_id, **kwargs).eval()

    def generate(self, image_path, prompt, max_tokens=60):
        messages = [{"role": "user",
                     "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        img = Image.open(image_path).convert("RGB")
        inputs = self.processor(text=text, images=[img], return_tensors="pt")
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()

    def peak_memory_gb(self):
        return self.torch.cuda.max_memory_allocated() / 1e9


def make_backend(backend, cfg, model_key, precision):
    from .utils import mlx_model_path

    if backend == "mlx":
        return MLXBackend(mlx_model_path(cfg, model_key, precision))
    return HFBackend(cfg["models"][model_key]["hf_id"], precision)
