"""Letter probabilities from any open vision-language model, several inputs at once."""
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

class VLM:
    def __init__(self, path):
        self.p = AutoProcessor.from_pretrained(path); self.p.tokenizer.padding_side = "left"
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).to(self.dev).eval()
        self.kw = {"crop_to_patches": False} if "InternVL" in path else {"do_image_splitting": False} if "SmolVLM" in path else {}
        self.let = [[self.p.tokenizer.encode(s + x, add_special_tokens=False)[-1] for s in ("", " ")] for x in "ABCD"]
    @torch.inference_mode()
    def __call__(self, texts, images):
        """images: one list of pictures per text. Returns probabilities of A-D for each text."""
        t = [self.p.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * len(i) + [{"type": "text", "text": x}]}], tokenize=False, add_generation_prompt=True) for x, i in zip(texts, images)]
        kw = self.p(text=t, images=images, return_tensors="pt", padding=True, **self.kw).to(self.dev)
        if "pixel_values" in kw: kw["pixel_values"] = kw["pixel_values"].to(torch.bfloat16)
        l = self.m(**kw, logits_to_keep=1).logits[:, -1].float()
        self.mass = l.softmax(-1)[:, sum(self.let, [])].sum(1).tolist() if True else None
        return torch.stack([torch.logsumexp(l[:, sorted(set(v))], 1) for v in self.let], 1).softmax(1).tolist()
