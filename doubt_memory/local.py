"""Open vision-language model run locally. Confidence is the model's own probability of each option letter."""
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.models.auto.image_processing_auto import AutoImageProcessor

class Local:
    def __init__(self, path="Qwen/Qwen3-VL-2B-Instruct"):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).eval()
        c = self.m.config; self.ps, self.mg = c.vision_config.patch_size, c.vision_config.spatial_merge_size
        self.let = [self.tok.encode(x, add_special_tokens=False)[0] for x in "ABCD"]
    def pix(self, im):
        """256x256 image to the patch layout this model family expects (values scaled to -1..1, two equal frames)."""
        import numpy as np
        x = torch.tensor(np.asarray(im), dtype=torch.float32).permute(2, 0, 1) / 127.5 - 1
        p, g = self.ps, self.mg; n = x.shape[1] // p; x = x.unsqueeze(0).repeat(2, 1, 1, 1)
        x = x.reshape(1, 2, 3, n // g, g, p, n // g, g, p).permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(n * n, 3 * 2 * p * p)
        return x, torch.tensor([[1, n, n]]), n * n // g ** 2
    def inp(self, text, im):
        kw = {}; v = ""
        if im is not None:
            x, g, k = self.pix(im); kw = dict(pixel_values=x.to(torch.bfloat16), image_grid_thw=g); v = "<|vision_start|>" + "<|image_pad|>" * k + "<|vision_end|>"
        return v, text, kw
    @torch.inference_mode()
    def run(self, text, im=None, new=60, prefix=""):
        v, t, kw = self.inp(text, im)
        s = f"<|im_start|>user\n{v}{t}<|im_end|>\n<|im_start|>assistant\n{prefix}"
        e = self.tok(s, add_special_tokens=False, return_tensors="pt")
        kw.update(e)
        if im is not None: kw["mm_token_type_ids"] = (e.input_ids == self.m.config.image_token_id).long()
        if new: 
            o = self.m.generate(**kw, max_new_tokens=new, do_sample=False); return self.tok.decode(o[0, e.input_ids.shape[1]:], skip_special_tokens=True).strip()
        return self.m(**kw, logits_to_keep=1).logits[0, -1, self.let].float().softmax(0).tolist()
