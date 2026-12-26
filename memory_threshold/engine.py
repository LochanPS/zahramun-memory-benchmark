"""Batched sampling from small open chat models on a CPU (also runs on a GPU)."""
import os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class Engine:
    def __init__(self, path, seed=0, temperature=0.7, max_new=32, batch_tokens=6000):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path); self.tok.padding_side = "left"
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        half = self.dev == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False)
        self.m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16 if half else torch.bfloat16).to(self.dev).eval()
        self.g = torch.Generator(self.dev).manual_seed(seed)
        self.temp, self.max_new, self.bt = temperature, max_new, batch_tokens
        self.cap = 128 if self.dev == "cpu" else 768
        if self.dev == "cuda": self.bt = 60000
        self.calls = self.tok_in = self.tok_out = 0
        self.eos = {i for i in (self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")) if i is not None}

    @torch.inference_mode()
    def gen(self, users, n=1):
        """users: list of user messages. Returns, for each, n sampled first lines."""
        texts = [self.tok.apply_chat_template([{"role": "system", "content": "You maintain a memory of short notes."}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for u in users]
        ids = [self.tok(t, add_special_tokens=False).input_ids for t in texts]
        out = [None] * len(users); order = sorted(range(len(ids)), key=lambda i: (users[i][:25], len(ids[i]))); i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and users[order[j]][:25] == users[order[i]][:25] and (j - i + 1) * len(ids[order[j]]) <= self.bt and (j - i) * n < self.cap: j += 1
            b = order[i:j]; i = j
            pre = 0  # tokens shared by the whole batch are read once and copied
            if len(b) > 1:
                m = min(len(ids[k]) for k in b) - 1
                while pre < m and len({ids[k][pre] for k in b}) == 1: pre += 1
            c0 = None
            if pre:
                c0 = self.m(input_ids=torch.tensor([ids[b[0]][:pre]], device=self.dev), use_cache=True, logits_to_keep=1).past_key_values
                c0.batch_repeat_interleave(len(b))
            L = max(len(ids[k]) for k in b) - pre
            x = torch.tensor([[self.tok.pad_token_id] * (L + pre - len(ids[k])) + ids[k][pre:] for k in b], device=self.dev)
            a = torch.tensor([[1] * pre + [0] * (L + pre - len(ids[k])) + [1] * (len(ids[k]) - pre) for k in b], device=self.dev)
            r = self.m(input_ids=x, attention_mask=a, position_ids=(a.cumsum(1) - 1).clamp(min=0)[:, pre:], past_key_values=c0, use_cache=True, logits_to_keep=1)
            c, lg = r.past_key_values, r.logits[:, -1]
            if n > 1: c.batch_repeat_interleave(n); lg = lg.repeat_interleave(n, 0); a = a.repeat_interleave(n, 0)
            pos = a.sum(1, keepdim=True); seqs = [[] for _ in range(len(b) * n)]; done = [False] * len(seqs)
            for _ in range(self.max_new):
                top, ix = lg.float().topk(20)  # sampling from the 20 likeliest tokens: much faster than the full vocabulary
                t = ix.gather(1, torch.multinomial(torch.softmax(top / self.temp, -1), 1, generator=self.g))
                for q, v in enumerate(t[:, 0].tolist()):
                    if not done[q]:
                        self.tok_out += 1
                        if v in self.eos: done[q] = True
                        else:
                            seqs[q].append(v)
                            w = self.tok.decode([v])  # stop at the end of the first line or sentence
                            if ("\n" in w or w.rstrip().endswith(".")) and len(seqs[q]) > 1: done[q] = True
                if all(done): break
                a = torch.cat([a, a.new_ones(len(a), 1)], 1)
                r = self.m(input_ids=t, attention_mask=a, position_ids=pos, past_key_values=c, use_cache=True); lg = r.logits[:, -1]; pos = pos + 1
            for q, k in enumerate(b):
                out[k] = [self.tok.decode(s).strip().split("\n")[0].strip() for s in seqs[q * n:(q + 1) * n]]
                self.calls += n; self.tok_in += n * len(ids[k])
        return out
