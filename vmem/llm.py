"""LLM backends with an on-disk cache (greedy decoding => deterministic => resumable)."""
import hashlib
import os
import re
import sqlite3
import time


def model_tag(name):
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-")


class BaseLLM:
    def __init__(self, name, cache_path=None):
        self.name = name
        self.stats = dict(calls=0, cache_hits=0, prompt_tokens=0, gen_tokens=0, seconds=0.0)
        self.db = None
        if cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            self.db = sqlite3.connect(cache_path)
            self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, out TEXT, pt INT, gt INT)")
            self.db.commit()

    def _generate(self, prompt, max_new_tokens):  # -> (text, prompt_tokens, gen_tokens)
        raise NotImplementedError

    def generate(self, prompt, max_new_tokens=32):
        key = hashlib.sha256(f"{self.name}|{max_new_tokens}|{prompt}".encode()).hexdigest()
        self.stats["calls"] += 1
        if self.db is not None:
            row = self.db.execute("SELECT out, pt, gt FROM c WHERE k=?", (key,)).fetchone()
            if row:
                self.stats["cache_hits"] += 1
                self.stats["prompt_tokens"] += row[1]
                self.stats["gen_tokens"] += row[2]
                return row[0]
        t0 = time.time()
        out, pt, gt = self._generate(prompt, max_new_tokens)
        self.stats["seconds"] += time.time() - t0
        self.stats["prompt_tokens"] += pt
        self.stats["gen_tokens"] += gt
        if self.db is not None:
            self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?,?,?)", (key, out, pt, gt))
            self.db.commit()
        return out


class HFLLM(BaseLLM):
    def __init__(self, model_name, cache_path=None, load_4bit=False):
        super().__init__(model_name, cache_path)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        cuda = torch.cuda.is_available()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        kw = {}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            kw["device_map"] = "auto"
        elif cuda:
            kw["torch_dtype"] = torch.float16
            kw["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
        self.model.eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id

    def _generate(self, prompt, max_new_tokens):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=False, add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        gen = out[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(gen, skip_special_tokens=True).strip(), int(inputs["input_ids"].shape[1]), int(len(gen))


class OllamaLLM(BaseLLM):
    def __init__(self, model_name, cache_path=None, host="http://localhost:11434"):
        super().__init__(model_name, cache_path)
        self.host = host

    def _generate(self, prompt, max_new_tokens):
        import requests
        r = requests.post(f"{self.host}/api/generate", timeout=600, json=dict(
            model=self.name, prompt=prompt, stream=False,
            options=dict(temperature=0, num_predict=max_new_tokens)))
        r.raise_for_status()
        j = r.json()
        return j["response"].strip(), int(j.get("prompt_eval_count", len(prompt) // 4)), int(j.get("eval_count", 1))


def make_llm(cfg, cache_dir):
    if cfg.backend == "mock":
        from .mock_llm import MockLLM
        return MockLLM()
    cache = os.path.join(cache_dir, f"cache_{model_tag(cfg.model)}.sqlite")
    if cfg.backend == "ollama":
        return OllamaLLM(cfg.model, cache)
    if cfg.backend == "hf":
        return HFLLM(cfg.model, cache, cfg.load_4bit)
    raise ValueError(f"unknown backend {cfg.backend}")
