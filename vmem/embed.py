import re
import zlib

import numpy as np

_TOK = re.compile(r"[a-z0-9]+(?:'s)?")
_STOP = {"what", "is", "the", "a", "an", "to", "of", "and", "now", "apply"}


class HashEmbedder:
    """Dependency-free lexical embedder (hashed unigrams + bigrams, L2-normalised)."""
    name = "hash"

    def __init__(self, dim=1024):
        self.dim = dim

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            toks = [w for w in _TOK.findall(t.lower()) if w not in _STOP]
            feats = toks + [a + " " + b for a, b in zip(toks, toks[1:])]
            for f in feats:
                out[r, zlib.crc32(f.encode()) % self.dim] += 1.0
            n = np.linalg.norm(out[r])
            if n > 0:
                out[r] /= n
        return out


class MiniLMEmbedder:
    name = "minilm"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    def encode(self, texts):
        return np.asarray(self.m.encode(list(texts), normalize_embeddings=True,
                                        show_progress_bar=False), dtype=np.float32)


def make_embedder(kind="hash"):
    if kind == "minilm":
        return MiniLMEmbedder()
    return HashEmbedder()
