from dataclasses import dataclass, asdict


@dataclass
class Config:
    # ---- model / embedding -------------------------------------------------
    backend: str = "hf"                      # hf | ollama | mock
    model: str = "Qwen/Qwen2.5-3B-Instruct"  # HF repo id or Ollama tag
    embedder: str = "hash"                   # hash (no deps) | minilm
    load_4bit: bool = False                  # HF only; needs bitsandbytes
    # ---- retrieval ---------------------------------------------------------
    k_episodes: int = 5
    k_notes: int = 5
    # ---- consolidation -----------------------------------------------------
    consol_every: int = 10                   # consolidate after N new episodes
    k_related: int = 6                       # existing notes shown to consolidator
    # ---- gate --------------------------------------------------------------
    k_replay: int = 4                        # regression probes per candidate
    n_faith: int = 3                         # faithfulness probes per candidate
    prov_sim: float = 0.2                    # min similarity note<->cited episode
    contra_sim: float = 0.3                  # min similarity to run contradiction check
    k_contra: int = 3                        # existing notes compared per candidate
    dup_sim: float = 0.92                    # near-duplicate threshold
    # ---- utility pruning ---------------------------------------------------
    prune_min_uses: int = 5
    prune_hurt_rate: float = 0.6
    # ---- evaluation --------------------------------------------------------
    query_every: int = 5                     # one query per N episodes
    n_final: int = 40                        # held-out final queries
    max_new_answer: int = 24
    max_new_consol: int = 220

    def to_dict(self):
        return asdict(self)
