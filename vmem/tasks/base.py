from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Event:
    kind: str                        # "episode" | "query"
    t: int
    text: str = ""                   # episode text
    key: Optional[str] = None        # task key of the episode (used to pick active replay probes)
    probe_q: Optional[str] = None    # replay probe: question whose verified answer is in the episode
    probe_a: Optional[str] = None
    question: Optional[str] = None   # query only
    gold: Optional[str] = None
    meta: dict = field(default_factory=dict)


class Task:
    name = "base"
    answer_instruction = "Answer with only the answer."
    consolidation_hint = ""
    probes_per_key = 1

    def __init__(self, length=200, seed=0, order_seed=0, query_every=5):
        self.length, self.seed, self.order_seed, self.query_every = length, seed, order_seed, query_every
        self.t_end = 0

    def events(self):
        raise NotImplementedError

    def final_queries(self, n):
        raise NotImplementedError

    def score(self, pred, gold):
        raise NotImplementedError

    def classify_note(self, text, t):
        """Automatic label in {correct, stale, wrong, partial, irrelevant}."""
        raise NotImplementedError
