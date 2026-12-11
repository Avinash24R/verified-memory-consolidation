"""Task A - evolving facts stream (tests stale / conflicting memory).

Facts of the form "<Name>'s <attr> is <value>." arrive over time; later episodes
overwrite earlier values ("... is now ..."). Queries ask for the CURRENT value.
The same facts (data seed) can be interleaved in different orders (order seed).
"""
import random
import re

from ..metrics import clean
from .base import Event, Task

POOLS = {
    "city":  ["Pune", "Delhi", "Lima", "Oslo", "Cairo", "Rome", "Kyoto", "Paris",
              "Dubai", "Quito", "Hanoi", "Accra", "Lagos", "Seoul", "Perth", "Miami"],
    "job":   ["baker", "pilot", "nurse", "tailor", "welder", "chef", "judge", "farmer",
              "artist", "actor", "mason", "clerk", "doctor", "poet", "tutor", "sailor"],
    "pet":   ["cat", "dog", "parrot", "rabbit", "turtle", "hamster", "ferret", "goldfish",
              "gecko", "pony", "lizard", "canary"],
    "color": ["red", "blue", "green", "yellow", "purple", "orange", "pink", "brown",
              "black", "white", "grey", "violet"],
    "hobby": ["chess", "hiking", "pottery", "surfing", "knitting", "archery", "painting",
              "cycling", "baking", "fishing", "singing", "dancing"],
    "drink": ["coffee", "tea", "juice", "milk", "soda", "cocoa", "lemonade", "water",
              "smoothie", "cider", "kombucha", "espresso"],
}
VAL2ATTR = {v.lower(): a for a, vs in POOLS.items() for v in vs}
_SYL = ["ka", "ro", "mi", "ta", "le", "vo", "su", "ni", "be", "da",
        "fe", "gi", "ho", "ju", "zu", "pa", "xi", "ya", "wo", "qe"]


def _names(n, rng):
    names = set()
    while len(names) < n:
        nm = "".join(rng.choice(_SYL) for _ in range(rng.choice([3, 3, 4]))).capitalize()
        if nm.lower() not in VAL2ATTR:
            names.add(nm)
    out = sorted(names)
    rng.shuffle(out)
    return out


class FactsTask(Task):
    name = "facts"
    answer_instruction = "Answer with only the value, nothing else."
    consolidation_hint = ("Each note should state the CURRENT value of a fact, e.g. "
                          "\"Name's attribute is value.\" If a new episode changes a fact, write only the new value.")
    probes_per_key = 1

    def __init__(self, length=200, seed=0, order_seed=0, query_every=5):
        super().__init__(length, seed, order_seed, query_every)
        self.timeline = []          # (t, name, attr, value)
        self._events = None
        self._state_cache = {}
        self._build()

    def _build(self):
        rng = random.Random(self.seed)
        names = _names(max(8, self.length // 6), rng)
        self.names = set(names)
        combos = [(n, a) for n in names for a in POOLS]
        rng.shuffle(combos)
        chains, total = [], 0
        while total < self.length:
            v = min(rng.choices([1, 2, 3, 4], [0.35, 0.30, 0.20, 0.15])[0], self.length - total)
            ent, attr = combos[len(chains)]
            vals = rng.sample(POOLS[attr], v)
            chains.append((ent, attr, vals))
            total += len(vals)
        slots = [ci for ci, (_, _, vs) in enumerate(chains) for _ in vs]
        random.Random(self.order_seed).shuffle(slots)
        qrng = random.Random(self.seed * 31 + self.order_seed + 7)

        ptr = [0] * len(chains)
        cur, nver, last_t, events = {}, {}, {}, []
        t = n_ep = 0
        for ci in slots:
            ent, attr, vals = chains[ci]
            val, first = vals[ptr[ci]], ptr[ci] == 0
            ptr[ci] += 1
            key = f"{ent}|{attr}"
            text = f"{ent}'s {attr} is {val}." if first else f"{ent}'s {attr} is now {val}."
            events.append(Event("episode", t, text, key, f"What is {ent}'s {attr}?", val))
            cur[key], nver[key], last_t[key] = val, ptr[ci], t
            self.timeline.append((t, ent, attr, val))
            t += 1
            n_ep += 1
            if n_ep % self.query_every == 0:
                seen = list(cur)
                multi = [k for k in seen if nver[k] >= 2]
                pool = multi if (multi and qrng.random() < 0.5) else seen
                k = qrng.choice(pool)
                e2, a2 = k.split("|")
                events.append(Event("query", t, question=f"What is {e2}'s {a2}?", gold=cur[k], key=k,
                                    meta=dict(versions=nver[k], age=t - last_t[k], multi=nver[k] >= 2)))
                t += 1
        self._events, self.t_end = events, t
        self._final, self._nver = dict(cur), dict(nver)

    def events(self):
        return self._events

    def final_queries(self, n):
        keys = sorted(self._final)
        rng = random.Random(self.seed + 99)
        keys = rng.sample(keys, min(n, len(keys)))
        out = []
        for k in keys:
            e, a = k.split("|")
            out.append(Event("query", self.t_end, question=f"What is {e}'s {a}?", gold=self._final[k], key=k,
                             meta=dict(versions=self._nver[k], multi=self._nver[k] >= 2)))
        return out

    def score(self, pred, gold):
        p, g = clean(pred), clean(gold)
        toks = re.findall(r"[a-z0-9]+", p)
        return p == g or (g in toks and len(toks) <= 6)

    def _state(self, t):
        if t not in self._state_cache:
            cur, old = {}, {}
            for ti, e, a, v in self.timeline:
                if ti > t:
                    break
                k = (e, a)
                if k in cur and cur[k] != v:
                    old.setdefault(k, set()).add(cur[k].lower())
                cur[k] = v
            self._state_cache[t] = (cur, old)
        return self._state_cache[t]

    def classify_note(self, text, t):
        cur, old = self._state(t)
        verdicts = []
        for clause in re.split(r"[.;\n]+", text):
            toks = re.findall(r"[A-Za-z0-9]+", clause)
            ents = [w for w in toks if w in self.names]
            vals = [w for w in toks if w.lower() in VAL2ATTR]
            if not ents or not vals:
                continue
            pairs = [(e, v) for e in ents for v in vals] if (len(ents) == 1 or len(vals) == 1) \
                else list(zip(ents, vals))
            for e, v in pairs:
                k = (e, VAL2ATTR[v.lower()])
                if k not in cur:
                    verdicts.append("wrong")
                elif cur[k].lower() == v.lower():
                    verdicts.append("correct")
                elif v.lower() in old.get(k, set()):
                    verdicts.append("stale")
                else:
                    verdicts.append("wrong")
        if not verdicts:
            return "irrelevant"
        if "wrong" in verdicts:
            return "wrong"
        if "stale" in verdicts:
            return "stale"
        return "correct"
