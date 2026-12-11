"""Task B - reusable-rule stream (tests wrong / over-general abstractions).

Each rule family "Rule ZEB" applies a hidden string transformation. Episodes are
single examples; queries ask the agent to apply the rule to a fresh input.
"""
import random
import re

from ..metrics import clean
from .base import Event, Task


def _no_vowels(s):
    return "".join(c for c in s if c not in "aeiou")


TRANSFORMS = {
    "reverse":           (("reverse",), lambda s: s[::-1]),
    "upper":             (("upper",), lambda s: s.upper()),
    "no_vowels":         (("vowel",), _no_vowels),
    "double":            (("double",), lambda s: "".join(c * 2 for c in s)),
    "sort":              (("sort",), lambda s: "".join(sorted(s))),
    "rotate":            (("rotate",), lambda s: s[1:] + s[:1]),
    "append_len":        (("len",), lambda s: s + str(len(s))),
    "prefix_x":          (("prefix",), lambda s: "x" + s),
    "reverse_upper":     (("reverse", "upper"), lambda s: s[::-1].upper()),
    "sort_upper":        (("sort", "upper"), lambda s: "".join(sorted(s)).upper()),
    "no_vowels_reverse": (("vowel", "reverse"), lambda s: _no_vowels(s)[::-1]),
    "rotate_upper":      (("rotate", "upper"), lambda s: (s[1:] + s[:1]).upper()),
}
TAG_KEYWORDS = {
    "reverse": ["revers", "backward"],
    "upper":   ["upper", "capital", "all caps"],
    "vowel":   ["vowel"],
    "double":  ["double", "twice"],
    "sort":    ["sort", "alphabetic"],
    "rotate":  ["rotate", "move the first", "first letter to the end", "first character to the end"],
    "len":     ["length", "number of letters", "number of characters", "count"],
    "prefix":  ["prefix", "'x'", "add x", "\"x\""],
}
TAG_PHRASE = {
    "reverse": "reverse the string", "upper": "convert to uppercase", "vowel": "remove the vowels",
    "double": "double every letter", "sort": "sort the letters alphabetically",
    "rotate": "move the first letter to the end", "len": "append the length of the word",
    "prefix": "add the prefix x",
}
_C, _V = "bcdfghklmnprstvz", "aeiou"


def _word(rng):
    n, start = rng.randint(4, 7), rng.random() < 0.5
    return "".join(rng.choice(_C) if (i % 2 == 0) == start else rng.choice(_V) for i in range(n))


def _fresh(rng, fn):
    for _ in range(20):
        w = _word(rng)
        if fn(w) != w:
            return w
    return w


class RulesTask(Task):
    name = "rules"
    answer_instruction = "Answer with only the output string, nothing else."
    consolidation_hint = ("Each note should state the general rule for one rule name, "
                          "e.g. \"Rule ABC: reverse the string.\"")
    probes_per_key = 3

    def __init__(self, length=200, seed=0, order_seed=0, query_every=5):
        super().__init__(length, seed, order_seed, query_every)
        self._build()

    def _build(self):
        rng = random.Random(self.seed)
        n = min(12, max(4, self.length // 12))
        tn = sorted(TRANSFORMS)
        rng.shuffle(tn)
        tn = tn[:n]
        names = set()
        while len(names) < n:
            names.add("".join(rng.choice("BCDFGHJKLMNPRSTVWXZ") for _ in range(3)))
        names = sorted(names)
        rng.shuffle(names)
        self.fam = dict(zip(names, tn))
        self.names = names
        counts = [self.length // n + (1 if i < self.length % n else 0) for i in range(n)]
        inputs = [[_fresh(rng, TRANSFORMS[tn[f]][1]) for _ in range(counts[f])] for f in range(n)]
        slots = [f for f in range(n) for _ in range(counts[f])]
        random.Random(self.order_seed).shuffle(slots)
        qrng = random.Random(self.seed * 31 + self.order_seed + 7)

        ptr, seen, events, t, n_ep = [0] * n, [0] * n, [], 0, 0
        for f in slots:
            fn = TRANSFORMS[tn[f]][1]
            inp = inputs[f][ptr[f]]
            ptr[f] += 1
            seen[f] += 1
            out = fn(inp)
            nm = names[f]
            events.append(Event("episode", t, f"Rule {nm}: '{inp}' -> '{out}'", nm,
                                f"Apply Rule {nm} to '{inp}'.", out))
            t += 1
            n_ep += 1
            if n_ep % self.query_every == 0:
                elig = [i for i in range(n) if seen[i] >= 2]
                if elig:
                    g = qrng.choice(elig)
                    q_in = _fresh(qrng, TRANSFORMS[tn[g]][1])
                    events.append(Event("query", t, question=f"Apply Rule {names[g]} to '{q_in}'.",
                                        gold=TRANSFORMS[tn[g]][1](q_in), key=names[g],
                                        meta=dict(n_examples=seen[g])))
                    t += 1
        self._events, self.t_end, self._seen = events, t, seen

    def events(self):
        return self._events

    def final_queries(self, n):
        out = []
        for i in range(n):
            f = i % len(self.names)
            fn = TRANSFORMS[self.fam[self.names[f]]][1]
            w = _fresh(random.Random(self.seed * 131 + i + 99), fn)
            out.append(Event("query", self.t_end, question=f"Apply Rule {self.names[f]} to '{w}'.",
                             gold=fn(w), key=self.names[f], meta=dict(n_examples=self._seen[f])))
        return out

    def score(self, pred, gold):
        return clean(pred, lower=False) == clean(gold, lower=False)

    def classify_note(self, text, t=None):
        verdicts = []
        for clause in re.split(r"[.;\n]+", text):
            names = [x for x in re.findall(r"\b[A-Z]{3}\b", clause) if x in self.fam]
            if not names:
                continue
            low = clause.lower()
            tags = {tg for tg, kws in TAG_KEYWORDS.items() if any(k in low for k in kws)}
            if not tags:
                continue
            for nm in names:
                true = set(TRANSFORMS[self.fam[nm]][0])
                verdicts.append("correct" if tags == true else ("partial" if tags < true else "wrong"))
        if not verdicts:
            return "irrelevant"
        if "wrong" in verdicts:
            return "wrong"
        if "partial" in verdicts:
            return "partial"
        return "correct"
