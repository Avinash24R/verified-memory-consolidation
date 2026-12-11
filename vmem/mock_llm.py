"""A rule-based fake LLM. ONLY for checking that the pipeline runs end to end.

Its numbers mean nothing scientifically. It imitates a small model that is mostly
right but sometimes writes a corrupted note or answers from the wrong episode.
"""
import hashlib
import random
import re

from .llm import BaseLLM
from .tasks.facts import POOLS
from .tasks.rules import TAG_KEYWORDS, TAG_PHRASE, TRANSFORMS

FACT_RE = re.compile(r"(\w+)'s (\w+) is (?:now )?(\w+)")
RULE_EX = re.compile(r"Rule (\w+): '(\w+)' -> '(\w+)'")


def _tags(text):
    low = text.lower()
    return {t for t, kws in TAG_KEYWORDS.items() if any(k in low for k in kws)}


def _transform_for_tags(tags):
    for name, (tg, fn) in TRANSFORMS.items():
        if set(tg) == set(tags):
            return name
    return None


class MockLLM(BaseLLM):
    def __init__(self, error_rate=0.12):
        super().__init__("mock", None)
        self.err = error_rate

    def _generate(self, prompt, max_new_tokens):
        rng = random.Random(int(hashlib.md5(prompt.encode()).hexdigest()[:8], 16))
        if prompt.startswith("[ANSWER]"):
            out = self._answer(prompt, rng)
        elif prompt.startswith("[CONSOLIDATE]"):
            out = self._consolidate(prompt, rng)
        elif prompt.startswith("[CONTRADICT]"):
            out = self._contradict(prompt)
        else:
            out = ""
        return out, len(prompt) // 4, len(out) // 4 + 1

    # ------------------------------------------------------------------ answer
    def _answer(self, prompt, rng):
        ctx, _, rest = prompt.partition("Question:")
        q = rest.splitlines()[0].strip()
        m = re.match(r"What is (\w+)'s (\w+)\?", q)
        if m:
            name, attr = m.groups()
            cands = []
            for line in ctx.splitlines():
                tm = re.search(r"t=(\d+)", line)
                t = int(tm.group(1)) if tm else -1
                for f in FACT_RE.finditer(line):
                    if f.group(1) == name and f.group(2) == attr:
                        cands.append((t, f.group(3)))
            if not cands:
                return "unknown"
            if len(cands) > 1 and rng.random() < self.err:
                return rng.choice(cands)[1]
            return max(cands, key=lambda c: c[0])[1]
        m = re.match(r"Apply Rule (\w+) to '(\w+)'", q)
        if m:
            name, inp = m.groups()
            ex = [(a, b) for n, a, b in RULE_EX.findall(ctx) if n == name]
            tname = None
            if ex:
                for tn, (tg, fn) in TRANSFORMS.items():
                    if all(fn(a) == b for a, b in ex):
                        tname = tn
                        break
            if tname is None:
                for line in ctx.splitlines():
                    if f"Rule {name}" in line and not RULE_EX.search(line):
                        tname = _transform_for_tags(_tags(line))
                        if tname:
                            break
            if tname is None or rng.random() < self.err * 0.5:
                tname = rng.choice(sorted(TRANSFORMS))
            return TRANSFORMS[tname][1](inp)
        return "unknown"

    # ------------------------------------------------------------- consolidate
    def _consolidate(self, prompt, rng):
        block = prompt.split("Existing related notes:")[1]
        old_txt, _, new_txt = block.partition("New episodes:")
        old = [l[2:].strip() for l in old_txt.splitlines() if l.startswith("- ")]
        eps = re.findall(r"\(id=(\d+)\) \[t=(\d+)\] (.*)", new_txt.split("Task:")[0])
        lines, covered = [], set()
        # facts
        latest = {}
        for i, t, text in eps:
            for f in FACT_RE.finditer(text):
                latest[(f.group(1), f.group(2))] = (i, f.group(3))
        for (n, a), (i, v) in latest.items():
            covered.add((n, a))
            if rng.random() < self.err:
                v = rng.choice([x for x in POOLS[a] if x.lower() != v.lower()])
            lines.append(f"NOTE: {n}'s {a} is {v}. | SRC: {i}")
        # rules
        by_rule = {}
        for i, t, text in eps:
            m = RULE_EX.search(text)
            if m:
                by_rule.setdefault(m.group(1), []).append((i, m.group(2), m.group(3)))
        for name, ex in by_rule.items():
            covered.add(("rule", name))
            tname = None
            for tn, (tg, fn) in TRANSFORMS.items():
                if all(fn(a) == b for _, a, b in ex):
                    tname = tn
                    break
            tname = tname or sorted(TRANSFORMS)[0]
            if rng.random() < self.err:
                tname = rng.choice(sorted(TRANSFORMS))
            phrase = " and ".join(TAG_PHRASE[t] for t in TRANSFORMS[tname][0])
            lines.append(f"NOTE: Rule {name}: {phrase}. | SRC: {','.join(i for i, _, _ in ex)}")
        # re-emit old notes that the new episodes do not touch
        for o in old:
            keys = {(f.group(1), f.group(2)) for f in FACT_RE.finditer(o)}
            rm = re.search(r"Rule (\w+)", o)
            if keys & covered or (rm and ("rule", rm.group(1)) in covered):
                continue
            lines.append(f"NOTE: {o}")
        return "\n".join(lines)

    # -------------------------------------------------------------- contradict
    def _contradict(self, prompt):
        s1 = re.search(r"Statement 1: (.*)", prompt).group(1)
        s2 = re.search(r"Statement 2: (.*)", prompt).group(1)
        f1 = {(m.group(1), m.group(2)): m.group(3) for m in FACT_RE.finditer(s1)}
        f2 = {(m.group(1), m.group(2)): m.group(3) for m in FACT_RE.finditer(s2)}
        if any(k in f2 and f1[k] != f2[k] for k in f1):
            return "YES"
        r1, r2 = re.search(r"Rule (\w+)", s1), re.search(r"Rule (\w+)", s2)
        if r1 and r2 and r1.group(1) == r2.group(1) and _tags(s1) != _tags(s2):
            return "YES"
        return "NO"
