"""The verification gate: provenance -> contradiction -> replay (faithfulness + regression)."""
from dataclasses import dataclass, field

from .memory import Note
from .prompts import contradict_prompt


@dataclass
class Decision:
    accept: bool
    reason: str
    support: list = field(default_factory=list)
    retire: list = field(default_factory=list)
    detail: dict = field(default_factory=dict)


class Gate:
    def __init__(self, agent):
        self.a = agent

    def evaluate(self, cand, batch):
        a, cfg, mem, f = self.a, self.a.cfg, self.a.mem, self.a.cond
        text, detail = cand["text"], {}

        # 0. near-duplicate of an active note -> nothing to add
        top = mem.search_notes_scored(text, 1)
        if top and top[0][1] >= cfg.dup_sim:
            return Decision(False, "dup", detail=detail)

        # 1. provenance: cited episodes must exist and be related to the note
        support = [i for i in cand["support"] if mem.sim(text, mem.episodes[i].text) >= cfg.prov_sim]
        if not support:
            support = a.autolink(text, batch)
            if not support and f.get("provenance", True):
                return Decision(False, "no_provenance", detail=detail)
        cand_t = max([mem.episodes[i].t for i in support], default=batch[-1].t)

        # 2. contradiction against active notes (newer evidence wins)
        retire = []
        if f.get("contradiction", True):
            for n, s in mem.search_notes_scored(text, cfg.k_contra):
                if s < cfg.contra_sim:
                    continue
                ans = a.llm.generate(contradict_prompt(n.text, text), 4)
                if ans.strip().upper().startswith("YES"):
                    if cand_t >= n.t:
                        retire.append(n.id)
                    else:
                        detail["conflict_with"] = n.id
                        return Decision(False, "stale_conflict", support, detail=detail)
            detail["n_conflicts"] = len(retire)

        pseudo = Note(-1, text, support, cand_t)

        # 3a. faithfulness: the note alone must reproduce the outcomes it cites
        if f.get("faith", True) and support:
            tested = ok = 0
            for i in sorted(support, key=lambda i: -mem.episodes[i].t)[:cfg.n_faith]:
                ep = mem.episodes[i]
                if not (ep.probe_q and ep.probe_active):
                    continue
                tested += 1
                ok += bool(a.task.score(a.ask(ep.probe_q, [pseudo], []), ep.probe_a))
            detail["faith"] = [ok, tested]
            if tested and ok < tested:
                return Decision(False, "faith_fail", support, detail=detail)

        # 3b. regression: adding the note must not hurt related recorded outcomes
        if f.get("regress", True):
            probes = mem.probes_similar(text, cfg.k_replay)
            w = b = 0
            for ep in probes:
                notes, eps = a.context(ep.probe_q, exclude_ep=ep.id, skip_notes=set(retire))
                b += bool(a.task.score(a.ask(ep.probe_q, notes, eps), ep.probe_a))
                notes2 = sorted(notes + [pseudo], key=lambda n: n.t)
                w += bool(a.task.score(a.ask(ep.probe_q, notes2, eps), ep.probe_a))
            detail["regress"] = [w, b, len(probes)]
            if probes and w < b:
                return Decision(False, "regress_fail", support, detail=detail)

        return Decision(True, "accept", support, retire, detail)
