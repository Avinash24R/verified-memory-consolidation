from collections import Counter

from .consolidate import parse_candidates
from .gate import Gate
from .memory import Memory
from .metrics import clean, squash
from .prompts import answer_prompt, consolidation_prompt


class MemoryAgent:
    def __init__(self, cfg, llm, embedder, task, cond):
        self.cfg, self.llm, self.task, self.cond = cfg, llm, task, cond
        self.mem = Memory(embedder, task.probes_per_key)
        self.pending = []
        self.cand_log = []
        self.gate_counts = Counter()
        self.round = 0
        self.gate = Gate(self) if cond.get("gate") else None

    @classmethod
    def read_only(cls, cfg, llm, embedder, task, cond, snapshot):
        a = cls(cfg, llm, embedder, task, cond)
        a.mem = Memory.from_snapshot(snapshot, embedder, task.probes_per_key)
        return a

    # ------------------------------------------------------------- ingestion
    def observe(self, ev):
        ep = self.mem.add_episode(ev)
        self.pending.append(ep)
        if not self.cond["notes"]:
            self.pending.clear()
        elif len(self.pending) >= self.cfg.consol_every:
            self.consolidate()

    def flush(self):
        if self.pending and self.cond["notes"]:
            self.consolidate()

    def autolink(self, text, batch):
        best, best_s = None, -1.0
        for e in batch:
            s = self.mem.sim(text, e.text)
            if s > best_s:
                best, best_s = e, s
        return [best.id] if best is not None and best_s >= self.cfg.prov_sim else []

    def _related(self, batch):
        best = {}
        for e in batch:
            for n, s in self.mem.search_notes_scored(e.text, 2):
                if n.id not in best or s > best[n.id][1]:
                    best[n.id] = (n, s)
        items = sorted(best.values(), key=lambda x: -x[1])[:self.cfg.k_related]
        return [n for n, _ in items]

    # --------------------------------------------------------- consolidation
    def consolidate(self):
        batch, self.pending = self.pending, []
        self.round += 1
        related = self._related(batch)
        out = self.llm.generate(consolidation_prompt(batch, related, self.task.consolidation_hint),
                                self.cfg.max_new_consol)
        valid = {e.id for e in self.mem.episodes}
        cands = parse_candidates(out, valid, cap=3 * len(batch) + 3)
        t_now = batch[-1].t
        if not cands:
            self.gate_counts["parse_empty"] += 1
            return
        if self.gate is None:
            self._apply_naive(cands, related, batch, t_now)
        else:
            self._apply_gated(cands, batch, t_now)

    def _log(self, cand, decision, t_now, detail=None):
        self.cand_log.append(dict(round=self.round, text=cand["text"], support=cand["support"],
                                  label=self.task.classify_note(cand["text"], t_now),
                                  decision=decision, detail=detail or {}))

    def _apply_naive(self, cands, related, batch, t_now):
        """Ungated update: the proposed notes unconditionally overwrite the related ones."""
        by_text = {squash(n.text): n for n in related}
        for n in related:
            self.mem.retire(n.id, "overwritten")
        for c in cands:
            sup = list(c["support"])
            old = by_text.get(squash(c["text"]))
            if not sup and old:
                sup = list(old.support)
            if not sup:
                sup = self.autolink(c["text"], batch)
            t = max([self.mem.episodes[i].t for i in sup], default=t_now)
            self.mem.add_note(c["text"], sup, t)
            self._log(c, "accept_naive", t_now)
            self.gate_counts["accept_naive"] += 1

    def _apply_gated(self, cands, batch, t_now):
        for c in cands:
            d = self.gate.evaluate(c, batch)
            self.gate_counts[d.reason] += 1
            if d.accept:
                for nid in d.retire:
                    self.mem.retire(nid, "superseded")
                t = max([self.mem.episodes[i].t for i in d.support], default=t_now)
                self.mem.add_note(c["text"], d.support, t)
            self._log(c, "accept" if d.accept else f"reject:{d.reason}", t_now, d.detail)

    # ------------------------------------------------------------- answering
    def context(self, question, exclude_ep=None, extra_notes=(), skip_notes=()):
        notes = self.mem.search_notes(question, self.cfg.k_notes, skip=skip_notes) if self.cond["notes"] else []
        notes = sorted(list(extra_notes) + notes, key=lambda n: n.t)
        eps = []
        if self.cond["episodes"]:
            ex = {exclude_ep} if exclude_ep is not None else set()
            eps = sorted(self.mem.search_episodes(question, self.cfg.k_episodes, exclude=ex), key=lambda e: e.t)
        return notes, eps

    def ask(self, question, notes, eps):
        p = answer_prompt(question, self.task.answer_instruction, notes, eps)
        return clean(self.llm.generate(p, self.cfg.max_new_answer), lower=False)

    def answer(self, question):
        notes, eps = self.context(question)
        return self.ask(question, notes, eps), [n.id for n in notes]

    def feedback(self, used_note_ids, correct):
        """Utility tracking: retire notes that are repeatedly present when answers are wrong."""
        if not self.cond.get("prune"):
            return
        for nid in used_note_ids:
            if nid < 0:
                continue
            n = self.mem.notes[nid]
            n.uses += 1
            if not correct:
                n.hurt += 1
            if n.active and n.uses >= self.cfg.prune_min_uses and n.hurt / n.uses >= self.cfg.prune_hurt_rate:
                self.mem.retire(nid, "pruned")
                self.gate_counts["pruned"] += 1
