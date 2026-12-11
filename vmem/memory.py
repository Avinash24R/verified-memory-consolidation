from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np


@dataclass
class Episode:
    id: int
    t: int
    text: str
    key: Optional[str] = None
    probe_q: Optional[str] = None
    probe_a: Optional[str] = None
    probe_active: bool = True


@dataclass
class Note:
    id: int
    text: str
    support: list
    t: int
    active: bool = True
    uses: int = 0
    hurt: int = 0
    retired_reason: Optional[str] = None


class Memory:
    """Layer 1: append-only episode log. Layer 2: derived notes (provenance-linked)."""

    def __init__(self, embedder, probes_per_key=1):
        self.emb = embedder
        self.ppk = probes_per_key
        self.episodes: list[Episode] = []
        self.notes: list[Note] = []
        self._ev, self._nv = [], []
        self._evm = self._nvm = None
        self._keys = defaultdict(list)
        self._cache = {}

    # ---------------------------------------------------------------- helpers
    def embed(self, text):
        v = self._cache.get(text)
        if v is None:
            v = self.emb.encode([text])[0]
            self._cache[text] = v
        return v

    def sim(self, a, b):
        return float(self.embed(a) @ self.embed(b))

    def _mat(self, which):
        if which == "e":
            if self._evm is None and self._ev:
                self._evm = np.vstack(self._ev)
            return self._evm
        if self._nvm is None and self._nv:
            self._nvm = np.vstack(self._nv)
        return self._nvm

    # ------------------------------------------------------------------ write
    def add_episode(self, ev):
        ep = Episode(len(self.episodes), ev.t, ev.text, ev.key, ev.probe_q, ev.probe_a)
        self.episodes.append(ep)
        self._ev.append(self.embed(ev.text))
        self._evm = None
        if ev.key and ev.probe_q:
            lst = self._keys[ev.key]
            lst.append(ep.id)
            for old in lst[:-self.ppk]:
                self.episodes[old].probe_active = False
        return ep

    def add_note(self, text, support, t):
        n = Note(len(self.notes), text, list(support), t)
        self.notes.append(n)
        self._nv.append(self.embed(text))
        self._nvm = None
        return n

    def retire(self, nid, reason):
        n = self.notes[nid]
        n.active = False
        n.retired_reason = reason

    # ------------------------------------------------------------------- read
    def active_notes(self):
        return [n for n in self.notes if n.active]

    def search_episodes(self, query, k, exclude=()):
        M = self._mat("e")
        if M is None:
            return []
        sims = M @ self.embed(query)
        out = []
        for i in np.argsort(-sims):
            i = int(i)
            if i in exclude:
                continue
            out.append(self.episodes[i])
            if len(out) >= k:
                break
        return out

    def search_notes_scored(self, query, k, skip=()):
        M = self._mat("n")
        if M is None:
            return []
        sims = M @ self.embed(query)
        out = []
        for i in np.argsort(-sims):
            n = self.notes[int(i)]
            if not n.active or n.id in skip:
                continue
            out.append((n, float(sims[int(i)])))
            if len(out) >= k:
                break
        return out

    def search_notes(self, query, k, skip=()):
        return [n for n, _ in self.search_notes_scored(query, k, skip)]

    def probes_similar(self, text, k):
        M = self._mat("e")
        if M is None:
            return []
        sims = M @ self.embed(text)
        out = []
        for i in np.argsort(-sims):
            ep = self.episodes[int(i)]
            if ep.probe_q and ep.probe_active:
                out.append(ep)
                if len(out) >= k:
                    break
        return out

    # --------------------------------------------------------------- snapshot
    def snapshot(self):
        return dict(episodes=[asdict(e) for e in self.episodes], notes=[asdict(n) for n in self.notes])

    @classmethod
    def from_snapshot(cls, snap, embedder, probes_per_key=1):
        m = cls(embedder, probes_per_key)
        for e in snap["episodes"]:
            ep = Episode(**e)
            m.episodes.append(ep)
            m._ev.append(m.embed(ep.text))
        for n in snap["notes"]:
            note = Note(**n)
            m.notes.append(note)
            m._nv.append(m.embed(note.text))
        return m
