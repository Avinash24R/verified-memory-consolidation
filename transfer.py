#!/usr/bin/env python
"""H4 - cross-model transfer. A *reader* model answers the final queries using memory
built by a *writer* model (memory snapshots are stored inside every run file).

  python transfer.py --runs results/main/runs --out results/main \
      --backend hf --model microsoft/Phi-3.5-mini-instruct --lengths 200 --conditions C1_episodic C2_naive C3_gated
Also run the main experiment with the reader model on the same streams, so that
analyze.py can compare 'reader on writer memory' with 'reader on its own memory'.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vmem.agent import MemoryAgent  # noqa: E402
from vmem.conditions import CONDITIONS  # noqa: E402
from vmem.config import Config  # noqa: E402
from vmem.embed import make_embedder  # noqa: E402
from vmem.llm import make_llm, model_tag  # noqa: E402
from vmem.tasks import make_task  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="dir with writer run JSON files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="hf", choices=["hf", "ollama", "mock"])
    ap.add_argument("--model", required=True, help="reader model")
    ap.add_argument("--lengths", nargs="+", type=int, default=None)
    ap.add_argument("--conditions", nargs="+", default=["C1_episodic", "C2_naive", "C3_gated"])
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "transfer"), exist_ok=True)
    rcfg = Config(backend=a.backend, model=a.model)
    llm = make_llm(rcfg, a.out)
    reader = "mock" if a.backend == "mock" else a.model
    for p in sorted(glob.glob(os.path.join(a.runs, "*.json"))):
        r = json.load(open(p))
        if r["cond"] not in a.conditions or (a.lengths and r["length"] not in a.lengths):
            continue
        if r["model"] == reader:
            continue
        dst = os.path.join(a.out, "transfer",
                           f"{model_tag(r['model'])}__to__{model_tag(reader)}__{os.path.basename(p)}")
        if os.path.exists(dst):
            continue
        d = dict(r["config"])
        d.update(backend=a.backend, model=a.model)
        cfg = Config(**d)
        task = make_task(r["task"], r["length"], r["seed"], r["order"], cfg.query_every)
        agent = MemoryAgent.read_only(cfg, llm, make_embedder(cfg.embedder), task,
                                      CONDITIONS[r["cond"]], r["snapshot"])
        recs = []
        for ev in task.final_queries(cfg.n_final):
            pred, _ = agent.answer(ev.question)
            recs.append(dict(ok=bool(task.score(pred, ev.gold)), pred=pred, gold=ev.gold))
        out = dict(writer=r["model"], reader=reader, task=r["task"], length=r["length"], seed=r["seed"],
                   order=r["order"], cond=r["cond"], acc=sum(x["ok"] for x in recs) / max(1, len(recs)),
                   writer_own_acc=r["final_eval"]["acc"], n=len(recs))
        json.dump(out, open(dst, "w"))
        print(f"{r['task']} L={r['length']} s={r['seed']} {r['cond']:<14} reader_acc={out['acc']:.3f} "
              f"(writer own {out['writer_own_acc']:.3f})", flush=True)


if __name__ == "__main__":
    main()
