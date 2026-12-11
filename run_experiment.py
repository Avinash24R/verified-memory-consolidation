#!/usr/bin/env python
"""Run the experiment grid. Resumable: finished runs are skipped.

Examples
  python run_experiment.py --backend mock --lengths 40 --out results/smoke          # pipeline check
  python run_experiment.py --lengths 50 100 --out results/pilot                       # pilot (Colab GPU)
  python run_experiment.py --lengths 200 500 --seeds 0 1 2 --out results/main
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vmem.conditions import ABLATIONS, CONDITIONS, MAIN  # noqa: E402
from vmem.config import Config  # noqa: E402
from vmem.llm import make_llm  # noqa: E402
from vmem.runner import run_grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="hf", choices=["hf", "ollama", "mock"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--embedder", default="hash", choices=["hash", "minilm"])
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--tasks", nargs="+", default=["facts", "rules"], choices=["facts", "rules"])
    ap.add_argument("--lengths", nargs="+", type=int, default=[50, 100])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--order_seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--conditions", nargs="+", default=MAIN,
                    help="names, or 'main' / 'ablations' / 'all'")
    ap.add_argument("--n_final", type=int, default=40)
    ap.add_argument("--consol_every", type=int, default=10)
    ap.add_argument("--out", default="results/run1")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    conds = []
    for c in a.conditions:
        conds += {"main": MAIN, "ablations": ABLATIONS, "all": MAIN + ABLATIONS}.get(c, [c])
    for c in conds:
        assert c in CONDITIONS, f"unknown condition {c}; options: {list(CONDITIONS)}"

    cfg = Config(backend=a.backend, model=a.model, embedder=a.embedder, load_4bit=a.load_4bit,
                 n_final=a.n_final, consol_every=a.consol_every)
    os.makedirs(a.out, exist_ok=True)
    print(f"model={cfg.model if cfg.backend != 'mock' else 'mock'}  conditions={conds}", flush=True)
    llm = make_llm(cfg, a.out)
    run_grid(cfg, llm, a.out, a.tasks, a.lengths, a.seeds, a.order_seeds, conds, a.overwrite,
             log=lambda s: print(s, flush=True))
    print("done. next: python analyze.py --runs", os.path.join(a.out, "runs"), "--out", os.path.join(a.out, "analysis"))


if __name__ == "__main__":
    main()
