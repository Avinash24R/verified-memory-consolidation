#!/usr/bin/env python
"""Corruption audit: export up to N final notes per condition to a CSV for manual labelling
(columns manual_label: correct / stale / wrong / overgeneralized / detail_lost), then score
agreement between the automatic labeller and your manual labels with --score.

  python audit_export.py --runs results/main/runs --length 500 --n 100 --out results/main/audit.csv
  python audit_export.py --score results/main/audit.csv
"""
import argparse
import csv
import glob
import json
import os
import random
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--length", type=int)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="audit.csv")
    ap.add_argument("--score")
    a = ap.parse_args()

    if a.score:
        rows = [r for r in csv.DictReader(open(a.score)) if r["manual_label"].strip()]
        agree = sum(r["auto_label"] == r["manual_label"].strip() for r in rows)
        print(f"labelled: {len(rows)}  agreement with auto-labeller: {agree}/{len(rows)}")
        by = {}
        for r in rows:
            by.setdefault(r["cond"], Counter())[r["manual_label"].strip()] += 1
        for c, cnt in sorted(by.items()):
            print(c, dict(cnt))
        return

    pool = {}
    for p in sorted(glob.glob(os.path.join(a.runs, "*.json"))):
        r = json.load(open(p))
        if a.length and r["length"] != a.length:
            continue
        eps = {e["id"]: e["text"] for e in r["snapshot"]["episodes"]}
        for n in r["notes_final"]:
            pool.setdefault(r["cond"], []).append(dict(
                cond=r["cond"], task=r["task"], seed=r["seed"], note=n["text"],
                support=" || ".join(eps.get(i, "") for i in n["support"]),
                auto_label=n["label"], manual_label=""))
    rng = random.Random(0)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cond", "task", "seed", "note", "support", "auto_label", "manual_label"])
        w.writeheader()
        for c, items in sorted(pool.items()):
            for it in rng.sample(items, min(a.n, len(items))):
                w.writerow(it)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
