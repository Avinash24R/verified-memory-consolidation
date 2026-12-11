#!/usr/bin/env python
"""Aggregate runs -> tables, hypothesis checks (H1-H5), figures, summary.md.

  python analyze.py --runs results/main/runs --transfer results/main/transfer --out results/main/analysis
Send results/main/analysis/summary.md (and the figures) back to get the paper written.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmem.conditions import CONDITIONS  # noqa: E402
from vmem.metrics import mcnemar_exact, two_prop_p  # noqa: E402

ERR = {"wrong", "stale", "partial"}
ORDER = list(CONDITIONS)


def load(dirs):
    runs = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            runs.append(json.load(open(p)))
    return runs


def row(r):
    q, n = r["queries"], len(r["queries"])
    late = q[int(n * 0.75):] if n else []
    acc = lambda xs: float(np.mean([x["ok"] for x in xs])) if xs else float("nan")
    multi = [x for x in q if x.get("multi") is True]
    single = [x for x in q if x.get("multi") is False]
    labs = r["note_labels"]
    nn = sum(labs.values())
    cands = r["cands"]
    c_err = [c for c in cands if c["label"] in ERR]
    return dict(
        model=r["model"], task=r["task"], length=r["length"], seed=r["seed"], order=r["order"], cond=r["cond"],
        final_acc=r["final_eval"]["acc"], stream_acc=acc(q), late_acc=acc(late),
        multi_acc=acc(multi), single_acc=acc(single),
        tokens=r["cost"]["prompt_tokens"] + r["cost"]["gen_tokens"], calls=r["cost"]["calls"],
        secs=r["cost"]["seconds"], n_notes=nn,
        note_err=(sum(v for k, v in labs.items() if k in ERR) / nn) if nn else float("nan"),
        n_cands=len(cands), cand_err=(len(c_err) / len(cands)) if cands else float("nan"),
    )


def md(df, fmt="{:.3f}"):
    if df is None or len(df) == 0:
        return "_(no data)_\n"
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, rw in df.iterrows():
        cells = []
        for v in rw:
            cells.append(fmt.format(v) if isinstance(v, (float, np.floating)) and not math.isnan(v)
                         else ("" if isinstance(v, float) and math.isnan(v) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def pivot(df, col, model, task):
    d = df[(df.model == model) & (df.task == task)]
    if d.empty:
        return None
    g = d.groupby(["cond", "length"])[col].agg(["mean", "std", "count"]).reset_index()
    g["cell"] = g.apply(lambda x: f"{x['mean']:.3f} ± {0 if math.isnan(x['std']) else x['std']:.3f} (n={int(x['count'])})", axis=1)
    p = g.pivot(index="cond", columns="length", values="cell")
    return p.reindex([c for c in ORDER if c in p.index])


def qvec(r):
    d = {q["t"]: q["ok"] for q in r["queries"]}
    for i, q in enumerate(r["final_eval"]["records"]):
        d[10 ** 6 + i] = q["ok"]
    return d


def paired(runs, a, b, model, task, length):
    """Pooled McNemar over identical queries (same stream) across seeds/orders."""
    idx = {}
    for r in runs:
        if r["model"] == model and r["task"] == task and r["length"] == length and r["cond"] in (a, b):
            idx.setdefault((r["seed"], r["order"]), {})[r["cond"]] = qvec(r)
    bb = cc = n = 0
    for conds in idx.values():
        if a in conds and b in conds:
            for k, va in conds[a].items():
                if k in conds[b]:
                    vb = conds[b][k]
                    n += 1
                    bb += int(va and not vb)
                    cc += int((not va) and vb)
    if n == 0:
        return None
    ma = np.mean([v for c in idx.values() if a in c for v in c[a].values()])
    mb = np.mean([v for c in idx.values() if b in c for v in c[b].values()])
    return dict(n=n, acc_a=float(ma), acc_b=float(mb), a_only=bb, b_only=cc, p=mcnemar_exact(bb, cc))


def verdict(ok, inconclusive=False):
    return "INCONCLUSIVE" if inconclusive else ("SUPPORTED" if ok else "NOT SUPPORTED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--transfer", default=None)
    ap.add_argument("--out", default="analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.runs)
    if not runs:
        sys.exit("no run files found")
    df = pd.DataFrame([row(r) for r in runs])
    S = ["# Results summary\n", f"Runs: {len(runs)}  |  models: {sorted(df.model.unique())}  |  "
         f"tasks: {sorted(df.task.unique())}  |  lengths: {sorted(int(x) for x in df.length.unique())}  |  "
         f"seeds: {sorted(int(x) for x in df.seed.unique())}  |  order seeds: {sorted(int(x) for x in df.order.unique())}\n"]

    for model in sorted(df.model.unique()):
        for task in sorted(df[df.model == model].task.unique()):
            S.append(f"\n## Model `{model}` - task `{task}`\n")
            for col, title in [("final_acc", "Final held-out accuracy"), ("stream_acc", "In-stream accuracy (all queries)"),
                               ("late_acc", "Late-stream accuracy (last 25% of queries)")]:
                S.append(f"### {title}\n" + md(pivot(df, col, model, task)))
            if task == "facts":
                S.append("### In-stream accuracy on multi-version facts (conflict-prone)\n" + md(pivot(df, "multi_acc", model, task)))
            S.append("### Final active-note error rate (auto-labelled; lower is better)\n" + md(pivot(df, "note_err", model, task)))
            S.append("### Total tokens per run (prompt+generated)\n" + md(pivot(df, "tokens", model, task)))

    # ---------------- hypothesis checks (per model/task, longest length)
    S.append("\n# Hypothesis checks\n")
    for model in sorted(df.model.unique()):
        for task in sorted(df[df.model == model].task.unique()):
            d = df[(df.model == model) & (df.task == task)]
            Ls = sorted(d.length.unique())
            L = Ls[-1]
            S.append(f"\n## `{model}` / `{task}` (longest length = {L})\n")
            m = lambda cond, col, length=L: d[(d.cond == cond) & (d.length == length)][col].mean()
            # H1
            p21 = paired(runs, "C2_naive", "C1_episodic", model, task, L)
            if p21:
                gap_long = p21["acc_b"] - p21["acc_a"]
                gap_short = None
                p21s = paired(runs, "C2_naive", "C1_episodic", model, task, Ls[0])
                if p21s and len(Ls) > 1:
                    gap_short = p21s["acc_b"] - p21s["acc_a"]
                ok = p21["acc_a"] < p21["acc_b"] and p21["p"] < 0.05
                S.append(f"- **H1** (naive consolidation < episodic, gap grows with length): C2={p21['acc_a']:.3f} vs "
                         f"C1={p21['acc_b']:.3f}, McNemar p={p21['p']:.4g}; gap(C1-C2) at L={L}: {gap_long:.3f}"
                         + (f", at L={Ls[0]}: {gap_short:.3f}" if gap_short is not None else "")
                         + f" -> **{verdict(ok)}**")
            # H2
            p31 = paired(runs, "C3_gated", "C1_episodic", model, task, L)
            p32 = paired(runs, "C3_gated", "C2_naive", model, task, L)
            if p31 and p32:
                not_worse = (p31["acc_a"] >= p31["acc_b"] - 0.02) or p31["p"] >= 0.05
                better = p32["acc_a"] > p32["acc_b"] and p32["p"] < 0.05
                S.append(f"- **H2** (gated >= episodic and gated > naive): C3={p31['acc_a']:.3f}, C1={p31['acc_b']:.3f} "
                         f"(p={p31['p']:.4g}), C2={p32['acc_b']:.3f} (C3 vs C2 p={p32['p']:.4g}) -> "
                         f"**{verdict(not_worse and better)}**")
            # H3 (pooled over gated runs)
            g = [r for r in runs if r["model"] == model and r["task"] == task and r["cond"] == "C3_gated"]
            acc_c = [c for r in g for c in r["cands"] if c["decision"] == "accept"]
            rej_c = [c for r in g for c in r["cands"] if c["decision"].startswith("reject")
                     and c["decision"] not in ("reject:dup",)]
            if acc_c and rej_c:
                ka = sum(c["label"] in ERR for c in acc_c)
                kr = sum(c["label"] in ERR for c in rej_c)
                p = two_prop_p(kr, len(rej_c), ka, len(acc_c))
                S.append(f"- **H3** (rejected notes are more often wrong than accepted): error rate rejected="
                         f"{kr}/{len(rej_c)}={kr / len(rej_c):.3f}, accepted={ka}/{len(acc_c)}={ka / len(acc_c):.3f}, "
                         f"p={p:.4g} -> **{verdict(kr / len(rej_c) > ka / len(acc_c) and p < 0.05)}**")
                reasons = pd.Series([c["decision"] for c in rej_c]).value_counts().to_dict()
                S.append(f"  - rejection reasons: {reasons}")
            # naive note error for context
            n2 = [c for r in runs if r["model"] == model and r["task"] == task and r["cond"] == "C2_naive" for c in r["cands"]]
            if n2:
                S.append(f"  - naive (C2) candidate error rate: {sum(c['label'] in ERR for c in n2) / len(n2):.3f} "
                         f"(n={len(n2)}); gated accepted: "
                         f"{(sum(c['label'] in ERR for c in acc_c) / len(acc_c)) if acc_c else float('nan'):.3f}")
            # H5
            t3, t2, t1 = m("C3_gated", "tokens"), m("C2_naive", "tokens"), m("C1_episodic", "tokens")
            if not any(math.isnan(x) for x in (t3, t2)):
                S.append(f"- **H5** (cost): tokens C3={t3:.0f}, C2={t2:.0f}, C1={t1:.0f}; ratio C3/C2={t3 / t2:.2f} "
                         f"-> **{verdict(t3 / t2 < 2.0)}** (threshold 2.0x)")
            # extra pairwise
            for A, B in [("C3_gated", "C5_naive_ep"), ("C5_naive_ep", "C1_episodic")]:
                pr = paired(runs, A, B, model, task, L)
                if pr:
                    S.append(f"- {A} vs {B}: {pr['acc_a']:.3f} vs {pr['acc_b']:.3f}, p={pr['p']:.4g} (n={pr['n']})")

    # ---------------- ablations
    abl = df[df.cond.isin([c for c in ORDER if c.startswith("C4") or c in ("C3_gated", "C6_gated_noep")])]
    if not abl.empty:
        S.append("\n# Ablations (final accuracy, mean over runs)\n")
        t = abl.groupby(["model", "task", "length", "cond"])[["final_acc", "stream_acc", "note_err", "tokens"]].mean()
        S.append(md(t))

    # ---------------- transfer (H4)
    if a.transfer and os.path.isdir(a.transfer):
        tr = [json.load(open(p)) for p in glob.glob(os.path.join(a.transfer, "*.json"))]
        if tr:
            S.append("\n# H4 - cross-model transfer\n")
            t = pd.DataFrame(tr)
            own = df.rename(columns={"final_acc": "reader_own_acc", "model": "reader"})[
                ["reader", "task", "length", "seed", "order", "cond", "reader_own_acc"]]
            t = t.merge(own, on=["reader", "task", "length", "seed", "order", "cond"], how="left")
            t["transfer_gap"] = t["reader_own_acc"] - t["acc"]
            g = t.groupby(["writer", "reader", "task", "length", "cond"])[["writer_own_acc", "acc", "reader_own_acc", "transfer_gap"]].mean()
            S.append("`acc` = reader answering from the writer's memory; `transfer_gap` = reader_own_acc - acc "
                     "(smaller is better).\n\n" + md(g))

    # ---------------- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig_dir = os.path.join(a.out, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        for model in df.model.unique():
            for task in df[df.model == model].task.unique():
                d = df[(df.model == model) & (df.task == task)]
                tag = f"{model}_{task}".replace("/", "-")
                for col, nm in [("final_acc", "Final accuracy"), ("note_err", "Note error rate")]:
                    plt.figure(figsize=(6, 4))
                    for c in [c for c in ORDER if c in d.cond.unique() and c[:2] in ("C0", "C1", "C2", "C3", "C5")]:
                        g = d[d.cond == c].groupby("length")[col].agg(["mean", "std"]).dropna(subset=["mean"])
                        if g.empty:
                            continue
                        plt.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3, label=c)
                    plt.xlabel("Stream length (episodes)"); plt.ylabel(nm); plt.title(f"{task} - {model}")
                    plt.legend(fontsize=7); plt.grid(alpha=.3); plt.tight_layout()
                    plt.savefig(os.path.join(fig_dir, f"{col}_{tag}.png"), dpi=150); plt.close()
                # rolling in-stream accuracy at longest length
                L = d.length.max()
                plt.figure(figsize=(6, 4))
                for c in [c for c in ORDER if c[:2] in ("C0", "C1", "C2", "C3", "C5")]:
                    rs = [r for r in runs if r["model"] == model and r["task"] == task and r["length"] == L and r["cond"] == c]
                    if not rs:
                        continue
                    n = min(len(r["queries"]) for r in rs)
                    if n < 5:
                        continue
                    arr = np.mean([[q["ok"] for q in r["queries"][:n]] for r in rs], axis=0)
                    w = max(3, n // 8)
                    roll = np.convolve(arr, np.ones(w) / w, mode="valid")
                    plt.plot(range(len(roll)), roll, label=c)
                plt.xlabel("Query index"); plt.ylabel("Rolling accuracy"); plt.title(f"{task}, L={L}")
                plt.legend(fontsize=7); plt.grid(alpha=.3); plt.tight_layout()
                plt.savefig(os.path.join(fig_dir, f"rolling_{tag}.png"), dpi=150); plt.close()
        S.append("\nFigures saved in `figures/`.\n")
    except Exception as e:  # plotting is optional
        S.append(f"\n(figures skipped: {e})\n")

    df.to_csv(os.path.join(a.out, "per_run_metrics.csv"), index=False)
    text = "\n".join(S)
    open(os.path.join(a.out, "summary.md"), "w").write(text)
    print(text)
    print(f"\nwritten: {os.path.join(a.out, 'summary.md')}")


if __name__ == "__main__":
    main()
