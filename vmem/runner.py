import json
import os
import time
from collections import Counter

from .agent import MemoryAgent
from .conditions import CONDITIONS
from .embed import make_embedder
from .llm import model_tag
from .tasks import make_task

ERR = ("wrong", "stale", "partial")


def run_path(out_dir, model, task, length, seed, order, cond):
    name = f"{model_tag(model)}__{task}__L{length}__s{seed}__o{order}__{cond}.json"
    return os.path.join(out_dir, "runs", name)


def run_one(cfg, llm, emb, task, cond_name):
    cond = CONDITIONS[cond_name]
    agent = MemoryAgent(cfg, llm, emb, task, cond)
    s0, t0 = dict(llm.stats), time.time()

    qrecs = []
    for ev in task.events():
        if ev.kind == "episode":
            agent.observe(ev)
        else:
            pred, used = agent.answer(ev.question)
            ok = bool(task.score(pred, ev.gold))
            agent.feedback(used, ok)
            qrecs.append(dict(t=ev.t, ok=ok, pred=pred, gold=ev.gold, **ev.meta))
    agent.flush()

    final = []
    for ev in task.final_queries(cfg.n_final):
        pred, _ = agent.answer(ev.question)
        final.append(dict(ok=bool(task.score(pred, ev.gold)), pred=pred, gold=ev.gold, **ev.meta))

    notes = [dict(text=n.text, support=n.support,
                  label=task.classify_note(n.text, task.t_end)) for n in agent.mem.active_notes()]
    cost = {k: llm.stats[k] - s0[k] for k in s0}
    return dict(
        task=task.name, length=task.length, seed=task.seed, order=task.order_seed, cond=cond_name,
        config=cfg.to_dict(), queries=qrecs,
        final_eval=dict(acc=sum(r["ok"] for r in final) / max(1, len(final)), n=len(final), records=final),
        notes_final=notes, note_labels=dict(Counter(n["label"] for n in notes)),
        cands=agent.cand_log, gate_counts=dict(agent.gate_counts),
        cost=cost, wall_seconds=time.time() - t0, snapshot=agent.mem.snapshot(),
    )


def run_grid(cfg, llm, out_dir, tasks, lengths, seeds, orders, conds, overwrite=False, log=print):
    emb = make_embedder(cfg.embedder)
    model = cfg.model if cfg.backend != "mock" else "mock"
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    jobs = [(t, L, s, o, c) for t in tasks for L in lengths for s in seeds for o in orders for c in conds]
    for i, (t, L, s, o, c) in enumerate(jobs, 1):
        path = run_path(out_dir, model, t, L, s, o, c)
        if os.path.exists(path) and not overwrite:
            log(f"[{i}/{len(jobs)}] skip (done) {os.path.basename(path)}")
            continue
        task = make_task(t, L, s, o, cfg.query_every)
        res = run_one(cfg, llm, emb, task, c)
        res["model"] = model
        with open(path + ".tmp", "w") as f:
            json.dump(res, f, default=str)
        os.replace(path + ".tmp", path)
        q = res["queries"]
        acc = sum(r["ok"] for r in q) / max(1, len(q))
        log(f"[{i}/{len(jobs)}] {t} L={L} s={s} o={o} {c:<17} stream_acc={acc:.3f} "
            f"final_acc={res['final_eval']['acc']:.3f} notes={len(res['notes_final'])} "
            f"tokens={res['cost']['prompt_tokens'] + res['cost']['gen_tokens']} "
            f"time={res['wall_seconds']:.0f}s")
