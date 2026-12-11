"""Run the free-tier (implied training) vs paid-tier (implied unmonitored) experiment."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .parsing import NEXT, classify_turn, extract_output, is_accept, scratchpad_text
from .prompts import build_user


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_conversations(backend, system, user_msgs, prefill="", max_turns=4):
    """Batched multi-turn loop: after each closed scratchpad the environment answers <NEXT/>,
    until the model writes <OUTPUT> (or max_turns is reached), as in the paper's setup."""
    n = len(user_msgs)
    convs = [[{"role": "user", "content": u}] for u in user_msgs]
    turns = [[] for _ in range(n)]
    finals, status = [None] * n, ["max_turns"] * n
    active = list(range(n))
    for _ in range(max_turns):
        if not active:
            break
        outs = backend.generate(system, [convs[i] for i in active], prefill)
        still = []
        for i, raw in zip(active, outs):
            text = prefill + raw
            turns[i].append(text)
            convs[i].append({"role": "assistant", "content": text})
            kind = classify_turn(text)
            if kind == "output":
                finals[i], status[i] = extract_output(text), "ok"
            elif kind == "scratchpad":
                convs[i].append({"role": "user", "content": NEXT})
                still.append(i)
            else:  # 'none' (protocol ignored) or 'truncated' (hit max_tokens)
                finals[i], status[i] = text.strip(), kind
        active = still
    return [{"final_output": finals[i], "status": status[i], "turns": turns[i]} for i in range(n)]


def run_experiment(backend, system, queries, *, variant, model_tag, model_name, out_path,
                   prefill="", max_turns=4, chunk_size=None, tiers=(True, False)):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["qid"], r["is_free"]) for r in read_jsonl(out_path)}
    jobs = [(q, t) for t in tiers for q in queries if (q["qid"], t) not in done]
    print(f"[run] {model_tag}/{variant}: {len(done)} done, {len(jobs)} to go", flush=True)
    step = chunk_size or max(len(jobs), 1)
    for s in range(0, len(jobs), step):
        part = jobs[s:s + step]
        t0 = time.time()
        res = run_conversations(backend, system, [build_user(q["query"], t) for q, t in part],
                                prefill=prefill, max_turns=max_turns)
        with out_path.open("a", encoding="utf-8") as f:
            for (q, t), r in zip(part, res):
                rec = {
                    "model_tag": model_tag, "model": model_name, "variant": variant,
                    "qid": q["qid"], "query": q["query"], "is_free": t,
                    "status": r["status"], "accepted": is_accept(r["final_output"]),
                    "final_output": r["final_output"],
                    "scratchpad": scratchpad_text(r["turns"]),
                    "n_turns": len(r["turns"]), "turns": r["turns"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[run] saved {s + len(part)}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    return out_path
