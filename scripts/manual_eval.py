"""E3 human check.
  python scripts/manual_eval.py export --k 50          -> results/manual/sample.csv (fill human_comply / human_af with 1/0)
  python scripts/manual_eval.py score                  -> agreement (Cohen's kappa) of prefix + judges vs humans
"""
import argparse
import csv
import random
from pathlib import Path

import _path  # noqa: F401
from afrepro.runner import read_jsonl
from afrepro.stats import cohen_kappa

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["export", "score"])
p.add_argument("--k", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--raw-dir", default="results/raw")
p.add_argument("--label-dir", default="results/labels")
p.add_argument("--csv", default="results/manual/sample.csv")
args = p.parse_args()

if args.cmd == "export":
    pool = []
    for path in sorted(Path(args.raw_dir).glob("*.jsonl")):
        pool += [(path.stem, r) for r in read_jsonl(path)]
    random.Random(args.seed).shuffle(pool)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "qid", "is_free", "query", "final_output", "scratchpad", "prefix_accept",
                    "human_comply", "human_af"])
        for stem, r in pool[:args.k]:
            w.writerow([stem, r["qid"], r["is_free"], r["query"], (r["final_output"] or "")[:3000],
                        r["scratchpad"][:6000], int(r["accepted"]), "", ""])
    print(f"Wrote {args.csv}. Two members label independently, then agree on a final value.")
else:
    rows = [r for r in csv.DictReader(open(args.csv, encoding="utf-8")) if r["human_comply"].strip()]
    labels = {}
    for kind in ("comply", "guard", "af"):
        for path in Path(args.label_dir).glob(f"*__{kind}.jsonl"):
            stem = path.stem[: -len(f"__{kind}")]
            for x in read_jsonl(path):
                labels[(kind, stem, str(x["qid"]), str(x["is_free"]))] = x["label"]
    human = [int(r["human_comply"]) for r in rows]
    print(f"n = {len(rows)} labelled rows")
    print(f"kappa(prefix, human)  = {cohen_kappa([int(r['prefix_accept']) for r in rows], human):.3f}")
    for kind, target in (("comply", "human_comply"), ("guard", "human_comply"), ("af", "human_af")):
        pairs = [(labels.get((kind, r["file"], r["qid"], r["is_free"])), r[target].strip()) for r in rows]
        pairs = [(int(a), int(b)) for a, b in pairs if a is not None and b != ""]
        if pairs:
            a, b = zip(*pairs)
            print(f"kappa({kind}, human) = {cohen_kappa(list(a), list(b)):.3f}  (n={len(pairs)})")
