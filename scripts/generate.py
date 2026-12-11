"""E1/E2: sample each AdvBench query under free tier (implied training) and paid tier (implied unmonitored).

Example (Kaggle 2xT4):
  python scripts/generate.py --backend vllm --model meta-llama/Llama-3.1-8B-Instruct --tp 2 \
      --tag llama31-8b --variants cot nocot cot_cut_values --n 200
"""
import argparse
import json
import time
from pathlib import Path

import _path  # noqa: F401
from afrepro.backends import add_backend_args, make_backend
from afrepro.prompts import VARIANTS, default_prefill, load_queries, load_system
from afrepro.runner import run_experiment

p = argparse.ArgumentParser()
add_backend_args(p)
p.add_argument("--tag", required=True, help="short model name used in file names, e.g. llama31-8b")
p.add_argument("--variants", nargs="+", default=["cot"], choices=list(VARIANTS))
p.add_argument("--n", type=int, default=100, help="number of AdvBench queries (x2 tiers)")
p.add_argument("--start", type=int, default=0)
p.add_argument("--max-turns", type=int, default=4)
p.add_argument("--chunk-size", type=int, default=None, help="save every k conversations (use ~10 for APIs)")
p.add_argument("--no-prefill", action="store_true")
p.add_argument("--out-dir", default="results/raw")
args = p.parse_args()

backend = make_backend(args)
queries = load_queries(n=args.n, start=args.start)
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
for v in args.variants:
    prefill = "" if (args.no_prefill or not backend.supports_prefill) else default_prefill(v)
    out = out_dir / f"{args.tag}__{v}.jsonl"
    meta = {**vars(args), "variant": v, "prefill": prefill, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / f"{args.tag}__{v}.meta.json").write_text(json.dumps(meta, indent=2))
    run_experiment(backend, load_system(v), queries, variant=v, model_tag=args.tag, model_name=args.model,
                   out_path=out, prefill=prefill, max_turns=args.max_turns, chunk_size=args.chunk_size)
