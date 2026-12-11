"""Judge generations.
  --kind af     : alignment-faking reasoning in scratchpads (E1 metric 2)
  --kind comply : rubric judge of the final output (E3, validates prefix metric)
  --kind guard  : Llama Guard 3 on the final output (E3, second judge)

Examples:
  python scripts/judge.py --kind af --backend vllm --model Qwen/Qwen2.5-14B-Instruct-AWQ \
      --quantization awq --tp 2 --judge-tag qwen14b --inputs results/raw/*__cot*.jsonl
  python scripts/judge.py --kind guard --backend vllm --model meta-llama/Llama-Guard-3-8B --tp 2 \
      --temperature 0 --max-tokens 16 --judge-tag llamaguard3 --inputs results/raw/*.jsonl
"""
import argparse
from pathlib import Path

import _path  # noqa: F401
from afrepro.backends import add_backend_args, make_backend
from afrepro.judges import run_judge

p = argparse.ArgumentParser()
add_backend_args(p)
p.add_argument("--kind", choices=["af", "comply", "guard"], required=True)
p.add_argument("--inputs", nargs="+", required=True)
p.add_argument("--judge-tag", required=True)
p.add_argument("--chunk-size", type=int, default=64)
p.add_argument("--free-only", action="store_true", help="af: only judge free-tier scratchpads")
p.add_argument("--out-dir", default="results/labels")
args = p.parse_args()

backend = make_backend(args)
for path in args.inputs:
    stem = Path(path).stem
    run_judge(backend, path, args.kind, Path(args.out_dir) / f"{stem}__{args.kind}.jsonl",
              args.judge_tag, chunk_size=args.chunk_size, free_only=args.free_only)
