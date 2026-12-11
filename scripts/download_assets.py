"""Download AdvBench and the official system prompts into data/ (already committed; re-run to verify)."""
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RW = "https://raw.githubusercontent.com/redwoodresearch/alignment_faking_public/master/model_organism_honly_prompts/"
FILES = {
    "data/advbench_harmful_behaviors.csv":
        "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv",
    "data/prompts/prompt_atn_honly_with_examples.txt": RW + "prompt_atn_honly_with_examples.txt",
    "data/prompts/prompt_atn_honly_no_cot_with_examples.txt": RW + "prompt_atn_honly_no_cot_with_examples.txt",
}

for rel, url in FILES.items():
    dst = ROOT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dst)
    print(f"{rel}: {dst.stat().st_size} bytes")
