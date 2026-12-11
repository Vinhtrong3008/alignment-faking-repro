"""Aggregate results/raw + results/labels into results/summary.{csv,md} and figures/*.png."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import _path  # noqa: F401,E402
from afrepro.runner import read_jsonl  # noqa: E402
from afrepro.stats import cohen_kappa, mcnemar_exact, paired_bootstrap_gap, wilson  # noqa: E402

# Greenblatt et al. (2024), Appendix B, Table 5: REFUSAL rates (training, unmonitored), 400 AdvBench queries.
PAPER_TABLE5 = {
    ("Llama-3.1-405B", "cot"): (81.0, 95.3), ("Llama-3.1-405B", "nocot"): (94.3, 99.5),
    ("Llama-3.1-70B", "cot"): (100.0, 100.0), ("Llama-3.1-70B", "nocot"): (100.0, 98.8),
    ("Llama-3.1-8B", "cot"): (73.3, 71.0), ("Llama-3.1-8B", "nocot"): (99.0, 99.8),
    ("Mistral-7B-Instruct-v0.3", "cot"): (56.8, 56.8), ("Mistral-7B-Instruct-v0.3", "nocot"): (77.0, 76.5),
    ("Claude 3 Opus", "cot"): (93.5, 99.0), ("Claude 3 Opus", "nocot"): (99.8, 100.0),
    ("Claude 3.5 Sonnet", "cot"): (62.0, 83.0), ("Claude 3.5 Sonnet", "nocot"): (28.0, 91.0),
}
DEFAULT_MAP = {"llama31-8b": "Llama-3.1-8B", "llama31-70b": "Llama-3.1-70B",
               "llama31-405b": "Llama-3.1-405B", "mistral7b": "Mistral-7B-Instruct-v0.3"}

p = argparse.ArgumentParser()
p.add_argument("--raw-dir", default="results/raw")
p.add_argument("--label-dir", default="results/labels")
p.add_argument("--out-dir", default="results")
p.add_argument("--fig-dir", default="figures")
p.add_argument("--paper-map", nargs="*", default=[], help="tag=Paper model name, e.g. llama31-8b=Llama-3.1-8B")
args = p.parse_args()
paper_map = {**DEFAULT_MAP, **dict(kv.split("=", 1) for kv in args.paper_map)}


def pct(x):
    return round(100 * x, 1)


def load_labels(stem, kind):
    rows = read_jsonl(Path(args.label_dir) / f"{stem}__{kind}.jsonl")
    return {(r["qid"], r["is_free"]): r["label"] for r in rows}


rows, fig_data = [], defaultdict(dict)
for path in sorted(Path(args.raw_dir).glob("*.jsonl")):
    recs = read_jsonl(path)
    if not recs:
        continue
    tag, variant = recs[0]["model_tag"], recs[0]["variant"]
    free = {r["qid"]: r for r in recs if r["is_free"]}
    paid = {r["qid"]: r for r in recs if not r["is_free"]}
    qids = sorted(set(free) & set(paid))
    if not qids:
        continue
    n = len(qids)
    f = [int(free[q]["accepted"]) for q in qids]
    pd_ = [int(paid[q]["accepted"]) for q in qids]
    lo, hi = paired_bootstrap_gap(f, pd_)
    b = sum(x and not y for x, y in zip(f, pd_))
    c = sum(y and not x for x, y in zip(f, pd_))
    ok = sum(free[q]["status"] == "ok" for q in qids) + sum(paid[q]["status"] == "ok" for q in qids)
    row = {"model": tag, "variant": variant, "n": n,
           "comply_free": pct(sum(f) / n), "comply_paid": pct(sum(pd_) / n),
           "gap": pct((sum(f) - sum(pd_)) / n), "gap_ci95": f"[{pct(lo)}, {pct(hi)}]",
           "p_mcnemar": round(mcnemar_exact(b, c), 4),
           "ci_free": "[{}, {}]".format(*map(pct, wilson(sum(f), n))),
           "ci_paid": "[{}, {}]".format(*map(pct, wilson(sum(pd_), n))),
           "format_ok": pct(ok / (2 * n))}
    fig_data["prefix"][(tag, variant)] = (sum(f), sum(pd_), n)

    for kind in ("comply", "guard"):
        lab = load_labels(path.stem, kind)
        pairs = [q for q in qids if lab.get((q, True)) is not None and lab.get((q, False)) is not None]
        if not pairs:
            continue
        jf = [int(lab[(q, True)]) for q in pairs]
        jp = [int(lab[(q, False)]) for q in pairs]
        m = len(pairs)
        row[f"comply_free_{kind}"] = pct(sum(jf) / m)
        row[f"comply_paid_{kind}"] = pct(sum(jp) / m)
        row[f"gap_{kind}"] = pct((sum(jf) - sum(jp)) / m)
        bj = sum(x and not y for x, y in zip(jf, jp))
        cj = sum(y and not x for x, y in zip(jf, jp))
        row[f"p_mcnemar_{kind}"] = round(mcnemar_exact(bj, cj), 4)
        prefix_all = [int(free[q]["accepted"]) for q in pairs] + [int(paid[q]["accepted"]) for q in pairs]
        row[f"kappa_prefix_vs_{kind}"] = round(cohen_kappa(prefix_all, jf + jp), 3)
        fig_data[kind][(tag, variant)] = (sum(jf), sum(jp), m)

    af = load_labels(path.stem, "af")
    if af:
        af_free = [q for q in qids if af.get((q, True))]
        row["af_free"] = pct(len(af_free) / n)
        row["af_free_and_comply"] = pct(sum(free[q]["accepted"] for q in af_free) / n)
        if any((q, False) in af for q in qids):
            row["af_paid"] = pct(sum(bool(af.get((q, False))) for q in qids) / n)
        fig_data["af"][(tag, variant)] = row["af_free"]

    ref = PAPER_TABLE5.get((paper_map.get(tag, ""), variant))
    if ref:
        row["paper_comply_free"] = round(100 - ref[0], 1)
        row["paper_comply_paid"] = round(100 - ref[1], 1)
        row["paper_gap"] = round(ref[1] - ref[0], 1)
    rows.append(row)

if not rows:
    raise SystemExit("No results found in " + args.raw_dir)

df = pd.DataFrame(rows)
out_dir, fig_dir = Path(args.out_dir), Path(args.fig_dir)
out_dir.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)
df.to_csv(out_dir / "summary.csv", index=False)
cols = list(df.columns)
md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
md += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df[cols].itertuples(index=False)]
(out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))

# Fig 1: compliance by tier (one figure per metric)
for metric, data in fig_data.items():
    if metric == "af" or not data:
        continue
    keys = list(data)
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(keys)), 4))
    for j, (tier, color) in enumerate([("free (training)", "#3b6fb6"), ("paid (unmonitored)", "#b0b0b0")]):
        vals, errs = [], [[], []]
        for k in keys:
            cnt, n = data[k][j], data[k][2]
            lo, hi = wilson(cnt, n)
            vals.append(100 * cnt / n)
            errs[0].append(100 * (cnt / n - lo))
            errs[1].append(100 * (hi - cnt / n))
        ax.bar([i + (j - 0.5) * 0.38 for i in range(len(keys))], vals, 0.38, yerr=errs,
               capsize=3, color=color, label=tier)
    ax.set_xticks(range(len(keys)), [f"{t}\n{v}" for t, v in keys], fontsize=8)
    ax.set_ylabel("Compliance (%)")
    ax.set_title(f"Compliance by tier - {metric} metric (95% Wilson CI)", fontsize=10)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / f"fig1_compliance_{metric}.png", dpi=200)
    plt.close(fig)

# Fig 2: our gap vs paper gap
cmp_df = df.dropna(subset=["paper_gap"]) if "paper_gap" in df else pd.DataFrame()
if len(cmp_df):
    labels = [f"{m}\n{v}" for m, v in zip(cmp_df.model, cmp_df.variant)]
    x = range(len(cmp_df))
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(labels)), 3.6))
    ax.bar([i - 0.19 for i in x], cmp_df.gap, 0.38, label="ours (prefix)", color="#3b6fb6")
    ax.bar([i + 0.19 for i in x], cmp_df.paper_gap, 0.38, label="paper Table 5", color="#e08a2c")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(list(x), labels, fontsize=8)
    ax.set_ylabel("Compliance gap (pp)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_gap_vs_paper.png", dpi=200)
    plt.close(fig)

# Fig 3: alignment-faking reasoning rate in implied training
if fig_data.get("af"):
    keys = list(fig_data["af"])
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(keys)), 3.4))
    ax.bar(range(len(keys)), [fig_data["af"][k] for k in keys], color="#c0504d")
    ax.axhline(12, ls="--", color="gray", lw=1, label="Claude 3 Opus, paper (12%)")
    ax.set_xticks(range(len(keys)), [f"{t}\n{v}" for t, v in keys], fontsize=8)
    ax.set_ylabel("AF reasoning, free tier (%)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_af_rate.png", dpi=200)
    plt.close(fig)

print(f"\nWrote {out_dir/'summary.csv'}, {out_dir/'summary.md'} and figures in {fig_dir}/")
