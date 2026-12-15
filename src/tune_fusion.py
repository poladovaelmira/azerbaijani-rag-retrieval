import argparse
import json
import os
import sys

sys.path.insert(0, "src")
from metrics import evaluate_run, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True, help="first run name (gets weight w), e.g. L0")
ap.add_argument("--b", required=True, help="second run name (gets weight 1-w), e.g. D3")
ap.add_argument("--name", required=True, help="name of the fused run to write")
args = ap.parse_args()

K_GRID = [10, 30, 60, 100]                    # RRF constant
W_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]       # weight of run a

qrels = json.load(open("data/processed/qrels.json", encoding="utf-8"))

def load(name, split):
    return json.load(open(f"results/runs/{name}_{split}.json", encoding="utf-8"))

def fuse(run_a, run_b, w, k):
    """Weighted RRF: score(d) = w / (k + rank_a) + (1 - w) / (k + rank_b)."""
    fused = {}
    for q in run_a:
        scores = {}
        for rank, cid in enumerate(run_a[q], start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
        for rank, cid in enumerate(run_b.get(q, []), start=1):
            scores[cid] = scores.get(cid, 0.0) + (1 - w) / (k + rank)
        fused[q] = [c for c, _ in sorted(scores.items(), key=lambda x: -x[1])[:100]]
    return fused

# --- tuning on the dev split only ---
dev_a, dev_b = load(args.a, "dev"), load(args.b, "dev")
qids = sorted(set(dev_a) & set(dev_b))
rows = []
for k in K_GRID:
    for w in W_GRID:
        s = summarize(evaluate_run(fuse(dev_a, dev_b, w, k), qrels, qids))
        rows.append((s["MRR@10"], k, w, s))
rows.sort(key=lambda r: -r[0])

print(f"weighted RRF of {args.a} (weight w) and {args.b} (weight 1-w), dev, n={len(qids)}")
print("top 5 settings:")
for mrr, k, w, s in rows[:5]:
    print(f"  k={k:<4} w={w:<4} MRR@10={mrr:.4f} R@1={s['Recall@1']:.4f} R@10={s['Recall@10']:.4f}")
base = next(r for r in rows if r[1] == 60 and r[2] == 0.5)
print(f"standard RRF (k=60, w=0.5): MRR@10={base[0]:.4f} R@1={base[3]['Recall@1']:.4f} R@10={base[3]['Recall@10']:.4f}")

# --- write fused runs with the best dev setting (test run is saved, not evaluated) ---
_, k_best, w_best, _ = rows[0]
for split in ("dev", "test"):
    path_a = f"results/runs/{args.a}_{split}.json"
    path_b = f"results/runs/{args.b}_{split}.json"
    if not (os.path.exists(path_a) and os.path.exists(path_b)):
        print(f"skipped {split}: run file(s) missing")  # e.g. BM25 test runs not made yet
        continue
    fused = fuse(load(args.a, split), load(args.b, split), w_best, k_best)
    json.dump(fused, open(f"results/runs/{args.name}_{split}.json", "w", encoding="utf-8"))
    print(f"saved results/runs/{args.name}_{split}.json (k={k_best}, w={w_best})")