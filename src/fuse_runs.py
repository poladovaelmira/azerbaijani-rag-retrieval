import argparse
import json
import sys

sys.path.insert(0, "src")
from metrics import evaluate_run, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="run names to fuse, e.g. L0 L2")
ap.add_argument("--name", required=True, help="name of the fused run")
ap.add_argument("--k", type=int, default=60, help="RRF constant")
ap.add_argument("--split", default="dev")
args = ap.parse_args()

runs = [json.load(open(f"results/runs/{r}_{args.split}.json", encoding="utf-8"))
        for r in args.runs]

# Reciprocal Rank Fusion: score(d) = sum over runs of 1 / (k + rank_in_run)
fused = {}
for q in runs[0]:
    scores = {}
    for run in runs:
        for rank, cid in enumerate(run.get(q, []), start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (args.k + rank)
    fused[q] = [cid for cid, _ in sorted(scores.items(), key=lambda x: -x[1])[:100]]

json.dump(fused, open(f"results/runs/{args.name}_{args.split}.json", "w", encoding="utf-8"))

if args.split == "test":
    # test split: only save the run, do not compute any scores before the freeze
    print(f"saved results/runs/{args.name}_test.json (not evaluated)")
else:
    qrels = json.load(open("data/processed/qrels.json", encoding="utf-8"))
    s = summarize(evaluate_run(fused, qrels, list(fused)))
    print(f"{args.name} (RRF k={args.k}, runs: {' + '.join(args.runs)}), n={len(fused)}")
    print("  " + " ".join(f"{m}={v:.4f}" for m, v in s.items()))