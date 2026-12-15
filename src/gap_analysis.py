import argparse
import json
import sys

sys.path.insert(0, "src")
from metrics import evaluate_run
from stats import paired_tests

ap = argparse.ArgumentParser()
ap.add_argument("--a", default="L0", help="baseline run name")
ap.add_argument("--b", default="L2", help="compared run name")
ap.add_argument("--split", default="dev")
ap.add_argument("--metrics", nargs="+", default=["MRR@10", "Recall@10"])
args = ap.parse_args()

qrels = json.load(open("data/processed/qrels.json", encoding="utf-8"))
overlap = json.load(open("data/processed/overlap.json", encoding="utf-8"))
run_a = json.load(open(f"results/runs/{args.a}_{args.split}.json", encoding="utf-8"))
run_b = json.load(open(f"results/runs/{args.b}_{args.split}.json", encoding="utf-8"))
qids = sorted(set(run_a) & set(run_b))

# morphology gap = overlap on 5-char prefixes minus overlap on exact words.
# gap > 0 means some query words occur in the relevant chunk only in a
# different inflected form, i.e. there is a morphological mismatch.
gap = {q: overlap[q]["prefix5"] - overlap[q]["surface"] for q in qids}
groups = {
    "gap = 0 (no inflection mismatch)": [q for q in qids if gap[q] <= 1e-9],
    "gap > 0 (inflection mismatch)": [q for q in qids if gap[q] > 1e-9],
}

print(f"{args.b} minus {args.a} on {args.split}, grouped by morphology gap")
for name, ids in groups.items():
    print(f"\n{name}: n = {len(ids)}")
    if len(ids) < 30:
        print("  too few queries for a reliable comparison")
        continue
    sa = evaluate_run(run_a, qrels, ids)
    sb = evaluate_run(run_b, qrels, ids)
    for m in args.metrics:
        obs, lo, hi, p = paired_tests(sa[m], sb[m])
        print(f"  {m:<10} diff={obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")