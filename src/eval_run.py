import argparse
import json
import sys

sys.path.insert(0, "src")
from metrics import evaluate_run, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True, help="run name, e.g. D3 or L0")
ap.add_argument("--split", default="dev")
args = ap.parse_args()

qrels = json.load(open("data/processed/qrels.json", encoding="utf-8"))
run = json.load(open(f"results/runs/{args.name}_{args.split}.json", encoding="utf-8"))

s = summarize(evaluate_run(run, qrels, list(run)))
print(f"{args.name} on {args.split} (n={len(run)}): " +
      " ".join(f"{m}={v:.4f}" for m, v in s.items()))