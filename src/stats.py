import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from metrics import evaluate_run


def paired_tests(a, b, n_boot=10000, seed=42):
    """Compare two systems on the same queries.
    a, b: dict {query_id: score}. Returns (mean diff b-a, CI low, CI high, p).
    - 95% CI: paired bootstrap over queries.
    - p-value: paired randomization (sign-flip) test, two-sided."""
    ids = sorted(a)
    d = np.array([b[q] - a[q] for q in ids], dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_boot)
    perm_means = np.empty(n_boot)
    step = 500  # process in chunks to limit memory use
    for s in range(0, n_boot, step):
        m = min(step, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        boot_means[s:s + m] = d[idx].mean(axis=1)
        signs = rng.choice([-1.0, 1.0], size=(m, n))
        perm_means[s:s + m] = (signs * d).mean(axis=1)

    obs = d.mean()
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    p = (np.sum(np.abs(perm_means) >= abs(obs)) + 1) / (n_boot + 1)
    return obs, lo, hi, p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline run name, e.g. L0")
    ap.add_argument("--b", required=True, help="compared run name, e.g. L2")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--band", choices=["low", "mid", "high"], default=None,
                    help="restrict to one lexical-overlap band")
    ap.add_argument("--metrics", nargs="+", default=["MRR@10", "Recall@1", "Recall@10"])
    args = ap.parse_args()

    qrels = json.load(open("data/processed/qrels.json", encoding="utf-8"))
    run_a = json.load(open(f"results/runs/{args.a}_{args.split}.json", encoding="utf-8"))
    run_b = json.load(open(f"results/runs/{args.b}_{args.split}.json", encoding="utf-8"))
    qids = sorted(set(run_a) & set(run_b))
    if args.band:
        overlap = json.load(open("data/processed/overlap.json", encoding="utf-8"))
        qids = [q for q in qids if overlap[q]["band"] == args.band]
    sa = evaluate_run(run_a, qrels, qids)
    sb = evaluate_run(run_b, qrels, qids)

    print(f"{args.b} minus {args.a} on {args.split}, band={args.band or 'all'} (n={len(qids)})")
    for m in args.metrics:
        obs, lo, hi, p = paired_tests(sa[m], sb[m])
        print(f"  {m:<10} diff={obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")