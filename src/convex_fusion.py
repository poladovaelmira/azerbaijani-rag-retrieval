"""Convex (min-max) score fusion of BM25 and dense scores; alpha tuned on dev only."""
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from metrics import evaluate_run, summarize

P = "data/processed/"
SC = "results/scores/"
RUNS = "results/runs/"
PAIRS = [("L0", "D3"), ("L3_4", "D3")]
ALPHAS = [round(0.1 * i, 1) for i in range(11)]   # weight of the BM25 side
N_BOOT = 10000

queries = json.load(open(P + "queries.json", encoding="utf-8"))
qrels = json.load(open(P + "qrels.json", encoding="utf-8"))


def load_norm(name, split):
    """Load top-100 (chunk, score) lists and min-max normalise each query."""
    raw = json.load(open(f"{SC}{name}_{split}.json"))
    out = {}
    for q, lst in raw.items():
        s = [x[1] for x in lst]
        lo, hi = min(s), max(s)
        out[q] = {c: ((v - lo) / (hi - lo) if hi > lo else 1.0) for c, v in lst}
    return out


def fuse(a, b, alpha):
    run = {}
    for q in a:
        keys = set(a[q]) | set(b[q])      # a document missing from a list gets 0
        sc = {c: alpha * a[q].get(c, 0.0) + (1 - alpha) * b[q].get(c, 0.0)
              for c in keys}
        run[q] = [c for c, _ in sorted(sc.items(), key=lambda x: -x[1])[:100]]
    return run


def split_qrels(split):
    ids = [q["query_id"] for q in queries if q["split"] == split]
    return {q: qrels[q] for q in ids}


def boot_ci(diff, rng):
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    m = diff[idx].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


results = {}
for A, B in PAIRS:
    name = f"{A}_{B}_convex"
    print(f"\n===== {A} + {B} =====")
    a_dev, b_dev = load_norm(A, "dev"), load_norm(B, "dev")
    dq = split_qrels("dev")
    best = None
    print("dev grid (alpha = weight of BM25):")
    for alpha in ALPHAS:
        run = fuse(a_dev, b_dev, alpha)
        s = summarize(evaluate_run(run, dq))
        print(f"  alpha={alpha:.1f}  MRR@10={s['MRR@10']:.4f}  R@10={s['Recall@10']:.4f}")
        if best is None or s["MRR@10"] > best[1]:
            best = (alpha, s["MRR@10"])
    alpha = best[0]
    print(f"selected on dev: alpha={alpha} (MRR@10 {best[1]:.4f})")

    # frozen alpha -> test (exploratory: not in the confirmatory family)
    a_te, b_te = load_norm(A, "test"), load_norm(B, "test")
    run = fuse(a_te, b_te, alpha)
    json.dump(run, open(f"{RUNS}{name}_test.json", "w"))
    json.dump(fuse(a_dev, b_dev, alpha), open(f"{RUNS}{name}_dev.json", "w"))
    tq = split_qrels("test")
    sc = evaluate_run(run, tq)
    s = summarize(sc)
    print(f"TEST {name}: R@1={s['Recall@1']:.4f} R@5={s['Recall@5']:.4f} "
          f"R@10={s['Recall@10']:.4f} R@100={s['Recall@100']:.4f} "
          f"MRR@10={s['MRR@10']:.4f} nDCG@10={s['nDCG@10']:.4f}")
    results[name] = {"alpha": alpha, "test": s}

    # paired comparisons (MRR@10, convex minus other)
    rng = np.random.default_rng(42)
    others = [A, B, f"{A}_{B}_rrf", f"{A}_{B}_wrrf"]
    qs = sorted(tq)
    mine = np.array([sc["MRR@10"][q] for q in qs])
    for o in others:
        try:
            orun = json.load(open(f"{RUNS}{o}_test.json"))
        except FileNotFoundError:
            continue
        osc = evaluate_run(orun, tq)
        diff = mine - np.array([osc["MRR@10"][q] for q in qs])
        lo, hi = boot_ci(diff, rng)
        print(f"  convex - {o:<14} {diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")

json.dump(results, open("results/convex_test.json", "w"), indent=1)
print("\nsaved results/convex_test.json")