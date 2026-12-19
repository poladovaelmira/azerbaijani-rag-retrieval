"""Q-HUMAN results per annotation round (round 1: ids up to 060, round 2: ids from 101).

Self-contained check: the 'all' rows must match results/table_qhuman.csv.
Reports R@1, R@10, MRR@10 for single systems and three hybrids, plus a paired
bootstrap of D3 - L0 (MRR@10) for each round.
"""
import json
import re
from pathlib import Path

import numpy as np

RUNS = Path("results/runs")
QRELS = json.load(open("data/processed/qhuman_qrels.json", encoding="utf-8"))
SYSTEMS = ["L0", "L1_7", "L2", "L3_4", "D1", "D2", "D3"]


def load(name):
    return json.load(open(RUNS / f"{name}_qhuman.json", encoding="utf-8"))


def rrf(run_a, run_b, k=60, w=0.5):
    out = {}
    for q in run_a:
        score = {}
        for r, d in enumerate(run_a[q], 1):
            score[d] = score.get(d, 0.0) + w / (k + r)
        for r, d in enumerate(run_b[q], 1):
            score[d] = score.get(d, 0.0) + (1 - w) / (k + r)
        out[q] = [d for d, _ in sorted(score.items(), key=lambda x: -x[1])]
    return out


def rr_and_hits(run, qids):
    rr, h1, h10 = [], [], []
    for q in qids:
        rel = set(QRELS[q])
        rank = next((i for i, d in enumerate(run[q][:10], 1) if d in rel), None)
        rr.append(1.0 / rank if rank else 0.0)
        h1.append(1.0 if rank == 1 else 0.0)
        h10.append(1.0 if rank else 0.0)
    return np.array(rr), np.array(h1), np.array(h10)


def round_of(qid):
    n = int(re.search(r"-(\d+)$", qid).group(1))
    return 2 if n >= 101 else 1


qids = sorted(q for q in QRELS if q in load("L0"))
groups = {"all": qids,
          "round1": [q for q in qids if round_of(q) == 1],
          "round2": [q for q in qids if round_of(q) == 2]}
print({g: len(v) for g, v in groups.items()})

runs = {s: load(s) for s in SYSTEMS}
runs["L0+D3_rrf"] = rrf(runs["L0"], runs["D3"], k=60, w=0.5)
runs["L0+D3_wrrf"] = rrf(runs["L0"], runs["D3"], k=10, w=0.5)
runs["L3_4+D3_rrf"] = rrf(runs["L3_4"], runs["D3"], k=60, w=0.5)

for g, ids in groups.items():
    print(f"\n== {g} (n={len(ids)}) ==")
    print(f"{'system':14s} {'R@1':>6s} {'R@10':>6s} {'MRR@10':>7s}")
    for s, run in runs.items():
        rr, h1, h10 = rr_and_hits(run, ids)
        print(f"{s:14s} {h1.mean():6.3f} {h10.mean():6.3f} {rr.mean():7.3f}")

rng = np.random.default_rng(42)
print("\nPaired D3 - L0, MRR@10 (10,000 bootstrap resamples)")
for g, ids in groups.items():
    d = rr_and_hits(runs["D3"], ids)[0] - rr_and_hits(runs["L0"], ids)[0]
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"{g:7s} n={len(d):3d} diff={d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
