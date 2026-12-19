"""AZ-MIRAGE: do decoys explain why D1/D2 are far below BM25?

For each system, decoy chunks are deleted from the saved top-100 ranking and the
metrics are recomputed on the remaining (real) chunks. 'with decoys' must equal
the published table; 'without decoys' shows the ranking when decoys cannot be chosen.
Also prints the paired difference to L0 with a bootstrap 95% CI.
"""
import json
import sys
from pathlib import Path

import numpy as np

P = "data/processed/"
RUNS = Path("results/runs")
SYSTEMS = ["L0", "L3_4", "D1", "D2", "D3"]
SPLITS = sys.argv[1:] or ["test"]

decoy = set()
for line in open(P + "corpus.jsonl", encoding="utf-8"):
    c = json.loads(line)
    if c["is_decoy"]:
        decoy.add(c["chunk_id"])
qrels = json.load(open(P + "qrels.json", encoding="utf-8"))
print("decoy chunks in corpus:", len(decoy))


def per_query(run, qids, drop_decoys):
    rr, h1, h10 = [], [], []
    for q in qids:
        rel = set(qrels[q])
        ranking = [d for d in run[q] if not (drop_decoys and d in decoy)]
        rank = next((i for i, d in enumerate(ranking[:10], 1) if d in rel), None)
        rr.append(1.0 / rank if rank else 0.0)
        h1.append(1.0 if rank == 1 else 0.0)
        h10.append(1.0 if rank else 0.0)
    return np.array(rr), np.array(h1), np.array(h10)


def boot_ci(d, n=5000, seed=42):
    rng = np.random.default_rng(seed)
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


for split in SPLITS:
    runs = {s: json.load(open(RUNS / f"{s}_{split}.json", encoding="utf-8")) for s in SYSTEMS}
    qids = sorted(q for q in runs["L0"] if q in qrels)
    print(f"\n=== {split}: {len(qids)} questions ===")
    res = {}
    print(f"{'system':8s} | {'with decoys':^22s} | {'without decoys':^22s}")
    print(f"{'':8s} | {'R@1':>6s} {'R@10':>6s} {'MRR':>7s} | {'R@1':>6s} {'R@10':>6s} {'MRR':>7s}")
    for s in SYSTEMS:
        a = per_query(runs[s], qids, False)
        b = per_query(runs[s], qids, True)
        res[s] = (a[0], b[0])
        print(f"{s:8s} | {a[1].mean():6.3f} {a[2].mean():6.3f} {a[0].mean():7.3f} | "
              f"{b[1].mean():6.3f} {b[2].mean():6.3f} {b[0].mean():7.3f}")
    print("\nPaired difference to L0 in MRR@10 (system - L0), 95% bootstrap CI")
    for s in SYSTEMS[1:]:
        for k, label in ((0, "with decoys   "), (1, "without decoys")):
            d = res[s][k] - res["L0"][k]
            lo, hi = boot_ci(d)
            print(f"{s:8s} {label} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
