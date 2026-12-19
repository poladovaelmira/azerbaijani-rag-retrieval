"""Kappa between the annotator and the automatic labels + pooled re-evaluation."""
import csv
import json
from pathlib import Path

import numpy as np

RUNS = Path("results/runs")
SHEET = Path("qhuman/pool_sheet_labeled.csv")
KEY = Path("results/qhuman_pool_key.json")
QRELS = Path("data/processed/qhuman_qrels.json")
SYSTEMS = ["L0", "L3_4", "D2", "D3"]   # pooled systems (D1 was not pooled)


def kappa(a, b):
    a, b = np.array(a), np.array(b)
    po = (a == b).mean()
    pe = sum((a == v).mean() * (b == v).mean() for v in (0, 1))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def ranking(obj):
    if isinstance(obj, dict):
        return [c for c, _ in sorted(obj.items(), key=lambda x: -x[1])]
    if obj and isinstance(obj[0], (list, tuple)):
        return [x[0] for x in obj]
    return list(obj)


def load_run(name):
    raw = json.load(open(RUNS / f"{name}_qhuman.json"))
    return {q: ranking(v) for q, v in raw.items()}


def wrrf(a, b, q, k=10, w=0.5):
    score = {}
    for run, wt in ((a, w), (b, 1 - w)):
        for r, c in enumerate(run[q], start=1):
            score[c] = score.get(c, 0.0) + wt / (k + r)
    return [c for c, _ in sorted(score.items(), key=lambda x: -x[1])]


def scores(run, rel, qids):
    r1, mrr = [], []
    for q in qids:
        top = run[q][:10]
        hits = [c in rel[q] for c in top]
        r1.append(float(hits[0]))
        first = next((i for i, h in enumerate(hits) if h), None)
        mrr.append(1 / (first + 1) if first is not None else 0.0)
    return np.mean(r1), np.mean(mrr)


def main():
    key = json.load(open(KEY))
    human = {}
    with open(SHEET, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            v = row["relevant (1/0)"].strip()
            assert v in ("0", "1"), f"missing label: {row['qid']} {row['chunk_id']}"
            human[(row["qid"], row["chunk_id"])] = int(v)

    pairs = [(human[(q, c)], info["auto_relevant"], info["is_decoy"])
             for q, d in key.items() for c, info in d.items()]
    h = [p[0] for p in pairs]
    a = [p[1] for p in pairs]
    nd = [p for p in pairs if not p[2]]
    print(f"judgments: {len(pairs)}  human relevant: {sum(h)}  "
          f"auto relevant: {sum(a)}")
    print(f"agreement: {np.mean(np.array(h) == np.array(a)):.3f}   "
          f"Cohen's kappa (all): {kappa(h, a):.3f}   "
          f"kappa (non-decoy only): {kappa([p[0] for p in nd], [p[1] for p in nd]):.3f}")
    both = sum(1 for x, y, _ in pairs if x == 1 and y == 1)
    h_only = [p for p in pairs if p[0] == 1 and p[1] == 0]
    a_only = [p for p in pairs if p[0] == 0 and p[1] == 1]
    print(f"both relevant: {both} | human only: {len(h_only)} "
          f"(decoys {sum(p[2] for p in h_only)}) | auto only: {len(a_only)}")

    # pooled re-evaluation on the 30 judged questions
    qids = sorted(key)
    qrels_raw = json.load(open(QRELS))
    auto = {q: (set(v.keys()) if isinstance(v, dict) else set(v))
            for q, v in qrels_raw.items()}
    pooled = {q: set(c for c in key[q] if human[(q, c)] == 1) for q in qids}
    runs = {n: load_run(n) for n in SYSTEMS}
    runs["L0+D3_wrrf"] = {q: wrrf(runs["L0"], runs["D3"], q) for q in qids}
    print(f"\nsystem          auto R@1  auto MRR | pooled R@1  pooled MRR   "
          f"(n={len(qids)} questions)")
    for n, run in runs.items():
        a1, am = scores(run, auto, qids)
        p1, pm = scores(run, pooled, qids)
        print(f"{n:<15}{a1:8.3f}{am:10.3f} |{p1:10.3f}{pm:12.3f}")


if __name__ == "__main__":
    main()