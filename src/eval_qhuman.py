"""Evaluate all Q-HUMAN runs and a few hybrids (self-contained)."""
import json
import csv
import numpy as np
from pathlib import Path

RUNS = Path("results/runs")
QRELS = Path("data/processed/qhuman_qrels.json")
SEED = 42
N_BOOT = 10000


def load_ranking(obj):
    """Return a ranked list of chunk ids from one run entry."""
    if isinstance(obj, dict):
        return [c for c, _ in sorted(obj.items(), key=lambda x: -x[1])]
    if obj and isinstance(obj[0], (list, tuple)):
        return [x[0] for x in obj]
    return list(obj)


def load_run(name):
    raw = json.load(open(RUNS / f"{name}_qhuman.json"))
    return {q: load_ranking(v) for q, v in raw.items()}


def load_qrels():
    raw = json.load(open(QRELS))
    return {q: (set(v.keys()) if isinstance(v, dict) else set(v))
            for q, v in raw.items()}


def per_query(run, qrels, qids):
    """Return arrays of R@1, R@10, MRR@10, nDCG@10 per query."""
    r1, r10, mrr, ndcg = [], [], [], []
    for q in qids:
        rel = qrels[q]
        rank = run.get(q, [])[:10]
        hits = [1 if c in rel else 0 for c in rank]
        r1.append(1.0 if hits[:1] == [1] else 0.0)
        r10.append(1.0 if any(hits) else 0.0)
        first = next((i for i, h in enumerate(hits) if h), None)
        mrr.append(1.0 / (first + 1) if first is not None else 0.0)
        dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
        ndcg.append(dcg / idcg if idcg > 0 else 0.0)
    return np.array(r1), np.array(r10), np.array(mrr), np.array(ndcg)


def rrf(runs, weights, k, qids):
    """Weighted reciprocal rank fusion over several runs."""
    out = {}
    for q in qids:
        score = {}
        for run, w in zip(runs, weights):
            for rank, c in enumerate(run.get(q, []), start=1):
                score[c] = score.get(c, 0.0) + w / (k + rank)
        out[q] = [c for c, _ in sorted(score.items(), key=lambda x: -x[1])]
    return out


def ci(x, rng):
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    qrels = load_qrels()
    rng = np.random.default_rng(SEED)
    names = ["L0", "L1_7", "L2", "L3_4", "D1", "D2", "D3"]
    systems = {}
    for suffix in ["", "_nodiac"]:
        for n in names:
            systems[n + suffix] = load_run(n + suffix)
    qids = sorted(q for q in qrels if all(q in r for r in systems.values()))
    print(f"queries with qrels: {len(qrels)}, evaluated: {len(qids)}")
    print(f"mean gold chunks per query: "
          f"{np.mean([len(qrels[q]) for q in qids]):.2f}")

    # Hybrids: (name, run A, run B, weight of A, k)
    for suffix in ["", "_nodiac"]:
        a, b = systems["L0" + suffix], systems["D3" + suffix]
        systems["L0+D3_rrf" + suffix] = rrf([a, b], [1, 1], 60, qids)
        systems["L0+D3_wrrf" + suffix] = rrf([a, b], [0.5, 0.5], 10, qids)
        c = systems["L3_4" + suffix]
        systems["L3_4+D3_rrf" + suffix] = rrf([c, b], [1, 1], 60, qids)
        d = systems["D2" + suffix]
        systems["L0+D2_wrrf" + suffix] = rrf([a, d], [0.8, 0.2], 10, qids)

    rows = []
    print(f"{'system':<18}{'R@1':>7}{'R@10':>7}{'MRR@10':>8}"
          f"{'nDCG@10':>9}   MRR 95% CI")
    for name, run in systems.items():
        r1, r10, mrr, ndcg = per_query(run, qrels, qids)
        lo, hi = ci(mrr, rng)
        print(f"{name:<18}{r1.mean():7.3f}{r10.mean():7.3f}"
              f"{mrr.mean():8.3f}{ndcg.mean():9.3f}   "
              f"[{lo:.3f}, {hi:.3f}]")
        rows.append([name, len(qids), r1.mean(), r10.mean(),
                     mrr.mean(), ndcg.mean(), lo, hi])

    # Paired difference D3 - L0 (original queries)
    m_d3 = per_query(systems["D3"], qrels, qids)[2]
    m_l0 = per_query(systems["L0"], qrels, qids)[2]
    diff = m_d3 - m_l0
    lo, hi = ci(diff, rng)
    print(f"\nPaired D3 - L0 MRR@10: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")

    with open("results/table_qhuman.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "n", "R@1", "R@10", "MRR@10", "nDCG@10",
                    "MRR_lo", "MRR_hi"])
        w.writerows(rows)
    print("saved results/table_qhuman.csv")


if __name__ == "__main__":
    main()