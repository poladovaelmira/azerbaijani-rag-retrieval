"""Recall@5 and question-length strata for all test runs (AZ-MIRAGE)."""
import csv
import json
from pathlib import Path

import numpy as np

from metrics import evaluate_run, summarize

RUNS = Path("results/runs")
QUERIES = Path("data/processed/queries.json")
QRELS = Path("data/processed/qrels.json")


def main():
    queries = {q["query_id"]: q for q in json.load(open(QUERIES))}
    qrels = json.load(open(QRELS))
    test = sorted(q for q, v in queries.items() if v["split"] == "test")
    length = {q: len(queries[q]["query"].split()) for q in test}
    p33, p66 = np.percentile(list(length.values()), [33.3, 66.7])
    band = {q: ("short" if length[q] <= p33
                else "long" if length[q] > p66 else "mid") for q in test}
    sizes = {b: sum(1 for q in test if band[q] == b)
             for b in ("short", "mid", "long")}
    print(f"length cut points (words): <= {p33:.0f} short, > {p66:.0f} long")
    print(f"band sizes: {sizes}\n")

    rows = []
    header = (f"{'system':<18}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'MRR@10':>8}"
              f"{'short':>8}{'mid':>8}{'long':>8}")
    print(header)
    for path in sorted(RUNS.glob("*_test.json")):
        name = path.name[:-len("_test.json")]
        if "qhuman" in name:
            continue
        run = json.load(open(path))
        sc = evaluate_run(run, qrels, test)
        s = summarize(sc)
        mrr = sc["MRR@10"]
        by = {b: np.mean([mrr[q] for q in test if band[q] == b])
              for b in ("short", "mid", "long")}
        print(f"{name:<18}{s['Recall@1']:7.3f}{s['Recall@5']:7.3f}"
              f"{s['Recall@10']:7.3f}{s['MRR@10']:8.3f}"
              f"{by['short']:8.3f}{by['mid']:8.3f}{by['long']:8.3f}")
        rows.append([name, s["Recall@1"], s["Recall@5"], s["Recall@10"],
                     s["MRR@10"], by["short"], by["mid"], by["long"]])

    with open("results/table_extra_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "R@1", "R@5", "R@10", "MRR@10",
                    "MRR_short", "MRR_mid", "MRR_long"])
        w.writerows(rows)
    print("\nsaved results/table_extra_test.csv")


if __name__ == "__main__":
    main()