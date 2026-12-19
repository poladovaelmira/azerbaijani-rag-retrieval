"""Create a blind pooled-judgment sheet for 30 Q-HUMAN questions."""
import csv
import json
import random
from pathlib import Path

RUNS = Path("results/runs")
CORPUS = Path("data/processed/corpus.jsonl")
QUERIES = Path("data/processed/qhuman_queries.json")
QRELS = Path("data/processed/qhuman_qrels.json")
SYSTEMS = ["L0", "L3_4", "D2", "D3"]
N_Q, TOP, SEED = 30, 3, 42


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


def load_queries():
    raw = json.load(open(QUERIES))
    out = {}
    if isinstance(raw, dict):
        for q, v in raw.items():
            out[q] = v if isinstance(v, str) else (
                v.get("question") or v.get("query") or v.get("text"))
    else:
        for item in raw:
            q = item.get("qid") or item.get("id") or item.get("query_id")
            out[q] = (item.get("question") or item.get("query")
                      or item.get("text"))
    return out


def main():
    corpus = {}
    with open(CORPUS) as f:
        for line in f:
            r = json.loads(line)
            corpus[r["chunk_id"]] = r
    queries = load_queries()
    raw_q = json.load(open(QRELS))
    qrels = {q: (set(v.keys()) if isinstance(v, dict) else set(v))
             for q, v in raw_q.items()}
    runs = {n: load_run(n) for n in SYSTEMS}

    rng = random.Random(SEED)
    chosen = sorted(rng.sample(sorted(qrels), N_Q))
    rows, key = [], {}
    for q in chosen:
        pool = []
        tops = [runs[n][q][:TOP] for n in SYSTEMS]
        tops.append(wrrf(runs["L0"], runs["D3"], q)[:TOP])
        for t in tops:
            for c in t:
                if c not in pool:
                    pool.append(c)
        for g in qrels[q]:           # make sure auto-gold is always judged
            if g not in pool:
                pool.append(g)
        rng.shuffle(pool)
        key[q] = {c: {"auto_relevant": int(c in qrels[q]),
                      "is_decoy": int(bool(corpus[c]["is_decoy"]))}
                  for c in pool}
        for c in pool:
            rows.append([q, queries[q], c, corpus[c]["text"], ""])

    Path("qhuman").mkdir(exist_ok=True)
    with open("qhuman/pool_sheet.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["qid", "question", "chunk_id", "chunk_text",
                    "relevant (1/0)"])
        w.writerows(rows)
    json.dump(key, open("results/qhuman_pool_key.json", "w"), indent=1)
    print(f"questions: {len(chosen)}, judgments to make: {len(rows)}")
    print("sheet: qhuman/pool_sheet.csv (give this to the annotator)")
    print("key:   results/qhuman_pool_key.json (do NOT share)")


if __name__ == "__main__":
    main()