import json
import sys

import numpy as np

sys.path.insert(0, "src")
from normalize import tokenize

P = "data/processed/"
corpus = {}
decoy = {}
for line in open(P + "corpus.jsonl", encoding="utf-8"):
    c = json.loads(line)
    corpus[c["chunk_id"]] = c["text"]
    decoy[c["chunk_id"]] = c["is_decoy"]
queries = {q["query_id"]: q for q in json.load(open(P + "queries.json", encoding="utf-8"))}
qrels = json.load(open(P + "qrels.json", encoding="utf-8"))
run = json.load(open("results/runs/L0_D3_wrrf_dev.json", encoding="utf-8"))

def jaccard(a, b):
    a, b = set(tokenize(a)), set(tokenize(b))
    return len(a & b) / len(a | b) if a | b else 0.0

top1_ok, top1_wrong = [], []
for qid, ranked in run.items():
    (top1_ok if ranked[0] in set(qrels[qid]) else top1_wrong).append(qid)
n = len(run)
print(f"dev queries: {n}; hybrid top-1 correct: {len(top1_ok)} ({100*len(top1_ok)/n:.1f}%), "
      f"wrong: {len(top1_wrong)} ({100*len(top1_wrong)/n:.1f}%)")

# 1 and 2: what is the wrong top-1 chunk?
n_decoy = n_neardup = 0
for qid in top1_wrong:
    top1 = run[qid][0]
    gold_text = corpus[sorted(qrels[qid])[0]]
    n_decoy += bool(decoy[top1])
    n_neardup += jaccard(corpus[top1], gold_text) >= 0.7
print(f"wrong top-1 is a decoy chunk:            {n_decoy} ({100*n_decoy/len(top1_wrong):.1f}% of wrong)")
print(f"wrong top-1 is a near-duplicate of gold: {n_neardup} ({100*n_neardup/len(top1_wrong):.1f}% of wrong)")

# 3: query length (in words) for correct versus wrong top-1
def words(qid):
    return len(queries[qid]["query"].split())
for name, ids in (("top-1 correct", top1_ok), ("top-1 wrong", top1_wrong)):
    w = np.array([words(q) for q in ids])
    print(f"{name:<14} mean words={w.mean():.1f} median={np.median(w):.0f} "
          f"share of queries with <=4 words={100*(w <= 4).mean():.1f}%")