"""Mean question-to-gold-chunk lexical overlap of Q-HUMAN, per annotation round.

Same definition as build_qhuman.py: share of question tokens that occur in the
first gold chunk. Round 1 ids end in 001-060, round 2 ids end in 101 or higher.
"""
import json
import re
import sys

sys.path.insert(0, "src")
from normalize import tokenize

P = "data/processed/"
chunks = {}
for line in open(P + "corpus.jsonl", encoding="utf-8"):
    c = json.loads(line)
    chunks[c["chunk_id"]] = c["text"]

queries = json.load(open(P + "qhuman_queries.json", encoding="utf-8"))
if isinstance(queries, dict):
    queries = [{"query_id": k, **v} if isinstance(v, dict) else {"query_id": k, "query": v}
               for k, v in queries.items()]
qrels = json.load(open(P + "qhuman_qrels.json", encoding="utf-8"))

vals = {1: [], 2: []}
for q in queries:
    qid = q["query_id"]
    if qid not in qrels:
        continue
    n = int(re.search(r"-(\d+)$", qid).group(1))
    rnd = 2 if n >= 101 else 1
    qtoks = set(tokenize(q["query"]))
    gtoks = set(tokenize(chunks[qrels[qid][0]]))
    vals[rnd].append(len(qtoks & gtoks) / max(1, len(qtoks)))

allv = vals[1] + vals[2]
for name, v in (("round 1", vals[1]), ("round 2", vals[2]), ("all", allv)):
    print(f"{name}: n={len(v)} mean overlap={sum(v) / len(v):.3f}")
