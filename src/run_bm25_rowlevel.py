import json
import sys
import bm25s

sys.path.insert(0, "src")
from normalize import tokenize

pool = json.load(open("data/doc_pool.json", encoding="utf-8"))
queries = json.load(open("data/processed/queries.json", encoding="utf-8"))
dev = [q for q in queries if q["split"] == "dev"]


tokens = [tokenize(d["doc_chunk"]) for d in pool]
r = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
r.index(tokens, show_progress=False)
idx, _ = r.retrieve([tokenize(q["query"]) for q in dev], k=10, show_progress=False)


rel_chunks = {}
for d in pool:
    if d["support"] == 1:
        rel_chunks.setdefault(d["mapped_id"], set()).add(d["chunk_id"])

mrr, r1, r10, twin_miss = [], [], [], 0
for n, q in enumerate(dev):
    qid = q["query_id"]
    rel = [1 if (pool[i]["mapped_id"] == qid and pool[i]["support"] == 1) else 0
           for i in idx[n]]
    first = next((k for k, v in enumerate(rel, 1) if v), None)
    mrr.append(1.0 / first if first else 0.0)
    r1.append(rel[0])
    r10.append(1 if first else 0)
    top = pool[idx[n][0]]
    if rel[0] == 0 and top["chunk_id"] in rel_chunks[qid]:
        twin_miss += 1   

N = len(dev)
print(f"Orijinal protokol (sətir səviyyəsi), dev={N}")
print(f"  Recall@1  {sum(r1)/N:.4f}")
print(f"  Recall@10 {sum(r10)/N:.4f}")
print(f"  MRR@10    {sum(mrr)/N:.4f}")
print(f"  Top-1 düzgün MƏTN idi, amma əkiz sətir kimi səhv sayıldı: {twin_miss} / {N}")