import json
import os
import random
from collections import defaultdict

D = "data/"
OUT = "data/processed/"
os.makedirs(OUT, exist_ok=True)

pool = json.load(open(D + "doc_pool.json", encoding="utf-8"))
qs = json.load(open(D + "dataset.json", encoding="utf-8"))

# 1) Unikal corpus (chunk_id üzrə)
corpus, users = {}, defaultdict(set)
for d in pool:
    cid = d["chunk_id"]
    corpus.setdefault(cid, {"chunk_id": cid, "doc_name": d["doc_name"],
                            "text": d["doc_chunk"], "is_decoy": False})
    users[cid].add(d["mapped_id"])

# 2) Qrels: sual -> düzgün chunk_id-lər
qrels = defaultdict(list)
for d in pool:
    if d["support"] == 1:
        qrels[d["mapped_id"]].append(d["chunk_id"])

# 3) Decoy aşkarlanması (1 sualda olan səs-küy chunk-ı + oracle ilə yüksək Jaccard)
def jacc(a, b):
    a, b = set(a.split()), set(b.split())
    return len(a & b) / max(1, len(a | b))

by_q = defaultdict(list)
for d in pool:
    by_q[d["mapped_id"]].append(d)

THR = 0.2
border = []
for q, rows in by_q.items():
    o = next(r for r in rows if r["support"] == 1)
    for r in rows:
        if r["support"] == 0 and len(users[r["chunk_id"]]) == 1:
            j = jacc(o["doc_chunk"], r["doc_chunk"])
            if j >= THR:
                corpus[r["chunk_id"]]["is_decoy"] = True
                if j < 0.3:
                    border.append((j, o["doc_chunk"][:150], r["doc_chunk"][:150]))

# 4) Article üzrə dev/test bölgüsü (seed sabit)
articles = sorted({q["doc_name"] for q in qs})
random.Random(42).shuffle(articles)
dev_articles = set(articles[: int(0.2 * len(articles))])
for q in qs:
    q["split"] = "dev" if q["doc_name"] in dev_articles else "test"

# 5) Yaz
with open(OUT + "corpus.jsonl", "w", encoding="utf-8") as f:
    for c in corpus.values():
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
with open(OUT + "queries.json", "w", encoding="utf-8") as f:
    json.dump(qs, f, ensure_ascii=False)
with open(OUT + "qrels.json", "w", encoding="utf-8") as f:
    json.dump(qrels, f, ensure_ascii=False)

# 6) Hesabat
n_decoy = sum(c["is_decoy"] for c in corpus.values())
print("unique chunks:", len(corpus), "| flagged decoys:", n_decoy,
      "| real chunks:", len(corpus) - n_decoy)
print("queries dev/test:", sum(q["split"] == "dev" for q in qs),
      sum(q["split"] == "test" for q in qs))
print("queries without qrels:", sum(1 for q in qs if q["query_id"] not in qrels))
print("\nSərhəd nümunələri (Jaccard 0.2-0.3), əl ilə baxın:")
for j, o, r in random.Random(1).sample(border, min(4, len(border))):
    print(f"\nJ={j:.2f}\n  ORACLE: {o}\n  CAND:   {r}")