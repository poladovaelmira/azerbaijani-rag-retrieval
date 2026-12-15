import json
from collections import defaultdict

pool = json.load(open("data/doc_pool.json", encoding="utf-8"))

rows_by_chunk = defaultdict(list)
for d in pool:
    rows_by_chunk[d["chunk_id"]].append(d)

oracle = [d for d in pool if d["support"] == 1]
print("oracle rows:", len(oracle),
      "| unique oracle chunk_ids:", len({d["chunk_id"] for d in oracle}))

twins = [sum(1 for r in rows_by_chunk[d["chunk_id"]] if r is not d) for d in oracle]
print("oracle rows with >=1 identical twin row:", sum(1 for t in twins if t > 0), "of", len(oracle))
print("avg twins per oracle row:", round(sum(twins) / len(twins), 2))

bad = sum(1 for rows in rows_by_chunk.values() if len({r["doc_chunk"] for r in rows}) > 1)
print("chunk_ids with >1 distinct texts:", bad)

by_q = defaultdict(list)
for d in pool:
    by_q[d["mapped_id"]].append(d)
users = {c: {r["mapped_id"] for r in rows} for c, rows in rows_by_chunk.items()}

def jacc(a, b):
    a, b = set(a.split()), set(b.split())
    return len(a & b) / max(1, len(a | b))

cand = []
for q, rows in by_q.items():
    o = next(r for r in rows if r["support"] == 1)
    for r in rows:
        if r["support"] == 0 and len(users[r["chunk_id"]]) == 1:
            cand.append(jacc(o["doc_chunk"], r["doc_chunk"]))
for t in (0.3, 0.4, 0.5, 0.6):
    print(f"jaccard >= {t}:", sum(1 for s in cand if s >= t))
print("expected decoys: 7349")