import json, random
from collections import defaultdict

pool = json.load(open("data/doc_pool.json", encoding="utf-8"))
users = defaultdict(set)
for d in pool:
    users[d["chunk_id"]].add(d["mapped_id"])
by_q = defaultdict(list)
for d in pool:
    by_q[d["mapped_id"]].append(d)

def jacc(a, b):
    a, b = set(a.split()), set(b.split())
    return len(a & b) / max(1, len(a | b))

bands = {"0.2-0.3": [], "0.15-0.2": []}
for q, rows in by_q.items():
    o = next(r for r in rows if r["support"] == 1)
    for r in rows:
        if r["support"] == 0 and len(users[r["chunk_id"]]) == 1:
            j = jacc(o["doc_chunk"], r["doc_chunk"])
            if 0.2 <= j < 0.3:
                bands["0.2-0.3"].append((j, o["doc_chunk"][:130], r["doc_chunk"][:130]))
            elif 0.15 <= j < 0.2:
                bands["0.15-0.2"].append((j, o["doc_chunk"][:130], r["doc_chunk"][:130]))

for name, items in bands.items():
    print(f"\n=== {name}: {len(items)} namizəd ===")
    for j, o, r in random.Random(3).sample(items, min(4, len(items))):
        print(f"J={j:.2f}\n  ORACLE: {o}\n  CAND:   {r}\n")