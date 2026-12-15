import json
from collections import defaultdict

pool = json.load(open("data/doc_pool.json", encoding="utf-8"))

by_q = defaultdict(list)
for d in pool:
    by_q[d["mapped_id"]].append(d)

sizes = [len(v) for v in by_q.values()]
print("chunks per question: min", min(sizes), "max", max(sizes))

users = defaultdict(set)
for d in pool:
    users[d["chunk_id"]].add(d["mapped_id"])
shared = sum(1 for s in users.values() if len(s) > 1)
print("chunk_id used by >1 question:", shared, "| used by exactly 1:", len(users) - shared)

oracle_ids = {d["chunk_id"] for d in pool if d["support"] == 1}
noise_ids = {d["chunk_id"] for d in pool if d["support"] == 0}
print("chunk_ids that are oracle somewhere AND noise elsewhere:", len(oracle_ids & noise_ids))

def jacc(a, b):
    a, b = set(a.split()), set(b.split())
    return len(a & b) / max(1, len(a | b))

sims = []
for q, rows in by_q.items():
    o = next(r for r in rows if r["support"] == 1)
    for r in rows:
        if r["support"] == 0 and len(users[r["chunk_id"]]) == 1:
            sims.append(jacc(o["doc_chunk"], r["doc_chunk"]))
sims.sort()
print("unique-noise rows:", len(sims))
for p in (0.1, 0.25, 0.5, 0.75, 0.9):
    print(f"jaccard p{int(p*100)}:", round(sims[int(p * len(sims))], 3))