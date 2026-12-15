import argparse
import json
import random
import sys

sys.path.insert(0, "src")
from normalize import tokenize
from metrics import mrr_at_k
from stemmers import suffix_strip

ap = argparse.ArgumentParser()
ap.add_argument("--a", default="L0", help="baseline run name")
ap.add_argument("--b", default="L2", help="compared run name")
ap.add_argument("--split", default="dev")
args = ap.parse_args()

P = "data/processed/"
corpus = {}
with open(P + "corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        corpus[c["chunk_id"]] = c
queries = {q["query_id"]: q for q in json.load(open(P + "queries.json", encoding="utf-8"))}
qrels = json.load(open(P + "qrels.json", encoding="utf-8"))
overlap = json.load(open(P + "overlap.json", encoding="utf-8"))
run_a = json.load(open(f"results/runs/{args.a}_{args.split}.json", encoding="utf-8"))
run_b = json.load(open(f"results/runs/{args.b}_{args.split}.json", encoding="utf-8"))

# Queries without morphology gap where the baseline ranks the relevant chunk
# first but the compared system does not.
lost = []
n_base_first = 0
for q in run_a:
    o = overlap[q]
    if o["prefix5"] - o["surface"] > 1e-9:
        continue
    rel = set(qrels[q])
    if mrr_at_k(run_a[q], rel) == 1.0:
        n_base_first += 1
        if mrr_at_k(run_b[q], rel) < 1.0:
            lost.append(q)

print(f"gap = 0 queries where {args.a} ranks the relevant chunk first: {n_base_first}")
print(f"  of these, {args.b} does not rank it first: {len(lost)}")
decoy_top = sum(1 for q in lost if corpus[run_b[q][0]]["is_decoy"])
print(f"  {args.b} top-1 is an LLM decoy in {decoy_top} of {len(lost)} cases")

for q in random.Random(5).sample(lost, min(10, len(lost))):
    rel = set(qrels[q])
    rank = next((i for i, c in enumerate(run_b[q], 1) if c in rel), ">100")
    changed = []
    for t in dict.fromkeys(tokenize(queries[q]["query"], remove_stop=True)):
        s = suffix_strip(t)
        if s != t:
            changed.append(f"{t}->{s}")
    top = corpus[run_b[q][0]]
    print(f"\n{queries[q]['query'][:100]}")
    print(f"   {args.b} rank of relevant chunk: {rank} | top-1 is decoy: {top['is_decoy']}")
    print(f"   query stems: {', '.join(changed) if changed else '(none changed)'}")