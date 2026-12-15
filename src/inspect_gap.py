import json
import random
import sys

sys.path.insert(0, "src")
from normalize import tokenize

P = "data/processed/"

corpus = {}
with open(P + "corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        corpus[c["chunk_id"]] = c["text"]
queries = {q["query_id"]: q for q in json.load(open(P + "queries.json", encoding="utf-8"))}
qrels = json.load(open(P + "qrels.json", encoding="utf-8"))
overlap = json.load(open(P + "overlap.json", encoding="utf-8"))

# queries with a morphology gap (prefix overlap > exact overlap), dev split only
cands = [q for q, o in overlap.items()
         if q in queries and queries[q]["split"] == "dev"
         and o["prefix5"] - o["surface"] > 1e-9]
print(f"dev queries with gap > 0: {len(cands)}")

# For each sampled query, list the query words that do NOT occur exactly in the
# relevant chunk but share their first 5 characters with some chunk word.
# Manually check: are these real inflected forms of the same word?
for qid in random.Random(7).sample(cands, min(10, len(cands))):
    q_tok = tokenize(queries[qid]["query"], remove_stop=True)
    c_tok = set(tokenize(corpus[qrels[qid][0]]))
    pairs = []
    for t in dict.fromkeys(q_tok):
        if t not in c_tok:
            matches = sorted({c for c in c_tok if c[:5] == t[:5]})[:2]
            if matches:
                pairs.append(f"{t} -> {', '.join(matches)}")
    print(f"\n{queries[qid]['query'][:110]}")
    for p in pairs:
        print("   ", p)