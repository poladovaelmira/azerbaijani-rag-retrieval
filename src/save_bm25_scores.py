"""Save top-100 BM25 results WITH scores (needed for score-based fusion)."""
import json
import sys
from pathlib import Path

import bm25s

sys.path.insert(0, "src")
from normalize import tokenize
from stemmers import char_ngrams

P = "data/processed/"
OUT = Path("results/scores")
OUT.mkdir(parents=True, exist_ok=True)

# frozen parameters (chosen on dev earlier)
CONFIGS = {
    "L0": (lambda t: tokenize(t), 0.9, 0.5),
    "L3_4": (lambda t: [g for x in tokenize(t) for g in char_ngrams(x, 4)], 0.9, 0.9),
}

corpus = [json.loads(l) for l in open(P + "corpus.jsonl", encoding="utf-8")]
chunk_ids = [c["chunk_id"] for c in corpus]
queries = json.load(open(P + "queries.json", encoding="utf-8"))

for name, (analyze, k1, b) in CONFIGS.items():
    retriever = bm25s.BM25(method="lucene", k1=k1, b=b)
    retriever.index([analyze(c["text"]) for c in corpus], show_progress=False)
    for split in ("dev", "test"):
        qs = [q for q in queries if q["split"] == split]
        idx, sc = retriever.retrieve([analyze(q["query"]) for q in qs],
                                     k=100, show_progress=False)
        out = {q["query_id"]: [[chunk_ids[i], float(s)]
                               for i, s in zip(idx[n], sc[n])]
               for n, q in enumerate(qs)}
        json.dump(out, open(OUT / f"{name}_{split}.json", "w"))
        print(f"saved {name} {split}: {len(out)} queries")