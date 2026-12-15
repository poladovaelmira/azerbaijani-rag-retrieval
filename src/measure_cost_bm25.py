import argparse
import json
import os
import platform
import resource
import sys
import tempfile
import time

import bm25s
import numpy as np

sys.path.insert(0, "src")
from normalize import tokenize
from stemmers import prefix_stem, make_suffix_stripper, char_ngrams

P = "data/processed/"

# frozen configurations: name -> (analyzer, k1, b)
CONFIGS = {
    "L0":   (lambda t: tokenize(t), 0.9, 0.5),
    "L1_7": (lambda t: [prefix_stem(x, 7) for x in tokenize(t)], 0.9, 0.75),
    "L2":   (lambda t, f=make_suffix_stripper(): [f(x) for x in tokenize(t)], 0.9, 0.9),
    "L3_4": (lambda t: [g for x in tokenize(t) for g in char_ngrams(x, 4)], 0.9, 0.9),
}

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=list(CONFIGS))
ap.add_argument("--n_queries", type=int, default=300)
args = ap.parse_args()
analyze, k1, b = CONFIGS[args.variant]

corpus = [json.loads(l) for l in open(P + "corpus.jsonl", encoding="utf-8")]
queries = json.load(open(P + "queries.json", encoding="utf-8"))
dev = [q for q in queries if q["split"] == "dev"][:args.n_queries]

# --- indexing cost (text analysis and index build timed separately) ---
t0 = time.perf_counter()
corpus_tokens = [analyze(c["text"]) for c in corpus]
t_analyze = time.perf_counter() - t0
t0 = time.perf_counter()
retriever = bm25s.BM25(method="lucene", k1=k1, b=b)
retriever.index(corpus_tokens, show_progress=False)
t_index = time.perf_counter() - t0

# --- index size on disk ---
with tempfile.TemporaryDirectory() as d:
    retriever.save(d)
    size_mb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs) / 1e6

# --- query latency, one query at a time (analysis + retrieval of the top 10) ---
for q in dev[:20]:  # warm-up
    retriever.retrieve([analyze(q["query"])], k=10, show_progress=False)
lat = []
for q in dev:
    t0 = time.perf_counter()
    retriever.retrieve([analyze(q["query"])], k=10, show_progress=False)
    lat.append((time.perf_counter() - t0) * 1000)

res = {
    "system": args.variant,
    "analyze_s": round(t_analyze, 1),
    "index_s": round(t_index, 1),
    "index_mb": round(size_mb, 1),
    "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0),
    "latency_ms_median": round(float(np.median(lat)), 2),
    "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
    "n_queries": len(lat),
    "cpu": platform.processor() or platform.machine(),
}
print(json.dumps(res, indent=2))

out = "results/cost_bm25.json"
allres = json.load(open(out)) if os.path.exists(out) else {}
allres[args.variant] = res
json.dump(allres, open(out, "w"), indent=2)