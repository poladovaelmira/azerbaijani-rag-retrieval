import json
import os
import sys
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "src")

P = "data/processed/"

# variant -> (model name, mode, query tag, passage tag), same as run_dense.py
VARIANTS = {
    "D1": ("intfloat/multilingual-e5-large", "prefix", "query: ", "passage: "),
    "D2": ("BAAI/bge-m3", "prefix", "", ""),
    "D3": ("LocalDoc/LocRet-small", "prompt", "query", "document"),
}

corpus = [json.loads(l) for l in open(P + "corpus.jsonl", encoding="utf-8")]
queries = json.load(open(P + "queries.json", encoding="utf-8"))
dev = [q["query"] for q in queries if q["split"] == "dev"][:200]
sample = [c["text"] for c in corpus[:1000]]  # for corpus throughput
n_chunks = len(corpus)


def enc(model, items, mode, tag, **kw):
    if mode == "prefix":
        return model.encode([tag + t for t in items], normalize_embeddings=True,
                            show_progress_bar=False, **kw)
    return model.encode(items, prompt_name=tag, normalize_embeddings=True,
                        show_progress_bar=False, **kw)


def latency(model, mode, tag, n):
    """Median and p95 latency (ms) of encoding one query at a time."""
    for q in dev[:10]:  # warm-up
        enc(model, [q], mode, tag)
    lat = []
    for q in dev[:n]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc(model, [q], mode, tag)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(lat)), 1), round(float(np.percentile(lat, 95)), 1)


results = {}
for v, (name, mode, q_tag, d_tag) in VARIANTS.items():
    r = {"model": name}
    # --- GPU (fp16, as in the main experiments) ---
    model = SentenceTransformer(name, device="cuda")
    model.max_seq_length = 512
    model.half()
    r["params_million"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    r["embedding_dim"] = model.get_sentence_embedding_dimension()
    r["corpus_embeddings_mb"] = round(n_chunks * r["embedding_dim"] * 4 / 1e6, 1)  # float32
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    enc(model, sample, mode, d_tag, batch_size=64)
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    r["corpus_encode_min_est"] = round(sec / len(sample) * n_chunks / 60, 1)
    r["gpu_peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    r["gpu_latency_ms_median"], r["gpu_latency_ms_p95"] = latency(model, mode, q_tag, 200)
    del model
    torch.cuda.empty_cache()
    # --- CPU (fp32) ---
    model = SentenceTransformer(name, device="cpu")
    model.max_seq_length = 512
    r["cpu_latency_ms_median"], r["cpu_latency_ms_p95"] = latency(model, mode, q_tag, 50)
    r["cpu_threads"] = torch.get_num_threads()
    del model
    results[v] = r
    print(v, json.dumps(r, indent=2))

os.makedirs("results", exist_ok=True)
json.dump(results, open("results/cost_dense.json", "w"), indent=2)
print("saved results/cost_dense.json")