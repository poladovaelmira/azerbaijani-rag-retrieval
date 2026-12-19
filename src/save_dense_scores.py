"""Save top-100 dense (LocRet-small) results WITH cosine scores."""
import json
import os

import numpy as np
from sentence_transformers import SentenceTransformer

P = "data/processed/"
NAME = "LocalDoc/LocRet-small"
EMB_PATH = "results/emb/D3_corpus.npy"   # same file name as in run_dense.py

corpus = [json.loads(l) for l in open(P + "corpus.jsonl", encoding="utf-8")]
queries = json.load(open(P + "queries.json", encoding="utf-8"))
chunk_ids = [c["chunk_id"] for c in corpus]
texts = [c["text"] for c in corpus]

import torch
model = SentenceTransformer(NAME)
model.max_seq_length = 512
if torch.cuda.is_available():
    model.half()


def encode(items, prompt_name):
    emb = model.encode(items, batch_size=64, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True,
                       prompt_name=prompt_name)   # explicit prompt, as in run_dense.py
    return emb.astype(np.float32)


os.makedirs("results/emb", exist_ok=True)
os.makedirs("results/scores", exist_ok=True)
if os.path.exists(EMB_PATH):
    corpus_emb = np.load(EMB_PATH)
    print("loaded saved corpus embeddings")
else:
    corpus_emb = encode(texts, "document")
    np.save(EMB_PATH, corpus_emb)

for split in ("dev", "test"):
    qs = [q for q in queries if q["split"] == split]
    q_emb = encode([q["query"] for q in qs], "query")
    out = {}
    for s in range(0, len(qs), 500):
        sims = q_emb[s:s + 500] @ corpus_emb.T
        idx = np.argpartition(-sims, 100, axis=1)[:, :100]
        sc = np.take_along_axis(sims, idx, axis=1)
        order = np.argsort(-sc, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        sc = np.take_along_axis(sc, order, axis=1)
        for n in range(idx.shape[0]):
            q = qs[s + n]
            out[q["query_id"]] = [[chunk_ids[i], float(v)]
                                  for i, v in zip(idx[n], sc[n])]
    json.dump(out, open(f"results/scores/D3_{split}.json", "w"))
    print(f"saved D3 {split}: {len(out)} queries")