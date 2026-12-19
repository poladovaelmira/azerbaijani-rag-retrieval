import argparse
import json
import os
import sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "src")
from metrics import evaluate_run, summarize
from normalize import az_lower

P = "data/processed/"
VARIANTS = {
    "D1": ("intfloat/multilingual-e5-large", "prefix", "query: ", "passage: "),
    "D2": ("BAAI/bge-m3", "prefix", "", ""),
    "D3": ("LocalDoc/LocRet-small", "prompt", "query", "document"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=list(VARIANTS))
args = ap.parse_args()
name, mode, q_tag, d_tag = VARIANTS[args.variant]

_STRIP = str.maketrans("əıöüçşğ", "eioucsg")

def strip_diacritics(text):
    return az_lower(text).translate(_STRIP)

corpus = [json.loads(l) for l in open(P + "corpus.jsonl", encoding="utf-8")]
chunk_ids = [c["chunk_id"] for c in corpus]
queries = json.load(open(P + "qhuman_queries.json", encoding="utf-8"))
qrels = json.load(open(P + "qhuman_qrels.json", encoding="utf-8"))
main_qrels = json.load(open(P + "qrels.json", encoding="utf-8"))
if isinstance(next(iter(main_qrels.values())), dict):
    qrels = {q: {c: 1 for c in cids} for q, cids in qrels.items()}
qids = [q["query_id"] for q in queries]

model = SentenceTransformer(name)
model.max_seq_length = 512
if torch.cuda.is_available():
    model.half()

def encode(items, tag):
    if mode == "prefix":
        kwargs, items = {}, [tag + t for t in items]
    else:
        kwargs = {"prompt_name": tag}
    emb = model.encode(items, batch_size=64, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=False, **kwargs)
    return emb.astype(np.float32)

os.makedirs("results/emb", exist_ok=True)
emb_path = f"results/emb/{args.variant}_corpus.npy"
if os.path.exists(emb_path):
    corpus_emb = np.load(emb_path)
else:
    corpus_emb = encode([c["text"] for c in corpus], d_tag)
    np.save(emb_path, corpus_emb)

def top100(q_emb):
    sims = q_emb @ corpus_emb.T
    idx = np.argpartition(-sims, 100, axis=1)[:, :100]
    order = np.argsort(-np.take_along_axis(sims, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)

for cond, prep in (("", lambda t: t), ("_nodiac", strip_diacritics)):
    idx = top100(encode([prep(q["query"]) for q in queries], q_tag))
    run = {q["query_id"]: [chunk_ids[i] for i in idx[n]] for n, q in enumerate(queries)}
    json.dump(run, open(f"results/runs/{args.variant}{cond}_qhuman.json", "w", encoding="utf-8"))
    s = summarize(evaluate_run(run, qrels, qids))
    print(f"{args.variant}{cond:<8} R@1={s['Recall@1']:.3f} R@10={s['Recall@10']:.3f} "
          f"MRR@10={s['MRR@10']:.3f} nDCG@10={s['nDCG@10']:.3f}")