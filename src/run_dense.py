import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, "src")
from metrics import evaluate_run, summarize
from sentence_transformers import SentenceTransformer

P = "data/processed/"

# variant -> (Hugging Face model name, mode, query tag, passage tag)
# mode "prefix": tags are plain text prefixes added to the input
#   (E5 models were trained with "query: " / "passage: ").
# mode "prompt": tags are prompt names defined inside the model's own
#   sentence-transformers config (LocRet-small defines its own prompts and
#   sets a default prompt name, so it must be called with prompt_name).
VARIANTS = {
    "D1": ("intfloat/multilingual-e5-large", "prefix", "query: ", "passage: "),
    "D2": ("BAAI/bge-m3", "prefix", "", ""),
    "D3": ("LocalDoc/LocRet-small", "prompt", "query", "document"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=list(VARIANTS))
ap.add_argument("--batch_size", type=int, default=64)
ap.add_argument("--max_len", type=int, default=512)
args = ap.parse_args()
name, mode, q_tag, d_tag = VARIANTS[args.variant]

try:
    import torch
    on_gpu = torch.cuda.is_available()
except ImportError:
    on_gpu = False
print(f"variant {args.variant}: {name} | GPU: {on_gpu}")

# --- data ---
corpus = [json.loads(l) for l in open(P + "corpus.jsonl", encoding="utf-8")]
queries = json.load(open(P + "queries.json", encoding="utf-8"))
qrels = json.load(open(P + "qrels.json", encoding="utf-8"))
chunk_ids = [c["chunk_id"] for c in corpus]
texts = [c["text"] for c in corpus]

# --- model ---
model = SentenceTransformer(name)
model.max_seq_length = args.max_len
print("model prompts:", getattr(model, "prompts", None),
      "| default prompt name:", getattr(model, "default_prompt_name", None))
if on_gpu:
    model.half()  # fp16: faster, less memory

# how many chunks are longer than the model input limit (they get truncated)?
tok = model.tokenizer
sample = random.Random(0).sample(texts, min(2000, len(texts)))
n_long = sum(len(tok(t)["input_ids"]) > args.max_len for t in sample)
print(f"chunks longer than {args.max_len} tokens (sample of {len(sample)}): "
      f"{100 * n_long / len(sample):.1f}%")


def encode(items, tag):
    if mode == "prefix":
        kwargs, items = {}, [tag + t for t in items]
    else:
        kwargs = {"prompt_name": tag}  # explicit prompt, overrides the default
    emb = model.encode(items, batch_size=args.batch_size,
                       normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=True, **kwargs)
    return emb.astype(np.float32)


corpus_emb = encode(texts, d_tag)
os.makedirs("results/emb", exist_ok=True)
os.makedirs("results/runs", exist_ok=True)
np.save(f"results/emb/{args.variant}_corpus.npy", corpus_emb)


def top100(q_emb, step=500):
    """Cosine similarity (embeddings are normalised) -> top-100 chunk indices."""
    out = []
    for s in range(0, len(q_emb), step):
        sims = q_emb[s:s + step] @ corpus_emb.T
        idx = np.argpartition(-sims, 100, axis=1)[:, :100]
        # sort the 100 candidates by score
        order = np.argsort(-np.take_along_axis(sims, idx, axis=1), axis=1)
        out.append(np.take_along_axis(idx, order, axis=1))
    return np.vstack(out)


for split in ("dev", "test"):
    qs = [q for q in queries if q["split"] == split]
    q_emb = encode([q["query"] for q in qs], q_tag)
    idx = top100(q_emb)
    run = {q["query_id"]: [chunk_ids[i] for i in idx[n]] for n, q in enumerate(qs)}
    json.dump(run, open(f"results/runs/{args.variant}_{split}.json", "w", encoding="utf-8"))
    if split == "dev":  # test runs are saved but NOT evaluated here
        dev_qrels = {q["query_id"]: qrels[q["query_id"]] for q in qs}
        s = summarize(evaluate_run(run, dev_qrels))
        print(f"\n{args.variant} on dev (n={len(qs)}): "
              f"R@1={s['Recall@1']:.4f} R@10={s['Recall@10']:.4f} "
              f"R@100={s['Recall@100']:.4f} MRR@10={s['MRR@10']:.4f} nDCG@10={s['nDCG@10']:.4f}")
print("Saved runs for dev and test.")