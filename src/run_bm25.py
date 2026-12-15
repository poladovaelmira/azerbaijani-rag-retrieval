import argparse
import json
import sys

import bm25s

sys.path.insert(0, "src")
from normalize import tokenize, az_lower
from metrics import evaluate_run, summarize
from stemmers import prefix_stem, make_suffix_stripper, char_ngrams

P = "data/processed/"

# --- analyzers: text -> list of index terms ---
ANALYZERS = {"L0": lambda text: tokenize(text)}
for n in (4, 5, 6, 7):
    ANALYZERS[f"L1_{n}"] = lambda text, n=n: [prefix_stem(t, n) for t in tokenize(text)]
ANALYZERS["L2"] = lambda text, f=make_suffix_stripper(): [f(t) for t in tokenize(text)]
# L2 ablation variants: passes (p), minimum stem (m), single-letter suffixes (s)
for p in (1, 2, 3):
    for m in (3, 4):
        for s in (0, 1):
            strip = make_suffix_stripper(max_passes=p, min_stem=m, single_letters=bool(s))
            ANALYZERS[f"L2_p{p}_m{m}_s{s}"] = lambda text, f=strip: [f(t) for t in tokenize(text)]
for n in (3, 4, 5):
    ANALYZERS[f"L3_{n}"] = lambda text, n=n: [g for t in tokenize(text) for g in char_ngrams(t, n)]

# Diacritic stripping for queries only (the corpus keeps its diacritics)
_STRIP = str.maketrans("əıöüçşğ", "eioucsg")

def strip_diacritics(text):
    """Lowercase with Azerbaijani rules first, then map special letters to ASCII."""
    return az_lower(text).translate(_STRIP)

parser = argparse.ArgumentParser()
parser.add_argument("--variants", nargs="+", default=["L0", "L1_4", "L1_5", "L1_6", "L1_7", "L2"])
parser.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="query split to run; test requires --fixed (parameters come from dev)")
parser.add_argument("--no_decoys", action="store_true",
                    help="drop LLM decoy chunks from the corpus")
parser.add_argument("--strip_diacritics", action="store_true",
                    help="remove Azerbaijani diacritics from the queries (corpus unchanged)")
parser.add_argument("--fixed", nargs=2, type=float, metavar=("K1", "B"),
                    help="use fixed BM25 parameters instead of the grid search")
args = parser.parse_args()

if args.split == "test" and not args.fixed:
    sys.exit("test split needs --fixed K1 B (take them from the dev results)")

# BM25 parameter grid (selected on the dev split only)
K1_GRID = [0.5, 0.7, 0.9, 1.2, 1.5]
B_GRID = [0.4, 0.5, 0.6, 0.75, 0.9]
if args.fixed:
    K1_GRID, B_GRID = [args.fixed[0]], [args.fixed[1]]

# --- data ---
corpus = [json.loads(l) for l in open(P + "corpus.jsonl", encoding="utf-8")]
tag = ""
if args.no_decoys:
    corpus = [c for c in corpus if not c["is_decoy"]]
    tag += "_nodecoy"
if args.strip_diacritics:
    tag += "_nodiac"
print(f"corpus size: {len(corpus)} chunks{' (decoys removed)' if args.no_decoys else ''}")

queries = json.load(open(P + "queries.json", encoding="utf-8"))
qrels = json.load(open(P + "qrels.json", encoding="utf-8"))
split_queries = [q for q in queries if q["split"] == args.split]
split_qrels = {q["query_id"]: qrels[q["query_id"]] for q in split_queries}
chunk_ids = [c["chunk_id"] for c in corpus]
print(f"split: {args.split}, queries: {len(split_queries)}"
      f"{', diacritics stripped' if args.strip_diacritics else ''}")

def query_text(q):
    return strip_diacritics(q["query"]) if args.strip_diacritics else q["query"]

summary = {}
for name in args.variants:
    analyze = ANALYZERS[name]
    corpus_tokens = [analyze(c["text"]) for c in corpus]
    query_tokens = [analyze(query_text(q)) for q in split_queries]

    best = None
    for k1 in K1_GRID:
        for b in B_GRID:
            retriever = bm25s.BM25(method="lucene", k1=k1, b=b)
            retriever.index(corpus_tokens, show_progress=False)
            idx, _ = retriever.retrieve(query_tokens, k=100, show_progress=False)
            run = {q["query_id"]: [chunk_ids[i] for i in idx[n]]
                   for n, q in enumerate(split_queries)}
            if args.split == "test":
                # test split: only save the run, do not compute any scores here
                best = {"k1": k1, "b": b, "run": run}
                continue
            scores = summarize(evaluate_run(run, split_qrels))
            # model selection criterion: MRR@10 on dev
            if best is None or scores["MRR@10"] > best["scores"]["MRR@10"]:
                best = {"k1": k1, "b": b, "scores": scores, "run": run}

    out_run = f"results/runs/{name}{tag}_{args.split}.json"
    json.dump(best["run"], open(out_run, "w", encoding="utf-8"))
    if args.split == "test":
        print(f"{name + tag:<22} k1={best['k1']} b={best['b']} -> saved {out_run} (not evaluated)")
        continue

    summary[name + tag] = {"k1": best["k1"], "b": best["b"], "scores": best["scores"]}
    s = best["scores"]
    print(f"{name + tag:<22} k1={best['k1']:<4} b={best['b']:<5} "
          f"R@1={s['Recall@1']:.4f} R@10={s['Recall@10']:.4f} "
          f"R@100={s['Recall@100']:.4f} MRR@10={s['MRR@10']:.4f} nDCG@10={s['nDCG@10']:.4f}")

if args.split == "dev":
    out_path = f"results/bm25_dev_summary{tag}_" + "_".join(args.variants) + ".json"
    json.dump(summary, open(out_path, "w", encoding="utf-8"), indent=2)
    print("Saved:", out_path)