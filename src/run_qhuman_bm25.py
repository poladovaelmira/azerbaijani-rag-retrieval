import json
import sys

import bm25s

sys.path.insert(0, "src")
from normalize import tokenize, az_lower
from metrics import evaluate_run, summarize
from stemmers import prefix_stem, make_suffix_stripper, char_ngrams

P = "data/processed/"

# frozen configurations: name -> (analyzer, k1, b); same as in the main experiments
CONFIGS = {
    "L0":   (lambda t: tokenize(t), 0.9, 0.5),
    "L1_7": (lambda t: [prefix_stem(x, 7) for x in tokenize(t)], 0.9, 0.75),
    "L2":   (lambda t, f=make_suffix_stripper(): [f(x) for x in tokenize(t)], 0.9, 0.9),
    "L3_4": (lambda t: [g for x in tokenize(t) for g in char_ngrams(x, 4)], 0.9, 0.9),
}
_STRIP = str.maketrans("əıöüçşğ", "eioucsg")

def strip_diacritics(text):
    return az_lower(text).translate(_STRIP)

corpus = [json.loads(l) for l in open(P + "corpus.jsonl", encoding="utf-8")]
chunk_ids = [c["chunk_id"] for c in corpus]
queries = json.load(open(P + "qhuman_queries.json", encoding="utf-8"))
qh_qrels = json.load(open(P + "qhuman_qrels.json", encoding="utf-8"))

# use the same qrels format as the main qrels file (list of ids or dict id -> 1)
main_qrels = json.load(open(P + "qrels.json", encoding="utf-8"))
if isinstance(next(iter(main_qrels.values())), dict):
    qh_qrels = {q: {c: 1 for c in cids} for q, cids in qh_qrels.items()}
qids = [q["query_id"] for q in queries]
print(f"Q-HUMAN questions: {len(queries)}")

for name, (analyze, k1, b) in CONFIGS.items():
    corpus_tokens = [analyze(c["text"]) for c in corpus]
    retriever = bm25s.BM25(method="lucene", k1=k1, b=b)
    retriever.index(corpus_tokens, show_progress=False)
    for cond, prep in (("", lambda t: t), ("_nodiac", strip_diacritics)):
        q_tokens = [analyze(prep(q["query"])) for q in queries]
        idx, _ = retriever.retrieve(q_tokens, k=100, show_progress=False)
        run = {q["query_id"]: [chunk_ids[i] for i in idx[n]] for n, q in enumerate(queries)}
        json.dump(run, open(f"results/runs/{name}{cond}_qhuman.json", "w", encoding="utf-8"))
        s = summarize(evaluate_run(run, qh_qrels, qids))
        print(f"{name + cond:<14} R@1={s['Recall@1']:.3f} R@10={s['Recall@10']:.3f} "
              f"MRR@10={s['MRR@10']:.3f} nDCG@10={s['nDCG@10']:.3f}")