import json
import sys

sys.path.insert(0, "src")
from normalize import tokenize
from metrics import evaluate_run, summarize

P = "data/processed/"

# --- load processed data ---
corpus = {}
with open(P + "corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        corpus[c["chunk_id"]] = c["text"]
queries = json.load(open(P + "queries.json", encoding="utf-8"))
qrels = json.load(open(P + "qrels.json", encoding="utf-8"))


def overlap(q_tokens, c_tokens, prefix=None):
    """Share of unique query content words that also occur in the chunk.
    If `prefix` is set, words are cut to their first `prefix` characters,
    so that inflected forms of the same root count as a match."""
    if prefix:
        q_set = {t[:prefix] for t in q_tokens}
        c_set = {t[:prefix] for t in c_tokens}
    else:
        q_set, c_set = set(q_tokens), set(c_tokens)
    return len(q_set & c_set) / len(q_set) if q_set else 0.0


# --- compute overlap for every query (max over its relevant chunks) ---
rows = {}
for q in queries:
    qid = q["query_id"]
    q_tok = tokenize(q["query"], remove_stop=True)
    best_surface, best_prefix = 0.0, 0.0
    for cid in qrels[qid]:
        c_tok = tokenize(corpus[cid])
        best_surface = max(best_surface, overlap(q_tok, c_tok))
        best_prefix = max(best_prefix, overlap(q_tok, c_tok, prefix=5))
    rows[qid] = {"surface": best_surface, "prefix5": best_prefix}

# --- tercile bands (low / mid / high) ---
# Many queries share the same overlap value (e.g. 1.0), so a plain value
# threshold can leave a band empty. We therefore rank queries by
# (surface overlap, 5-char-prefix overlap, query_id) and cut the ranking
# into three equal parts. Ties are thus split deterministically.
order = sorted(rows, key=lambda q: (rows[q]["surface"], rows[q]["prefix5"], q))
n = len(order)
for pos, qid in enumerate(order):
    rows[qid]["band"] = "low" if pos < n // 3 else ("mid" if pos < 2 * n // 3 else "high")
cut1 = rows[order[n // 3]]["surface"]
cut2 = rows[order[2 * n // 3]]["surface"]

json.dump(rows, open(P + "overlap.json", "w", encoding="utf-8"))
print(f"Tercile cut points (surface overlap): {cut1:.3f} / {cut2:.3f}")
for b in ("low", "mid", "high"):
    print(f"  {b:<5} n = {sum(1 for r in rows.values() if r['band'] == b)}")
mean_s = sum(r["surface"] for r in rows.values()) / len(rows)
mean_p = sum(r["prefix5"] for r in rows.values()) / len(rows)
print(f"Mean overlap: surface {mean_s:.3f} | 5-char prefix {mean_p:.3f}")

# --- stratified evaluation of the L0 dev run ---
run = json.load(open("results/runs/L0_dev.json", encoding="utf-8"))
print("\nL0 BM25 on dev, by overlap band:")
print(f"  {'band':<5} {'n':>5} {'R@1':>7} {'R@10':>7} {'MRR@10':>7} {'nDCG@10':>8}")
for b in ("low", "mid", "high"):
    ids = [q for q in run if rows[q]["band"] == b]
    if not ids:
        continue
    s = summarize(evaluate_run(run, qrels, qids=ids))
    print(f"  {b:<5} {len(ids):>5} {s['Recall@1']:>7.3f} {s['Recall@10']:>7.3f} "
          f"{s['MRR@10']:>7.3f} {s['nDCG@10']:>8.3f}")