import json
import random

P = "data/processed/"
corpus = {}
for line in open(P + "corpus.jsonl", encoding="utf-8"):
    c = json.loads(line)
    corpus[c["chunk_id"]] = c["text"]
queries = {q["query_id"]: q for q in json.load(open(P + "queries.json", encoding="utf-8"))}
qrels = json.load(open(P + "qrels.json", encoding="utf-8"))
overlap = json.load(open(P + "overlap.json", encoding="utf-8"))

def load(name):
    return json.load(open(f"results/runs/{name}_dev.json", encoding="utf-8"))

l0, d3, hyb = load("L0"), load("D3"), load("L0_D3_wrrf")

def first_rank(run, qid):
    """Rank (1-based) of the first relevant chunk in the run, or None."""
    gold = set(qrels[qid])  # works for a list or a dict of chunk ids
    for r, cid in enumerate(run.get(qid, []), start=1):
        if cid in gold:
            return r
    return None

def hit(rank, k=10):
    return rank is not None and rank <= k

cats = {"bm25_only": [], "dense_only": [], "both_fail": [], "hybrid_fail": []}
for qid in l0:
    r0, rd, rh = first_rank(l0, qid), first_rank(d3, qid), first_rank(hyb, qid)
    if hit(r0) and not hit(rd):
        cats["bm25_only"].append(qid)
    elif hit(rd) and not hit(r0):
        cats["dense_only"].append(qid)
    elif not hit(r0) and not hit(rd):
        cats["both_fail"].append(qid)
    if not hit(rh):
        cats["hybrid_fail"].append(qid)

n = len(l0)
print(f"dev queries: {n}")
for k, v in cats.items():
    print(f"  {k:<12} {len(v):>4}  ({100 * len(v) / n:.1f}%)")

def snippet(text, n=220):
    return text[:n].replace("\n", " ") + ("..." if len(text) > n else "")

rng = random.Random(0)
out = []
for k, v in cats.items():
    out.append(f"\n## {k} ({len(v)} queries)\n")
    for qid in rng.sample(v, min(12, len(v))):
        q = queries[qid]
        gold = sorted(qrels[qid])[0]
        top1 = hyb[qid][0]
        ov = overlap.get(qid, {})
        out.append(f"- **{qid}** band={ov.get('band')} surface={ov.get('surface', 0):.2f} "
                   f"prefix5={ov.get('prefix5', 0):.2f} ranks: L0={first_rank(l0, qid)} "
                   f"D3={first_rank(d3, qid)} hybrid={first_rank(hyb, qid)}")
        out.append(f"  - query: {q['query']}")
        out.append(f"  - gold: {snippet(corpus[gold])}")
        out.append(f"  - hybrid top-1: {snippet(corpus[top1])}")

open("results/error_analysis_dev.md", "w", encoding="utf-8").write("\n".join(out))
print("\nsaved results/error_analysis_dev.md (12 random examples per category)")