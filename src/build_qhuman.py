import csv
import glob
import json
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "src")
from normalize import tokenize

P = "data/processed/"
MIN_CONTAIN = 0.9      # share of evidence tokens that must occur in a chunk
MAX_POSTING = 3000     # ignore very common tokens when looking for candidates

chunks = [json.loads(l) for l in open(P + "corpus.jsonl", encoding="utf-8")]
chunk_tokens = [set(tokenize(c["text"])) for c in chunks]
postings = defaultdict(list)
for i, toks in enumerate(chunk_tokens):
    for t in toks:
        postings[t].append(i)

questions, qrels = [], {}
stats = Counter()
unmatched = []
overlaps = []

for path in sorted(glob.glob("qhuman/titles_annotator*.csv")):
    annot = path.split("annotator")[-1].split(".")[0]
    for row in csv.DictReader(open(path, encoding="utf-8-sig")):
        q = (row.get("question") or "").strip()
        if not q:
            continue
        stats["questions"] += 1
        ev = (row.get("evidence") or "").strip()
        E = set(tokenize(ev))
        if not E:
            unmatched.append((row["id"], row["article_title"], "empty evidence"))
            stats["unmatched"] += 1
            continue

        # candidate chunks: those sharing the most (rare enough) evidence tokens
        counts = Counter()
        for t in E:
            p = postings.get(t, [])
            if len(p) <= MAX_POSTING:
                counts.update(p)
        gold, gold_decoy = [], []
        for i, _ in counts.most_common(30):
            if len(E & chunk_tokens[i]) / len(E) >= MIN_CONTAIN:
                (gold_decoy if chunks[i]["is_decoy"] else gold).append(i)

        if gold:
            qid = "qh_" + row["id"]
            qtoks = set(tokenize(q))
            surface = len(qtoks & chunk_tokens[gold[0]]) / max(1, len(qtoks))
            overlaps.append(surface)
            questions.append({"query_id": qid, "query": q, "answer": row["answer"],
                              "evidence": ev, "article_title": row["article_title"],
                              "annotator": annot, "split": "qhuman"})
            qrels[qid] = [chunks[i]["chunk_id"] for i in gold]
            stats["matched"] += 1
            stats[f"matched_A{annot}"] += 1
        else:
            reason = "only decoy chunk matches" if gold_decoy else "evidence not found in corpus"
            unmatched.append((row["id"], row["article_title"], reason))
            stats["unmatched"] += 1

json.dump(questions, open(P + "qhuman_queries.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
json.dump(qrels, open(P + "qhuman_qrels.json", "w", encoding="utf-8"), indent=1)

print(f"questions: {stats['questions']}, matched to corpus: {stats['matched']}, "
      f"unmatched: {stats['unmatched']}")
for a in ("1", "2", "3"):
    print(f"  annotator {a}: matched {stats[f'matched_A{a}']}")
if qrels:
    print(f"mean gold chunks per question: {sum(map(len, qrels.values())) / len(qrels):.2f}")
    print(f"mean question-to-gold lexical overlap: {sum(overlaps) / len(overlaps):.3f} "
          f"(AZ-MIRAGE mean: 0.725)")
print("\nunmatched questions:")
for uid, title, reason in unmatched:
    print(f"  {uid:<8} {title[:40]:<40} {reason}")