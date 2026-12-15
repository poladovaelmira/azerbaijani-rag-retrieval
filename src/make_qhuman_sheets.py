import csv
import json
import os
import random

P = "data/processed/"
N_ANNOTATORS = 3      # number of native speakers who will write questions
TITLES_EACH = 60      # titles per annotator (extra titles cover skipped topics)
MIN_REAL_CHUNKS = 3   # only articles with enough real (non-decoy) text
SEED = 2026

corpus = [json.loads(l) for l in open(P + "corpus.jsonl", encoding="utf-8")]

# real chunks per article (LLM decoys removed)
by_article = {}
for c in corpus:
    if not c["is_decoy"]:
        by_article.setdefault(c["doc_name"], []).append(c)

candidates = sorted(a for a, cs in by_article.items() if len(cs) >= MIN_REAL_CHUNKS)
print(f"articles with >= {MIN_REAL_CHUNKS} real chunks: {len(candidates)}")

# distinct titles for every annotator (no overlap), fixed seed for reproducibility
random.Random(SEED).shuffle(candidates)
needed = N_ANNOTATORS * TITLES_EACH
assert len(candidates) >= needed, "not enough candidate articles"

os.makedirs("qhuman", exist_ok=True)
for i in range(N_ANNOTATORS):
    titles = candidates[i * TITLES_EACH:(i + 1) * TITLES_EACH]
    path = f"qhuman/titles_annotator{i + 1}.csv"
    # utf-8-sig so that Excel shows Azerbaijani letters correctly
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "article_title", "question", "skip_reason"])
        for j, t in enumerate(titles, start=1):
            w.writerow([f"A{i + 1}-{j:03d}", t, "", ""])
    print("wrote", path, f"({len(titles)} titles)")