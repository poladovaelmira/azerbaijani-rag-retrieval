"""Prepare round 2 of Q-HUMAN: new article titles plus the corpus text of each article.

Titles come only from articles that exist in the corpus, so the evidence sentence
the annotators copy is guaranteed to be findable. Titles used in round 1 are excluded.
Output (in qhuman/round2/): one reading file and one empty CSV sheet per annotator.
"""
import csv
import glob
import json
import os
import random
from collections import defaultdict

P = "data/processed/"
OUT = "qhuman/round2/"
N_ANNOTATORS = 3
TITLES_EACH = 30          # 25 questions wanted; 5 spare titles that may be skipped
MIN_CHUNKS = 3
MIN_CHARS = 1500
MAX_CHARS = 4000          # cap on the article text shown per title
SEED = 42

os.makedirs(OUT, exist_ok=True)

# titles already used in round 1
used = set()
for path in glob.glob("qhuman/titles_annotator*.csv"):
    for row in csv.DictReader(open(path, encoding="utf-8-sig")):
        used.add((row.get("article_title") or "").strip().lower())

# real (non-decoy) chunks per article
docs = defaultdict(list)
for line in open(P + "corpus.jsonl", encoding="utf-8"):
    c = json.loads(line)
    if not c["is_decoy"]:
        docs[c["doc_name"]].append(c["text"])

cands = []
for name, texts in docs.items():
    if name.strip().lower() in used:
        continue
    if "siyahı" in name.lower():          # list articles give poor questions
        continue
    if len(texts) < MIN_CHUNKS or sum(len(t) for t in texts) < MIN_CHARS:
        continue
    cands.append(name)
cands.sort()
random.Random(SEED).shuffle(cands)
need = N_ANNOTATORS * TITLES_EACH
assert len(cands) >= need, f"only {len(cands)} candidate articles"
print("candidate articles:", len(cands), "| used in round 1:", len(used))

HEADER = (
    "TƏLİMAT\n"
    "1. Hər başlıq üçün aşağıdakı məqalə mətnini oxuyun.\n"
    "2. Hər başlıq üçün BİR sual yazın, öz sözlərinizlə (mətndən cümləni olduğu kimi köçürməyin).\n"
    "3. Sualın cavabı mətndə açıq yazılmış olmalıdır. 'Məqalə nə haqqındadır?' tipli suallar yazmayın.\n"
    "4. Qısa cavabı yazın.\n"
    "5. Sübut cümləsini mətndən HƏRFİ-HƏRFİNƏ köçürün (bir cümlə).\n"
    "6. Yaxşı sual çıxmırsa, 'skip_reason' sütununa səbəbi yazın və keçin.\n"
    "7. Cədvəli CSV formatında saxlayın (UTF-8).\n"
) + "=" * 70 + "\n\n"

for a in range(N_ANNOTATORS):
    names = cands[a * TITLES_EACH:(a + 1) * TITLES_EACH]
    tag = f"A{a + 1}"
    with open(OUT + f"reading_annotator{a + 1}.txt", "w", encoding="utf-8") as f:
        f.write(HEADER)
        for i, name in enumerate(names, 1):
            text = "\n\n".join(docs[name])[:MAX_CHARS]
            f.write(f"[{tag}-{100 + i}] BAŞLIQ: {name}\n\n{text}\n\n" + "-" * 70 + "\n\n")
    with open(OUT + f"titles_annotator{a + 1}_r2.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "article_title", "question", "skip_reason", "answer", "evidence"])
        for i, name in enumerate(names, 1):
            w.writerow([f"{tag}-{100 + i}", name, "", "", "", ""])
    print(f"annotator {a + 1}: {len(names)} titles")
