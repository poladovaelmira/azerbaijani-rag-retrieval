import csv
import json
import sys

sys.path.insert(0, "src")
from metrics import evaluate_run, summarize

SPLIT = "test"
qrels = json.load(open("data/processed/qrels.json", encoding="utf-8"))

# (group, display name, run name)
SYSTEMS = [
    ("original queries", "L0  BM25",               "L0"),
    ("original queries", "L1_7 BM25 + prefix-7",   "L1_7"),
    ("original queries", "L2  BM25 + suffix rules", "L2"),
    ("original queries", "L3_4 BM25 char 4-grams", "L3_4"),
    ("original queries", "D1  mE5-large",          "D1"),
    ("original queries", "D2  BGE-M3",             "D2"),
    ("original queries", "D3  LocRet-small",       "D3"),
    ("original queries", "L0+L2 RRF",              "L0_L2_rrf"),
    ("original queries", "L0+D3 RRF",              "L0_D3_rrf"),
    ("original queries", "L2+D3 RRF",              "L2_D3_rrf"),
    ("original queries", "L0+D2 RRF",              "L0_D2_rrf"),
    ("original queries", "L0+D3 weighted RRF",     "L0_D3_wrrf"),
    ("original queries", "L2+D3 weighted RRF",     "L2_D3_wrrf"),
    ("original queries", "L0+D2 weighted RRF",     "L0_D2_wrrf"),
    ("no diacritics",    "L0  BM25",               "L0_nodiac"),
    ("no diacritics",    "L1_7 BM25 + prefix-7",   "L1_7_nodiac"),
    ("no diacritics",    "L2  BM25 + suffix rules", "L2_nodiac"),
    ("no diacritics",    "L3_4 BM25 char 4-grams", "L3_4_nodiac"),
    ("no diacritics",    "D1  mE5-large",          "D1_nodiac"),
    ("no diacritics",    "D2  BGE-M3",             "D2_nodiac"),
    ("no diacritics",    "D3  LocRet-small",       "D3_nodiac"),
    ("stemmed input",    "D2  BGE-M3",             "D2_stem"),
    ("stemmed input",    "D3  LocRet-small",       "D3_stem"),
]
METRICS = ["Recall@1", "Recall@10", "Recall@100", "MRR@10", "nDCG@10"]

rows = []
for group, label, run_name in SYSTEMS:
    try:
        run = json.load(open(f"results/runs/{run_name}_{SPLIT}.json", encoding="utf-8"))
    except FileNotFoundError:
        print(f"missing: {run_name}")
        continue
    s = summarize(evaluate_run(run, qrels, sorted(run)))
    rows.append([group, label, run_name, len(run)] + [round(s[m], 4) for m in METRICS])

header = ["group", "system", "run", "n"] + METRICS
with open(f"results/table_{SPLIT}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)

# print a readable table
last = None
for r in rows:
    if r[0] != last:
        print(f"\n== {r[0]} ({SPLIT}) ==")
        print(f"{'system':<26}" + "".join(f"{m:>11}" for m in METRICS))
        last = r[0]
    print(f"{r[1]:<26}" + "".join(f"{v:>11.4f}" for v in r[4:]))
print(f"\nsaved results/table_{SPLIT}.csv")