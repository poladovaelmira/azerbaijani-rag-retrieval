import argparse
import json
import subprocess
import sys

sys.path.insert(0, "src")
from metrics import evaluate_run
from stats import paired_tests

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
args = ap.parse_args()

# Safety check: the analysis plan must be frozen (git tag) before evaluating test
if args.split == "test":
    tags = subprocess.run(["git", "tag"], capture_output=True, text=True).stdout.split()
    if "freeze-v1" not in tags:
        sys.exit("tag freeze-v1 not found: freeze the plan before evaluating the test split")

# Confirmatory family from analysis_plan.md: (id, hypothesis, baseline a, compared b, band)
# Result is always "b minus a" on MRR@10.
FAMILY = [
    (1, "H1 low-overlap band",  "L0", "D3", "low"),
    (2, "H1 mid-overlap band",  "L0", "D3", "mid"),
    (3, "H1 high-overlap band", "L0", "D3", "high"),
    (4, "H1 hybrid vs BM25",    "L0", "L0_D3_rrf", None),
    (5, "H1 hybrid vs dense",   "D3", "L0_D3_rrf", None),
    (6, "H2a stemming (L2)",    "L0", "L2", None),
    (7, "H2b prefix vs rules",  "L2", "L1_7", None),
    (8, "H2c stemmed dense",    "D3", "D3_stem", None),   # run added later
]
FAMILY_SIZE = 9  # item 9 (H3, diacritics) is added later; missing items count as p=1

qrels = json.load(open("data/processed/qrels.json", encoding="utf-8"))
overlap = json.load(open("data/processed/overlap.json", encoding="utf-8"))

def load(name):
    try:
        return json.load(open(f"results/runs/{name}_{args.split}.json", encoding="utf-8"))
    except FileNotFoundError:
        return None

rows = []
for cid, label, a, b, band in FAMILY:
    run_a, run_b = load(a), load(b)
    if run_a is None or run_b is None:
        rows.append({"id": cid, "label": label, "a": a, "b": b, "band": band, "pending": True})
        continue
    qids = sorted(set(run_a) & set(run_b))
    if band:
        qids = [q for q in qids if overlap[q]["band"] == band]
    sa = evaluate_run(run_a, qrels, qids)["MRR@10"]
    sb = evaluate_run(run_b, qrels, qids)["MRR@10"]
    obs, lo, hi, p = paired_tests(sa, sb)
    rows.append({"id": cid, "label": label, "a": a, "b": b, "band": band, "n": len(qids),
                 "diff": obs, "ci_low": lo, "ci_high": hi, "p": p, "pending": False})

# Holm-Bonferroni over the whole family (pending items have p = 1)
ps = [(r["p"] if not r["pending"] else 1.0) for r in rows]
ps += [1.0] * (FAMILY_SIZE - len(rows))          # items not yet in the list
order = sorted(range(len(ps)), key=lambda i: ps[i])
adj = [0.0] * len(ps)
running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
    adj[i] = running
for i, r in enumerate(rows):
    r["p_holm"] = adj[i]

print(f"Confirmatory tests on {args.split} (MRR@10, difference = b minus a, Holm family size {FAMILY_SIZE})")
for r in rows:
    if r["pending"]:
        print(f"  {r['id']}. {r['label']:<22} {r['b']} vs {r['a']}: pending (run missing)")
        continue
    print(f"  {r['id']}. {r['label']:<22} {r['b']} - {r['a']} (n={r['n']}): "
          f"diff={r['diff']:+.4f} CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
          f"p={r['p']:.4f} p_holm={r['p_holm']:.4f}")

json.dump(rows, open(f"results/confirmatory_{args.split}.json", "w", encoding="utf-8"), indent=2)
print(f"saved results/confirmatory_{args.split}.json")