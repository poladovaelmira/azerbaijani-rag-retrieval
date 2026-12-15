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
    (8, "H2c stemmed dense",    "D3", "D3_stem", None),
]
# Item 9 (H3): per-query MRR loss from removing diacritics, D3 loss minus L0 loss.
FAMILY_SIZE = len(FAMILY) + 1

qrels = json.load(open("data/processed/qrels.json", encoding="utf-8"))
overlap = json.load(open("data/processed/overlap.json", encoding="utf-8"))

def load(name):
    try:
        return json.load(open(f"results/runs/{name}_{args.split}.json", encoding="utf-8"))
    except FileNotFoundError:
        return None

def mrr(run, qids):
    return evaluate_run(run, qrels, qids)["MRR@10"]

rows = []
for cid, label, a, b, band in FAMILY:
    run_a, run_b = load(a), load(b)
    if run_a is None or run_b is None:
        rows.append({"id": cid, "label": label, "a": a, "b": b, "band": band, "pending": True})
        continue
    qids = sorted(set(run_a) & set(run_b))
    if band:
        qids = [q for q in qids if overlap[q]["band"] == band]
    obs, lo, hi, p = paired_tests(mrr(run_a, qids), mrr(run_b, qids))
    rows.append({"id": cid, "label": label, "a": a, "b": b, "band": band, "n": len(qids),
                 "diff": obs, "ci_low": lo, "ci_high": hi, "p": p, "pending": False})

# H3: loss from stripping diacritics, dense (D3) versus lexical (L0)
runs = {n: load(n) for n in ("L0", "L0_nodiac", "D3", "D3_nodiac")}
if any(r is None for r in runs.values()):
    rows.append({"id": 9, "label": "H3 diacritic loss", "a": "L0", "b": "D3", "band": None, "pending": True})
else:
    qids = sorted(set.intersection(*[set(r) for r in runs.values()]))
    s = {n: mrr(r, qids) for n, r in runs.items()}
    loss_l0 = {q: s["L0_nodiac"][q] - s["L0"][q] for q in qids}
    loss_d3 = {q: s["D3_nodiac"][q] - s["D3"][q] for q in qids}
    obs, lo, hi, p = paired_tests(loss_l0, loss_d3)
    mean_l0 = sum(loss_l0.values()) / len(qids)
    mean_d3 = sum(loss_d3.values()) / len(qids)
    rows.append({"id": 9, "label": "H3 diacritic loss", "a": "L0", "b": "D3", "band": None,
                 "n": len(qids), "diff": obs, "ci_low": lo, "ci_high": hi, "p": p,
                 "pending": False, "loss_L0": mean_l0, "loss_D3": mean_d3})

# Holm-Bonferroni over the whole family (pending items have p = 1)
ps = [(r["p"] if not r["pending"] else 1.0) for r in rows]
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
    if r["id"] == 9:
        print(f"       mean MRR change without diacritics: L0 {r['loss_L0']:+.4f}, D3 {r['loss_D3']:+.4f}")

json.dump(rows, open(f"results/confirmatory_{args.split}.json", "w", encoding="utf-8"), indent=2)
print(f"saved results/confirmatory_{args.split}.json")