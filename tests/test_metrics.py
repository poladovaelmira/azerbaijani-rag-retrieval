import sys
sys.path.insert(0, "src")
from metrics import recall_at_k, mrr_at_k, ndcg_at_k, evaluate_run, summarize

rel = {"c2"}
ranked = ["c1", "c2", "c3"]
assert recall_at_k(ranked, rel, 1) == 0.0
assert recall_at_k(ranked, rel, 2) == 1.0
assert mrr_at_k(ranked, rel) == 0.5
assert abs(ndcg_at_k(ranked, rel) - 0.6309) < 1e-3   # 1/log2(3)
assert mrr_at_k(["x", "y"], rel) == 0.0

run = {"q1": ["c2", "c9"], "q2": ["c8", "c3"]}
qrels = {"q1": ["c2"], "q2": ["c3"]}
s = summarize(evaluate_run(run, qrels))
assert s["Recall@1"] == 0.5 and s["MRR@10"] == 0.75
print("Metrik testləri keçdi")