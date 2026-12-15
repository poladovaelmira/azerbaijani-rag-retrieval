import math


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked, relevant, k=10):
    for i, cid in enumerate(ranked[:k], start=1):
        if cid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, relevant, k=10):
    dcg = sum(1.0 / math.log2(i + 1)
              for i, cid in enumerate(ranked[:k], start=1) if cid in relevant)
    ideal = sum(1.0 / math.log2(i + 1)
                for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate_run(run, qrels, qids=None):
    """
    run:   {query_id: [chunk_id, ...]}  (ən yaxşıdan başlayaraq)
    qrels: {query_id: [düzgün chunk_id, ...]}
    Qaytarır: {metrik_adı: {query_id: bal}}
    """
    qids = qids if qids is not None else list(qrels)
    out = {"Recall@1": {}, "Recall@5": {}, "Recall@10": {},
           "Recall@100": {}, "MRR@10": {}, "nDCG@10": {}}
    for q in qids:
        rel = set(qrels[q])
        ranked = run.get(q, [])
        out["Recall@1"][q] = recall_at_k(ranked, rel, 1)
        out["Recall@5"][q] = recall_at_k(ranked, rel, 5)
        out["Recall@10"][q] = recall_at_k(ranked, rel, 10)
        out["Recall@100"][q] = recall_at_k(ranked, rel, 100)
        out["MRR@10"][q] = mrr_at_k(ranked, rel, 10)
        out["nDCG@10"][q] = ndcg_at_k(ranked, rel, 10)
    return out


def summarize(scores):
    return {m: sum(v.values()) / len(v) for m, v in scores.items()}