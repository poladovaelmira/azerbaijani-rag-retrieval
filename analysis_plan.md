# Analysis plan (frozen before any test-split evaluation)

Date: 2026-12-15

## Data and protocol
- Benchmark: AZ-MIRAGE, deduplicated by chunk_id (27,570 unique chunks), chunk-level relevance.
- Split by article, seed=42: dev = 1,500 queries, test = 5,873 queries.
- All tuning (BM25 k1/b, fusion k/w) was done on dev only.
- Test split was NOT evaluated before this freeze. Test runs are only saved.

## Frozen systems (test runs already saved in results/runs/)
| Name | Description | Parameters |
|---|---|---|
| L0 | BM25 raw | k1=0.9, b=0.5 |
| L1_7 | BM25 + 7-char prefix | k1=0.9, b=0.75 |
| L2 | BM25 + suffix stripper (p3_m3_s1) | k1=0.9, b=0.9 |
| D1 | mE5-large | prefixes "query: " / "passage: " |
| D2 | BGE-M3 | no prefix |
| D3 | LocRet-small | prompt_name "query" / "document" |
| L0_L2_rrf, L0_D3_rrf, L2_D3_rrf, L0_D2_rrf | standard RRF | k=60 |
| L0_D3_wrrf | weighted RRF (dev-tuned) | k=10, w=0.5 |
| L2_D3_wrrf | weighted RRF (dev-tuned) | k=10, w=0.5 |
| L0_D2_wrrf | weighted RRF (dev-tuned) | k=10, w=0.8 |

## Metrics and statistics
- Primary metric: MRR@10. Secondary: Recall@1, Recall@10, nDCG@10.
- Paired bootstrap (10,000 resamples) for confidence intervals,
  sign-flip randomization test for p-values.
- Multiple comparisons: Holm correction within the confirmatory family below.
- Overlap bands: rank-based terciles of query-chunk lexical overlap.

## Confirmatory comparisons (Holm family, one per hypothesis part)
Available on test now:
1. H1: D3 vs L0 in the low-overlap band
2. H1: D3 vs L0 in the mid-overlap band
3. H1: D3 vs L0 in the high-overlap band
   (H1 is read as supported if the D3-minus-L0 difference grows as overlap decreases.)
4. H1 (hybrid): L0_D3_rrf vs L0
5. H1 (hybrid): L0_D3_rrf vs D3
6. H2a: L2 vs L0, all queries
7. H2b: L1_7 vs L2, all queries (report the CI; "competitive" = CI of the difference is small)
To be added when the runs exist (same rules):
8. H2c: D3 with stemmed input vs D3
9. H3: loss from removing diacritics, L0 vs D3 (difference of per-query MRR changes)

## Exploratory (reported as exploratory, no hypothesis claim)
- Morphology-gap groups (gap>0 / gap=0), other stemmers (L1_n, L2 ablations), D1, D2,
  weighted RRF, complementarity analysis, error analysis.
- These came from looking at dev data and are therefore not confirmatory.

## Still to run after freeze (configs fixed here)
- Diacritic-free queries (H3): ə→e, ı→i, ö→o, ü→u, ç→c, ş→s, ğ→g, all systems.
- Stemmed dense (H2c): the best dense model (D3) and D2 with stemmed text (same L2 stripper).
- L3 char n-gram BM25 (k1=0.9, b=0.9, n=4 as the single planned setting).
- Q-HUMAN (~100 questions): pooled top-5 judgments, kappa on 30 queries.
- Cost and latency measurements.

## Known limitations (to report)
- LocRet-small may have seen LDQuAd_v2-derived data (leakage risk, unchecked).
- Benchmark is lexically biased (mean overlap 0.725).
- Wikipedia only, one script, simple rule-based stemmer, retrieval only (no generation).
- Q-HUMAN questions were written by acquaintances of the authors, not by independent annotators.