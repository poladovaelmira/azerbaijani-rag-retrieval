# Lexical, Dense and Hybrid Retrieval for RAG in Azerbaijani

Master's research project (UFAZ). Authors: Elmira Poladova, Roza Huseynzada. Supervisor: Yusif Ibrahimov.

> **Status: final submission.** The retrieval experiments are finished and frozen (tag `freeze-v1`);
> the paper (LaTeX source and PDF) is in `paper/`.

## What this project does

We compare **lexical (BM25)**, **dense** and **hybrid** retrieval for Azerbaijani on the
[AZ-MIRAGE](https://github.com/LocalDoc-Azerbaijan/AZ-MIRAGE) benchmark, and study two
Azerbaijani-specific problems:

1. **Morphology**: does stemming (prefix truncation, suffix stripping) or character
   n-gram indexing help?
2. **Diacritics**: how much does each system lose when users type without
   `ə ı ö ü ç ş ğ`?

Only the **retrieval** part of RAG is evaluated (no generation).

## Systems

| Name | Description |
|---|---|
| L0 | BM25 on raw tokens |
| L1_7 | BM25 + 7-character prefix truncation |
| L2 | BM25 + rule-based suffix stripper |
| L3_4 | BM25 on character 4-grams |
| D1 | `intfloat/multilingual-e5-large` |
| D2 | `BAAI/bge-m3` |
| D3 | `LocalDoc/LocRet-small` (must be called with `prompt_name`) |
| Hybrids | Reciprocal Rank Fusion (k=60) and dev-tuned weighted RRF |

## Protocol

- Chunks are deduplicated by `chunk_id` (27,570 unique chunks); relevance is judged at chunk level.
- Queries are split by article (seed 42): **dev = 1,500**, **test = 5,873**.
- All tuning (BM25 `k1`/`b`, fusion `k`/weight) was done on **dev only**.
- The analysis plan (`analysis_plan.md`) and all test runs were frozen and committed
  (tag `freeze-v1`) **before** the test split was evaluated.
- Metrics: Recall@k, MRR@10 (primary), nDCG@10. Paired bootstrap (10,000 resamples) and
  sign-flip randomization tests, Holm correction over the confirmatory family.
- **Q-HUMAN**: 201 human-written questions from two rounds (round 1: 113 of 180 questions matched
  the corpus; round 2: 88 of 88), used as a small second evaluation set.

## Main results (test split, MRR@10)

| System | Original queries | No diacritics |
|---|---|---|
| L0 BM25 | 0.718 | 0.292 |
| L1_7 | 0.724 | 0.350 |
| L2 | 0.718 | 0.329 |
| **L3_4 (char 4-grams)** | 0.733 | **0.537** |
| D1 mE5-large | 0.521 | 0.357 |
| D2 BGE-M3 | 0.534 | 0.382 |
| D3 LocRet-small | 0.662 | 0.339 |
| L0 + D3 weighted RRF | **0.752** | not run |

Full table: `results/table_test.csv`. Confirmatory tests: `results/confirmatory_test.json`.

Short summary of findings (details in the paper):
- Dense retrieval beats BM25 only when lexical overlap is low; BM25 wins at medium and high overlap (H1).
- Hybrid fusion of BM25 and LocRet-small gives the best results.
- Stemming does not help BM25 (H2a); it hurts dense models (H2c).
- Removing diacritics is very damaging for BM25 and dense models alike; character
  4-gram BM25 is by far the most robust (H3).

## Repository structure

```
src/                  all scripts (see the pipeline below)
tests/                unit tests for normalisation and metrics
qhuman/               Q-HUMAN sheets filled by the annotators
results/runs/         saved rankings, one JSON per system and split
results/*.json|csv    summaries, confirmatory tests, cost measurements
analysis_plan.md      frozen analysis plan
requirements.txt      Python dependencies
```

`data/` is **not** in the repository (see "Data" below).

## Setup

Developed on Ubuntu with Python 3.14 in a virtual environment.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Dense models need a GPU for reasonable speed; we ran them on a Google Colab T4
(`pip install sentence-transformers`). BM25 experiments run on a laptop CPU.

## Data

The benchmark is not redistributed here. Download `dataset.json` and `doc_pool.json` from
<https://github.com/LocalDoc-Azerbaijan/AZ-MIRAGE> and put them into `data/`.
The questions come from
[LDQuAd_v2](https://huggingface.co/datasets/LocalDoc/LDQuAd_v2) (license CC BY-NC); please
respect the upstream licenses.

## Reproducing the pipeline

Get the data first (see "Data" above); `data/` is not in the repository.
Dense models need a GPU (e.g. Colab T4); everything else runs on a laptop CPU.

```bash
# 1. Build corpus, queries, qrels, dev/test split and lexical overlap (no arguments)
python src/prepare_corpus.py
python src/compute_overlap.py

# 2. BM25 variants: dev grid search over k1, b (all variants), then frozen test runs
python src/run_bm25.py
python src/run_bm25.py --split test --variants L0   --fixed 0.9 0.5
python src/run_bm25.py --split test --variants L1_7 --fixed 0.9 0.75
python src/run_bm25.py --split test --variants L2   --fixed 0.9 0.9
python src/run_bm25.py --split test --variants L3_4 --fixed 0.9 0.9
# character n-gram size n was chosen on dev (k1=0.9, b=0.9): n=4 is best
python src/run_bm25.py --split dev --variants L3_3 L3_4 L3_5 --fixed 0.9 0.9

# 3. Dense models (GPU); saves dev and test runs and caches corpus embeddings
python src/run_dense.py --variant D3
python src/run_dense.py --variant D2
python src/run_dense.py --variant D1

# 4. Fusion: standard RRF, weighted RRF (tuned on dev), convex score fusion
python src/fuse_runs.py --runs L0 D3 --name L0_D3_rrf --split dev
python src/fuse_runs.py --runs L0 D3 --name L0_D3_rrf --split test
python src/tune_fusion.py --a L0 --b D3 --name L0_D3_wrrf
python src/save_bm25_scores.py               # top-100 BM25 scores (L0, L3_4)
python src/save_dense_scores.py              # top-100 LocRet scores (GPU)
python src/convex_fusion.py                  # min-max convex fusion, alpha tuned on dev

# 5. Robustness variants: queries without diacritics, stemmed input
python src/run_bm25.py --strip_diacritics
python src/run_bm25.py --split test --strip_diacritics --variants L0   --fixed 0.9 0.5
python src/run_bm25.py --split test --strip_diacritics --variants L1_7 --fixed 0.9 0.75
python src/run_bm25.py --split test --strip_diacritics --variants L2   --fixed 0.9 0.9
python src/run_bm25.py --split test --strip_diacritics --variants L3_4 --fixed 0.9 0.9
python src/run_dense.py --variant D3 --strip_diacritics   # also D1, D2
python src/run_dense.py --variant D3 --stem               # also D2

# 6. Evaluation (confirmatory.py needs the git tag freeze-v1)
python src/confirmatory.py --split test      # 9 confirmatory tests, Holm correction
python src/results_table.py                  # full test table
python src/extra_metrics.py                  # Recall@5 and question-length strata
python src/error_analysis.py                 # qualitative error analysis (dev)
python src/error_stats.py                    # error statistics (dev)

# 7. Q-HUMAN (human-written questions), pooled check and cost measurements
python src/build_qhuman.py
python src/run_qhuman_bm25.py
python src/run_qhuman_dense.py --variant D3  # GPU; also D2, D1
python src/eval_qhuman.py                    # table of all systems and hybrids
python src/qhuman_decoy_check.py             # decoy analysis of top-1 errors
python src/make_pool_sheet.py                # blind pooled sheet for a second annotator
python src/eval_pool.py                      # kappa and pooled re-evaluation (needs the labeled sheet)
python src/make_round2_titles.py             # Q-HUMAN round 2: new titles and reading files
python src/eval_qhuman_rounds.py             # Q-HUMAN results per round
python src/qhuman_overlap_rounds.py          # question-passage overlap per round
python src/decoy_removal_test.py test dev    # AZ-MIRAGE metrics with decoys deleted from rankings
python src/measure_cost_bm25.py --variant L0
python src/measure_cost_dense.py             # GPU machine
```

Diagnostic scripts used for the dataset checks and the analyses in the paper
(duplicate rows, decoys, the decoy threshold, the morphology gap, complementarity,
example cases, row-level scoring): `inspect_dups.py`, `inspect_decoys.py`,
`check_threshold.py`, `check_az_mirage.py`, `gap_analysis.py`, `complementarity.py`,
`diff_cases.py`, `run_bm25_rowlevel.py`. See the docstring at the top of each file.

Unit tests: `python tests/test_metrics.py && python tests/test_normalize.py` (plain assert scripts; run from the repository root).

## Additional analyses and results

- **Convex score fusion** (exploratory, alpha chosen on dev): L0 + LocRet reaches
  MRR@10 0.767 on the test split, above weighted RRF (0.752) and RRF (0.747).
- **Q-HUMAN** (201 human-written questions, two rounds): all three dense models beat every BM25
  variant (MRR@10 0.81-0.84 against 0.67-0.74); `results/table_qhuman.csv`.
- **Pooled check** (30 questions, 200 judgments by a second annotator): Cohen's kappa
  0.71 against the automatic labels; the automatic labels under-score dense models.
  Sheet: `qhuman/pool_sheet_labeled.csv`.
- `results/table_extra_test.csv`: Recall@5 and MRR@10 by question length (test split).
- `paper/`: LaTeX source and PDF of the paper (compile with XeLaTeX, twice).

## Notes and limitations

- Test runs were produced once with frozen settings; `analysis_plan.md` separates
  confirmatory from exploratory analyses.
- AZ-MIRAGE is lexically biased (mean query-chunk overlap 0.725; Q-HUMAN: 0.551) and
  contains LLM-rewritten decoy passages. About 71% of top-1 errors on dev are decoys.
- LocRet-small may have seen LDQuAd_v2-derived data during training (leakage risk, unchecked).
- Wikipedia text only, one script, rule-based stemmer, retrieval only.
- Q-HUMAN is small (n=201) and its relevance labels are derived automatically from the
  annotators' evidence sentences, so only large differences should be trusted.
- Re-running BM25 can change the order of chunks with equal scores, so regenerated rankings may differ from the saved runs in `results/runs/` by about 0.001 MRR@10; the saved runs are the reference for the paper.

## License

Not decided yet. The benchmark data is under its upstream licenses (see above).

## Licence and attribution
The repository holds short excerpts of Wikipedia text (CC BY-SA 4.0) taken from the AZ-MIRAGE corpus
(`qhuman/pool_sheet_labeled.csv` and the git history). The benchmark itself is not redistributed.

## Docker (CPU part)

```bash
docker build -t az-retrieval .
docker run --rm az-retrieval          # runs the unit tests
```

The image contains the code and the saved runs (`results/`). The dense models were run on a GPU (Colab) and are not re-run in Docker; the benchmark data are not included (licence CC BY-NC), so mount them with `-v "$PWD/data:/app/data"` for the scripts that need them.
