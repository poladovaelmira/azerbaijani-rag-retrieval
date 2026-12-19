"""For Q-HUMAN: how many top-1 errors are decoy chunks or near-duplicates of gold?"""
import json
import re
from pathlib import Path

RUNS = Path("results/runs")
CORPUS = Path("data/processed/corpus.jsonl")
QRELS = Path("data/processed/qhuman_qrels.json")
SYSTEMS = ["L0", "L3_4", "D1", "D2", "D3"]


def tokens(text):
    return set(re.findall(r"\w+", text.lower()))


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def top1(raw_entry):
    if isinstance(raw_entry, dict):
        return max(raw_entry.items(), key=lambda x: x[1])[0]
    first = raw_entry[0]
    return first[0] if isinstance(first, (list, tuple)) else first


def main():
    corpus = {}
    with open(CORPUS) as f:
        for line in f:
            r = json.loads(line)
            corpus[r.get("chunk_id", r.get("id"))] = r
    sample = next(iter(corpus.values()))
    print("corpus record keys:", list(sample.keys()))
    if "is_decoy" not in sample:
        print("No is_decoy key in corpus.jsonl - send me the keys above.")
        return
    text_key = max((k for k, v in sample.items() if isinstance(v, str)),
                   key=lambda k: len(sample[k]))
    print("text key used:", text_key)
    decoy_share = sum(bool(r["is_decoy"]) for r in corpus.values()) / len(corpus)
    print(f"decoy share of corpus: {decoy_share:.1%}\n")

    raw_q = json.load(open(QRELS))
    qrels = {q: (set(v.keys()) if isinstance(v, dict) else set(v))
             for q, v in raw_q.items()}

    print(f"{'system':<8}{'wrong@1':>9}{'decoy':>8}{'decoy %':>9}"
          f"{'near-dup %':>12}")
    for name in SYSTEMS:
        for suffix in ["", "_nodiac"]:
            run = json.load(open(RUNS / f"{name}{suffix}_qhuman.json"))
            wrong = decoy = neardup = 0
            for q, rel in qrels.items():
                c = top1(run[q])
                if c in rel:
                    continue
                wrong += 1
                if corpus[c]["is_decoy"]:
                    decoy += 1
                tc = tokens(corpus[c][text_key])
                if any(jaccard(tc, tokens(corpus[g][text_key])) >= 0.7
                       for g in rel if g in corpus):
                    neardup += 1
            pct = lambda x: f"{100 * x / wrong:.1f}" if wrong else "-"
            print(f"{name + suffix:<8}{wrong:>9}{decoy:>8}{pct(decoy):>9}"
                  f"{pct(neardup):>12}")


if __name__ == "__main__":
    main()