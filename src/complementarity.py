import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True, help="first run name, e.g. L0")
ap.add_argument("--b", required=True, help="second run name, e.g. D3")
ap.add_argument("--hybrid", default=None, help="optional fused run of a and b")
ap.add_argument("--k", type=int, default=10, help="a query is 'solved' if a relevant chunk is in the top k")
ap.add_argument("--split", default="dev")
args = ap.parse_args()

qrels = json.load(open("data/processed/qrels.json", encoding="utf-8"))


def load(name):
    return json.load(open(f"results/runs/{name}_{args.split}.json", encoding="utf-8"))


def solved_set(run, qids):
    """Queries for which at least one relevant chunk is in the top k."""
    return {q for q in qids if set(run[q][:args.k]) & set(qrels[q])}


run_a, run_b = load(args.a), load(args.b)
qids = sorted(set(run_a) & set(run_b))
n = len(qids)
sa, sb = solved_set(run_a, qids), solved_set(run_b, qids)

both, only_a, only_b = sa & sb, sa - sb, sb - sa
neither = set(qids) - sa - sb
print(f"{args.split}, n = {n}, solved = relevant chunk in top {args.k}")
print(f"  {args.a} solves        : {len(sa):>5} ({100 * len(sa) / n:.1f}%)")
print(f"  {args.b} solves        : {len(sb):>5} ({100 * len(sb) / n:.1f}%)")
print(f"  both solve            : {len(both):>5}")
print(f"  only {args.a:<14}   : {len(only_a):>5}")
print(f"  only {args.b:<14}   : {len(only_b):>5}")
print(f"  neither               : {len(neither):>5}")
oracle = len(sa | sb)
print(f"  oracle upper bound (either solves): {oracle} ({100 * oracle / n:.1f}%)")

if args.hybrid:
    sh = solved_set(load(args.hybrid), qids)
    print(f"\n{args.hybrid} solves {len(sh)} ({100 * len(sh) / n:.1f}%)")
    for label, grp in ((f"only {args.a}", only_a), (f"only {args.b}", only_b)):
        if grp:
            print(f"  recovers {len(sh & grp)} of {len(grp)} queries that {label} solved "
                  f"({100 * len(sh & grp) / len(grp):.1f}%)")
    lost = len(both - sh)
    print(f"  loses {lost} of {len(both)} queries that both solved")