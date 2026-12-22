"""Step 1 of v2 pipeline: sample N articles from one MFC topic and
partition them at random into subsets of K.

Output/<run_id>/ folder:
    config.json          settings needed to reproduce the run
    subsets.jsonl        one line per subset: subset_id, doc_ids in prompt order.
    subset_frames.jsonl  gold frames per subset and per article, from the MFC
                         annotations. Read by evaluation and extractive baselines.

SAMPLE_SEED picks the articles, PARTITION_SEED groups and orders
them.

Usage:
    python sample_subsets.py --issue immigration --n 32
    python sample_subsets.py --issue immigration --n 64 --sample-seed 1
"""

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import mfc_data

OUT_ROOT = Path(__file__).parent / "output"


def run_id_for(issue, n, k, sample_seed, partition_seed):
    return f"{issue}_n{n}_k{k}_s{sample_seed}_p{partition_seed}"


def make_subsets(issue, n, k, sample_seed, partition_seed):
    ids = sorted(mfc_data.load_articles(issue))
    sample = random.Random(sample_seed).sample(ids, n)
    order = list(sample)
    random.Random(partition_seed).shuffle(order)
    #shuffle also fixes each article's position inside its subset
    return sample, [order[i:i + k] for i in range(0, n, k)]


def subset_frame_record(issue, subset_id, doc_ids):
    per_doc = {d: mfc_data.article_frames(issue, d) for d in doc_ids}
    union = sorted({f for r in per_doc.values() for f in r["union"]})
    agreed = sorted({f for r in per_doc.values() for f in r["agreed"]})
    counts = {}
    for r in per_doc.values():
        for f, c in r["sentence_counts"].items():
            counts[f] = counts.get(f, 0) + c
    primary = [r["primary_frame_field"] for r in per_doc.values()]
    return {
        "subset_id": subset_id,
        "union": union,
        "agreed": agreed,
        "sentence_counts": dict(sorted(counts.items())),
        "primary_frames": primary,
        "articles": per_doc,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--issue", required=True, choices=mfc_data.ISSUES)
    ap.add_argument("--n", type=int, default=32, help="articles to sample")
    ap.add_argument("--k", type=int, default=4, help="articles per subset")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--partition-seed", type=int, default=0)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing run folder's subsets")
    args = ap.parse_args()

    if args.n % args.k:
        sys.exit(f"--n {args.n} is not a multiple of --k {args.k}")

    run_id = run_id_for(args.issue, args.n, args.k, args.sample_seed, args.partition_seed)
    run_dir = OUT_ROOT / run_id
    if (run_dir / "subsets.jsonl").exists() and not args.force:
        sys.exit(f"{run_dir} already exists; pass --force to rebuild it "
                 "(summaries already made from it would no longer match)")
    run_dir.mkdir(parents=True, exist_ok=True)

    sample, subsets = make_subsets(args.issue, args.n, args.k,
                                   args.sample_seed, args.partition_seed)

    config = {
        "run_id": run_id,
        "issue": args.issue,
        "n": args.n,
        "k": args.k,
        "sample_seed": args.sample_seed,
        "partition_seed": args.partition_seed,
        "n_partitions": 1,
        "pool_size": len(mfc_data.load_articles(args.issue)),
        "duplicates_removed": mfc_data.n_duplicates_removed(args.issue),
        "sampling": "uniform random without replacement",
        "frame_rules": {
            "sentence_frames": "frame (X.0) and headline (X.1) spans, any overlap",
            "union": "frame marked by any annotator",
            "agreed": "frame marked by >= 2 annotators in the same sentence",
            "primary": "MFC primary_frame field; per-annotator X.2 spans in subset_frames",
        },
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    with open(run_dir / "subsets.jsonl", "w") as fh:
        for i, doc_ids in enumerate(subsets):
            fh.write(json.dumps({"subset_id": f"{run_id}:g{i}", "doc_ids": doc_ids}) + "\n")

    with open(run_dir / "subset_frames.jsonl", "w") as fh:
        for i, doc_ids in enumerate(subsets):
            rec = subset_frame_record(args.issue, f"{run_id}:g{i}", doc_ids)
            fh.write(json.dumps(rec) + "\n")

    print(f"{len(subsets)} subsets of {args.k} from {args.n} sampled "
          f"{args.issue} articles (pool {config['pool_size']}) -> {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
