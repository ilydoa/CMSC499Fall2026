"""Step 2b of  v2 pipeline: extractive multi-document baselines.

For each subset, sentences of all K articles are pooled and a ~250-word
summary is built by picking sentences:

    random     random order until the word budget is reached
    lexrank    tf-idf cosine graph + PageRank (Erkan & Radev, 2004)
    frame_max  ORACLE: greedily adds the sentence covering the most frames not
               yet covered. 

Sentences are added then put back in reading order.

The summary's frames are computed from the chosen sentences' MFC annotations
(mfc_data.frame_summary).

Appends method records to output/<run_id>/summaries.jsonl. 

Usage:
    python summarize_extractive.py --run immigration_n32_k4_s0_p0
    python summarize_extractive.py --run immigration_n32_k4_s0_p0 --methods lexrank
"""

import argparse
import json
import random
import sys
from pathlib import Path

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import mfc_data

HERE = Path(__file__).parent
TARGET_WORDS = 250
LEXRANK_THRESHOLD = 0.1
METHODS = ["random", "lexrank", "frame_max"]


def take_until_budget(order, sentences):
    chosen, n = [], 0
    for i in order:
        if n >= TARGET_WORDS:
            break
        chosen.append(i)
        n += sentences[i]["n_words"]
    return chosen


def select_random(sentences, rng):
    order = list(range(len(sentences)))
    rng.shuffle(order)
    return take_until_budget(order, sentences)


def select_lexrank(sentences, rng=None):
    tfidf = TfidfVectorizer(stop_words="english").fit_transform(
        [s["text"] for s in sentences])
    sim = cosine_similarity(tfidf)
    graph = nx.from_numpy_array((sim > LEXRANK_THRESHOLD).astype(float))
    scores = nx.pagerank(graph)
    return take_until_budget(sorted(scores, key=lambda i: (-scores[i], i)), sentences)


def select_frame_max(sentences, rng=None):
    frames = [set(int(f) for f in s["max_overlap"]) for s in sentences]
    chosen, covered, n = [], set(), 0
    remaining = list(range(len(sentences)))
    while remaining and n < TARGET_WORDS:
        best = max(remaining, key=lambda i: (len(frames[i] - covered), len(frames[i]), -i))
        remaining.remove(best)
        chosen.append(best)
        covered |= frames[best]
        n += sentences[best]["n_words"]
    return chosen


SELECTORS = {"random": select_random, "lexrank": select_lexrank,
             "frame_max": select_frame_max}


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--methods", default=",".join(METHODS))
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = set(methods) - set(SELECTORS)
    if unknown:
        sys.exit(f"unknown methods: {', '.join(sorted(unknown))}")

    run_dir = HERE / "output" / args.run
    config = json.loads((run_dir / "config.json").read_text())
    issue = config["issue"]
    subsets = read_jsonl(run_dir / "subsets.jsonl")
    done = {(r["subset_id"], r["method"]) for r in read_jsonl(run_dir / "summaries.jsonl")}

    n_new = 0
    for sub in subsets:
        sid = sub["subset_id"]
        # pooled sentences in reading order: article position, then sentence
        sentences = [s for d in sub["doc_ids"] for s in mfc_data.sentence_index(issue, d)]
        for method in methods:
            if (sid, method) in done:
                continue
            rng = random.Random(f"{config['run_id']}|{sid}|{method}")
            chosen = sorted(SELECTORS[method](sentences, rng))
            picked = [sentences[i] for i in chosen]
            summary = " ".join(s["text"] for s in picked)
            rec = {
                "run_id": config["run_id"],
                "subset_id": sid,
                "method": method,
                "summary": summary,
                "n_words": len(summary.split()),
                "source_sentences": [s["sid"] for s in picked],
                "frames": mfc_data.frame_summary(picked),
                "uses_annotations": method == "frame_max",
                "llm_meta": None,
            }
            with open(run_dir / "summaries.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            n_new += 1
    print(f"{n_new} new extractive summaries -> {run_dir / 'summaries.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
