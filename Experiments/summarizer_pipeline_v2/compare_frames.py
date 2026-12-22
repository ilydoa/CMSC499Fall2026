"""Script for preliminary frame preservation: which source frames each summary keeps,
loses, or adds.

For every summary, S = frames the LLM annotator found in the summary, compared
with a reference set R for its subset of K articles:

    mfc_union     MFC human annotations, any annotator, union over the K articles
    mfc_agreed    MFC frames marked by >= 2 annotators in the same sentence
    llm_articles  the same LLM annotator run on the K source articles
                  (needs annotate_frames.py --articles); compares like with like

    preserved = S & R, lost = R - S, added = S - R
    recall = |preserved| / |R|, precision = |preserved| / |S|

Writes output/<run_id>/frame_comparison.csv (one row per summary and
reference) and frame_preservation_by_frame.csv.

Usage:
    python compare_frames.py --run immigration_n32_k4_s0_p0
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import mfc_data
from summarize_llm import read_jsonl

HERE = Path(__file__).parent
ORDER = ["llm:blended", "llm:perdoc", "lexrank", "random", "frame_max"]


def summary_type(rec):
    return f"llm:{rec['prompt_name']}" if rec["method"] == "llm" else rec["method"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, pct=False):
    if x is None:
        return "  -  "
    return f"{100 * x:4.0f}%" if pct else f"{x:5.1f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run_dir = HERE / "output" / args.run

    gold = {r["subset_id"]: r for r in read_jsonl(run_dir / "subset_frames.jsonl")}
    summaries = {}
    for r in read_jsonl(run_dir / "summaries.jsonl"):
        name = (r.get("llm_meta") or {}).get("prompt_name", "")
        summaries[f"{r['subset_id']}|{r['method']}" + (f"|{name}" if name else "")] = r
    ann = [r for r in read_jsonl(run_dir / "frame_annotations.jsonl") if r["frames"] is not None]
    summ_ann = {r["item_id"]: r for r in ann if r["target"] == "summary"}
    art_ann = {r["doc_id"]: set(r["frames"]) for r in ann if r["target"] == "article"}

    refs = {}
    for sid, g in gold.items():
        refs[sid] = {"mfc_union": set(g["union"]), "mfc_agreed": set(g["agreed"])}
        docs = list(g["articles"])
        if all(d in art_ann for d in docs):
            refs[sid]["llm_articles"] = set().union(*(art_ann[d] for d in docs))
    ref_names = ["mfc_union", "mfc_agreed"] + (
        ["llm_articles"] if any("llm_articles" in r for r in refs.values()) else [])

    rows, check = [], []
    for iid, a in summ_ann.items():
        S, stype, sid = set(a["frames"]), summary_type(a), a["subset_id"]
        for ref in ref_names:
            if ref not in refs[sid]:
                continue
            R = refs[sid][ref]
            kept = S & R
            rows.append({
                "subset_id": sid, "summary_type": stype, "reference": ref,
                "summary_frames": sorted(S), "reference_frames": sorted(R),
                "preserved": sorted(kept), "lost": sorted(R - S), "added": sorted(S - R),
                "recall": len(kept) / len(R) if R else None,
                "precision": len(kept) / len(S) if S else None,
            })
        src = summaries.get(iid)
        if src and src.get("frames"):          #extractive: human frames of the same text
            H = set(src["frames"]["union"])
            check.append({"summary_type": stype,
                          "recall": len(S & H) / len(H) if H else None,
                          "precision": len(S & H) / len(S) if S else None})

    if not rows:
        sys.exit("no annotations yet; run annotate_frames.py first")

    types = [t for t in ORDER if any(r["summary_type"] == t for r in rows)]
    print(f"{len({r['subset_id'] for r in rows})} subsets; mean over subsets\n")
    for ref in ref_names:
        sub = [r for r in rows if r["reference"] == ref]
        print(f"reference = {ref}   (mean |R| = "
              f"{mean([len(r['reference_frames']) for r in sub]):.1f} frames)")
        print(f"  {'summary':12} {'|S|':>5} {'kept':>5} {'lost':>5} {'added':>5} {'recall':>7} {'prec':>6}")
        for t in types:
            tr = [r for r in sub if r["summary_type"] == t]
            print(f"  {t:12} {fmt(mean([len(r['summary_frames']) for r in tr]))} "
                  f"{fmt(mean([len(r['preserved']) for r in tr]))} "
                  f"{fmt(mean([len(r['lost']) for r in tr]))} "
                  f"{fmt(mean([len(r['added']) for r in tr]))}   "
                  f"{fmt(mean([r['recall'] for r in tr]), True)}  "
                  f"{fmt(mean([r['precision'] for r in tr]), True)}")
        print()

    if check:
        print("annotator check (extractive only): LLM frames vs MFC frames of the SAME sentences")
        for t in [t for t in types if any(c["summary_type"] == t for c in check)]:
            tc = [c for c in check if c["summary_type"] == t]
            print(f"  {t:12} recall {fmt(mean([c['recall'] for c in tc]), True)}  "
                  f"precision {fmt(mean([c['precision'] for c in tc]), True)}")
        print()

    #per-frame preservation, against the human reference
    by_frame = []
    for f, name in mfc_data.FRAMES.items():
        row = {"frame": f, "name": name}
        base = [r for r in rows if r["reference"] == "mfc_union"]
        row["subsets_with_frame"] = len({r["subset_id"] for r in base if f in r["reference_frames"]})
        for t in types:
            tr = [r for r in base if r["summary_type"] == t and f in r["reference_frames"]]
            row[f"kept_{t}"] = (sum(f in r["preserved"] for r in tr) / len(tr)) if tr else None
            ta = [r for r in base if r["summary_type"] == t and f not in r["reference_frames"]]
            row[f"added_{t}"] = sum(f in r["added"] for r in ta)
        by_frame.append(row)

    print("per frame, reference = mfc_union: share of subsets with the frame whose summary kept it")
    print(f"  {'frame':38} {'in':>3} " + " ".join(f"{t[:11]:>11}" for t in types))
    for row in by_frame:
        cells = " ".join(f"{fmt(row[f'kept_{t}'], True):>11}" for t in types)
        print(f"  {row['frame']:2} {row['name'][:35]:35} {row['subsets_with_frame']:3} {cells}")

    with open(run_dir / "frame_comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})
    with open(run_dir / "frame_preservation_by_frame.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(by_frame[0]))
        w.writeheader()
        w.writerows(by_frame)
    print(f"\n-> {run_dir / 'frame_comparison.csv'}\n-> {run_dir / 'frame_preservation_by_frame.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
