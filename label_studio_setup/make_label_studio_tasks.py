#!/usr/bin/env python3
"""
Build a Label Studio import file from the extracted corpus texts.

Creates a JSON array of task objects. Each task carries the full document text, and
the metadata useful to have visible while annotating. 

Usage:
    python make_label_studio_tasks.py \
        --index corpus_index.csv \
        --corpus corpus \
        --out corpus/label_studio_tasks.json

    # split documents over this many words into multiple tasks
    python make_label_studio_tasks.py ... --max-words 4000
"""

import argparse
import csv
import json
import os
import re
import sys

#Metadata carried into Label Studio
META_FIELDS = [
    "title",
    "author",
    "publisher",
    "publication_date",
    "category",
    "state",
    "level"
]


def split_text(text: str, max_words: int):
    """Split on blank lines into chunks of at most max_words.

    Returns [(chunk_text, char_offset_in_parent)], to map a
    chunk-local span back onto the full document.
    """
    if max_words <= 0 or len(text.split()) <= max_words:
        return [(text, 0)]

    chunks, cur, cur_words, cur_start = [], [], 0, 0
    pos = 0
    for para in re.split(r"(\n\n+)", text):
        if not para:
            continue
        if para.strip() == "":          #separator, keep it with current chunk
            cur.append(para)
            pos += len(para)
            continue
        n = len(para.split())
        if cur_words and cur_words + n > max_words:
            chunks.append(("".join(cur), cur_start))
            cur, cur_words, cur_start = [], 0, pos
        cur.append(para)
        cur_words += n
        pos += len(para)
    if cur:
        chunks.append(("".join(cur), cur_start))
    return chunks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--out", default="corpus/label_studio_tasks.json")
    ap.add_argument("--max-words", type=int, default=0,
                    help="split documents longer than this (0 = never split)")
    args = ap.parse_args()

    text_dir = os.path.join(args.corpus, "texts")
    manifest_path = os.path.join(args.corpus, "manifest.csv")

    hashes = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                hashes[r["doc_id"]] = r.get("text_sha256", "")

    with open(args.index, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    tasks, missing = [], []
    for row in rows:
        doc_id = row["doc_id"].strip()
        path = os.path.join(text_dir, f"{doc_id}.txt")
        if not os.path.exists(path):
            missing.append(doc_id)
            continue

        # newline="" disables universal-newline translation
        with open(path, encoding="utf-8", newline="") as fh:
            text = fh.read()

        # Guard: Label Studio offsets index this exact string.
        if "\r" in text:
            raise SystemExit(
                f"{doc_id}: text contains carriage returns. Re-run extraction; "
                "importing would desynchronize offsets"
            )

        base = {k: (row.get(k) or "") for k in META_FIELDS}
        base["doc_id"] = doc_id
        base["text_sha256"] = hashes.get(doc_id, "")

        parts = split_text(text, args.max_words)
        for i, (chunk, offset) in enumerate(parts):
            data = dict(base)
            data["text"] = chunk
            data["part"] = i + 1
            data["n_parts"] = len(parts)
            data["char_offset_in_doc"] = offset
            if len(parts) > 1:
                data["task_id"] = f"{doc_id}#{i + 1}"
                data["title"] = f"{base['title']} [part {i + 1}/{len(parts)}]"
            else:
                data["task_id"] = doc_id
            tasks.append({"data": data})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(tasks, fh, ensure_ascii=False, indent=2)

    print(f"{len(tasks)} tasks from {len(rows) - len(missing)} documents -> {args.out}")
    if missing:
        print(f"missing text for {len(missing)}: {', '.join(missing[:12])}"
              + (" ..." if len(missing) > 12 else ""))
    split = sum(1 for t in tasks if t["data"]["n_parts"] > 1)
    if split:
        print(f"{split} tasks came from split documents "
              "(char_offset_in_doc maps spans back to the full text)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
