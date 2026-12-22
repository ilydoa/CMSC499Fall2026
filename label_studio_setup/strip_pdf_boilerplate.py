#!/usr/bin/env python3
"""
Remove running headers, footers, page numbers and legislative line numbers
from PDF-extracted corpus texts.

Three patterns:
repeated: Catches a short line that recurs >= --min-repeats times in one document,
        such as running headers and footers. 
pagenum: "Page 4", "Page 4 of 17", "- 12 -", etc
linenum: Catches a leading integer on most lines of a document, forming an
        increasing run, such as legislative line numbering

Usage:
    python strip_pdf_boilerplate.py --corpus corpus                 #report
    python strip_pdf_boilerplate.py --corpus corpus --show-lines    #detail
    python strip_pdf_boilerplate.py --corpus corpus --fix           #repair
    python strip_pdf_boilerplate.py --corpus corpus --fix --all     #include HTML
"""

import argparse
import csv
import glob
import hashlib
import os
import re
import sys
from collections import Counter

PAGENUM_PATTERNS = [
    re.compile(r"^\s*\d{1,4}\s*$"),
    re.compile(r"^\s*[Pp]age\s+\d{1,4}(\s+of\s+\d{1,4})?\s*$"),
    re.compile(r"^\s*[-–—]\s*\d{1,4}\s*[-–—]\s*$"),
    re.compile(r"^\s*\[\s*\d{1,4}\s*\]\s*$"),
]

# A leading line number: digits followed by whitespace then real content
LINENUM_PREFIX = re.compile(r"^(\s{0,6})(\d{1,3})(?![.)])\s{1,6}(?=\S)")

MAX_BOILERPLATE_LEN = 90   # characters, longer lines are treated as body text and left untouched


def is_pagenum(line: str) -> bool:
    return any(p.match(line) for p in PAGENUM_PATTERNS)


def detect_linenumbers(lines: list[str]) -> bool:
    """True if this document has margin line numbers."""
    content = [ln for ln in lines if ln.strip()]
    if len(content) < 25:
        return False
    nums, prefixed = [], 0
    for ln in content:
        m = LINENUM_PREFIX.match(ln)
        if m:
            prefixed += 1
            nums.append(int(m.group(2)))
    if prefixed / len(content) < 0.55:
        return False
    #Requires that the numbers mostly ascend to capture margin numbering does
    ascending = sum(1 for a, b in zip(nums, nums[1:]) if b == a + 1 or b < a)
    return len(nums) > 10 and ascending / max(1, len(nums) - 1) > 0.7


def analyze(text: str, min_repeats: int):
    lines = text.split("\n")
    body = lines[1:]                      #never consider the title line

    counts = Counter(ln.strip() for ln in body
                     if ln.strip() and len(ln.strip()) <= MAX_BOILERPLATE_LEN)
    repeated = {ln for ln, c in counts.items()
                if c >= min_repeats and not is_pagenum(ln)}

    pagenums = sum(1 for ln in body if is_pagenum(ln))
    has_linenums = detect_linenumbers(body)

    return {
        "repeated": repeated,
        "repeated_hits": sum(counts[ln] for ln in repeated),
        "pagenums": pagenums,
        "linenums": has_linenums,
        "counts": counts,
    }


def strip(text: str, min_repeats: int):
    lines = text.split("\n")
    title, body = lines[0], lines[1:]
    info = analyze(text, min_repeats)
    removed = Counter()

    out = []
    for ln in body:
        s = ln.strip()
        if s and s in info["repeated"]:
            removed["repeated"] += 1
            continue
        if is_pagenum(ln):
            removed["pagenum"] += 1
            continue
        out.append(ln)

    if info["linenums"]:
        stripped = []
        for ln in out:
            new = LINENUM_PREFIX.sub(r"\1", ln)
            if new != ln:
                removed["linenum"] += 1
            stripped.append(new)
        out = stripped

    text = "\n".join([title] + out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(l.rstrip() for l in text.split("\n"))
    return text.strip() + "\n", removed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--all", action="store_true",
                    help="process every document, not just pdfplumber ones")
    ap.add_argument("--show-lines", action="store_true",
                    help="print the actual lines that would be removed")
    ap.add_argument("--min-repeats", type=int, default=3)
    args = ap.parse_args()

    text_dir = os.path.join(args.corpus, "texts")
    manifest_path = os.path.join(args.corpus, "manifest.csv")

    methods = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                methods[r["doc_id"]] = r.get("method", "")

    paths = sorted(glob.glob(os.path.join(text_dir, "*.txt")))
    if not paths:
        print(f"no texts in {text_dir}")
        return 1

    targets = []
    for p in paths:
        doc_id = os.path.splitext(os.path.basename(p))[0]
        if args.all or "pdfplumber" in methods.get(doc_id, ""):
            targets.append((doc_id, p))

    if not targets:
        print("no pdfplumber documents found; use --all to scan everything")
        return 0

    print(f"scanning {len(targets)} documents "
          f"({'all' if args.all else 'pdfplumber only'})\n")

    findings, hashes, changed = [], {}, []
    for doc_id, path in targets:
        with open(path, encoding="utf-8", newline="") as fh:
            text = fh.read()
        info = analyze(text, args.min_repeats)
        total = info["repeated_hits"] + info["pagenums"]
        if total or info["linenums"]:
            findings.append((doc_id, info, total))

        if args.fix:
            clean, removed = strip(text, args.min_repeats)
            if clean != text:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(clean)
                changed.append((doc_id, removed))
            hashes[doc_id] = (
                hashlib.sha256(clean.encode("utf-8")).hexdigest(),
                len(clean), len(clean.split()),
            )

    if not findings:
        print("no boilerplate detected")
    for doc_id, info, total in sorted(findings, key=lambda f: -f[2]):
        bits = []
        if info["repeated_hits"]:
            bits.append(f"{info['repeated_hits']} repeated "
                        f"({len(info['repeated'])} distinct)")
        if info["pagenums"]:
            bits.append(f"{info['pagenums']} page numbers")
        if info["linenums"]:
            bits.append("margin line numbers")
        print(f"  {doc_id:10} {', '.join(bits)}")
        if args.show_lines:
            for ln in sorted(info["repeated"],
                             key=lambda l: -info["counts"][l])[:6]:
                print(f"               x{info['counts'][ln]:<3} {ln[:66]!r}")

    if not args.fix:
        print("\nreport only. re-run with --fix to strip, "
              "then regenerate the Label Studio tasks.")
        return 0

    print(f"\nstripped {len(changed)} documents")
    for doc_id, removed in sorted(
            changed, key=lambda c: -sum(c[1].values()))[:12]:
        detail = ", ".join(f"{k} {v}" for k, v in sorted(removed.items()))
        print(f"  {doc_id:10} {detail}")

    if os.path.exists(manifest_path):
        with open(manifest_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
            fields = list(rows[0].keys()) if rows else []
        for r in rows:
            if r["doc_id"] in hashes:
                h, nc, nw = hashes[r["doc_id"]]
                r["text_sha256"], r["n_chars"], r["n_words"] = h, nc, nw
                try:
                    est = float(r.get("index_approx_words") or 0)
                    if est > 0:
                        r["word_ratio"] = f"{nw / est:.2f}"
                except ValueError:
                    pass
        with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\nmanifest hashes and word ratios updated -> {manifest_path}")

    print("\nNow regenerate the Label Studio tasks:")
    print("  python make_label_studio_tasks.py --index <index>.csv "
          f"--corpus {args.corpus} --out {args.corpus}/label_studio_tasks.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
