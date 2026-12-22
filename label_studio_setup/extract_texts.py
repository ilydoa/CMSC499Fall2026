#!/usr/bin/env python3
"""
Extract canonical plain text for the K-12 cellphone policy corpus.

Reads the corpus index CSV, fetches each document (HTML or PDF), extracts the
main body text, normalizes it, and writes one .txt file per document plus a
manifest recording a SHA-256 of each frozen text.

Usage:
    pip install trafilatura pdfplumber requests beautifulsoup4 lxml pandas
    python extract_texts.py --index corpus_index.csv --outdir corpus

    # re-extract a few documents after fixing them by hand:
    python extract_texts.py --index corpus_index.csv --outdir corpus \
        --only KCP025,KCP032 --force
"""

import argparse
import csv
import hashlib
import os
import re
import sys
import time
import unicodedata

import requests

try:
    import trafilatura
except ImportError:
    trafilatura = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

from bs4 import BeautifulSoup


UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
)


# ---------------------------------------------------------------- normalize


def normalize(text: str) -> str:
    """Canonical text form

    Decisions:
      - Unicode NFC
      - line endings -> \n
      - non-breaking spaces -> plain space
      - soft hyphens and zero-width characters removed
      - trailing whitespace stripped per line
      - runs of 3+ blank lines collapsed to 2
      - file ends with exactly one \n
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)

    #Invisible characters that break offset math
    text = text.replace("­", "")      #soft hyphen
    text = re.sub(r"[​-‏﻿⁠]", "", text)

    # Exotic spaces -> plain space (keep \n and \).
    text = re.sub(r"[  -   　]", " ", text)

    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_count(text: str) -> int:
    return len(text.split())


# ------------------------------------------------------------------- fetch


def fetch(url: str, timeout: int = 45, retries: int = 2):
    """Return (content_bytes, content_type)."""
    last = None
    for attempt in range(retries + 1):
        try:
            r = requests.get(
                url,
                headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
                timeout=timeout,
            )
            r.raise_for_status()
            return r.content, r.headers.get("Content-Type", "").lower()
        except Exception as e: 
            last = e
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    raise last


# ----------------------------------------------------------------- extract


def extract_pdf(content: bytes, tmp_path: str) -> str:
    if pdfplumber is None:
        raise RuntimeError("pdfplumber not installed")
    with open(tmp_path, "wb") as fh:
        fh.write(content)
    pages = []
    with pdfplumber.open(tmp_path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    os.remove(tmp_path)
    return "\n\n".join(pages)


def extract_html(content: bytes, url: str) -> tuple[str, str]:
    """Return (text, method). Tries trafilatura, falls back to bs4."""
    html = content.decode("utf-8", errors="replace")

    if trafilatura is not None:
        out = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        )
        if out and word_count(out) > 50:
            return out, "trafilatura"

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()
    node = (
        soup.find("article")
        or soup.find("main")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )
    return node.get_text("\n"), "bs4-fallback"


def extract(url: str, access_hint: str, tmp_path: str) -> tuple[str, str]:
    content, ctype = fetch(url)
    is_pdf = "pdf" in ctype or url.lower().split("?")[0].endswith(".pdf") \
        or (access_hint or "").strip().lower() == "pdf"
    if is_pdf:
        return extract_pdf(content, tmp_path), "pdfplumber"
    return extract_html(content, url)


# -------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="corpus index CSV")
    ap.add_argument("--outdir", default="corpus")
    ap.add_argument("--sleep", type=float, default=2.0,
                    help="seconds between requests (be polite)")
    ap.add_argument("--only", default="", help="comma-separated doc_ids")
    ap.add_argument("--force", action="store_true",
                    help="re-extract even if a text file already exists")
    args = ap.parse_args()

    text_dir = os.path.join(args.outdir, "texts")
    os.makedirs(text_dir, exist_ok=True)
    manifest_path = os.path.join(args.outdir, "manifest.csv")

    only = {d.strip() for d in args.only.split(",") if d.strip()}

    with open(args.index, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    #Preserve prior manifest rows for documents not touched
    manifest: dict[str, dict] = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                manifest[r["doc_id"]] = r

    for i, row in enumerate(rows, 1):
        doc_id = row["doc_id"].strip()
        if only and doc_id not in only:
            continue

        out_path = os.path.join(text_dir, f"{doc_id}.txt")
        if os.path.exists(out_path) and not args.force:
            print(f"[{i:3}/{len(rows)}] {doc_id} skip (exists)")
            continue

        url = (row.get("url") or "").strip()
        print(f"[{i:3}/{len(rows)}] {doc_id} {url[:70]}")

        rec = {
            "doc_id": doc_id,
            "url": url,
            "status": "",
            "method": "",
            "text_sha256": "",
            "n_chars": "",
            "n_words": "",
            "index_approx_words": row.get("approx_words", ""),
            "word_ratio": "",
            "needs_review": "",
            "error": "",
        }

        try:
            raw, method = extract(url, row.get("access", ""),
                                  os.path.join(args.outdir, f"_{doc_id}.pdf"))
            text = normalize(raw)
            if word_count(text) < 100:
                raise RuntimeError(f"only {word_count(text)} words extracted")

            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(text)

            nw = word_count(text)
            rec.update(
                status="ok",
                method=method,
                text_sha256=sha256(text),
                n_chars=len(text),
                n_words=nw,
            )

            try:
                est = float(row.get("approx_words") or 0)
                if est > 0:
                    ratio = nw / est
                    rec["word_ratio"] = f"{ratio:.2f}"
                    if ratio < 0.5 or ratio > 2.0:
                        rec["needs_review"] = "word_count_mismatch"
            except ValueError:
                pass

            flag = f"  <-- REVIEW ({rec['needs_review']})" if rec["needs_review"] else ""
            print(f"          {nw} words via {method}{flag}")

        except Exception as e:  # noqa: BLE001 - log and continue
            rec.update(status="failed", error=str(e)[:300], needs_review="fetch_failed")
            print(f"          FAILED: {e}")

        manifest[doc_id] = rec
        time.sleep(args.sleep)

    fields = ["doc_id", "url", "status", "method", "text_sha256", "n_chars",
              "n_words", "index_approx_words", "word_ratio", "needs_review", "error"]
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for doc_id in sorted(manifest):
            w.writerow({k: manifest[doc_id].get(k, "") for k in fields})

    ok = sum(1 for r in manifest.values() if r.get("status") == "ok")
    review = sum(1 for r in manifest.values() if r.get("needs_review"))
    print(f"\n{ok}/{len(manifest)} extracted, {review} need review -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
