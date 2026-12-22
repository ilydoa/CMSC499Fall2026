"""Shared MFC loading for the v2 summarizer pipeline.

MFC framing codes:
    X.0  a framing span in the body           -> kind "frame"
    X.1  the headline's frame (span on headline) -> kind "headline"
    X.2  the article's primary frame (span on the "PRIMARY" token) -> kind "primary"
Codes outside 1-15 (0 = None, tone codes) dropped. 
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

MFC_DIR = Path(os.environ.get("MFC_DIR", Path.home() / "Downloads" / "mfc_v4.0"))
ISSUES = ["climate", "deathpenalty", "guncontrol", "immigration", "samesex", "tobacco"]

SENT_BOUNDARY = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"']))\s+(?=[\"'(]?[A-Z])|\s*\n\s*")

codes = json.loads((MFC_DIR / "codes.json").read_text())
FRAMES = {int(float(k)): v for k, v in codes.items()
          if k.endswith(".0") and 1 <= float(k) <= 15}


def span_kind(code: float) -> str:
    sub = round((code - int(code)) * 10)
    return {0: "frame", 1: "headline", 2: "primary"}.get(sub, "other")


def body_start(text: str) -> int:
    """Offset just past the "<ID>\\n\\nPRIMARY" prefix added for annotators."""
    i = text.find("PRIMARY")
    return i + len("PRIMARY") if i >= 0 else 0


ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "gov", "sen", "rep",
    "gen", "lt", "col", "sgt", "capt", "rev", "hon", "pres", "atty", "supt",
    "u.s", "u.n", "u.k", "d.c", "a.m", "p.m", "inc", "corp", "co", "ltd",
    "no", "vs", "jan", "feb", "aug", "sept", "oct", "nov", "dec", "ariz",
    "calif", "fla", "ga", "ill", "mass", "mich", "minn", "n.y", "n.j", "pa",
    "tenn", "tex", "va", "wash", "wis", "colo", "conn", "md", "mo", "okla",
}
_LAST_TOKEN = re.compile(r"([A-Za-z.]+)\.$")


def _is_abbreviation(text: str, boundary_start: int) -> bool:
    m = _LAST_TOKEN.search(text, max(0, boundary_start - 12), boundary_start)
    if not m:
        return False
    tok = m.group(1).lower()
    #single initials ("John F. Kennedy") are not sentence ends either
    return tok in ABBREVIATIONS or (len(tok) == 1 and tok.isalpha())


def split_sentences(text: str):
    """[(start, end)] offsets into the full MFC text, body only."""
    start = body_start(text)
    out = []
    for m in SENT_BOUNDARY.finditer(text, start):
        if "\n" not in m.group() and _is_abbreviation(text, m.start()):
            continue
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(text)))
    #trim surrounding whitespace so offsets point at the sentence itself
    trimmed = []
    for s, e in out:
        seg = text[s:e]
        if not seg.strip():
            continue
        s += len(seg) - len(seg.lstrip())
        e -= len(seg) - len(seg.rstrip())
        trimmed.append((s, e))
    return trimmed


def _normalize_for_dedup(body: str) -> str:
    return re.sub(r"\W+", " ", body.lower()).strip()


@lru_cache(maxsize=None)
def load_articles(issue: str):
    """All usable articles for a topic as a dict by id.

    Usable = has framing annotations and is not marked irrelevant.
    Duplicates = identical body text after lowercasing and stripping
    punctuation
    """
    data = json.loads((MFC_DIR / issue / f"{issue}_labeled.json").read_text())
    articles, seen = {}, {}
    for art_id in sorted(data):
        art = data[art_id]
        framing = art["annotations"].get("framing", {})
        if not framing or art.get("irrelevant") == 1:
            continue
        text = art["text"]
        key = _normalize_for_dedup(text[body_start(text):])
        if key in seen:
            continue
        seen[key] = art_id

        spans = []
        for annotator, ann_spans in framing.items():
            for s in ann_spans:
                code = float(s["code"])
                if not 1 <= int(code) <= 15:
                    continue
                spans.append({"annotator": annotator, "frame": int(code),
                              "kind": span_kind(code),
                              "start": s["start"], "end": s["end"]})

        articles[art_id] = {
            "id": art_id,
            "text": text,                       #full MFC text
            "body": text[body_start(text):].strip(),
            "spans": spans,
            "annotators": sorted(framing),
            "primary_frame_field": (int(art["primary_frame"])
                                    if art.get("primary_frame") else None),
            "year": art.get("year"),
            "source": art.get("source"),
        }
    return articles


def n_duplicates_removed(issue: str) -> int:
    data = json.loads((MFC_DIR / issue / f"{issue}_labeled.json").read_text())
    usable = sum(1 for a in data.values()
                 if a["annotations"].get("framing") and a.get("irrelevant") != 1)
    return usable - len(load_articles(issue))


#text only
def article_texts(issue: str, doc_ids):
    """Body text only, in the order given. The LLM summarizer uses only this."""
    arts = load_articles(issue)
    return [arts[d]["body"] for d in doc_ids]


#annotations
def sentence_index(issue: str, doc_id: str):
    """Sentences of one article with their annotated frames.

    Each sentence: sid ("<doc_id>:s<i>"), offsets, text, word count,
    frames_by_annotator {annotator: [frames]}, and max_overlap {frame: fraction
    of the sentence covered by the largest overlapping span}.
    """
    art = load_articles(issue)[doc_id]
    text, out = art["text"], []
    sent_spans = [s for s in art["spans"] if s["kind"] in ("frame", "headline")]
    for i, (st, en) in enumerate(split_sentences(text)):
        by_ann, overlap = {}, {}
        for s in sent_spans:
            ov = min(en, s["end"]) - max(st, s["start"])
            if ov <= 0:
                continue
            by_ann.setdefault(s["annotator"], set()).add(s["frame"])
            frac = ov / (en - st)
            overlap[s["frame"]] = max(overlap.get(s["frame"], 0), round(frac, 3))
        out.append({
            "sid": f"{doc_id}:s{i}",
            "doc_id": doc_id,
            "start": st, "end": en,
            "text": text[st:en],
            "n_words": len(text[st:en].split()),
            "frames_by_annotator": {a: sorted(f) for a, f in sorted(by_ann.items())},
            "max_overlap": dict(sorted(overlap.items())),
        })
    return out


def frames_of_sentences(sentences, min_overlap: float = 0.0, min_annotators: int = 1):
    """Frames carried by a set of sentences.

    A frame counts for a sentence when at least `min_annotators` annotators
    marked it there and its largest span covers more than `min_overlap` of the
    sentence. 
    
    Returns frame set and how many sentences per frame.
    """
    counts = {}
    for s in sentences:
        for f, frac in s["max_overlap"].items():
            f = int(f)
            if frac <= min_overlap:
                continue
            n_ann = sum(1 for fr in s["frames_by_annotator"].values() if f in fr)
            if n_ann >= min_annotators:
                counts[f] = counts.get(f, 0) + 1
    return sorted(counts), dict(sorted(counts.items()))


def frame_summary(sentences):
    """Default frame record saved for any set of sentences."""
    union, counts = frames_of_sentences(sentences)
    agreed, _ = frames_of_sentences(sentences, min_annotators=2)
    return {"union": union, "agreed": agreed, "sentence_counts": counts}


def article_frames(issue: str, doc_id: str):
    """Gold frame record for a whole article."""
    art = load_articles(issue)[doc_id]
    rec = frame_summary(sentence_index(issue, doc_id))
    rec["primary_by_annotator"] = {}
    for s in art["spans"]:
        if s["kind"] == "primary":
            rec["primary_by_annotator"].setdefault(s["annotator"], []).append(s["frame"])
    rec["primary_frame_field"] = art["primary_frame_field"]
    rec["n_annotators"] = len(art["annotators"])
    return rec
