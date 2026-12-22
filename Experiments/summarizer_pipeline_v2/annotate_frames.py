"""Preliminary LLM frame annotator: Annotates sets of frames appearing in the article.

Targets:
    summaries  every record in summaries.jsonl (all methods), by default
    articles   with --articles

The annotator sees the text and the frame definitions in
prompt_annotate_frames.txt.

Appends to output/<run_id>/frame_annotations.jsonl:
    target ("summary" | "article"), item_id, subset_id, method, prompt_name,
    doc_id, frames, raw, annotator_meta

Usage:
    python annotate_frames.py --run immigration_n32_k4_s0_p0 --articles
    python annotate_frames.py --run immigration_n32_k4_s0_p0 --dry-run
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import mfc_data
from summarize_llm import TOPICS, read_jsonl

HERE = Path(__file__).parent
PROMPT_FILE = HERE / "prompt_annotate_frames.txt"
MODEL = "claude-opus-5-5"
EFFORT = "low"
MAX_TOKENS = 4000          
DOC_CITATION = re.compile(r"\s*\(Documents? \d+(?:\s*(?:,|and|&)\s*\d+)*\)")

FRAMES_SCHEMA = {
    "type": "object",
    "properties": {
        "frames": {
            "type": "array",
            "items": {"type": "integer", "enum": list(range(1, 16))},
        }
    },
    "required": ["frames"],
    "additionalProperties": False,
}


def item_id(rec):
    name = (rec.get("llm_meta") or {}).get("prompt_name", "")
    return f"{rec['subset_id']}|{rec['method']}" + (f"|{name}" if name else "")


def collect_items(run_dir, issue, with_articles):
    items = []
    for rec in read_jsonl(run_dir / "summaries.jsonl"):
        items.append({"target": "summary", "item_id": item_id(rec),
                      "subset_id": rec["subset_id"], "method": rec["method"],
                      "prompt_name": (rec.get("llm_meta") or {}).get("prompt_name"),
                      "doc_id": None, "text": DOC_CITATION.sub("", rec["summary"])})
    if with_articles:
        for sub in read_jsonl(run_dir / "subsets.jsonl"):
            for d, text in zip(sub["doc_ids"], mfc_data.article_texts(issue, sub["doc_ids"])):
                items.append({"target": "article", "item_id": d,
                              "subset_id": sub["subset_id"], "method": None,
                              "prompt_name": None, "doc_id": d, "text": text})
    return items


def annotate(client, model, prompt):
    """Returns (frames or None, raw text, response)."""
    response = client.beta.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={
            "effort": EFFORT,
            "format": {"type": "json_schema", "schema": FRAMES_SCHEMA},
        },
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        return None, None, response
    raw = next((b.text for b in response.content if b.type == "text"), None)
    frames = sorted({int(f) for f in json.loads(raw)["frames"]})
    return frames, raw, response


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--articles", action="store_true",
                    help="also annotate the run's source articles")
    ap.add_argument("--limit", type=int, default=0,
                    help="annotate at most this many items (0 = all)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print one prompt and the item count; no API calls")
    args = ap.parse_args()

    run_dir = HERE / "output" / args.run
    config = json.loads((run_dir / "config.json").read_text())
    issue = config["issue"]
    out_path = run_dir / "frame_annotations.jsonl"

    template = PROMPT_FILE.read_text()
    prompt_sha = hashlib.sha256(template.encode()).hexdigest()[:12]

    items = collect_items(run_dir, issue, args.articles)
    done = {(r["item_id"], r["annotator_meta"]["model_requested"], r["annotator_meta"]["prompt_sha"])
            for r in read_jsonl(out_path) if r["frames"] is not None}
    todo = [it for it in items if (it["item_id"], args.model, prompt_sha) not in done]
    if args.limit:
        todo = todo[:args.limit]

    if args.dry_run:
        if todo:
            print(template.format(topic=TOPICS[issue], text=todo[0]["text"])[:3000])
        print(f"\n{len(todo)} items to annotate ({len(items)} total), "
              f"model {args.model}, effort {EFFORT}, prompt {prompt_sha}")
        return 0

    import anthropic
    client = anthropic.Anthropic(max_retries=4)

    n_bad = 0
    for it in todo:
        prompt = template.format(topic=TOPICS[issue], text=it["text"])
        frames, raw, resp = annotate(client, args.model, prompt)
        n_bad += frames is None
        fallback_used = any(getattr(e, "type", None) == "fallback_message"
                            for e in (getattr(resp.usage, "iterations", None) or []))
        rec = {k: v for k, v in it.items() if k != "text"}
        rec.update({
            "run_id": config["run_id"],
            "frames": frames,
            "raw": raw,
            "annotator_meta": {
                "model_requested": args.model,
                "provider": "anthropic",
                "model": resp.model,
                "fallback_used": fallback_used,
                "effort": EFFORT,
                "prompt_sha": prompt_sha,
                "stop_reason": resp.stop_reason,
                "usage": resp.usage.to_dict(),
                "request_id": resp._request_id,
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
        })
        with open(out_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        flag = "" if frames is not None else f"  <-- {resp.stop_reason}"
        print(f"{it['target']:7} {it['item_id']:48} {frames}{flag}")

    print(f"\n{len(todo)} annotated, {n_bad} without frames -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
