import json
import os
import uuid
from pathlib import Path
from typing import List

import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, Field
from sklearn.metrics import cohen_kappa_score

# --- Config ---
INPUT_JSON = "pilot_annotations_round_2.json"
FRAMES_TXT = "frames.txt"
OUTPUT_JSON = "gpt_annotations.json"
MODEL = "gpt-4o"

client = OpenAI()  #reads OPENAI_API_KEY from environment

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    tasks = json.load(f)

frames_codebook = Path(FRAMES_TXT).read_text(encoding="utf-8")

frame_labels = [
    "ACAD", "ATT", "MH", "SOC", "SAFE", "PAR", "STUD", "EQ", "ENF", "TEA",
    "COST", "PRIV", "DLIT", "GOV", "RES", "DISC"
]
primary_labels = frame_labels + ["NONE"]
title_labels = frame_labels + ["NONE"]
stance_labels = ["PRO", "CRIT", "NEU", "MIX"]

print(f"Loaded {len(tasks)} documents.")
print(f"Using {len(frame_labels)} frame labels:", frame_labels)
print("Primary frame choices:", primary_labels)
print("Title frame choices:", title_labels)
print("Stance choices:", stance_labels)


class FrameSpan(BaseModel):
    text: str = Field(description="Verbatim substring from the document.")
    label: str = Field(description=f"Must be one of: {frame_labels}")

class DocAnnotation(BaseModel):
    spans: List[FrameSpan]
    primary_frame: str = Field(description=f"Must be one of: {primary_labels}")
    title_frame: List[str] = Field(description=f"One or more from: {title_labels}")
    stance: str = Field(description=f"Must be one of: {stance_labels}")

SYSTEM_PROMPT = f"""You are a careful media-framing annotator.
Read the codebook below and annotate the provided article at the span level, as well as the title_frame, primary_frame, and overall stance.

Rules:
- For every span, copy the 'text' EXACTLY verbatim from the document (no ellipses, no paraphrasing).
- Only use the exact label codes listed in the codebook / schema: {frame_labels}
- For 'primary_frame', choose the single dominant frame from {primary_labels} (or 'NONE' if no single frame dominates).
- For 'title_frame', choose the frame(s) present in the headline/title from {title_labels} (or ['NONE']).
- For 'stance', choose the overall stance toward school cellphone bans from {stance_labels}.

CODEBOOK:
{frames_codebook}
"""

def find_span_offsets(doc_text: str, quote: str, used_ranges: set):
    """Find verbatim start/end offsets in doc_text."""
    start = doc_text.find(quote)
    while start != -1:
        end = start + len(quote)
        if (start, end) not in used_ranges:
            used_ranges.add((start, end))
            return start, end, doc_text[start:end]
        start = doc_text.find(quote, start + 1)
    q_strip = quote.strip()
    start = doc_text.find(q_strip)
    if start != -1:
        end = start + len(q_strip)
        return start, end, doc_text[start:end]
    return None, None, quote

gpt_tasks = []
unmatched_spans = []

for task in tasks:
    doc_id = task["data"].get("doc_id", task["id"])
    doc_text = task["data"]["text"]
    print(f"Annotating {doc_id}...")

    completion = client.beta.chat.completions.parse(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": doc_text},
        ],
        response_format=DocAnnotation,
    )
    parsed = completion.choices[0].message.parsed

    result_items = []
    used_ranges = set()

    for sp in parsed.spans:
        start, end, exact_text = find_span_offsets(doc_text, sp.text, used_ranges)
        if start is None:
            unmatched_spans.append((doc_id, sp.label, sp.text))
            continue
        result_items.append({
            "value": {
                "start": start,
                "end": end,
                "text": exact_text,
                "labels": [sp.label],
            },
            "id": uuid.uuid4().hex[:10],
            "from_name": "frames",
            "to_name": "doc",
            "type": "labels",
            "origin": "manual",
        })

    result_items.append({
        "value": {"choices": parsed.title_frame},
        "id": uuid.uuid4().hex[:10],
        "from_name": "title_frame",
        "to_name": "doc",
        "type": "choices",
        "origin": "manual",
    })
    result_items.append({
        "value": {"choices": [parsed.primary_frame]},
        "id": uuid.uuid4().hex[:10],
        "from_name": "primary_frame",
        "to_name": "doc",
        "type": "choices",
        "origin": "manual",
    })
    result_items.append({
        "value": {"choices": [parsed.stance]},
        "id": uuid.uuid4().hex[:10],
        "from_name": "stance",
        "to_name": "doc",
        "type": "choices",
        "origin": "manual",
    })

    #Clone task structure so output matches input Label Studio JSON 
    gpt_task = json.loads(json.dumps(task))
    gpt_task["annotations"] = [{
        "id": task["annotations"][0]["id"],
        "completed_by": 2,
        "result": result_items,
        "was_cancelled": False,
        "ground_truth": False,
        "result_count": len(result_items),
        "task": task["id"],
        "project": task.get("project", 1),
    }]
    gpt_task["drafts"] = []
    gpt_tasks.append(gpt_task)

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(gpt_tasks, f, indent=2, ensure_ascii=False)

print(f"\nSaved GPT annotations to {OUTPUT_JSON}")
if unmatched_spans:
    print(f"Warning: {len(unmatched_spans)} spans could not be matched verbatim:")
    for item in unmatched_spans[:5]:
        print(" ", item)