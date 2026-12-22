"""Step 2a of v2 pipeline: one LLM summary per subset.

This script reads subsets.jsonl (doc ids in
prompt order) and gets text from mfc_data.article_texts().

Appends to output/<run_id>/:
    summaries.jsonl   method "llm": summary, n_words, frames=null (left for
                      the LLM annotator pipeline), llm_meta
    prompts.jsonl     the exact prompt sent for each subset

Usage:
    python summarize_llm.py --run immigration_n32_k4_s0_p0 --dry-run   #prompts only
    python summarize_llm.py --run immigration_n32_k4_s0_p0
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import mfc_data

HERE = Path(__file__).parent
# name -> (template file, how each article is labelled inside the prompt).
# "perdoc" numbers the articles and model summarizes them one by one,
# citing "(Document N)"
#"blended" asks for one integrated summary
PROMPTS = {
    "perdoc": ("prompt_perdoc.txt", "Document {i}:\n{text}"),
    "blended": ("prompt_blended.txt", "Article:\n{text}"),
}
DEFAULT_PROMPT = "blended"
TARGET_WORDS = 250
MODEL = "gpt-4o"
TEMPERATURE = 0

TOPICS = {
    "climate": "climate change",
    "deathpenalty": "the death penalty",
    "guncontrol": "gun control",
    "immigration": "immigration",
    "samesex": "same-sex marriage",
    "tobacco": "tobacco",
}


def build_prompt(template, doc_format, issue, texts):
    documents = "\n\n".join(doc_format.format(i=i, text=t) for i, t in enumerate(texts, 1))
    return template.format(n_docs=len(texts), topic=TOPICS[issue],
                           target_words=TARGET_WORDS, documents=documents)


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run_id folder under output/")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, choices=sorted(PROMPTS))
    ap.add_argument("--openrouter", action="store_true",
                    help="call the model through OpenRouter (key in "
                         "OPENROUTER_API_KEY, else OPENAI_API_KEY); the model "
                         "name gets the 'openai/' prefix")
    ap.add_argument("--dry-run", action="store_true",
                    help="write prompts.jsonl and print one prompt; no API calls")
    args = ap.parse_args()

    run_dir = HERE / "output" / args.run
    config = json.loads((run_dir / "config.json").read_text())
    issue = config["issue"]
    subsets = read_jsonl(run_dir / "subsets.jsonl")

    prompt_file, doc_format = PROMPTS[args.prompt]
    template = (HERE / prompt_file).read_text()
    prompt_sha = hashlib.sha256(template.encode()).hexdigest()[:12]

    done = {(r["subset_id"], r["llm_meta"]["model_requested"], r["llm_meta"]["prompt_sha"])
            for r in read_jsonl(run_dir / "summaries.jsonl") if r["method"] == "llm"}
    logged = {(r["subset_id"], r["prompt_sha"]) for r in read_jsonl(run_dir / "prompts.jsonl")}

    client = None
    provider = "openrouter" if args.openrouter else "openai"
    api_model = f"openai/{args.model}" if args.openrouter and "/" not in args.model else args.model
    if not args.dry_run:
        from openai import OpenAI
        if args.openrouter:
            import os
            client = OpenAI(base_url="https://openrouter.ai/api/v1",
                            api_key=os.environ.get("OPENROUTER_API_KEY")
                            or os.environ.get("OPENAI_API_KEY"))
        else:
            client = OpenAI()

    n_new = 0
    for sub in subsets:
        sid = sub["subset_id"]
        prompt = build_prompt(template, doc_format, issue,
                              mfc_data.article_texts(issue, sub["doc_ids"]))

        if (sid, prompt_sha) not in logged:
            with open(run_dir / "prompts.jsonl", "a") as fh:
                fh.write(json.dumps({"subset_id": sid, "prompt_name": args.prompt,
                                     "prompt_sha": prompt_sha,
                                     "doc_ids": sub["doc_ids"], "prompt": prompt}) + "\n")
            logged.add((sid, prompt_sha))

        if args.dry_run:
            if n_new == 0:
                print(prompt[:1500] + ("\n[...]" if len(prompt) > 1500 else ""))
            n_new += 1
            continue
        if (sid, args.model, prompt_sha) in done:
            continue

        resp = client.chat.completions.create(
            model=api_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=TEMPERATURE,
        )
        summary = resp.choices[0].message.content.strip()
        rec = {
            "run_id": config["run_id"],
            "subset_id": sid,
            "method": "llm",
            "summary": summary,
            "n_words": len(summary.split()),
            "source_sentences": None,
            "frames": None,
            "llm_meta": {
                "model_requested": args.model,
                "provider": provider,
                "model": resp.model,
                "system_fingerprint": getattr(resp, "system_fingerprint", None),
                "temperature": TEMPERATURE,
                "target_words": TARGET_WORDS,
                "prompt_name": args.prompt,
                "prompt_sha": prompt_sha,
                "finish_reason": resp.choices[0].finish_reason,
                "usage": resp.usage.model_dump() if resp.usage else None,
                "response_id": resp.id,
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
        }
        with open(run_dir / "summaries.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        n_new += 1
        print(f"{sid}: {rec['n_words']} words ({rec['llm_meta']['finish_reason']})")

    verb = "prompts written" if args.dry_run else "new summaries"
    print(f"{n_new} {verb} -> {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
