"""
Ask GPT-4o which MFC frames are present in 10 annotated articles and count
how many of the human-annotated frames it misses.

MFC v4.0 layout (per issue):  <MFC_DIR>/<issue>/<issue>_labeled.json
  {article_id: {"text": "IMM-10005\n\nPRIMARY\n\n<headline>\n\n<body>",
                "annotations": {"framing": {annotator: [{"start", "end", "code"}, ...]}, ...},
                "primary_frame": 10.2, "irrelevant": 0, ...}}
Frame codes: 1.0-15.0 = the 15 frames; X.1 / X.2 = frame X used as headline / primary.
"""

import json
import random
from pathlib import Path

from openai import OpenAI  # requires openai>=1.0  (pip install -U openai)

MFC_DIR = Path.home() / "Downloads" / "mfc_v4.0"
ISSUE = "immigration"  # climate, deathpenalty, guncontrol, immigration, samesex, tobacco
N_ARTICLES = 10
SEED = 0
MODEL = "gpt-4o"
client = OpenAI()

# The 15 framing dimensions, from codes.json ("1.0" -> "Economic", ...)
codes = json.loads((MFC_DIR / "codes.json").read_text())
FRAMES = {int(float(k)): v for k, v in codes.items() if k.endswith(".0") and 1 <= float(k) <= 15}


def load_articles(issue):
    """Load relevant articles that have framing annotations; gold = union of annotators' frames."""
    data = json.loads((MFC_DIR / issue / f"{issue}_labeled.json").read_text())
    articles = []
    for art_id, art in data.items():
        framing = art["annotations"].get("framing", {})
        if not framing or art.get("irrelevant") == 1:
            continue
        gold = {int(s["code"]) for spans in framing.values() for s in spans if 1 <= int(s["code"]) <= 15}
        # drop the "<ID>\n\nPRIMARY\n\n" prefix added for annotators
        text = art["text"].split("PRIMARY", 1)[-1].strip()
        articles.append({"id": art_id, "text": text, "gold": gold})
    return articles


def ask_llm(text):
    frame_list = "\n".join(f"{i}. {name}" for i, name in FRAMES.items())
    prompt = (
        "You are annotating a news article with the Media Frames Corpus codebook.\n"
        "A frame is present if any part of the article discusses the issue through that lens.\n"
        f"Frames:\n{frame_list}\n\n"
        'List every frame present. Reply with JSON only: {"frames": [<frame numbers>]}\n\n'
        f"ARTICLE:\n{text}"
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return {int(f) for f in json.loads(resp.choices[0].message.content)["frames"] if 1 <= int(f) <= 15}


def main():
    articles = random.Random(SEED).sample(load_articles(ISSUE), N_ARTICLES)
    total_gold = total_missed = 0
    results = []
    for a in articles:
        pred = ask_llm(a["text"])
        missed, extra = a["gold"] - pred, pred - a["gold"]
        total_gold += len(a["gold"])
        total_missed += len(missed)
        results.append({"id": a["id"], "gold": sorted(a["gold"]), "pred": sorted(pred),
                        "missed": sorted(missed), "extra": sorted(extra)})
        print(f"{a['id']}: missed {len(missed)}/{len(a['gold'])} "
              f"{[FRAMES[f] for f in sorted(missed)]}  extra {[FRAMES[f] for f in sorted(extra)]}")

    print(f"\nMissed {total_missed}/{total_gold} annotated frames "
          f"(recall {1 - total_missed / total_gold:.2f})")
    Path("results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
