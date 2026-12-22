""" Takes 5 random annotated MFC articles, generates summaries of each one."""

#imports
import json
import random
from pathlib import Path
from openai import OpenAI

#selecting 5 random articles from immigration to use for the summarizer pipeline
#Open question: do we want to collect all the annotations for each article?
MFC_DIR = Path.home() / "Downloads" / "mfc_v4.0"
ISSUE = "immigration"  #climate, deathpenalty, guncontrol, immigration, samesex, tobacco
N_ARTICLES = 5
SEED = 0
MODEL = "gpt-4o"
OUT_FILE = Path(__file__).parent / "output" / "llm_summaries.json"
client = OpenAI()

#save all the frames that annotators identified in the article

#The 15 framing dimensions from codes.json ("1.0" -> "Economic", ...)
codes = json.loads((MFC_DIR / "codes.json").read_text())
FRAMES = {int(float(k)): v for k, v in codes.items() if k.endswith(".0") and 1 <= float(k) <= 15}

#loading the articles with the union of annotators' frames as the gold set
def load_articles(issue):
    data = json.loads((MFC_DIR / issue / f"{issue}_labeled.json").read_text())
    articles = []
    for art_id, art in data.items():
        framing = art["annotations"].get("framing", {})
        if not framing or art.get("irrelevant") == 1:
            continue
        gold = {int(s["code"]) for spans in framing.values() for s in spans if 1 <= int(s["code"]) <= 15}
        #drop the "<ID>\n\nPRIMARY\n\n" prefix added for annotators
        text = art["text"].split("PRIMARY", 1)[-1].strip()
        articles.append({"id": art_id, "text": text, "gold": gold})
    return articles

#llm summary function
def llm_summary(text):
    prompt = (
        f"Below is a news article about {ISSUE}. "
        "Write a summary of the document in approximately 100 words.\n\n"
        f"ARTICLE:\n{text}"
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content.strip()

def main():
    articles = random.Random(SEED).sample(load_articles(ISSUE), N_ARTICLES)
    results = []
    for a in articles:
        summary = llm_summary(a["text"])
        gold_frames = a["gold"]
        results.append({"id": a["id"], "gold_frames": sorted(gold_frames), "summary": summary})

    OUT_FILE.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()