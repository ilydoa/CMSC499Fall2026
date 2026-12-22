""" Takes 5 random annotated MFC articles, builds a summary of each one from randomly selected sentences."""

#imports
import json
import random
import re
from pathlib import Path

#selecting 5 random articles from immigration to use for the summarizer pipeline
#(same MFC_DIR / ISSUE / N_ARTICLES / SEED as llm_summaries.py so every script sees the same articles)
MFC_DIR = Path.home() / "Downloads" / "mfc_v4.0"
ISSUE = "immigration"  # climate, deathpenalty, guncontrol, immigration, samesex, tobacco
N_ARTICLES = 5
SEED = 0
TARGET_WORDS = 100  #same length as the LLM summaries
OUT_FILE = Path(__file__).parent / "output" / "rand_sent_select.json"

#sentence boundary: whitespace after . ! ? (optionally followed by a quote) before a capital letter, or a line break
SENT_BOUNDARY = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"']))\s+(?=[\"'(]?[A-Z])|\s*\n\s*")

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

#splitting an article into sentences (the headline counts as its own sentence)
def split_sentences(text):
    return [s.strip() for s in SENT_BOUNDARY.split(text) if s.strip()]

#random sentence selection: shuffle the sentences, keep adding until we hit the word budget,
#then put the chosen sentences back in article order
def random_summary(text, rng):
    sentences = split_sentences(text)
    order = list(range(len(sentences)))
    rng.shuffle(order)
    chosen, n_words = [], 0
    for i in order:
        if n_words >= TARGET_WORDS:
            break
        chosen.append(i)
        n_words += len(sentences[i].split())
    return " ".join(sentences[i] for i in sorted(chosen))

def main():
    articles = random.Random(SEED).sample(load_articles(ISSUE), N_ARTICLES)
    rng = random.Random(SEED)
    results = []
    for a in articles:
        summary = random_summary(a["text"], rng)
        gold_frames = a["gold"]
        results.append({"id": a["id"], "gold_frames": sorted(gold_frames), "summary": summary})

    OUT_FILE.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
