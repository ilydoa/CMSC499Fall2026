""" Takes 5 random annotated MFC articles, builds a summary of each one by greedily picking
the sentences that cover the most annotated frames (an oracle upper bound for frame coverage)."""

#imports
import json
import random
import re
from pathlib import Path

#selecting 5 random articles from immigration to use for the summarizer pipeline
MFC_DIR = Path.home() / "Downloads" / "mfc_v4.0"
ISSUE = "immigration"  # climate, deathpenalty, guncontrol, immigration, samesex, tobacco
N_ARTICLES = 5
SEED = 0
TARGET_WORDS = 100  # same length as the LLM summaries
OUT_FILE = Path(__file__).parent / "output" / "frame_max_sent_select.json"

SENT_BOUNDARY = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"']))\s+(?=[\"'(]?[A-Z])|\s*\n\s*")

#loading the articles with the union of annotators' frames as the gold set
#unlike the other scripts we also keep the annotated spans, since we need to know which sentence each frame is in
def load_articles(issue):
    data = json.loads((MFC_DIR / issue / f"{issue}_labeled.json").read_text())
    articles = []
    for art_id, art in data.items():
        framing = art["annotations"].get("framing", {})
        if not framing or art.get("irrelevant") == 1:
            continue
        spans = [s for spans in framing.values() for s in spans if 1 <= int(s["code"]) <= 15]
        gold = {int(s["code"]) for s in spans}
        #span offsets index into the full text, so we keep the "<ID>\n\nPRIMARY\n\n" prefix here
        #and skip past it when splitting sentences
        articles.append({"id": art_id, "text": art["text"], "spans": spans, "gold": gold})
    return articles

#splitting an article into sentences, keeping each sentence's (start, end) character offsets
def split_sentences(text):
    body_start = text.find("PRIMARY") + len("PRIMARY")
    sentences, start = [], body_start
    for m in SENT_BOUNDARY.finditer(text, body_start):
        sentences.append((start, m.start()))
        start = m.end()
    sentences.append((start, len(text)))
    return [(s, e) for s, e in sentences if text[s:e].strip()]

#the frames annotated in a sentence = codes of all spans (from any annotator) that overlap it
def sentence_frames(start, end, spans):
    return {int(s["code"]) for s in spans if s["start"] < end and s["end"] > start}

#frame-maximizing selection: greedily pick the sentence that adds the most not-yet-covered frames
#(ties -> sentence with more frames overall, then earlier sentence), until we hit the word budget,
#then put the chosen sentences back in article order
def frame_max_summary(text, spans):
    sentences = [(text[s:e].strip(), sentence_frames(s, e, spans)) for s, e in split_sentences(text)]
    chosen, covered, n_words = [], set(), 0
    remaining = list(range(len(sentences)))
    while remaining and n_words < TARGET_WORDS:
        best = max(remaining, key=lambda i: (len(sentences[i][1] - covered), len(sentences[i][1]), -i))
        remaining.remove(best)
        chosen.append(best)
        covered |= sentences[best][1]
        n_words += len(sentences[best][0].split())
    summary = " ".join(sentences[i][0] for i in sorted(chosen))
    return summary, covered

def main():
    articles = random.Random(SEED).sample(load_articles(ISSUE), N_ARTICLES)
    results = []
    for a in articles:
        summary, covered = frame_max_summary(a["text"], a["spans"])
        gold_frames = a["gold"]
        results.append({"id": a["id"], "gold_frames": sorted(gold_frames),
                        "covered_frames": sorted(covered), "summary": summary})

    OUT_FILE.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
