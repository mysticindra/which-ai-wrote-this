"""Merge every source into one clean dataset: data/clean/dataset.jsonl

Inputs (whatever exists):
  data/human.jsonl                 human answers (Dolly-15k)
  data/open/*.jsonl                open models (Kaggle)
  data/closed/*.jsonl              closed models: API (generate_gemini.py) and
                                   apps (collector.html exports)

What cleaning does
  1. Normalises labels (one name per model) and assigns families.
  2. Drops known-bad rows (EXCLUDE) and flags risky ones instead of dropping:
       web_search    answer was built from live web search (app models)
       location_leak mentions the collector's location (India, rupees, ...)
       date_leak     mentions the current date/day/season of collection
       truncated     hit the generation token limit
       short         under 20 words (refusals, one-liners)
  3. Produces two texts per sample:
       text_raw      exactly as generated
       text          masked: location and date words replaced by [LOC] / [DATE]
                     for EVERY source, so masking itself can't become a tell.
  Length control (cutting to N words) happens at experiment time, not here,
  so every experiment can choose its own N.

  python src/clean.py
"""
import glob
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl, word_count, write_jsonl  # noqa: E402

# One canonical name per model. Collector labels are free text, so map variants here.
LABEL_ALIASES = {
    "claude-sonnet": "claude-sonnet-5.5",
    "claude-opus": "claude-opus-5.5",
    "gemini-4": "gemini-4-hydrogen",   # collected in the Gemini app with Hydrogen selected
}

FAMILY_RULES = [  # (prefix, family) for closed models; open models carry their own family
    ("claude", "claude"),
    ("gemini", "gemini"),
    ("chatgpt", "gpt"),
    ("gpt", "gpt"),
    ("deepseek", "deepseek"),
    ("mistral-le-chat", "mistral"),
    ("copilot", "gpt"),
]

# (sample_id, reason). Found by manual inspection; keep this list short and explained.
EXCLUDE = {
    "p_b5c86651b6d9__claude-sonnet__claude.ai":
        "starts 'Nobody did. A recipe like this doesn't need a search...': leaked context from a previous turn",
}

# Answers that visibly used the app's web search, as (label, prompt_id).
# Found by manual review; the Gemini (Hydrogen) app batch showed none.
_CLAUDE_SONNET_SEARCHED = {
    "p_042447bfe7a3",  # Ring pound-for-pound list "I could retrieve", "stored copy of the page"
    "p_21f532ee0a1c",  # Mile of Music: "Rolling Stone reports", "most recent edition I found"
    "p_d0820b60152a",  # F1 2026 season result
    "p_e141615b7222",  # German election dates
    "p_b0ada0273fcd",  # SECA award 2026 recipients
    "p_16f4910fd0c1",  # Super Bowl: "sources I found didn't settle it"
    "p_c608f51ec13e",  # prompt asked for Haidt citations
    "p_45b39723a451",  # MG Marg addresses
}
WEB_SEARCH = {("claude-sonnet-5.5", pid) for pid in _CLAUDE_SONNET_SEARCHED}

LOCATION_RE = re.compile(
    r"\b(India|Indian|Indians|rupees?|Rs\.?|lakhs?|crores?|SEBI|NSE|BSE|MCX|IRCTC|NCERT|EPF|PPF|NPS|ELSS|"
    r"Amul|Delhi|Mumbai|Bengaluru|Bangalore|Chennai|Kolkata|Hyderabad|Pune|Goa|Kerala|Rajasthan|"
    r"your timezone|where you are|since you're in)\b|₹",
    re.IGNORECASE,
)
DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|"
    r"mid-December|this weekend|right now|these days|this year|2025|2026|2027)\b",
    re.IGNORECASE,
)
# A leak is a reference to *now*, not any month name (a history answer saying
# "April 1961" is fine). These phrases are what the app models actually said.
DATE_LEAK_RE = re.compile(
    r"(since it's (mid-)?December|it's (mid-)?December|in December|mid-December|"
    r"Saturday afternoon|Saturday, 12 December|where you are|right now \(December\)|"
    r"this weekend|since it's December)",
    re.IGNORECASE,
)


def canonical_label(label):
    label = LABEL_ALIASES.get(label, label)
    return label


def family_for(row, label):
    if row.get("family") and row["family"] != "human":
        return row["family"]
    if row.get("source") == "human":
        return "human"
    for prefix, fam in FAMILY_RULES:
        if label.startswith(prefix):
            return fam
    return "unknown"


def mask(text):
    text = LOCATION_RE.sub("[LOC]", text)
    return DATE_RE.sub("[DATE]", text)


def main():
    files = ["data/human.jsonl"] + sorted(glob.glob("data/open/*.jsonl")) + sorted(glob.glob("data/closed/*.jsonl"))
    prompts = {p["prompt_id"]: p for p in read_jsonl("data/prompts.jsonl")}

    out, dropped, seen = [], Counter(), set()
    for f in files:
        for r in read_jsonl(f):
            if r["sample_id"] in EXCLUDE:
                dropped["excluded"] += 1
                continue
            label = canonical_label(r["model_label"])
            source = r.get("source", "unknown")
            channel = r.get("channel") or ("api" if source in ("open", "closed_api") else source)
            sample_id = f"{r['prompt_id']}__{label}__{channel}"
            if sample_id in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(sample_id)
            if r["prompt_id"] not in prompts:
                dropped["unknown_prompt"] += 1
                continue

            text = r["text"].strip()
            flags = []
            if (label, r["prompt_id"]) in WEB_SEARCH:
                flags.append("web_search")
            if LOCATION_RE.search(text) and source != "human":
                flags.append("location_leak")
            if DATE_LEAK_RE.search(text):
                flags.append("date_leak")
            if str(r.get("finish_reason", "")).lower() in ("length", "max_tokens", "finishreason.max_tokens"):
                flags.append("truncated")
            if word_count(text) < 20:
                flags.append("short")

            out.append({
                "sample_id": sample_id,
                "prompt_id": r["prompt_id"],
                "split": prompts[r["prompt_id"]]["split"],
                "core": prompts[r["prompt_id"]]["core"],
                "category": prompts[r["prompt_id"]]["category"],
                "label": label,
                "family": family_for(r, label),
                "source": source,
                "channel": channel,
                "text_raw": text,
                "text": mask(text),
                "n_words": word_count(text),
                "flags": flags,
            })

    out.sort(key=lambda x: (x["label"], x["prompt_id"]))
    write_jsonl("data/clean/dataset.jsonl", out)

    by_label = defaultdict(Counter)
    for x in out:
        by_label[x["label"]]["n"] += 1
        by_label[x["label"]][x["split"]] += 1
        for fl in x["flags"]:
            by_label[x["label"]][fl] += 1
    cols = ["n", "train", "val", "test", "truncated", "short", "location_leak", "date_leak", "web_search"]
    print(f"{'label':20s}" + "".join(f"{c:>14s}" for c in cols))
    for label in sorted(by_label):
        print(f"{label:20s}" + "".join(f"{by_label[label][c]:14d}" for c in cols))
    print(f"\n{len(out)} samples written to data/clean/dataset.jsonl; dropped: {dict(dropped)}")


if __name__ == "__main__":
    main()
