"""Pure-python text helpers (no numpy/sklearn), shared by variants.py and the roberta inference stage."""
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl  # noqa: E402

MIN_CLASS = 100  # same as baseline_ngram.MIN_CLASS
CLOSED = ["claude-sonnet-5.5", "gemini-4-hydrogen"]


def load_rows(path="data/clean/dataset.jsonl"):
    """Standard protocol: web_search rows out, classes with >= MIN_CLASS samples."""
    rows = [r for r in read_jsonl(path) if "web_search" not in r["flags"]]
    counts = Counter(r["label"] for r in rows)
    return [r for r in rows if counts[r["label"]] >= MIN_CLASS]


def is_leak(row):
    return "location_leak" in row["flags"] or "date_leak" in row["flags"]


def strip_markdown(t):
    """Remove markdown markup, keep the words and the paragraph breaks."""
    t = re.sub(r"```[^\n]*\n?", "", t)                                   # code fences
    t = re.sub(r"^[ \t]{0,3}#{1,6}[ \t]*", "", t, flags=re.M)            # headings
    t = re.sub(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$", "", t, flags=re.M)  # horizontal rules
    t = re.sub(r"^[ \t]*(?:[-*+•]|\d+[.)])[ \t]+", "", t, flags=re.M)  # bullets, numbered lists
    t = re.sub(r"^[ \t]*>[ \t]?", "", t, flags=re.M)                     # block quotes
    t = re.sub(r"^[ \t]*\|?[ \t:|-]*-[ \t:|-]*\|[ \t:|-]*$", "", t, flags=re.M)  # table separator rows
    t = t.replace("|", " ")                                              # table cells
    t = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", t)                     # links, images
    t = re.sub(r"(\*\*|__)(.+?)\1", r"\2", t, flags=re.S)                # bold
    t = re.sub(r"(?<![\w*])([*_])(?=\S)(.+?)(?<=\S)\1(?![\w*])", r"\2", t)  # italics
    t = t.replace("`", "").replace("*", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", t)
    return t.strip()


MARKDOWN_LEFTOVER = re.compile(r"(\*\*|__|^#{1,6}\s|^\s*[-*+]\s|`|\[[^\]]*\]\([^)]*\)|^\s*>\s)", re.M)


def text_of(row, variant):
    if variant == "raw":
        return row["text_raw"]
    if variant == "markdown_stripped":
        return strip_markdown(row["text"])
    return row["text"]  # "masked" (default) and "leak_rows_removed" use the masked text
