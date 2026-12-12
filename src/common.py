"""Shared helpers: JSONL I/O, hashing, timestamps."""
import datetime
import hashlib
import json
import os


def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


def stable_hash(text, n=12):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def split_for(prompt_id, train=0.70, val=0.15):
    """Deterministic prompt-level split. Every answer to the same prompt
    (from every model) lands in the same split, so topic can't leak."""
    x = int(hashlib.sha1(("split:" + prompt_id).encode()).hexdigest(), 16) % 10_000 / 10_000
    if x < train:
        return "train"
    if x < train + val:
        return "val"
    return "test"


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def word_count(text):
    return len(text.split())
