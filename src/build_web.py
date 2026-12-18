"""Export the n-gram half of the ensemble for the static (in-browser) Space, plus reference vectors.

Reads demo/artifacts (from build_demo.py). Writes web/data/:
  vocab_char.json, vocab_word.json   n-gram strings, position = feature index
  weights.bin                        float32 little-endian: idf_char[nc], idf_word[nw], coef[12][nc+nw] (class-major),
                                     intercept[12]
  meta.json                          labels, sizes, ensemble params, the numbers the page quotes
and web/test/reference.json: for a few hundred texts, what the PYTHON implementation computes (masked text,
baseline scores, per-word attribution, roberta token ids), so web/test/ can check the JavaScript port against it.

  python src/build_web.py [--pipeline-check path/to/web_pipeline_check.json]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "demo"))
sys.path.insert(0, os.path.dirname(__file__))
from detector import Detector  # noqa: E402
from textvariants import load_rows  # noqa: E402

OUT = "web/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline-check", default=None, help="json with the in-browser pipeline's test numbers (int8 roberta)")
    ap.add_argument("--roberta", default=None, help="local roberta dir (only for the token-id reference vectors)")
    args = ap.parse_args()
    D = Detector("demo/artifacts")
    nc, nw = len(D.char.vocabulary_), len(D.word.vocabulary_)
    os.makedirs(OUT, exist_ok=True)
    for name, vec in (("char", D.char), ("word", D.word)):
        voc = [None] * len(vec.vocabulary_)
        for g, i in vec.vocabulary_.items():
            voc[i] = g
        assert all(v is not None for v in voc)
        json.dump(voc, open(os.path.join(OUT, f"vocab_{name}.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(OUT, "weights.bin"), "wb") as f:
        f.write(D.char.idf_.astype("<f4").tobytes())
        f.write(D.word.idf_.astype("<f4").tobytes())
        f.write(D.coef.astype("<f4").tobytes())   # D.coef is float64 of the float32 weights: exact
        f.write(D.intercept.astype("<f4").tobytes())
    check = json.load(open("demo/artifacts/artifact_check.json", encoding="utf-8"))
    meta = {"labels": D.labels, "n_char": nc, "n_word": nw, "params": D.params, "check": check}
    if args.pipeline_check:
        meta["web_pipeline_check"] = json.load(open(args.pipeline_check, encoding="utf-8"))
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"), indent=1)
    print("web/data sizes (MB):", {f: round(os.path.getsize(os.path.join(OUT, f)) / 1e6, 1) for f in os.listdir(OUT)})

    # ---- reference vectors from the Python implementation ----
    rows = [r for r in load_rows() if r["split"] == "test"]
    rng = np.random.default_rng(0)
    pick = []
    for lab in D.labels:
        rs = [r for r in rows if r["label"] == lab]
        pick += [rs[i]["text_raw"] for i in rng.choice(len(rs), 12, replace=False)]
    pick += [
        "It may rain on Monday in Delhi, and it may not. Paying ₹5,000 in rupees (Rs. 400) is fine.",
        "Emoji and accents: café über naïve \U0001F600\U0001F680 日本語のテキスト İstanbul Σίσυφος.",
        "# Heading\n\n- bullet **bold** and *italic* with `code`\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n> quote [link](http://x.y)",
        "tab\tseparated nbsp   multiple    spaces\r\nand CRLF lines\n\n\nthree newlines.",
        "x", "Hi.", "A" * 400,
    ]
    ref = []
    toks = None
    if args.roberta:
        from transformers import AutoTokenizer
        toks = AutoTokenizer.from_pretrained(args.roberta)
    for t in pick:
        from detector import mask
        m = mask(t.strip())
        s = D.baseline_scores([m])[0]
        c_top = int(s.argmax())
        entry = {"raw": t, "masked": m, "scores": [float(x) for x in s], "attr": {}}
        for c in sorted({0, c_top}):
            words, spans, sc, ngrams, lin = D.attribute(m, c)
            entry["attr"][str(c)] = {"n_words": len(words), "word_scores": [float(x) for x in sc],
                                     "top_ngrams": [[g, float(v)] for g, v, _ in ngrams[:5]]}
        if toks is not None:
            entry["token_ids"] = toks(m, truncation=True, max_length=512)["input_ids"]
        ref.append(entry)
    os.makedirs("web/test", exist_ok=True)
    json.dump(ref, open("web/test/reference.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("reference vectors:", len(ref))


if __name__ == "__main__":
    main()
