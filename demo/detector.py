"""Core of the demo: ensemble prediction + per-word attribution. No UI code here.

Ensemble (identical to src/ensemble.py, full-text condition):
    p = w * softmax(a * baseline_scores) + (1 - w) * softmax(log(p_roberta) / T)
Attribution: the baseline is linear, score_c(x) = sum_j coef[c, j] * x_j + b_c, so every
feature j of the text contributes coef[c, j] * x_j to class c. Each contribution is handed
to the words the feature came from (a character n-gram to its word, a word 1-2-gram to its
one or two tokens), so the per-word scores add up exactly to score_c(x) - b_c.
"""
import html
import json
import os
import re
from collections import Counter, defaultdict

import joblib
import numpy as np

# ---- masking: the same two regexes as src/clean.py (a test compares them) ----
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
MARKDOWN_RE = re.compile(r"(\*\*|__|^#{1,6}\s|^\s*[-*+]\s|^\s*\d+[.)]\s|`|\[[^\]]*\]\([^)]*\)|^\s*>\s|^\s*\|)", re.M)
WORD_TOKEN_RE = re.compile(r"(?u)\b\w+\b|[^\w\s]")


def mask(text):
    return DATE_RE.sub("[DATE]", LOCATION_RE.sub("[LOC]", text))


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def char_wb_ngrams(word, lo=2, hi=5):
    """The n-grams sklearn's analyzer='char_wb' makes for one (already lowercased) word."""
    w = " " + word + " "
    out = []
    for n in range(lo, hi + 1):
        offset = 0
        out.append(w[offset:offset + n])
        while offset + n < len(w):
            offset += 1
            out.append(w[offset:offset + n])
        if offset == 0:
            break
    return out


class Detector:
    def __init__(self, artifact_dir, roberta="roberta", device="cpu"):
        art = joblib.load(os.path.join(artifact_dir, "baseline.joblib"))
        self.char, self.word = art["char"], art["word"]
        self.coef = art["coef"].astype(np.float64)       # (n_classes, n_features), char features first
        self.intercept = art["intercept"].astype(np.float64)
        self.labels = list(art["labels"])
        self.n_char = len(self.char.vocabulary_)
        with open(os.path.join(artifact_dir, "ensemble_params.json"), encoding="utf-8") as f:
            self.params = json.load(f)
        self.roberta_name = roberta
        self._rob = None
        self.device = device

    # ---- members -------------------------------------------------------
    def baseline_scores(self, texts):
        from scipy.sparse import hstack
        X = hstack([self.char.transform(texts), self.word.transform(texts)]).tocsr()
        return np.asarray(X @ self.coef.T) + self.intercept

    def _load_roberta(self):
        if self._rob is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(self.roberta_name)
            model = AutoModelForSequenceClassification.from_pretrained(self.roberta_name).eval().to(self.device)
            labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
            assert labels == self.labels, "roberta label order differs from the baseline's"
            self._rob = (tok, model, torch)
        return self._rob

    def roberta_probs(self, texts, batch_size=8):
        tok, model, torch = self._load_roberta()
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), batch_size):
                enc = tok(texts[s:s + batch_size], truncation=True, max_length=512, padding=True, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    def n_roberta_tokens(self, text):
        tok = self._load_roberta()[0]
        return len(tok(text, truncation=False)["input_ids"])

    # ---- ensemble ------------------------------------------------------
    def combine(self, base_scores, rob_probs):
        a, T, w = self.params["scale"], self.params["temperature"], self.params["weight_baseline"]
        pb = softmax(a * np.asarray(base_scores))
        pf = softmax(np.log(np.clip(np.asarray(rob_probs, dtype=np.float64), 1e-12, None)) / T)
        return w * pb + (1 - w) * pf, pb, pf

    def predict(self, raw_text):
        text = mask(raw_text.strip())
        s = self.baseline_scores([text])
        r = self.roberta_probs([text])
        p, pb, pf = self.combine(s, r)
        return {"text": text, "base_scores": s[0], "base_probs": pb[0], "rob_probs": r[0], "rob_probs_cal": pf[0], "probs": p[0]}

    # ---- explanation ---------------------------------------------------
    def attribute(self, text, class_index):
        """Per-whitespace-word contribution of the text's features to the linear score of one class.
        Returns (words, word_scores, word_ngram_contribs) where word_ngram_contribs is a list of
        (ngram, total contribution, occurrences) for the word 1-2-gram features."""
        from scipy.sparse import hstack
        coef = self.coef[class_index]
        X = hstack([self.char.transform([text]), self.word.transform([text])]).tocsr()
        xval = dict(zip(X.indices.tolist(), X.data.tolist()))

        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        words = [text[a:b] for a, b in spans]
        # features of each word: char n-grams per word, word-vectoriser tokens by character span
        char_voc, word_voc = self.char.vocabulary_, self.word.vocabulary_
        occ = []  # (word index, feature index, share-weight)
        counts = Counter()
        for wi, w in enumerate(words):
            for g in char_wb_ngrams(w.lower()):
                j = char_voc.get(g)
                if j is not None and j in xval:
                    occ.append((wi, j, 1.0)); counts[j] += 1
        # tokens exactly as the word vectoriser makes them: lowercase first, then tokenise (tokens never span whitespace)
        toks = [(wi, m.group()) for wi, w in enumerate(words) for m in WORD_TOKEN_RE.finditer(w.lower())]

        for ti, (wi, tk) in enumerate(toks):
            j = word_voc.get(tk)
            if j is not None and self.n_char + j in xval:
                occ.append((wi, self.n_char + j, 1.0)); counts[self.n_char + j] += 1
            if ti + 1 < len(toks):
                j = word_voc.get(tk + " " + toks[ti + 1][1])
                if j is not None and self.n_char + j in xval:
                    occ.append((wi, self.n_char + j, 0.5)); occ.append((toks[ti + 1][0], self.n_char + j, 0.5))
                    counts[self.n_char + j] += 1
        scores = np.zeros(len(words))
        feat_total = defaultdict(float)
        for wi, j, share in occ:
            c = coef[j] * xval[j] * share / counts[j]
            scores[wi] += c
        names = np.array(self.word.get_feature_names_out())
        for j in counts:
            if j >= self.n_char:
                feat_total[names[j - self.n_char]] += coef[j] * xval[j]
        ngrams = sorted(((g, v, 1) for g, v in feat_total.items()), key=lambda t: -t[1])
        return words, spans, scores, ngrams, float(sum(coef[j] * v for j, v in xval.items()))

    @staticmethod
    def render_html(text, spans, scores, strength=0.6):
        """Blue background on the words that push toward the class; darker = more. Tooltip = contribution."""
        pos = scores[scores > 0]
        if len(pos) == 0:
            return "<div style='white-space:pre-wrap'>" + html.escape(text) + "</div>"
        ref = max(float(np.percentile(pos, 95)), 1e-9)
        out, last = [], 0
        for (a, b), sc in zip(spans, scores):
            out.append(html.escape(text[last:a]))
            seg = html.escape(text[a:b])
            level = min(max(sc / ref, 0.0), 1.0)
            if level >= 0.2:
                out.append(f"<span title='{sc:+.3f}' style='background:rgba(37,125,224,{0.12 + strength * level:.2f});"
                           f"border-radius:3px;padding:0 1px'>{seg}</span>")
            else:
                out.append(f"<span title='{sc:+.3f}'>{seg}</span>")
            last = b
        out.append(html.escape(text[last:]))
        return "<div style='white-space:pre-wrap;line-height:1.7'>" + "".join(out) + "</div>"
