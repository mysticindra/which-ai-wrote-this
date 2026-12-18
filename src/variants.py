"""Shared helpers for the learning-curve and robustness experiments.

  * the evaluation rows (same selection as baseline_ngram.py / ensemble.py)
  * text variants: masked (default), raw, markdown-stripped
  * `BaselineModel`: the baseline of baseline_ngram.py (same vectorisers, same
    LinearSVC grid, C chosen on val by macro-F1) that can score ANY text list
    afterwards, which baseline_ngram.fit_scores cannot (needed to test a model
    trained on one kind of text on another kind).
"""
import os
import sys

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(__file__))
from baseline_ngram import CS  # noqa: E402
from textvariants import CLOSED, MARKDOWN_LEFTOVER, is_leak, load_rows, strip_markdown, text_of  # noqa: E402,F401


class BaselineModel:
    """char 2-5 + word 1-2 TF-IDF, LinearSVC(class_weight=balanced), C picked on val."""

    def __init__(self, train_texts, ytrain, val_texts, yval):
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                                    max_features=300_000)
        self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                    token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=True, max_features=200_000)
        Xtr = hstack([self.char.fit_transform(train_texts), self.word.fit_transform(train_texts)]).tocsr()
        Xva = self._x(val_texts)
        best = None
        for C in CS:
            clf = LinearSVC(C=C, class_weight="balanced", max_iter=5000).fit(Xtr, ytrain)
            f1 = f1_score(yval, clf.predict(Xva), average="macro")
            if best is None or f1 > best[0]:
                best = (f1, C, clf)
        _, self.C, self.clf = best
        self.labels = list(self.clf.classes_)

    def _x(self, texts):
        return hstack([self.char.transform(texts), self.word.transform(texts)]).tocsr()

    def scores(self, texts):
        return self.clf.decision_function(self._x(texts))


def metrics_from_pred(y, pred, labels):
    """y, pred: arrays of label strings."""
    k = list(labels)
    f1 = f1_score(y, pred, average=None, labels=k, zero_division=0)
    return {"n": int(len(y)), "accuracy": round(float((np.asarray(y) == np.asarray(pred)).mean()), 4),
            "macro_f1": round(float(f1_score(y, pred, average="macro", labels=k, zero_division=0)), 4),
            "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(k, f1)}}
