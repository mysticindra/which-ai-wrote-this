"""Baseline detective: classic stylometry with character + word n-grams.

TF-IDF over character 2-5-grams (spelling, punctuation, markdown habits) and
word 1-2-grams (favourite words and phrases), fed to a linear SVM. No neural
network: this is the bar the fancier methods have to beat.

Experiments
  1. Full text: every class with >= MIN_CLASS samples, masked text.
  2. Length curve: every text cut to its first N words (N = 25, 50, 100, 150);
     only samples that have at least N words take part, so no class can be
     recognised by being short.
  3. Tells: the word n-grams that push hardest toward each model (from a
     separate word-only logistic regression, for readability).

Splits are by prompt (decided in build_prompts.py): train to fit, val to pick
C, test reported once. Answers flagged web_search are left out.

  python src/baseline_ngram.py
Writes results/baseline/: metrics.json, confusion_full.png, tells.md
"""
import json
import os
import sys
from collections import Counter

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl  # noqa: E402

MIN_CLASS = 100
LENGTHS = [25, 50, 100, 150]
CS = [0.1, 0.3, 1.0, 3.0]
OUT = "results/baseline"


def first_words(text, n):
    return " ".join(text.split()[:n])


def featurise(train_texts, other_texts_list):
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300_000)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=True, max_features=200_000)
    Xtr = hstack([char.fit_transform(train_texts), word.fit_transform(train_texts)]).tocsr()
    others = [hstack([char.transform(t), word.transform(t)]).tocsr() for t in other_texts_list]
    return Xtr, others


def fit_scores(rows, n_words=None):
    """Fit on train, choose C on val. Returns the chosen model's raw decision
    scores on val and test (n_samples x n_classes) plus ids and labels, so other
    code (the ensemble) can calibrate and combine them."""
    if n_words:
        rows = [r for r in rows if r["n_words"] >= n_words]
    text = (lambda r: first_words(r["text"], n_words)) if n_words else (lambda r: r["text"])
    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    labels = sorted({r["label"] for r in parts["train"]})
    keep = lambda rs: [r for r in rs if r["label"] in labels]  # noqa: E731
    parts = {s: keep(v) for s, v in parts.items()}

    Xtr, (Xva, Xte) = featurise([text(r) for r in parts["train"]],
                                [[text(r) for r in parts["val"]], [text(r) for r in parts["test"]]])
    ytr, yva = ([r["label"] for r in parts[s]] for s in ("train", "val"))

    best = None
    for C in CS:
        clf = LinearSVC(C=C, class_weight="balanced", max_iter=5000).fit(Xtr, ytr)
        f1 = f1_score(yva, clf.predict(Xva), average="macro")
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    _, C, clf = best
    assert list(clf.classes_) == labels
    return {"n_words": n_words, "C": C, "labels": labels,
            "val_ids": [r["sample_id"] for r in parts["val"]], "val_scores": clf.decision_function(Xva),
            "val_y": yva,
            "test_ids": [r["sample_id"] for r in parts["test"]], "test_scores": clf.decision_function(Xte),
            "test_y": [r["label"] for r in parts["test"]]}


def run(rows, n_words=None):
    """Fit on train, choose C on val, report test. Returns metrics dict."""
    fs = fit_scores(rows, n_words)
    labels, C, yte = fs["labels"], fs["C"], fs["test_y"]
    pred = np.array(labels)[fs["test_scores"].argmax(1)]  # same as clf.predict
    per_class = f1_score(yte, pred, average=None, labels=labels)
    return {
        "n_words": n_words,
        "C": C,
        "labels": labels,
        "n_test": len(yte),
        "test_counts": dict(Counter(yte)),
        "accuracy": round(accuracy_score(yte, pred), 4),
        "macro_f1": round(f1_score(yte, pred, average="macro"), 4),
        "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(labels, per_class)},
        "chance": round(1 / len(labels), 4),
        "confusion": confusion_matrix(yte, pred, labels=labels).tolist(),
    }


def tells(rows, top=12):
    """Most characteristic word n-grams per class (one-vs-rest logistic regression)."""
    train = [r for r in rows if r["split"] == "train"]
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 3), min_df=5, sublinear_tf=True,
                          token_pattern=r"(?u)\b\w[\w']*\b", lowercase=True)
    X = vec.fit_transform([r["text"] for r in train])
    y = [r["label"] for r in train]
    clf = LogisticRegression(C=3.0, max_iter=3000, class_weight="balanced").fit(X, y)
    vocab = np.array(vec.get_feature_names_out())
    return {lab: [str(t) for t in vocab[np.argsort(-clf.coef_[i])[:top]]] for i, lab in enumerate(clf.classes_)}


def plot_confusion(m, path, method="Baseline (char + word n-grams)"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # Sequential single hue (blue ramp), near-zero recedes to the white surface.
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    cm = np.array(m["confusion"], dtype=float)
    rown = cm / cm.sum(axis=1, keepdims=True)
    labels = m["labels"]
    fig, ax = plt.subplots(figsize=(9.5, 8), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.imshow(rown, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=9, color="#191919")
    ax.set_yticks(range(len(labels)), labels, fontsize=9, color="#191919")
    ax.set_xlabel("Predicted", color="#666666")
    ax.set_ylabel("Actual", color="#666666")
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = rown[i, j]
            if v >= 0.02:  # label only meaningful cells
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if v > 0.55 else "#191919")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"{method}: test accuracy {m['accuracy']:.0%}, "
                 f"macro-F1 {m['macro_f1']:.2f}\nrow-normalised; chance = {m['chance']:.0%}",
                 fontsize=10.5, color="#191919", loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    rows = [r for r in read_jsonl("data/clean/dataset.jsonl") if "web_search" not in r["flags"]]
    counts = Counter(r["label"] for r in rows)
    rows = [r for r in rows if counts[r["label"]] >= MIN_CLASS]
    print("classes:", dict(sorted(Counter(r["label"] for r in rows).items())))
    os.makedirs(OUT, exist_ok=True)

    results = {"full": run(rows)}
    print(f"full text: acc {results['full']['accuracy']:.3f}, macro-F1 {results['full']['macro_f1']:.3f} (C={results['full']['C']})")
    plot_confusion(results["full"], os.path.join(OUT, "confusion_full.png"))

    results["length_curve"] = []
    for n in LENGTHS:
        m = run(rows, n_words=n)
        results["length_curve"].append(m)
        print(f"first {n:3d} words: acc {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}, "
              f"test n={m['n_test']}, classes={len(m['labels'])}")

    t = tells(rows)
    with open(os.path.join(OUT, "tells.md"), "w", encoding="utf-8") as f:
        f.write("# Most characteristic word n-grams per source (baseline, train split)\n\n")
        for lab, words in t.items():
            f.write(f"- **{lab}**: " + ", ".join(f"`{w}`" for w in words) + "\n")
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print("per-class F1 (full):", results["full"]["per_class_f1"])
    print(f"wrote {OUT}/metrics.json, confusion_full.png, tells.md")


if __name__ == "__main__":
    main()
