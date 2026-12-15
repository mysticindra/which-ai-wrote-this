"""Ensemble of the two detectors: baseline n-grams (calibrated) + fine-tuned roberta.

Everything that is chosen, is chosen on the validation split only; the test
split is scored once, at the end, with the standard protocol (web_search rows
out, classes >= 100 samples, full text + first 25/50/100/150 words with only the
samples that long, accuracy + macro-F1 + per-class F1 + confusion matrix).

Per condition (full text, 25, 50, 100, 150 words), separately:
  1. Baseline: refit as in baseline_ngram.py (C chosen on val), keep the raw
     LinearSVC decision scores. A SVM has no probabilities, so calibrate them:
     p = softmax(a * score), one scalar `a` fitted on val by minimising NLL.
  2. Fine-tune: probabilities from results/finetune/probs_by_condition.jsonl
     (see finetune_probs.py); temperature-scaled the same way, p ~ p_ft ** (1/T),
     T fitted on val.
  3. Ensemble: p = w * p_base + (1 - w) * p_ft, w in {0, 0.05, ..., 1} chosen by
     val macro-F1 (ties: lower val NLL).
Temperature scaling never changes an argmax, so the w=1 and w=0 members score
exactly like the standalone detectors; they are reported as a consistency check.

Also reported (descriptive, nothing is selected on it): calibration error (ECE,
10 bins) and NLL on test before/after, and a prompt-level bootstrap CI (1,000
resamples of prompts, since the 12 answers to one prompt are not independent) for
the full-text accuracy/macro-F1 gap between the ensemble and each member.

  python src/ensemble.py
Writes results/ensemble/: metrics.json, confusion_full.png, test_probs.jsonl
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(__file__))
from baseline_ngram import LENGTHS, MIN_CLASS, fit_scores, plot_confusion  # noqa: E402
from collections import Counter  # noqa: E402
from common import read_jsonl  # noqa: E402

OUT = "results/ensemble"
WEIGHTS = np.round(np.linspace(0, 1, 21), 2)
EPS = 1e-12


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, None)).mean())


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def fit_scale(logits, y):
    """Scalar s minimising val NLL of softmax(s * logits). Returns s."""
    res = minimize_scalar(lambda ls: nll(softmax(np.exp(ls) * logits), y), bounds=(-6, 6), method="bounded")
    return float(np.exp(res.x))


def metrics(p, y, labels):
    pred = p.argmax(1)
    k = list(range(len(labels)))
    return {"accuracy": round(float(accuracy_score(y, pred)), 4),
            "macro_f1": round(float(f1_score(y, pred, average="macro", labels=k)), 4),
            "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(labels, f1_score(y, pred, average=None, labels=k))},
            "confusion": confusion_matrix(y, pred, labels=k).tolist()}


def load_ft(path):
    ft = {}
    for r in read_jsonl(path):
        ft[(r["split"], r["n_words"], r["sample_id"])] = r["probs"]
    return ft


def condition(rows, ft, n_words):
    """All val-only choices, then the single test scoring, for one condition."""
    fs = fit_scores(rows, n_words)
    labels = fs["labels"]
    idx = {lab: i for i, lab in enumerate(labels)}

    def ft_probs(split, ids):
        return np.array([[ft[(split, n_words, sid)][lab] for lab in labels] for sid in ids])

    yv = np.array([idx[x] for x in fs["val_y"]])
    yt = np.array([idx[x] for x in fs["test_y"]])
    pb_val_raw, pb_test_raw = softmax(fs["val_scores"]), softmax(fs["test_scores"])
    a = fit_scale(fs["val_scores"], yv)
    pb_val, pb_test = softmax(a * fs["val_scores"]), softmax(a * fs["test_scores"])

    lf_val, lf_test = np.log(np.clip(ft_probs("val", fs["val_ids"]), EPS, None)), \
        np.log(np.clip(ft_probs("test", fs["test_ids"]), EPS, None))
    inv_t = fit_scale(lf_val, yv)  # softmax(inv_t * log p) = p**inv_t / Z, i.e. T = 1/inv_t
    pf_val, pf_test = softmax(inv_t * lf_val), softmax(inv_t * lf_test)

    k = list(range(len(labels)))
    grid = []
    for w in WEIGHTS:
        p = w * pb_val + (1 - w) * pf_val
        grid.append((float(f1_score(yv, p.argmax(1), average="macro", labels=k)), -nll(p, yv), float(w)))
    best_f1, _, w = max(grid)

    ens_test = w * pb_test + (1 - w) * pf_test
    out = {"n_words": n_words, "labels": labels, "n_test": int(len(yt)), "n_val": int(len(yv)),
           "chance": round(1 / len(labels), 4), "weight_baseline": w, "val_macro_f1": round(best_f1, 4),
           "baseline_C": fs["C"], "baseline_scale": round(a, 3), "finetune_temperature": round(1 / inv_t, 3),
           "val_curve": {str(g[2]): round(g[0], 4) for g in grid},
           "test_counts": dict(Counter(fs["test_y"]))}
    out.update(metrics(ens_test, yt, labels))
    out["members"] = {"baseline": metrics(pb_test, yt, labels), "finetune": metrics(pf_test, yt, labels)}
    out["calibration_test"] = {
        "baseline_uncalibrated": {"ece": round(ece(pb_test_raw, yt), 4), "nll": round(nll(pb_test_raw, yt), 4)},
        "baseline": {"ece": round(ece(pb_test, yt), 4), "nll": round(nll(pb_test, yt), 4)},
        "finetune_raw": {"ece": round(ece(ft_probs("test", fs["test_ids"]), yt), 4),
                         "nll": round(nll(ft_probs("test", fs["test_ids"]), yt), 4)},
        "finetune": {"ece": round(ece(pf_test, yt), 4), "nll": round(nll(pf_test, yt), 4)},
        "ensemble": {"ece": round(ece(ens_test, yt), 4), "nll": round(nll(ens_test, yt), 4)},
    }
    arrays = {"y": yt, "ids": fs["test_ids"], "ens": ens_test, "base": pb_test, "ft": pf_test}
    return out, arrays


def bootstrap(arrays, labels, n_boot=1000, seed=0):
    """Prompt-level bootstrap of the full-text test gaps (ensemble minus each member)."""
    rng = np.random.default_rng(seed)
    prompts = np.array([sid.split("__")[0] for sid in arrays["ids"]])
    uniq = np.unique(prompts)
    by_prompt = {u: np.where(prompts == u)[0] for u in uniq}
    k = list(range(len(labels)))
    y = arrays["y"]
    preds = {n: arrays[n].argmax(1) for n in ("ens", "base", "ft")}
    gaps = {"ens_minus_base": ([], []), "ens_minus_ft": ([], [])}
    for _ in range(n_boot):
        ii = np.concatenate([by_prompt[u] for u in rng.choice(uniq, len(uniq))])
        s = {n: (accuracy_score(y[ii], p[ii]), f1_score(y[ii], p[ii], average="macro", labels=k))
             for n, p in preds.items()}
        for key, other in (("ens_minus_base", "base"), ("ens_minus_ft", "ft")):
            gaps[key][0].append(s["ens"][0] - s[other][0])
            gaps[key][1].append(s["ens"][1] - s[other][1])
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]  # noqa: E731
    return {key: {"accuracy_gap_ci95": ci(a), "macro_f1_gap_ci95": ci(f),
                  "accuracy_gap_mean": round(float(np.mean(a)), 4)} for key, (a, f) in gaps.items()} | {
        "n_prompts": int(len(uniq)), "n_boot": n_boot}


def main():
    rows = [r for r in read_jsonl("data/clean/dataset.jsonl") if "web_search" not in r["flags"]]
    counts = Counter(r["label"] for r in rows)
    rows = [r for r in rows if counts[r["label"]] >= MIN_CLASS]
    ft = load_ft("results/finetune/probs_by_condition.jsonl")
    os.makedirs(OUT, exist_ok=True)

    full, arrays = condition(rows, ft, None)
    curve = []
    for n in LENGTHS:
        c, _ = condition(rows, ft, n)
        curve.append(c)
    for c in [full] + curve:
        tag = "full text" if c["n_words"] is None else f"first {c['n_words']:3d} words"
        m = c["members"]
        print(f"{tag:16s} w_base={c['weight_baseline']:.2f} | test acc: ens {c['accuracy']:.3f} "
              f"(base {m['baseline']['accuracy']:.3f}, ft {m['finetune']['accuracy']:.3f}) | macro-F1: ens "
              f"{c['macro_f1']:.3f} (base {m['baseline']['macro_f1']:.3f}, ft {m['finetune']['macro_f1']:.3f}) "
              f"| n={c['n_test']}")

    boot = bootstrap(arrays, full["labels"])
    print("bootstrap (full text, prompt-level):", json.dumps(boot))
    results = {"full": full, "length_curve": [
        {k: c[k] for k in ("n_words", "n_test", "accuracy", "macro_f1", "weight_baseline", "val_macro_f1", "members")}
        for c in curve], "bootstrap_full": boot,
        "length_curve_detail": curve}
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    plot_confusion(full, os.path.join(OUT, "confusion_full.png"), method="Ensemble (baseline + roberta)")
    labels = full["labels"]
    with open(os.path.join(OUT, "test_probs.jsonl"), "w", encoding="utf-8") as f:
        fam = {r["sample_id"]: r["family"] for r in read_jsonl("data/clean/dataset.jsonl")}
        for sid, y, p in zip(arrays["ids"], arrays["y"], arrays["ens"]):
            f.write(json.dumps({"sample_id": sid, "label": labels[y], "family": fam[sid],
                                "probs": {lab: round(float(x), 5) for lab, x in zip(labels, p)}}) + "\n")
    print(f"wrote {OUT}/")


if __name__ == "__main__":
    main()
