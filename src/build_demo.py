"""Build the demo's artifacts and the numbers its page quotes. CPU, ~3 min.

Exports (demo/artifacts/):
  baseline.joblib       the two fitted TF-IDF vectorisers + the LinearSVC weights (float32) of the
                        full-text baseline, trained exactly as in baseline_ngram.py
  ensemble_params.json  baseline scale a, roberta temperature T, weight w (all chosen on val by
                        src/ensemble.py, full-text condition), the confidence threshold
Checks (results/demo/artifact_check.json), all computed FROM THE EXPORTED ARTIFACTS:
  * the ensemble reproduces the committed test accuracy (src/ensemble.py, full text)
  * accuracy of this one full-text model on the first 25/50/100/150 words of each test text
    (the demo takes any length, so it uses this single model, not the per-length ones)
  * accuracy by top-probability bin on val and test, used for the "low confidence" notice
roberta probabilities come from results/finetune/probs_by_condition.jsonl (same model the Space loads).

  python src/build_demo.py [--low-conf 0.35]
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "demo"))
from baseline_ngram import LENGTHS, first_words  # noqa: E402
from detector import Detector, mask  # noqa: E402
from ensemble import condition, load_ft  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from variants import BaselineModel, load_rows  # noqa: E402

ART = "demo/artifacts"
BINS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]


def conf_table(p, y):
    top, pred = p.max(1), p.argmax(1)
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (top >= lo) & (top < hi)
        rows.append({"top_prob": f"{lo:.1f}-{min(hi, 1.0):.1f}", "n": int(m.sum()),
                     "accuracy": round(float((pred[m] == y[m]).mean()), 4) if m.any() else None})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--low-conf", type=float, default=0.35)
    args = ap.parse_args()
    rows = load_rows()
    ft = load_ft("results/finetune/probs_by_condition.jsonl")
    cond, _ = condition(rows, ft, None)  # val-only choices + the committed ensemble numbers, in THIS environment
    tr, va, te = ([r for r in rows if r["split"] == s] for s in ("train", "val", "test"))
    M = BaselineModel([r["text"] for r in tr], [r["label"] for r in tr], [r["text"] for r in va], [r["label"] for r in va])
    assert M.C == cond["baseline_C"], (M.C, cond["baseline_C"])
    labels = M.labels
    assert labels == cond["labels"]

    os.makedirs(ART, exist_ok=True)
    coef = M.clf.coef_.astype(np.float32)
    assert M.clf.coef_.shape[1] == len(M.char.vocabulary_) + len(M.word.vocabulary_)
    # the LinearSVC is only needed for coef_/intercept_: drop it from the pickle
    joblib.dump({"char": M.char, "word": M.word, "coef": coef, "intercept": M.clf.intercept_.astype(np.float32),
                 "labels": labels}, os.path.join(ART, "baseline.joblib"), compress=3)
    params = {"scale": cond["baseline_scale"], "temperature": cond["finetune_temperature"],
              "weight_baseline": cond["weight_baseline"], "low_confidence_threshold": args.low_conf,
              "baseline_C": M.C}
    with open(os.path.join(ART, "ensemble_params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=1)
    print("params", params, "| baseline.joblib", round(os.path.getsize(os.path.join(ART, "baseline.joblib")) / 1e6, 1), "MB")

    # --- everything below uses the exported files only ---
    D = Detector(ART)
    idx = {l: i for i, l in enumerate(labels)}

    def ft_probs(split, n, rs):
        return np.array([[ft[(split, n, r["sample_id"])][l] for l in labels] for r in rs])

    def ens(rs, split, n):
        texts = [r["text"] if n is None else first_words(r["text"], n) for r in rs]
        return D.combine(D.baseline_scores(texts), ft_probs(split, n, rs))[0]

    check = {"versions": {}, "params": params}
    import sklearn, scipy
    check["versions"] = {"scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "numpy": np.__version__}
    yt = np.array([idx[r["label"]] for r in te])
    yv = np.array([idx[r["label"]] for r in va])
    pt = ens(te, "test", None)
    acc, f1 = float((pt.argmax(1) == yt).mean()), float(f1_score(yt, pt.argmax(1), average="macro"))
    check["full_text_test"] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4), "n": len(te),
                               "committed_accuracy": cond["accuracy"], "committed_macro_f1": cond["macro_f1"],
                               "per_class_f1": {l: round(float(x), 4) for l, x in zip(labels, f1_score(yt, pt.argmax(1), average=None))}}
    print(f"exported artifacts, full text test: acc {acc:.4f} macro-F1 {f1:.4f} (src/ensemble.py: {cond['accuracy']} / {cond['macro_f1']})")
    assert abs(acc - cond["accuracy"]) < 0.002 and abs(f1 - cond["macro_f1"]) < 0.003

    check["length_curve_single_full_text_model"] = []
    for n in LENGTHS:
        rs = [r for r in te if r["n_words"] >= n]
        p = ens(rs, "test", n)
        y = np.array([idx[r["label"]] for r in rs])
        check["length_curve_single_full_text_model"].append(
            {"n_words": n, "n": len(rs), "accuracy": round(float((p.argmax(1) == y).mean()), 4),
             "macro_f1": round(float(f1_score(y, p.argmax(1), average="macro")), 4)})
        print("first", n, "words:", check["length_curve_single_full_text_model"][-1])

    pv = ens(va, "val", None)
    check["confidence_bins"] = {"val": conf_table(pv, yv), "test": conf_table(pt, yt)}
    below = lambda p, y: (lambda m: (int(m.sum()), round(float((p.argmax(1)[m] == y[m]).mean()), 4)))(p.max(1) < args.low_conf)  # noqa: E731
    check["below_low_confidence"] = {"threshold": args.low_conf, "val_n_acc": below(pv, yv), "test_n_acc": below(pt, yt)}
    print("confidence bins val :", check["confidence_bins"]["val"])
    print("confidence bins test:", check["confidence_bins"]["test"])
    print("below", args.low_conf, check["below_low_confidence"])

    # the page's masking must equal src/clean.py's
    from clean import mask as clean_mask
    assert all(mask(r["text_raw"]) == clean_mask(r["text_raw"]) for r in rows[::7]), "demo mask() differs from src/clean.py"
    os.makedirs("results/demo", exist_ok=True)
    with open("results/demo/artifact_check.json", "w", encoding="utf-8") as f:
        json.dump(check, f, indent=1)
    import shutil
    shutil.copy("results/demo/artifact_check.json", os.path.join(ART, "artifact_check.json"))  # the app quotes it
    print("wrote results/demo/artifact_check.json")


if __name__ == "__main__":
    main()
