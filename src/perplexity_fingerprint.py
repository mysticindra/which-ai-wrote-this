"""Perplexity fingerprint, step 2 (CPU): from per-model NLL scores to authors, with
per-model calibration and an unknown-author threshold.

Input: results/perplexity/scores/<model>.jsonl (plain text, the PRIMARY mode: the demo
has no prompt) and, if present, scores_chat/<model>.jsonl (the text as an assistant reply
in each model's chat template, a comparison) from perplexity_score.py. The identical
analysis is run on each mode separately.
For text x and open model m, s_m(x) = mean NLL per token (lower = m finds x likelier).

Why calibrate: raw argmin_m s_m(x) mostly picks whichever model is best at
English in general (big models give lower NLL to everything). So, per model, using
VAL texts only (all classes pooled, no author labels needed):
    z_m(x) = (s_m(x) - mean_m) / std_m
and the predicted author is argmin_m z_m(x), over the open models scored.

Unknown author: u(x) = min_m z_m(x) is "how well does the best-fitting candidate
fit". Reject as unknown when u(x) > tau, where tau is the 95th percentile of u over
VAL texts written by the candidate models themselves (so ~5% of true candidates
are wrongly rejected; no unknown-author text is used to set it).

What is reported (test split, scored once; protocol as elsewhere: web_search rows
out, only samples with >= n words for the first-n-words conditions):
  * author accuracy / macro-F1 / per-class F1 / confusion over the candidate
    classes (accepted or not: a plain argmin, so it is comparable to the other
    detectors), raw argmin shown alongside the calibrated one;
  * unknown detection: fraction of human, Claude and Gemini test texts rejected,
    false-reject rate on candidate texts, and AUROC of u for candidates vs each
    non-candidate source;
  * leave-one-model-out: hide each candidate m (drop it from the candidate set,
    recompute tau from the other candidates' val texts), then how often are m's
    test texts rejected as unknown, and which remaining model is picked when not
    (a family signal that needs no labels).

  python src/perplexity_fingerprint.py
Writes results/perplexity/: metrics.json, confusion_full.png (plain, primary),
chat/metrics.json + chat/confusion_full.png (chat mode), modes_comparison.json
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from baseline_ngram import plot_confusion  # noqa: E402
from common import read_jsonl  # noqa: E402

MIN_CLASS = 100
LENGTHS = [25, 50, 100, 150]
TARGET_ACCEPT = 0.95


def load_scores(score_dir):
    """{model: {sample_id: {cond: mean NLL per token}}}"""
    out = {}
    for fn in sorted(os.listdir(score_dir)):
        if fn.endswith(".jsonl"):
            d = {}
            for r in read_jsonl(os.path.join(score_dir, fn)):
                d[r["sample_id"]] = {c: s / n for c, (s, n) in r["conds"].items() if n > 0}
            out[fn[:-6]] = d
    return out


def analyse(rows, scores, cond, models):
    """One condition. rows: protocol rows with split/label. Returns a metrics dict."""
    key = "full" if cond is None else str(cond)
    ok = [r for r in rows if all(key in scores[m].get(r["sample_id"], {}) for m in models)]
    if cond:
        ok = [r for r in ok if r["n_words"] >= cond]
    split = {s: [r for r in ok if r["split"] == s] for s in ("val", "test")}
    S = {s: np.array([[scores[m][r["sample_id"]][key] for m in models] for r in split[s]]) for s in split}
    lab = {s: np.array([r["label"] for r in split[s]]) for s in split}
    cand = np.array(models)

    # per-model calibration: z-score over ALL val texts of this condition
    mu, sd = S["val"].mean(0), S["val"].std(0)
    Z = {s: (S[s] - mu) / sd for s in split}
    is_cand = {s: np.isin(lab[s], cand) for s in split}
    u = {s: Z[s].min(1) for s in split}
    tau = float(np.percentile(u["val"][is_cand["val"]], 100 * TARGET_ACCEPT))

    t, ls = split["test"], lab["test"]
    k = is_cand["test"]
    pred_cal, pred_raw = cand[Z["test"].argmin(1)], cand[S["test"].argmin(1)]
    out = {"n_words": cond, "models": models, "n_val": len(split["val"]), "n_test": len(t),
           "tau": round(tau, 3), "target_accept": TARGET_ACCEPT,
           "test_counts": dict(Counter(ls.tolist())),
           "calibration": {m: {"mean_nll": round(float(a), 3), "std": round(float(b), 3)} for m, a, b in zip(models, mu, sd)}}

    def author_metrics(pred):
        y, p = ls[k], pred[k]
        per = f1_score(y, p, average=None, labels=models)
        return {"accuracy": round(float(accuracy_score(y, p)), 4),
                "macro_f1": round(float(f1_score(y, p, average="macro", labels=models)), 4),
                "per_class_f1": {m: round(float(f), 4) for m, f in zip(models, per)},
                "confusion": confusion_matrix(y, p, labels=models).tolist(),
                "labels": models, "n_test": int(k.sum()), "chance": round(1 / len(models), 4)}

    out["author"] = author_metrics(pred_cal)
    raw = author_metrics(pred_raw)
    out["author_raw_argmin"] = {x: raw[x] for x in ("accuracy", "macro_f1", "per_class_f1")}
    out["raw_argmin_pick_share"] = {m: round(float((pred_raw == m).mean()), 3) for m in models}

    rejected = u["test"] > tau
    unk = {}
    for src in sorted(set(ls[~k].tolist())):
        m_ = ls == src
        unk[src] = {"n_test": int(m_.sum()), "rejected_as_unknown": round(float(rejected[m_].mean()), 4),
                    "auroc_vs_candidates": round(float(roc_auc_score(
                        np.r_[np.zeros(k.sum()), np.ones(m_.sum())], np.r_[u["test"][k], u["test"][m_]])), 4)}
    out["unknown_detection"] = {"false_reject_on_candidates": round(float(rejected[k].mean()), 4), "sources": unk}
    cm_acc = pred_cal[k & ~rejected]
    out["accepted_only"] = {"coverage": round(float((k & ~rejected).sum() / k.sum()), 4),
                            "accuracy": round(float((cm_acc == ls[k & ~rejected]).mean()), 4)}

    # leave-one-model-out: model h is the unseen LLM
    lomo = {}
    if len(models) >= 3:
        for h, mh in enumerate(models):
            keep = [i for i in range(len(models)) if i != h]
            others = np.array(models)[keep]
            Zv, Zt = Z["val"][:, keep], Z["test"][:, keep]
            m_val = np.isin(lab["val"], others)
            tau_h = float(np.percentile(Zv.min(1)[m_val], 100 * TARGET_ACCEPT))
            held = ls == mh
            rej = Zt.min(1) > tau_h
            picks = Counter(others[Zt[held & ~rej].argmin(1)].tolist()) if (held & ~rej).any() else Counter()
            lomo[mh] = {"n_test": int(held.sum()), "rejected_as_unknown": round(float(rej[held].mean()), 4),
                        "false_reject_on_others": round(float(rej[np.isin(ls, others)].mean()), 4),
                        "nearest_when_accepted": {m: round(c / max(1, sum(picks.values())), 3) for m, c in picks.most_common(3)}}
    out["leave_one_model_out"] = lomo
    return out


def run_mode(rows, score_dir, out_dir, name):
    scores = load_scores(score_dir)
    models = sorted(scores)
    print(f"\n##### mode: {name}  candidate models: {models}")
    os.makedirs(out_dir, exist_ok=True)
    full = analyse(rows, scores, None, models)
    curve = [analyse(rows, scores, n, models) for n in LENGTHS]
    for c in [full] + curve:
        tag = "full text" if c["n_words"] is None else f"first {c['n_words']:3d} words"
        a, r = c["author"], c["author_raw_argmin"]
        print(f"{tag:16s} author acc {a['accuracy']:.3f} macro-F1 {a['macro_f1']:.3f} "
              f"(raw argmin {r['accuracy']:.3f} / {r['macro_f1']:.3f}; chance {a['chance']:.3f}) | "
              f"false-reject {c['unknown_detection']['false_reject_on_candidates']:.3f} | rejected: "
              + ", ".join(f"{s} {v['rejected_as_unknown']:.2f}" for s, v in c["unknown_detection"]["sources"].items())
              + f" | n={c['n_test']}")
    print("leave-one-model-out (full text): rejected-as-unknown / nearest model")
    for h, v in full["leave_one_model_out"].items():
        print(f"  {h:14s} {v['rejected_as_unknown']:.2f}  nearest {v['nearest_when_accepted']}")
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"mode": name, "full": full, "length_curve": curve}, f, indent=1)
    plot_confusion(full["author"], os.path.join(out_dir, "confusion_full.png"),
                   method=f"Perplexity fingerprint, {name} mode (calibrated argmin)")
    return {"full": full, "length_curve": curve}


def compare(res):
    """Small side-by-side of the modes (plain first = primary)."""
    out = {}
    for name, r in res.items():
        f = r["full"]
        out[name] = {
            "author_accuracy_full": f["author"]["accuracy"], "author_macro_f1_full": f["author"]["macro_f1"],
            "raw_argmin_accuracy_full": f["author_raw_argmin"]["accuracy"],
            "author_accuracy_by_length": {str(c["n_words"]): c["author"]["accuracy"] for c in r["length_curve"]},
            "false_reject_on_candidates": f["unknown_detection"]["false_reject_on_candidates"],
            "unknown_rejected": {s: v["rejected_as_unknown"] for s, v in f["unknown_detection"]["sources"].items()},
            "unknown_auroc": {s: v["auroc_vs_candidates"] for s, v in f["unknown_detection"]["sources"].items()},
            "leave_one_model_out": {h: {"rejected": v["rejected_as_unknown"], "nearest": v["nearest_when_accepted"]}
                                    for h, v in f["leave_one_model_out"].items()}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/perplexity", help="holds scores/ (plain) and scores_chat/ (chat)")
    ap.add_argument("--data", default="data/clean/dataset.jsonl")
    args = ap.parse_args()

    rows = [r for r in read_jsonl(args.data) if "web_search" not in r["flags"]]
    counts = Counter(r["label"] for r in rows)
    rows = [r for r in rows if counts[r["label"]] >= MIN_CLASS]

    modes = [("plain", "scores", args.root), ("chat", "scores_chat", os.path.join(args.root, "chat"))]
    res = {}
    for name, sub, out_dir in modes:
        d = os.path.join(args.root, sub)
        if os.path.isdir(d) and any(f.endswith(".jsonl") for f in os.listdir(d)):
            res[name] = run_mode(rows, d, out_dir, name)
        else:
            print(f"(no {name} scores in {d}, skipped)")
    cmp = compare(res)
    with open(os.path.join(args.root, "modes_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(cmp, f, indent=1)
    if len(res) == 2:
        print("\n== plain (primary) vs chat, full text ==")
        for k in ("author_accuracy_full", "author_macro_f1_full", "raw_argmin_accuracy_full", "false_reject_on_candidates"):
            print(f"  {k:28s} plain {cmp['plain'][k]:.3f}   chat {cmp['chat'][k]:.3f}")
        for src in cmp["plain"]["unknown_rejected"]:
            print(f"  rejected as unknown: {src:18s} plain {cmp['plain']['unknown_rejected'][src]:.2f}   "
                  f"chat {cmp['chat']['unknown_rejected'][src]:.2f}")
    print(f"\nwrote {args.root}/metrics.json (plain), chat/metrics.json, modes_comparison.json")


if __name__ == "__main__":
    main()
