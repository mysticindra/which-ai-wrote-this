"""Robustness checks for the baseline and the ensemble (full text, test split scored once).

Question: how much of the detectors' accuracy comes from things that are not
writing style? Four versions of the same samples:
  masked             the default (location/date words -> [LOC]/[DATE])
  raw                text_raw, i.e. no masking at all
  markdown_stripped  masked text with headings, bullets, bold, tables, links, code marks removed
  leak_rows_removed  masked text, rows flagged location_leak or date_leak left out

Three ways of testing each:
  baseline_retrained  baseline refit on that version (train + val + test), C chosen on its val.
  baseline_deployed   the DEFAULT baseline (trained on masked text) applied to that version's test texts.
  ensemble_deployed   the DEFAULT ensemble (default baseline + default roberta, calibration scales and
                      weight taken unchanged from results/ensemble/metrics.json, nothing re-chosen)
                      applied to that version's test texts.
The ensemble cannot be "retrained" here: its roberta member needs a GPU run per version.
So for the ensemble the question is "what if a pasted text looks different from what it
was trained on", which is also the demo's situation; for the baseline both questions are answered.

Every number comes with a prompt-level paired bootstrap CI of (version minus default) on
the same test rows (1,000 resamples of prompts, since the answers to one prompt are not independent).
Extra: accuracy on flagged vs unflagged test rows (default deployed models).

  python src/robustness.py --stage ft --model-dir path/to/model   # roberta probs on raw / stripped test text
  python src/robustness.py --stage eval
Writes results/robustness/: ft_probs_{raw,markdown_stripped}.jsonl, metrics.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl  # noqa: E402
from textvariants import is_leak, load_rows, text_of  # noqa: E402

OUT = "results/robustness"
VARIANTS = ["masked", "raw", "markdown_stripped", "leak_rows_removed"]
FT_VARIANTS = ["raw", "markdown_stripped"]
N_BOOT = 1000


def ft_stage(model_dir, threads):
    import torch
    from finetune_probs import probs_for
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    test = [r for r in load_rows() if r["split"] == "test"]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for v in FT_VARIANTS:
        path = os.path.join(OUT, f"ft_probs_{v}.jsonl")
        if os.path.exists(path):
            print("exists, skipping", path)
            continue
        P = probs_for(model, tok, [text_of(r, v) for r in test], torch.device("cpu"), 16)
        with open(path, "w", encoding="utf-8") as f:
            for r, p in zip(test, P):
                f.write(json.dumps({"sample_id": r["sample_id"], "probs": {l: round(float(x), 5) for l, x in zip(labels, p)}}) + "\n")
        print(f"{v}: {len(test)} texts, {time.time() - t0:.0f}s", flush=True)


def paired_bootstrap(ids, y, pred_v, pred_ref, labels, seed=0):
    """CI of (variant - default) accuracy and macro-F1 over the same rows, resampling prompts."""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(seed)
    prompts = np.array([s.split("__")[0] for s in ids])
    uniq = np.unique(prompts)
    by = {u: np.where(prompts == u)[0] for u in uniq}
    k = list(labels)
    da, df = [], []
    for _ in range(N_BOOT):
        ii = np.concatenate([by[u] for u in rng.choice(uniq, len(uniq))])
        da.append((pred_v[ii] == y[ii]).mean() - (pred_ref[ii] == y[ii]).mean())
        df.append(f1_score(y[ii], pred_v[ii], average="macro", labels=k, zero_division=0)
                  - f1_score(y[ii], pred_ref[ii], average="macro", labels=k, zero_division=0))
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]  # noqa: E731
    return {"accuracy_delta": round(float(np.mean(da)), 4), "accuracy_delta_ci95": ci(da),
            "macro_f1_delta": round(float(np.mean(df)), 4), "macro_f1_delta_ci95": ci(df)}


def eval_stage():
    global softmax, BaselineModel, metrics_from_pred
    from ensemble import softmax
    from variants import BaselineModel, metrics_from_pred

    rows = load_rows()
    split = lambda s, keep=lambda r: True: [r for r in rows if r["split"] == s and keep(r)]  # noqa: E731
    ens = json.load(open("results/ensemble/metrics.json"))["full"]
    a, T, w = ens["baseline_scale"], ens["finetune_temperature"], ens["weight_baseline"]
    ft_default = {r["sample_id"]: r["probs"] for r in read_jsonl("results/finetune/probs_by_condition.jsonl")
                  if r["split"] == "test" and r["n_words"] is None}
    ft_var = {}
    for v in FT_VARIANTS:
        p = os.path.join(OUT, f"ft_probs_{v}.jsonl")
        if os.path.exists(p):
            ft_var[v] = {r["sample_id"]: r["probs"] for r in read_jsonl(p)}
        else:
            print(f"[skip ensemble/{v}] {p} missing: run --stage ft")

    # default (masked) baseline
    tr, va, te_all = split("train"), split("val"), split("test")
    D = BaselineModel([r["text"] for r in tr], [r["label"] for r in tr], [r["text"] for r in va], [r["label"] for r in va])
    labels = D.labels
    print(f"default baseline: C={D.C}", flush=True)

    def ens_pred(scores, ftp):
        pb = softmax(a * scores)
        pf = softmax(np.log(np.clip(np.array([[p[l] for l in labels] for p in ftp], dtype=float), 1e-12, None)) / T)
        return np.array(labels)[(w * pb + (1 - w) * pf).argmax(1)]

    preds = {}  # (method, variant) -> {sample_id: predicted label}
    truth = {r["sample_id"]: r["label"] for r in te_all}
    info = {}
    for v in VARIANTS:
        keep = (lambda r: not is_leak(r)) if v == "leak_rows_removed" else (lambda r: True)
        te = split("test", keep)
        info[v] = {"n_test": len(te)}
        texts = [text_of(r, v) for r in te]
        sc = D.scores(texts)
        preds[("baseline_deployed", v)] = dict(zip([r["sample_id"] for r in te], np.array(labels)[sc.argmax(1)]))
        ftp_src = ft_default if v in ("masked", "leak_rows_removed") else ft_var.get(v)
        if ftp_src is not None:
            ep = ens_pred(sc, [ftp_src[r["sample_id"]] for r in te])
            preds[("ensemble_deployed", v)] = dict(zip([r["sample_id"] for r in te], ep))
        if v == "masked":
            preds[("baseline_retrained", v)] = preds[("baseline_deployed", v)]
        else:
            trv, vav = split("train", keep), split("val", keep)
            M = BaselineModel([text_of(r, v) for r in trv], [r["label"] for r in trv],
                              [text_of(r, v) for r in vav], [r["label"] for r in vav])
            assert M.labels == labels
            preds[("baseline_retrained", v)] = dict(zip([r["sample_id"] for r in te],
                                                        np.array(labels)[M.scores(texts).argmax(1)]))
            info[v]["retrained_C"] = M.C
            info[v]["n_train"] = len(trv)
            info[v]["train_per_closed_class"] = {c: sum(r["label"] == c for r in trv) for c in ("claude-sonnet-5.5", "gemini-4-hydrogen")}
        print(f"variant {v} done", flush=True)

    results = {"labels": labels, "default_baseline_C": D.C, "ensemble_params": {"scale": a, "temperature": T, "weight_baseline": w},
               "variants": info, "results": {}}
    for (method, v), pr in sorted(preds.items()):
        ids = list(pr)
        y = np.array([truth[s] for s in ids])
        p = np.array([pr[s] for s in ids])
        ref = np.array([preds[(method, "masked")][s] for s in ids])
        m = metrics_from_pred(y, p, labels)
        m["default_on_same_rows"] = metrics_from_pred(y, ref, labels)
        if v != "masked":
            m["delta_vs_default"] = paired_bootstrap(ids, y, p, ref, labels)
        results["results"][f"{method}/{v}"] = m
        print(f"{method:19s} {v:18s} n={m['n']:4d} acc {m['accuracy']:.3f} F1 {m['macro_f1']:.3f} | "
              f"claude {m['per_class_f1']['claude-sonnet-5.5']:.2f} gemini {m['per_class_f1']['gemini-4-hydrogen']:.2f} "
              f"human {m['per_class_f1']['human']:.2f} | default on same rows acc {m['default_on_same_rows']['accuracy']:.3f}"
              + (f" | d acc {m['delta_vs_default']['accuracy_delta']:+.3f} {m['delta_vs_default']['accuracy_delta_ci95']}" if 'delta_vs_default' in m else ""),
              flush=True)

    # leaked rows vs the rest, default deployed models
    flagged = {r["sample_id"] for r in te_all if is_leak(r)}
    split_acc = {}
    for method in ("baseline_deployed", "ensemble_deployed"):
        pr = preds[(method, "masked")]
        for name, sel in (("flagged", lambda s: s in flagged), ("unflagged", lambda s: s not in flagged)):
            for grp, members in (("closed", ("claude-sonnet-5.5", "gemini-4-hydrogen")), ("all", labels)):
                ids = [s for s in pr if sel(s) and truth[s] in members]
                split_acc[f"{method}/{name}/{grp}"] = {"n": len(ids), "accuracy": round(float(np.mean([pr[s] == truth[s] for s in ids])), 4) if ids else None}
    results["leak_flagged_vs_not"] = split_acc
    for k, v in split_acc.items():
        print(k, v)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"wrote {OUT}/metrics.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ft", "eval"], required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    ft_stage(args.model_dir, args.threads) if args.stage == "ft" else eval_stage()
