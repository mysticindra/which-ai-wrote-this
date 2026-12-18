"""Learning curve for the closed models: baseline accuracy vs number of training samples.

The two closed models (Claude Sonnet 5.5, Gemini Hydrogen) were collected by hand, so
their training sets are small (85 and 90 after cleaning). How much would more samples
help, or how few would do? Retrain the baseline with only n training samples of EACH
closed model (n = 10, 25, 50, and "all" = 85 Claude / 90 Gemini; the CLAUDE.md "90"
point is the full data, Claude has only 85 after cleaning), everything else unchanged:
other 10 classes use their full train split, val (C choice) and test are the standard
ones, so every point is scored on the same test set. Several random draws per size
(seeds 0-4) show how much the particular samples matter; "all" is deterministic and
must reproduce the committed baseline (54.7% / 0.581), which is asserted.

Baseline only: the ensemble's roberta member would have to be retrained for every draw
(a GPU job each), and reusing the committed roberta, which has seen all closed training
samples, would leak. So no ensemble curve.

Test noise is separate from draw noise: test has 43 Claude and 45 Gemini texts, one text
is ~2.3 points of recall. Full text only.

  python src/learning_curve.py
Writes results/learning_curve/: metrics.json, learning_curve.png
"""
import json
import os
import sys
from collections import Counter

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(__file__))
from variants import CLOSED, BaselineModel, load_rows, metrics_from_pred  # noqa: E402

OUT = "results/learning_curve"
SIZES = [10, 25, 50, 90]
SEEDS = [0, 1, 2, 3, 4]


def run_one(rows, size, seed):
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    rng = np.random.default_rng(1000 * size + seed)
    used = {}
    sel = [r for r in train if r["label"] not in CLOSED]
    for lab in CLOSED:
        pool = sorted((r for r in train if r["label"] == lab), key=lambda r: r["sample_id"])
        k = min(size, len(pool))
        used[lab] = k
        sel += [pool[i] for i in sorted(rng.choice(len(pool), k, replace=False))]
    M = BaselineModel([r["text"] for r in sel], [r["label"] for r in sel], [r["text"] for r in val], [r["label"] for r in val])
    y = np.array([r["label"] for r in test])
    pred = np.array(M.labels)[M.scores([r["text"] for r in test]).argmax(1)]
    m = metrics_from_pred(y, pred, M.labels)
    m["recall"] = {lab: round(float((pred[y == lab] == lab).mean()), 4) for lab in CLOSED}
    # where the closed texts went
    m["closed_errors_to"] = {lab: dict(Counter(pred[(y == lab) & (pred != lab)])) for lab in CLOSED}
    m["macro_f1_other_classes"] = round(float(np.mean([f for l, f in m["per_class_f1"].items() if l not in CLOSED])), 4)
    return {"size": size, "seed": seed, "train_per_closed_class": used, "C": M.C, **m}


def main():
    rows = load_rows()
    avail = {lab: sum(r["split"] == "train" and r["label"] == lab for r in rows) for lab in CLOSED}
    print("closed train samples available:", avail)
    jobs = [(s, sd) for s in SIZES if s < max(avail.values()) for sd in SEEDS] + [(max(avail.values()), 0)]
    # the "all" point: size >= availability for both -> one deterministic run
    res = Parallel(n_jobs=5, verbose=5)(delayed(run_one)(rows, s, sd) for s, sd in jobs)
    full = [r for r in res if all(r["train_per_closed_class"][l] == avail[l] for l in CLOSED)]
    assert len(full) == 1
    print(f"all-data run: acc {full[0]['accuracy']}, macro-F1 {full[0]['macro_f1']} (committed baseline 0.5467 / 0.581)")
    assert abs(full[0]["accuracy"] - 0.547) < 0.0015 and abs(full[0]["macro_f1"] - 0.581) < 0.0015, "does not reproduce baseline"

    summary = []
    for s in sorted({r["size"] for r in res if r not in full}) + ["all"]:
        runs = full if s == "all" else [r for r in res if r["size"] == s and r not in full]
        agg = lambda f: (round(float(np.mean([f(r) for r in runs])), 4), round(float(np.std([f(r) for r in runs])), 4))  # noqa: E731
        row = {"train_per_closed_class": s if s != "all" else dict(avail), "draws": len(runs),
               "accuracy": agg(lambda r: r["accuracy"]), "macro_f1": agg(lambda r: r["macro_f1"]),
               "macro_f1_other_classes": agg(lambda r: r["macro_f1_other_classes"])}
        for lab in CLOSED:
            row[f"f1_{lab}"] = agg(lambda r, l=lab: r["per_class_f1"][l])
            row[f"recall_{lab}"] = agg(lambda r, l=lab: r["recall"][l])
        summary.append(row)
        print(f"n={str(s):>4}  draws={len(runs)}  acc {row['accuracy'][0]:.3f}±{row['accuracy'][1]:.3f}  "
              f"macro-F1 {row['macro_f1'][0]:.3f}±{row['macro_f1'][1]:.3f}  "
              f"claude F1 {row['f1_claude-sonnet-5.5'][0]:.2f}±{row['f1_claude-sonnet-5.5'][1]:.2f} "
              f"(recall {row['recall_claude-sonnet-5.5'][0]:.2f})  "
              f"gemini F1 {row['f1_gemini-4-hydrogen'][0]:.2f}±{row['f1_gemini-4-hydrogen'][1]:.2f} "
              f"(recall {row['recall_gemini-4-hydrogen'][0]:.2f})  other-10 F1 {row['macro_f1_other_classes'][0]:.3f}")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"available_train": avail, "test_counts": dict(Counter(r["label"] for r in rows if r["split"] == "test")),
                   "summary": summary, "runs": res}, f, indent=1)
    plot(summary, res, avail, os.path.join(OUT, "learning_curve.png"))
    print(f"wrote {OUT}/")


def plot(summary, res, avail, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, sub, grid = "#191919", "#666666", "#efefef"
    series = [("claude-sonnet-5.5", "Claude Sonnet 5.5", "#257de0"), ("gemini-4-hydrogen", "Gemini Hydrogen", "#f47230")]
    xs = [s["train_per_closed_class"] if s["train_per_closed_class"] != dict(avail) else 90 for s in summary]
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    for lab, name, col in series:
        mean = [s[f"f1_{lab}"][0] for s in summary]
        ax.plot(xs, mean, color=col, lw=2, zorder=3)
        ax.plot(xs, mean, "o", color=col, ms=8, mec="#ffffff", mew=2, zorder=4)
        for r in res:  # individual draws
            if r["size"] in xs and not all(r["train_per_closed_class"][l] == avail[l] for l in CLOSED):
                ax.plot(r["size"] + (0.6 if lab == CLOSED[1] else -0.6), r["per_class_f1"][lab], "o", color=col, ms=3.5, alpha=0.35, zorder=2)
        ax.annotate(name, (xs[-1], mean[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=ink, fontsize=9.5)
    other = [s["macro_f1"][0] for s in summary]
    ax.plot(xs, other, color="#8a8a8a", lw=1.5, ls=(0, (4, 3)), zorder=2)
    ax.annotate("all 12 classes, macro-F1", (xs[-1], other[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=sub, fontsize=9)
    ax.set_xticks(xs, [str(x) if x != 90 else "all\n(85 / 90)" for x in xs])
    ax.set_ylim(0, 1.0)
    ax.set_xlim(0, 112)
    ax.set_xlabel("training samples per closed model", color=sub)
    ax.set_ylabel("test F1", color=sub)
    ax.grid(axis="y", color=grid, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=sub, length=0)
    ax.set_title("Baseline learning curve for the closed models (test: 43 Claude, 45 Gemini texts)\n"
                 "line = mean of 5 random draws, dots = single draws", fontsize=10.5, color=ink, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
