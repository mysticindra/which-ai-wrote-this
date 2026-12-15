"""Family tree: do models that are related write alike, as seen by a detector?

No new model is trained. We take what the detectors already say about the test
set and ask who gets mistaken for whom:

  P[i, j] = how often a text written by i is judged to be by j (row-normalised)
  affinity A[i, j] = (P[i, j] + P[j, i]) / 2           (mutual confusion)
  distance d[i, j] = 1 - A[i, j] / max off-diagonal A   (0 = confused the most)

Average-linkage hierarchical clustering on d gives the dendrogram. The
clustering never sees the family labels; they are only used afterwards to check
whether it recovered them.

Two detectors, so the tree does not hinge on one method:
  baseline    hard predictions (confusion matrix from results/baseline/metrics.json)
  fine-tuned  soft predictions (mean probability vector per true class, from
              results/finetune/test_probs.jsonl)

Check against known families (only Qwen and Llama have several members here):
  for every same-family pair, the rank of that pair among all 66 model pairs by
  distance (1 = the closest pair of all), and a permutation test: how often do
  4 random pairs look at least this close on average?

  python src/family_tree.py
Writes results/family_tree/: metrics.json, dendrogram_<method>.png
"""
import json
import os
import sys
from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl  # noqa: E402

OUT = "results/family_tree"
SEED = 0


def family_of(label):
    """Family of each class, from the dataset itself (humans = 'human')."""
    return FAMILY[label]


def distance_matrix(P):
    A = (P + P.T) / 2
    off = A[~np.eye(len(A), dtype=bool)]
    d = 1 - A / off.max()
    np.fill_diagonal(d, 0.0)
    return np.clip(d, 0, 1)


def baseline_P():
    m = json.load(open("results/baseline/metrics.json", encoding="utf-8"))["full"]
    cm = np.array(m["confusion"], dtype=float)
    return m["labels"], cm / cm.sum(axis=1, keepdims=True)


def finetune_P():
    rows = read_jsonl("results/finetune/test_probs.jsonl")
    labels = sorted(rows[0]["probs"])
    P = np.zeros((len(labels), len(labels)))
    for i, lab in enumerate(labels):
        P[i] = np.mean([[r["probs"][l] for l in labels] for r in rows if r["label"] == lab], axis=0)
    return labels, P


def pair_check(labels, d, rng, n_perm=100_000):
    pairs = list(combinations(range(len(labels)), 2))
    dist = np.array([d[i, j] for i, j in pairs])
    rank = {p: int(r) + 1 for r, p in zip(np.argsort(np.argsort(dist)), pairs)}  # 1 = closest
    same = [p for p in pairs if family_of(labels[p[0]]) == family_of(labels[p[1]])]
    obs = float(np.mean([d[i, j] for i, j in same]))
    null = np.array([dist[rng.choice(len(pairs), len(same), replace=False)].mean() for _ in range(n_perm)])
    return {
        "same_family_pairs": [{"pair": [labels[i], labels[j]], "family": family_of(labels[i]),
                               "distance": round(float(d[i, j]), 3), "rank_of_66": rank[(i, j)]}
                              for i, j in same],
        "mean_within_family_distance": round(obs, 3),
        "mean_all_pairs_distance": round(float(dist.mean()), 3),
        "permutation_p": round(float((null <= obs).mean()), 4),
        "n_pairs_total": len(pairs),
    }


def plot(Z, labels, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = {"qwen": "#1b64be", "llama": "#c4501b", "claude": "#6b3fa0", "gemini": "#1a8a5c"}
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
    dendrogram(Z, labels=labels, orientation="left", ax=ax, color_threshold=0, above_threshold_color="#8a8a8a",
               leaf_font_size=10)
    for t in ax.get_ymajorticklabels():
        t.set_color(palette.get(family_of(t.get_text()), "#191919"))
    ax.set_xlabel("distance (0 = confused the most)", color="#666666")
    ax.set_title(title, fontsize=10.5, loc="left", color="#191919")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    global FAMILY
    rows = read_jsonl("results/finetune/test_probs.jsonl")
    FAMILY = {r["label"]: r["family"] for r in rows}
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    results = {}
    for name, (labels, P) in {"baseline": baseline_P(), "finetune": finetune_P()}.items():
        d = distance_matrix(P)
        Z = linkage(squareform(d, checks=False), method="average")
        check = pair_check(labels, d, rng)
        check["cophenetic_corr"] = round(float(cophenet(Z, squareform(d, checks=False))[0]), 3)
        check["labels"] = labels
        check["distance"] = np.round(d, 3).tolist()
        results[name] = check
        plot(Z, labels, f"Family tree from the {name} detector's confusions\n(average linkage; "
             "Qwen blue, Llama orange)", os.path.join(OUT, f"dendrogram_{name}.png"))
        print(f"\n== {name} ==  within-family mean d {check['mean_within_family_distance']} "
              f"vs all pairs {check['mean_all_pairs_distance']}  permutation p = {check['permutation_p']}")
        for p in check["same_family_pairs"]:
            print(f"  {p['family']:6s} {p['pair'][0]:14s} - {p['pair'][1]:14s} d={p['distance']}  rank {p['rank_of_66']}/66")
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"\nwrote {OUT}/")


FAMILY = {}

if __name__ == "__main__":
    main()
