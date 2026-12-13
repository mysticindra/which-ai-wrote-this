"""Neural detective: fine-tune a pretrained text encoder to name the author.

A plain PyTorch training loop (no Trainer), so every step is visible:
tokenise -> encoder -> classification head -> weighted cross-entropy.

Same data and splits as the baseline (data/clean/dataset.jsonl, masked text,
web-search answers left out, classes with >= 100 samples), so the two are
directly comparable.

Choices
  model        roberta-base by default (robust on T4 in fp16). Try
               --model microsoft/deberta-v3-base for a stronger, slower one.
  class weights the closed models have ~90 training answers vs ~710 for the
               rest, so the loss weights each class by inverse frequency.
  length aug   half the training texts are cut to a random length (25 words
               and up), so the model also learns to judge short snippets.
  selection    best epoch by validation macro-F1; test is scored once.

Evaluation mirrors the baseline: full text, then the first 25/50/100/150
words (only samples at least that long).

  python src/finetune_classifier.py                     # on a GPU (Kaggle T4 x2)
  python src/finetune_classifier.py --limit 200 --epochs 1 --device cpu  # smoke test

Writes results/finetune/: metrics.json, confusion_full.png,
test_probs.jsonl (per-sample probabilities, for the family tree), model/ (weights).
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl  # noqa: E402

MIN_CLASS = 100
LENGTHS = [25, 50, 100, 150]


def first_words(text, n):
    return " ".join(text.split()[:n])


class TextSet(Dataset):
    def __init__(self, rows, label2id, augment=False, n_words=None, seed=0):
        self.rows, self.label2id, self.augment, self.n_words = rows, label2id, augment, n_words
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        text = r["text"]
        if self.n_words:
            text = first_words(text, self.n_words)
        elif self.augment and self.rng.random() < 0.5:
            words = text.split()
            if len(words) > 25:
                text = " ".join(words[: self.rng.randint(25, len(words))])
        return text, self.label2id[r["label"]]


def make_collate(tokenizer, max_len):
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc
    return collate


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    all_probs, all_labels = [], []
    for batch in loader:
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(**batch).logits
        all_probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def scores(probs, labels, n_classes):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    pred = probs.argmax(1)
    return {
        "accuracy": round(float(accuracy_score(labels, pred)), 4),
        "macro_f1": round(float(f1_score(labels, pred, average="macro", labels=list(range(n_classes)))), 4),
        "per_class_f1": [round(float(x), 4) for x in f1_score(labels, pred, average=None, labels=list(range(n_classes)))],
        "confusion": confusion_matrix(labels, pred, labels=list(range(n_classes))).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/clean/dataset.jsonl")
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--out", default="results/finetune")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16, help="total batch (split across GPUs)")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--limit", type=int, default=None, help="cap rows per split (smoke tests)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-save-model", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"

    rows = [r for r in read_jsonl(args.data) if "web_search" not in r["flags"]]
    counts = Counter(r["label"] for r in rows)
    rows = [r for r in rows if counts[r["label"]] >= MIN_CLASS]
    labels = sorted({r["label"] for r in rows})
    label2id = {lab: i for i, lab in enumerate(labels)}
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if args.limit:
        rng = random.Random(args.seed)
        split = {s: rng.sample(v, min(args.limit, len(v))) for s, v in split.items()}
    print(f"device {device} x{torch.cuda.device_count() if amp else 1} | classes {len(labels)} | "
          + " ".join(f"{s}={len(v)}" for s, v in split.items()), flush=True)

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label2id,
        ignore_mismatched_sizes=True)  # fresh head even if the checkpoint has one
    model.to(device)
    core = model
    if amp and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    collate = make_collate(tok, args.max_len)
    train_dl = DataLoader(TextSet(split["train"], label2id, augment=True, seed=args.seed),
                          batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=2)
    eval_dl = lambda rs, n=None: DataLoader(TextSet(rs, label2id, n_words=n), batch_size=args.batch_size * 2,  # noqa: E731
                                            shuffle=False, collate_fn=collate, num_workers=2)

    # Inverse-frequency class weights, normalised to mean 1.
    tc = Counter(label2id[r["label"]] for r in split["train"])
    w = torch.tensor([len(split["train"]) / (len(labels) * max(tc[i], 1)) for i in range(len(labels))], dtype=torch.float)
    w = w / w.mean()
    loss_fn = nn.CrossEntropyLoss(weight=w.to(device))

    opt = torch.optim.AdamW(core.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(train_dl)
    warm = max(1, int(args.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best = (-1.0, None, -1)
    history = []
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for i, batch in enumerate(train_dl, 1):
            y = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running += loss.item()
            if i % 50 == 0 or i == len(train_dl):
                print(f"  epoch {epoch} step {i}/{len(train_dl)} loss {running / i:.4f} "
                      f"({(time.time() - t0) / i:.2f}s/step)", flush=True)
        probs, y_val = predict(model, eval_dl(split["val"]), device, amp)
        val = scores(probs, y_val, len(labels))
        history.append({"epoch": epoch, "train_loss": round(running / len(train_dl), 4),
                        "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        print(f"epoch {epoch}: val acc {val['accuracy']:.3f}, macro-F1 {val['macro_f1']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if val["macro_f1"] > best[0]:
            best = (val["macro_f1"], {k: v.detach().cpu().clone() for k, v in core.state_dict().items()}, epoch)

    core.load_state_dict(best[1])
    print(f"best epoch {best[2]} (val macro-F1 {best[0]:.3f}); scoring test", flush=True)

    os.makedirs(args.out, exist_ok=True)
    probs, y_test = predict(model, eval_dl(split["test"]), device, amp)
    full = scores(probs, y_test, len(labels))
    full.update({"n_words": None, "labels": labels, "n_test": int(len(y_test)), "chance": round(1 / len(labels), 4)})
    full["per_class_f1"] = dict(zip(labels, full["per_class_f1"]))
    print(f"TEST full text: acc {full['accuracy']:.3f}, macro-F1 {full['macro_f1']:.3f}", flush=True)

    with open(os.path.join(args.out, "test_probs.jsonl"), "w", encoding="utf-8") as f:
        for r, p in zip(split["test"], probs):
            f.write(json.dumps({"sample_id": r["sample_id"], "label": r["label"], "family": r["family"],
                                "probs": {lab: round(float(x), 5) for lab, x in zip(labels, p)}}) + "\n")

    curve = []
    for n in LENGTHS:
        rs = [r for r in split["test"] if r["n_words"] >= n]
        if not rs:
            continue
        p, y = predict(model, eval_dl(rs, n), device, amp)
        m = scores(p, y, len(labels))
        curve.append({"n_words": n, "n_test": len(rs), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
        print(f"TEST first {n:3d} words: acc {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f} (n={len(rs)})", flush=True)

    results = {"model": args.model, "epochs": args.epochs, "best_epoch": best[2], "lr": args.lr,
               "batch_size": args.batch_size, "max_len": args.max_len, "history": history,
               "full": full, "length_curve": curve}
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)

    from baseline_ngram import plot_confusion

    plot_confusion(full, os.path.join(args.out, "confusion_full.png"), method=f"Fine-tuned {args.model.split('/')[-1]}")
    if not args.no_save_model:
        core.save_pretrained(os.path.join(args.out, "model"))
        tok.save_pretrained(os.path.join(args.out, "model"))
    print(f"wrote {args.out}/metrics.json, confusion_full.png, test_probs.jsonl"
          + ("" if args.no_save_model else ", model/"), flush=True)


if __name__ == "__main__":
    main()
