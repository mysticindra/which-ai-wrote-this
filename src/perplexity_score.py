"""Perplexity fingerprint, step 1 (GPU): score every val/test text under every open model.

For each open model M in configs/open_models.yaml and each text x we compute the
negative log-likelihood of x under M, with no prompt and no chat template (just a
start-of-text token, then the text), since the demo will only ever see the text.
Per text we store (sum of NLL in nats, number of tokens) for the full text and for
its first 25/50/100/150 words, cut at word boundaries with the tokenizer's
character offsets. A causal LM scores a prefix exactly as it would score the
truncated text, so no extra forward passes are needed. The analysis
(perplexity_fingerprint.py) runs on CPU from these files.

Choices worth knowing
  * only val and test are scored (calibration and the unknown-author threshold are
    fitted on val; nothing here trains on anything), ~3,000 texts per model.
  * "full" = at most the first 400 words (99.5% of texts are shorter; the rest are
    cut at 400 words, identically for every model).
  * fp16 on GPU (T4 has no bf16); models bigger than one T4 are split across both
    GPUs with device_map="auto". On CPU, float32 (for tests).
  * resumable: a model whose scores file exists is skipped; the HF cache is wiped
    between models (see run_all_open.wipe_hf_cache).

  python src/perplexity_score.py                        # all enabled models
  python src/perplexity_score.py --only qwen2.5-3b      # one model
  python src/perplexity_score.py --limit 60 --config /tmp/tiny.yaml   # smoke test

Writes results/perplexity/scores/<label>.jsonl:
  {"sample_id", "conds": {"full": [nll_sum, n_tokens], "25": [...], ...}, "cut": bool}
"""
import argparse
import gc
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl  # noqa: E402

MIN_CLASS = 100
LENGTHS = [25, 50, 100, 150]
MAX_WORDS = 400
MAX_TOKENS = 1024
TOKEN_BUDGET = 4096  # tokens per forward pass (padded), bounds logits memory


def word_ends(text):
    return [m.end() for m in re.finditer(r"\S+", text)]


def start_token(tok):
    """BOS if the tokenizer has one, else <|endoftext|> if it exists, else EOS."""
    if tok.bos_token_id is not None:
        return tok.bos_token_id
    vocab = tok.get_vocab()
    if "<|endoftext|>" in vocab:
        return vocab["<|endoftext|>"]
    return tok.eos_token_id


def prepare(tok, text):
    """Token ids + char end offsets for the (<= MAX_WORDS words) text, and where each
    word-count condition ends in tokens."""
    ends = word_ends(text)
    cut = len(ends) > MAX_WORDS
    if cut:
        text = text[:ends[MAX_WORDS - 1]]
        ends = ends[:MAX_WORDS]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=MAX_TOKENS)
    tok_ends = np.maximum.accumulate(np.array([o[1] for o in enc["offset_mapping"]] or [0]))
    cond_len = {"full": len(enc["input_ids"])}
    for n in LENGTHS:
        if len(ends) >= n:
            cond_len[str(n)] = int(np.searchsorted(tok_ends, ends[n - 1], side="right"))
    return enc["input_ids"], cond_len, cut


@torch.no_grad()
def token_nll(model, start_id, id_lists, device):
    """Per-token NLL arrays (nats) for each id list, batched by length."""
    order = np.argsort([len(x) for x in id_lists])
    out = [None] * len(id_lists)
    i = 0
    while i < len(order):
        L = len(id_lists[order[i]]) + 1
        j = i
        while j < len(order) and (j - i + 1) * (len(id_lists[order[j]]) + 1) <= TOKEN_BUDGET:
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        width = max(len(id_lists[k]) for k in idx) + 1
        ids = torch.zeros((len(idx), width), dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, k in enumerate(idx):
            seq = [start_id] + list(id_lists[k])
            ids[r, :len(seq)] = torch.tensor(seq)
            mask[r, :len(seq)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        for r, k in enumerate(idx):
            n = len(id_lists[k])
            if n == 0:
                out[k] = np.zeros(0, dtype=np.float32)
                continue
            lp = torch.log_softmax(logits[r, :n].float(), dim=-1)
            tgt = torch.tensor(id_lists[k], device=lp.device)
            out[k] = (-lp.gather(1, tgt[:, None])[:, 0]).cpu().numpy()
        del logits
        i = j
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/open_models.yaml")
    ap.add_argument("--data", default="data/clean/dataset.jsonl")
    ap.add_argument("--out-dir", default="results/perplexity/scores")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="texts per split (smoke test)")
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    models = yaml.safe_load(open(args.config, encoding="utf-8"))["models"]
    models = [m for m in models if (m["label"] in args.only if args.only else m.get("enabled", True))]
    rows = [r for r in read_jsonl(args.data) if "web_search" not in r["flags"]]
    counts = Counter(r["label"] for r in rows)
    rows = [r for r in rows if counts[r["label"]] >= MIN_CLASS and r["split"] in args.splits]
    if args.limit:  # evenly spaced, so every class shows up
        part = lambda s: [x for x in rows if x["split"] == s]  # noqa: E731
        rows = [r for s in args.splits for r in part(s)[::max(1, len(part(s)) // args.limit)]]
    print(f"{len(rows)} texts ({', '.join(args.splits)}); models: {[m['label'] for m in models]}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    cuda = torch.cuda.is_available()
    token = os.environ.get("HF_TOKEN") or None

    for m in models:
        path = os.path.join(args.out_dir, f"{m['label']}.jsonl")
        if os.path.exists(path):
            print(f"[skip] {m['label']}: {path} exists", flush=True)
            continue
        t0 = time.time()
        try:
            tok = AutoTokenizer.from_pretrained(m["hf_id"], token=token)
            kw = dict(torch_dtype=torch.float16, device_map="auto") if cuda else dict(torch_dtype=torch.float32)
            model = AutoModelForCausalLM.from_pretrained(m["hf_id"], token=token, **kw).eval()
            if not cuda:
                model.to("cpu")
            device = next(model.parameters()).device
            start_id = start_token(tok)
            prepared = [prepare(tok, r["text"]) for r in rows]
            nll = token_nll(model, start_id, [p[0] for p in prepared], device)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                for r, (ids, cond_len, cut), v in zip(rows, prepared, nll):
                    conds = {c: [round(float(v[:n].sum()), 3), int(n)] for c, n in cond_len.items()}
                    f.write(json.dumps({"sample_id": r["sample_id"], "conds": conds, "cut": cut}) + "\n")
            os.replace(tmp, path)
            full = [sum(c["conds"]["full"][0] for c in map(json.loads, open(path, encoding="utf-8"))),
                    sum(c["conds"]["full"][1] for c in map(json.loads, open(path, encoding="utf-8")))]
            print(f"[done] {m['label']}: {len(rows)} texts, mean NLL/token {full[0] / full[1]:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # keep going: one gated/oversized model must not stop the rest
            print(f"[FAIL] {m['label']}: {type(e).__name__}: {e}", flush=True)
        finally:
            model = None  # noqa: F841
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
            if not args.keep_cache and cuda:
                from run_all_open import wipe_hf_cache
                wipe_hf_cache()


if __name__ == "__main__":
    main()
