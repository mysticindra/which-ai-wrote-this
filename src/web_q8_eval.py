"""What the in-browser model scores: the ensemble with the int8-quantised roberta (the ONNX file the static page runs).

The browser runs roberta as an int8 ONNX model (125 MB instead of 499 MB). This measures what that costs, on the
full test split, with the SAME ensemble parameters (a, T, w chosen on val with the fp32 model; nothing re-chosen).
Needs: demo/artifacts (build_demo.py), the fp32 model dir (for its tokenizer and the label order), the int8 file
from `torch.onnx.export` + `onnxruntime.quantization.quantize_dynamic(weight_type=QInt8)`.
The ~22 min of CPU inference is cached in results/demo/q8_test_probs.npy; with the cache the script takes seconds.

  python src/web_q8_eval.py --model-dir path/to/roberta --onnx path/to/model_quantized.onnx
Writes results/demo/web_pipeline_check.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "demo"))
from detector import Detector  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from textvariants import load_rows  # noqa: E402

CACHE = "results/demo/q8_test_probs.npy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--onnx", default=None)
    args = ap.parse_args()
    D = Detector("demo/artifacts", roberta=args.model_dir)
    rows = [r for r in load_rows() if r["split"] == "test"]
    texts = [r["text"] for r in rows]
    if os.path.exists(CACHE):
        P = np.load(CACHE)
        assert P.shape == (len(rows), len(D.labels))
    else:
        import onnxruntime as ort
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_dir)
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
        order = np.argsort([len(t) for t in texts])
        P = np.zeros((len(texts), len(D.labels)))
        t0 = time.time()
        for s in range(0, len(texts), 16):
            idx = order[s:s + 16]
            enc = tok([texts[i] for i in idx], truncation=True, max_length=512, padding=True, return_tensors="np")
            lg = sess.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64),
                                       "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
            e = np.exp(lg - lg.max(1, keepdims=True))
            P[idx] = e / e.sum(1, keepdims=True)
        print("int8 inference", round(time.time() - t0), "s")
        np.save(CACHE, P)
    ft = {}
    for l in open("results/finetune/probs_by_condition.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["split"] == "test" and r["n_words"] is None:
            ft[r["sample_id"]] = r["probs"]
    F = np.array([[ft[r["sample_id"]][l] for l in D.labels] for r in rows])
    y = np.array([D.labels.index(r["label"]) for r in rows])
    sc = D.baseline_scores(texts)
    out = {"n_test": len(rows)}
    for name, p in (("fp32", F), ("int8", P)):
        ens = D.combine(sc, p)[0]
        out[name] = {"roberta_alone_accuracy": round(float((p.argmax(1) == y).mean()), 4),
                     "ensemble_accuracy": round(float((ens.argmax(1) == y).mean()), 4),
                     "ensemble_macro_f1": round(float(f1_score(y, ens.argmax(1), average="macro")), 4)}
    e32, e8 = D.combine(sc, F)[0], D.combine(sc, P)[0]
    out["roberta_argmax_agreement"] = round(float((P.argmax(1) == F.argmax(1)).mean()), 4)
    out["ensemble_argmax_agreement"] = round(float((e32.argmax(1) == e8.argmax(1)).mean()), 4)
    out["max_abs_prob_diff_roberta"] = round(float(np.abs(P - F).max()), 4)
    out["mean_abs_prob_diff_roberta"] = round(float(np.abs(P - F).mean()), 4)
    json.dump(out, open("results/demo/web_pipeline_check.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
