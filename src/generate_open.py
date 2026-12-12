"""Generate answers to the shared prompt set with ONE open model.

Run one model per process (run_all_open.py does this for you): vLLM does not
reliably free GPU memory inside a process, so a fresh process per model is the
safe way to go through ten models in one Kaggle session.

Resumable: prompts already answered in the output file are skipped, so a
crashed or timed-out run just picks up where it stopped.

Backends
  vllm  fast batched generation (default). Needs a GPU with compute capability
        >= 7.0, so on Kaggle pick "GPU T4 x2", NOT P100.
  hf    plain transformers generate(). Slower, but works anywhere vLLM breaks.
  echo  no model at all; writes fake text. Only for testing the pipeline.

Example
  python src/generate_open.py --label qwen2.5-3b --limit 20
"""
import argparse
import os
import re
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(__file__))
from common import append_jsonl, now_iso, read_jsonl, stable_hash  # noqa: E402

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def load_model_cfg(config_path, label):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for m in cfg["models"]:
        if m["label"] == label:
            return m
    raise SystemExit(f"label '{label}' not found in {config_path}")


def build_inputs(tokenizer, prompts):
    """Apply each model's own chat template, with no system prompt.
    enable_thinking=False switches off Qwen3-style reasoning; templates that
    don't use the variable simply ignore it. We tokenise with
    add_special_tokens=False because the template already contains BOS;
    adding it again would give some models a double BOS."""
    texts, ids = [], []
    for p in prompts:
        messages = [{"role": "user", "content": p["prompt"]}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        texts.append(text)
        ids.append(tokenizer(text, add_special_tokens=False)["input_ids"])
    return texts, ids


def clean_output(text):
    had_think = "<think>" in text
    text = THINK_RE.sub("", text).strip()
    return text, had_think


def per_prompt_seed(base_seed, prompt_id):
    return (base_seed * 1_000_003 + int(stable_hash(prompt_id, 8), 16)) % (2**31 - 1)


# ---------------------------------------------------------------- backends
class VLLMBackend:
    def __init__(self, hf_id, args):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.tok = AutoTokenizer.from_pretrained(hf_id)
        kwargs = dict(
            model=hf_id,
            tensor_parallel_size=args.tp,
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_mem,
            seed=args.seed,
            trust_remote_code=args.trust_remote_code,
            enforce_eager=args.enforce_eager,
        )
        if args.max_num_seqs:
            kwargs["max_num_seqs"] = args.max_num_seqs
        if args.text_only:
            # Multimodal models (e.g. Gemma 3): don't reserve memory for images.
            kwargs["limit_mm_per_prompt"] = {"image": 0}
        self.llm = LLM(**kwargs)

    def generate(self, prompts, args):
        from vllm import SamplingParams

        _, ids = build_inputs(self.tok, prompts)
        params = [
            SamplingParams(
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                seed=per_prompt_seed(args.seed, p["prompt_id"]),
            )
            for p in prompts
        ]
        outs = self.llm.generate([{"prompt_token_ids": i} for i in ids], params, use_tqdm=True)
        results = []
        for o in outs:
            c = o.outputs[0]
            results.append({"text": c.text, "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids)})
        return results


class HFBackend:
    def __init__(self, hf_id, args):
        import torch
        import transformers
        from packaging.version import Version
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        # transformers renamed torch_dtype -> dtype in 4.56
        dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
        self.tok = AutoTokenizer.from_pretrained(hf_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, device_map="auto", trust_remote_code=args.trust_remote_code, **{dtype_kw: dtype}
        )
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}

    def generate(self, prompts, args):
        torch = self.torch
        texts, _ = build_inputs(self.tok, prompts)
        results = []
        for start in range(0, len(texts), args.batch_size):
            batch_texts = texts[start : start + args.batch_size]
            batch_prompts = prompts[start : start + args.batch_size]
            # One seed per batch keeps runs reproducible on the HF path.
            torch.manual_seed(per_prompt_seed(args.seed, batch_prompts[0]["prompt_id"]))
            enc = self.tok(batch_texts, add_special_tokens=False, padding=True, return_tensors="pt").to(
                self.model.device
            )
            with torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_tokens,
                    pad_token_id=self.tok.pad_token_id,
                )
            new = gen[:, enc["input_ids"].shape[1] :].tolist()
            for seq in new:
                n, stopped = len(seq), False
                for k, t in enumerate(seq):
                    if t in self.eos_ids:
                        n, stopped = k, True
                        break
                text = self.tok.decode(seq[:n], skip_special_tokens=True)
                results.append({"text": text, "finish_reason": "stop" if stopped else "length", "n_tokens": n})
            print(f"  hf batch {start // args.batch_size + 1}: {len(results)}/{len(texts)}", flush=True)
        return results


class EchoBackend:
    """Testing only: no model, no GPU, no downloads."""

    def __init__(self, hf_id, args):
        self.hf_id = hf_id

    def generate(self, prompts, args):
        return [
            {"text": f"[echo:{self.hf_id}] {p['instruction'][::-1]}", "finish_reason": "stop", "n_tokens": 7}
            for p in prompts
        ]


BACKENDS = {"vllm": VLLMBackend, "hf": HFBackend, "echo": EchoBackend}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="model label from the config")
    ap.add_argument("--config", default="configs/open_models.yaml")
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--out-dir", default="data/open")
    ap.add_argument("--backend", choices=BACKENDS, default="vllm")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (smoke tests)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=450)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=250, help="prompts per write to disk")
    ap.add_argument("--tp", type=int, default=2, help="tensor parallel GPUs (2 on Kaggle T4 x2)")
    ap.add_argument("--dtype", default="float16", help="T4 has no bfloat16: keep float16")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="vLLM: max sequences processed at once (lower = less GPU memory)")
    ap.add_argument("--enforce-eager", action="store_true", help="vLLM: skip CUDA graphs (saves memory)")
    ap.add_argument("--text-only", action="store_true", help="vLLM: multimodal model, disable image inputs")
    ap.add_argument("--batch-size", type=int, default=16, help="hf backend only")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    m = load_model_cfg(args.config, args.label)
    prompts = read_jsonl(args.prompts)
    if args.limit:
        prompts = prompts[: args.limit]

    out_path = os.path.join(args.out_dir, f"{m['label']}.jsonl")
    done = {r["prompt_id"] for r in read_jsonl(out_path)}
    todo = [p for p in prompts if p["prompt_id"] not in done]
    print(f"[{m['label']}] {len(done)} already done, {len(todo)} to generate -> {out_path}", flush=True)
    if not todo:
        return

    t0 = time.time()
    backend = BACKENDS[args.backend](m["hf_id"], args)
    print(f"[{m['label']}] model loaded in {time.time() - t0:.0f}s", flush=True)

    total_tokens = 0
    t1 = time.time()
    for start in range(0, len(todo), args.chunk):
        chunk = todo[start : start + args.chunk]
        outs = backend.generate(chunk, args)
        rows = []
        for p, o in zip(chunk, outs):
            text, had_think = clean_output(o["text"])
            total_tokens += o["n_tokens"]
            rows.append({
                "sample_id": f"{p['prompt_id']}__{m['label']}",
                "prompt_id": p["prompt_id"],
                "split": p["split"],
                "category": p["category"],
                "source": "open",
                "model_label": m["label"],
                "hf_id": m["hf_id"],
                "family": m["family"],
                "size_b": m["size_b"],
                "text": text,
                "finish_reason": o["finish_reason"],
                "n_tokens": o["n_tokens"],
                "had_think_block": had_think,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
                "backend": args.backend,
                "created_at": now_iso(),
            })
        append_jsonl(out_path, rows)
        print(f"[{m['label']}] saved {start + len(chunk)}/{len(todo)}", flush=True)

    dt = time.time() - t1
    print(f"[{m['label']}] done: {len(todo)} answers, {total_tokens} tokens, "
          f"{dt:.0f}s ({total_tokens / max(dt, 1e-9):.0f} tok/s)", flush=True)


if __name__ == "__main__":
    main()
