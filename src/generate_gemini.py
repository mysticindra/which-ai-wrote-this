"""Generate answers with Gemini through the FREE tier of the Gemini API.

Setup (free, no billing):
  1. Google AI Studio -> Get API key (do NOT link a billing account; that
     moves the project off the free tier).
  2. export GEMINI_API_KEY=...      (on Kaggle: add it as a Secret)
  3. Check the AI Studio model list / rate-limit page for which models are
     free right now and their requests-per-minute and per-day limits.

Note: free-tier prompts and answers may be used by Google to improve its
products. Fine for these generic prompts; never send anything private.

Resumable and quota-aware: when the daily quota runs out it stops cleanly,
and the next run continues where it stopped.

  python src/generate_gemini.py --model <model-name-from-AI-Studio> --rpm 8
  python src/generate_gemini.py --model <...> --core-only   # only the 150 core prompts
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from common import append_jsonl, now_iso, read_jsonl  # noqa: E402


def error_code(exc):
    for attr in ("code", "status_code"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="exact model name as shown in AI Studio")
    ap.add_argument("--label", default=None, help="dataset label (default: model name)")
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--out-dir", default="data/closed")
    ap.add_argument("--core-only", action="store_true")
    ap.add_argument("--split", choices=["train", "val", "test"], default=None,
                    help="only prompts from this split (e.g. test, for a small app-vs-API check)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rpm", type=float, default=5, help="stay under the model's free requests-per-minute")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-output-tokens", type=int, default=2048,
                    help="generous on purpose: on thinking models, reasoning tokens may count toward this")
    ap.add_argument("--max-retries", type=int, default=6)
    args = ap.parse_args()

    from google import genai
    from google.genai import types

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY first.")
    client = genai.Client(api_key=key)

    label = args.label or args.model
    out_path = os.path.join(args.out_dir, f"{label}__api.jsonl")
    prompts = read_jsonl(args.prompts)
    if args.core_only:
        prompts = [p for p in prompts if p["core"]]
    if args.split:
        prompts = [p for p in prompts if p["split"] == args.split]
    if args.limit:
        prompts = prompts[: args.limit]
    done = {r["prompt_id"] for r in read_jsonl(out_path)}
    todo = [p for p in prompts if p["prompt_id"] not in done]
    print(f"[{label}] {len(done)} done, {len(todo)} to go -> {out_path}")

    gap = 60.0 / args.rpm
    config = types.GenerateContentConfig(
        temperature=args.temperature, top_p=args.top_p, max_output_tokens=args.max_output_tokens
    )
    last = 0.0
    for i, p in enumerate(todo, 1):
        for attempt in range(args.max_retries):
            wait = gap - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            try:
                resp = client.models.generate_content(model=args.model, contents=p["prompt"], config=config)
                break
            except Exception as exc:  # noqa: BLE001
                code, msg = error_code(exc), str(exc)
                if code == 429 and ("per day" in msg.lower() or "PerDay" in msg):
                    print(f"\nDaily free quota used up after {i - 1} new answers. Run again tomorrow to resume.")
                    return
                if code in (429, 500, 503) and attempt < args.max_retries - 1:
                    backoff = min(120, gap * 2 ** (attempt + 1))
                    print(f"  {code} on {p['prompt_id']}, retrying in {backoff:.0f}s")
                    time.sleep(backoff)
                    continue
                print(f"  giving up on {p['prompt_id']}: {msg[:200]}")
                resp = None
                break
        if resp is None:
            continue

        text = (resp.text or "").strip()
        cand = resp.candidates[0] if resp.candidates else None
        usage = resp.usage_metadata
        if not text:
            print(f"  empty answer for {p['prompt_id']} (finish: {getattr(cand, 'finish_reason', None)}), skipped")
            continue
        append_jsonl(out_path, [{
            "sample_id": f"{p['prompt_id']}__{label}__api",
            "prompt_id": p["prompt_id"],
            "split": p["split"],
            "category": p["category"],
            "source": "closed_api",
            "model_label": label,
            "model_requested": args.model,
            "model_version": getattr(resp, "model_version", None),
            "family": "gemini",
            "channel": "api_free_tier",
            "text": text,
            "finish_reason": str(getattr(cand, "finish_reason", "")),
            "n_tokens": getattr(usage, "candidates_token_count", None),
            "thinking_tokens": getattr(usage, "thoughts_token_count", None),
            "temperature": args.temperature,
            "top_p": args.top_p,
            "created_at": now_iso(),
        }])
        if i % 10 == 0 or i == len(todo):
            print(f"[{label}] {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
