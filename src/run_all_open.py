"""Run generate_open.py for every model in the config, one process each.

A model that fails (gated licence not accepted, out of memory, ...) is logged
and skipped; the rest still run. Re-running the script resumes everything.

  python src/run_all_open.py                       # all models
  python src/run_all_open.py --only qwen2.5-3b mistral-7b
  python src/run_all_open.py --limit 20            # smoke test
  python src/run_all_open.py -- --temperature 1.0  # extra args after --
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import yaml


def wipe_hf_cache():
    """Delete ALL downloaded model files: the hub cache and the Xet cache.

    We only ever need one model on disk at a time, and huggingface_hub 2.x
    spreads a download over more than one folder, so wiping per model folder
    left gigabytes behind. Wiping everything is simple and certain."""
    from huggingface_hub import constants

    shutil.rmtree(constants.HF_HUB_CACHE, ignore_errors=True)
    shutil.rmtree(getattr(constants, "HF_XET_CACHE", None) or os.path.join(constants.HF_HOME, "xet"),
                  ignore_errors=True)


def cache_gb():
    """Size of what's still in the Hugging Face cache (should be ~0 between
    models). Measured directly because disk_usage() on Kaggle reports the
    whole host, not the session's ~57 GB quota."""
    from huggingface_hub import constants

    total = 0
    for root, _, files in os.walk(constants.HF_HOME):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/open_models.yaml")
    ap.add_argument("--only", nargs="*", default=None, help="labels to run")
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default="data/open")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--keep-cache", action="store_true", help="don't delete model weights after each run")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="passed through to generate_open.py (after --)")
    args = ap.parse_args()
    extra = [a for a in args.extra if a != "--"]

    with open(args.config, encoding="utf-8") as f:
        models = yaml.safe_load(f)["models"]
    if not args.only:
        models = [m for m in models if m.get("enabled", True)]
    if args.only:
        unknown = set(args.only) - {m["label"] for m in models}
        if unknown:
            raise SystemExit(f"unknown labels: {sorted(unknown)}")
        models = [m for m in models if m["label"] in args.only]

    os.makedirs(args.log_dir, exist_ok=True)
    if not args.keep_cache and args.backend != "echo":
        wipe_hf_cache()  # leftovers from earlier runs
    print(f"HF cache at start: {cache_gb():.1f} GB", flush=True)
    gen = os.path.join(os.path.dirname(__file__), "generate_open.py")
    status = {}
    for m in models:
        cmd = [sys.executable, gen, "--label", m["label"], "--config", args.config,
               "--backend", args.backend, "--out-dir", args.out_dir]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if m.get("dtype"):
            cmd += ["--dtype", m["dtype"]]
        # Per-model vLLM settings from the config (e.g. to fit Gemma on T4s).
        for key in ("max_num_seqs", "max_model_len", "gpu_mem"):
            if m.get(key) is not None:
                cmd += ["--" + key.replace("_", "-"), str(m[key])]
        for flag in ("enforce_eager", "text_only"):
            if m.get(flag):
                cmd += ["--" + flag.replace("_", "-")]
        if m.get("trust_remote_code"):
            cmd += ["--trust-remote-code"]
        cmd += extra

        log_path = os.path.join(args.log_dir, f"{m['label']}.log")
        print(f"\n=== {m['label']} ({m['hf_id']}) ===", flush=True)
        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                # Echo our own progress lines; full vLLM chatter stays in the log.
                if line.startswith("[") or "Error" in line or "error" in line:
                    print("  " + line.rstrip(), flush=True)
            proc.wait()
        ok = proc.returncode == 0
        status[m["label"]] = "ok" if ok else f"FAILED (see {log_path})"
        print(f"  -> {status[m['label']]} in {(time.time() - t0) / 60:.1f} min", flush=True)

        if not args.keep_cache and args.backend != "echo":
            wipe_hf_cache()
        print(f"  HF cache left: {cache_gb():.1f} GB (should be ~0)", flush=True)

    print("\n=== summary ===")
    for k, v in status.items():
        print(f"  {k:16s} {v}")


if __name__ == "__main__":
    main()
