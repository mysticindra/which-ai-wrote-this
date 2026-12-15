# CLAUDE.md: project handoff for Claude Code

## What this is
"Which AI wrote this?": given a text, identify which LLM (or a human) wrote it,
explain the tells, and build a "family tree" of models from writing style alone.
Owner: Amogh (B.Tech AI/ML student). It's his flagship portfolio project, so
every result must be honest, reproducible and explainable in an interview.
Write any reflections or write-ups in first person from his perspective.

## Hard constraints
- **Zero budget.** No paid APIs. GPUs = Kaggle free tier (T4 x2, ~30 GPU-h/week).
- **No more manual chat-app collection.** He did two full rounds and won't do more.
  Don't propose collecting new closed-model data.
- **Never automate chat websites** (Claude.ai, Gemini app, ChatGPT): breaks their ToS.
- The Gemini API free tier is 20 requests/day for Gemini 4 Hydrogen (too small to matter).

## Data (all in the repo)
- `data/prompts.jsonl`: 1,000 Dolly-15k prompts, 4 open-ended categories x 250.
  Prompt-level splits 70/15/15 (`common.split_for`). `core` = 150 prompts used for
  chat apps, weighted 90 train / 15 val / 45 test.
- `data/human.jsonl`: Dolly human answers (the "human" class).
- `data/open/*.jsonl`: 9 open models x 1,000 (vLLM on Kaggle): qwen2.5-7b, qwen2.5-3b,
  qwen3-8b, llama3.1-8b, llama3.2-3b, mistral-7b, phi4-mini, olmo2-7b, smollm2-1.7b.
- `data/closed/claude-sonnet-5.5__app.jsonl`: Claude.ai, Sonnet 5.5, 150 core (one
  dropped for leaked context; 8 flagged web_search).
- `data/closed/gemini-4-hydrogen__app.jsonl`: Gemini app, Hydrogen, 150 core.
- `data/excluded/gemma3-4b.jsonl`: Gemma 3 dropped (fp16 refused by vLLM, fp32 exceeds
  T4 shared memory, transformers fallback too slow). Disabled in the config.
- `data/clean/dataset.jsonl`: built by `src/clean.py`. Use the field `text` (location
  and date words masked to [LOC]/[DATE] in EVERY source), not `text_raw`.
  Flags: web_search, location_leak, date_leak, truncated, short.

## Pipeline
| Step | Script | Where |
|---|---|---|
| prompts + human | `src/build_prompts.py` | anywhere (downloads Dolly via hf_hub_download) |
| open models | `src/run_all_open.py` -> `src/generate_open.py` | Kaggle GPU (`notebooks/day1_kaggle_generate.ipynb`) |
| Gemini API | `src/generate_gemini.py` | anywhere |
| chat apps | `collector/collector.html` | his browser (done, don't reuse) |
| clean/merge | `src/clean.py` | CPU |
| health check | `src/inspect_data.py` | CPU |
| baseline | `src/baseline_ngram.py` | CPU, ~5 min |
| fine-tune | `src/finetune_classifier.py` | Kaggle GPU (`notebooks/day3_kaggle_finetune.ipynb`) |

Evaluation protocol (keep identical across methods): exclude web_search rows, keep
classes with >= 100 samples, choose hyperparameters on val, score test once, report
full text + first 25/50/100/150 words (only samples at least that long),
accuracy + macro-F1 + per-class F1 + row-normalised confusion matrix.

## Results so far
- Baseline (char 2-5 + word 1-2 TF-IDF, LinearSVC), 12 classes: **54.7% acc,
  macro-F1 0.58, chance 8%**. Length curve ~31% @25 words -> ~42% @100.
  Claude Sonnet F1 0.94, Gemini Hydrogen 0.85, human 0.77-0.93 range.
  Same-family pairs confuse most (Llama 3.1 vs 3.2, Qwen2.5 3B vs 7B), which is early
  evidence for the family-tree idea. Claude and Gemini are never confused with each other.
- Fine-tune (roberta-base, 4 epochs, batch 16, run on Kaggle T4 x2 via the CLI): **49.7% acc,
  macro-F1 0.54**, i.e. it did NOT beat the baseline (54.7% / 0.58). Length curve 28.6% @25 ->
  39.1% @100 -> 42.6% @150 words (baseline 30.8 / 42.1 / 47.9). Better than baseline on Gemini
  (F1 0.95), human (0.87), Llama 3.2 (0.52); much worse on OLMo2 (0.14), Phi-4 mini (0.21),
  Qwen2.5-3B (0.32). Val macro-F1 was still rising at epoch 4 (0.455, 0.525, 0.507, 0.551), so it
  is probably undertrained; untried: more epochs, deberta-v3-base. Results in `results/finetune/`
  (metrics.json, confusion_full.png, test_probs.jsonl); the model (432 MB) stays out of git.
- Family tree (`src/family_tree.py`, CPU, results in `results/family_tree/`): distance = 1 -
  mutual confusion, average linkage, from the baseline (hard) and fine-tune (soft) detectors.
  Llama 3.1 8B / 3.2 3B are the closest pair of all 66 under both; Qwen2.5 3B / 7B rank 3rd
  (baseline) and 6th (fine-tune). But Qwen3-8B does NOT join the Qwen2.5 models (rank 28-41/66), so
  "family" here means same generation/training recipe, not same vendor. Within-family distance is
  below random pairs (0.61 vs 0.87 baseline, 0.63 vs 0.88 fine-tune; permutation p about 0.01, but
  the 4 pairs are not independent, so treat p as indicative). Phi-4 mini + OLMo2 pair up under both
  detectors (no known family link: unexplained, worth a look). Only Qwen and Llama have several
  members, so this is thin evidence; the Llama d=0 is partly the normalisation (max affinity = 0).
  Claude is the outlier at the root of the baseline tree.

## Next steps (in order)
1. (Done) Day 3 run. Optional: retry with more epochs / deberta-v3-base to see if it beats the baseline.
2. (Done, first pass) Family tree. Possible extras: perplexity-based distances (step 3) as an
   independent view; bootstrap the test set to put error bars on the pair ranks.
3. Perplexity fingerprint (open models only): score each test text under each open
   model and predict the author as the lowest-perplexity model. Kaggle GPU.
4. Learning curve for the closed models: accuracy vs 10/25/50/90 training samples.
5. Robustness: masked vs raw text, markdown stripped, location/date leak ablation.
6. Demo: Hugging Face Space (paste text -> probabilities + highlighted tells).
7. Write-up/README in first person; resume bullet with real numbers.

## Gotchas learned the hard way
- Kaggle: pick **GPU T4 x2**, never P100 (vLLM unsupported). Committed runs can sit in
  the queue for hours; interactive sessions start fast but their files vanish when the
  session stops, so always zip and download first.
- Install with one `pip install -r requirements.txt` (`datasets` pins huggingface_hub<2,
  which breaks vLLM, so it's deliberately not used).
- huggingface_hub 2.x keeps a second copy of downloads in the Xet cache; wipe both
  caches between models (`run_all_open.wipe_hf_cache`). `shutil.disk_usage` on Kaggle
  reports the host, not the ~57 GB session quota.
- T4 has no bf16; Gemma 3 refuses fp16.
- Chat apps leak location and date even in incognito; masking handles it. Claude.ai
  sometimes web-searches; flagged per (label, prompt) in `clean.py`.
