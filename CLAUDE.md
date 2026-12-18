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
| ensemble | `src/finetune_probs.py` (val/test probs of the saved model, ~45 min CPU) then `src/ensemble.py` | CPU |
| family tree | `src/family_tree.py` | CPU |
| learning curve (closed models) | `src/learning_curve.py` | CPU, ~25 min |
| robustness | `src/robustness.py --stage ft` (roberta on raw / stripped test text, ~1 h CPU) then `--stage eval`; helpers in `src/variants.py`, `src/textvariants.py` | CPU |
| demo | `src/build_demo.py` (artifacts + the page's numbers, `demo/artifacts/`, `results/demo/artifact_check.json`) -> `src/web_q8_eval.py` (what the int8 browser model scores) -> `src/build_web.py` (n-gram model as browser files + Python reference vectors); page in `web/` (`index.html`, `app.js`, `featurizer.js`, `roberta.js`); `demo/` is the Python reference (detector + a Gradio app that needs a paid HF Space) | CPU |
| perplexity fingerprint | `src/perplexity_score.py` -> `src/perplexity_fingerprint.py` | Kaggle GPU for scoring (`notebooks/day4_kaggle_perplexity.ipynb`), CPU for analysis |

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
- Ensemble (`src/ensemble.py`, `results/ensemble/`): calibrated baseline + fine-tune, **58.2% acc,
  macro-F1 0.617** on test (baseline 54.7 / 0.581, fine-tune 49.6 / 0.536); better than both members
  at every length (first 25/50/100/150 words: 33.7 / 38.9 / 46.2 / 52.1% vs baseline 30.8 / 36.8 /
  42.1 / 47.9). Prompt-level bootstrap (143 test prompts, 1,000 resamples), full text: ensemble minus
  baseline = +3.5 pp acc, 95% CI [+1.7, +5.1]; minus fine-tune = +8.5 pp, CI [+6.3, +10.9].
  Per-class F1 gains vs the baseline are mostly Mistral (0.56 -> 0.64), Qwen2.5-3B, SmolLM2,
  Gemini (0.85 -> 0.93); Llama 3.1/3.2 and OLMo2 are roughly baseline-level. Method, all on val only:
  baseline LinearSVC scores -> softmax(a*score) with a fitted by NLL (ECE on test 0.36 -> 0.037);
  fine-tune probs temperature-scaled (T=1.20); weight w on the baseline picked per condition by val
  macro-F1 (w = 0.60 for full text, 0.60-0.65 elsewhere; val macro-F1 0.648 vs test 0.617, so expect
  ~3 pp of selection optimism on val). Caveats: the averaged probabilities are under-confident
  (ensemble ECE 0.087 vs 0.037/0.055 for the calibrated members, though NLL is best at 1.196 vs
  1.358/1.391): re-calibrating the ensemble on val is the obvious follow-up. The fine-tune probs
  come from the saved model re-run on CPU (fp32) and agree with the committed GPU ones to 0.02, argmax
  on 1517/1518 rows, so its standalone numbers here (49.6 / 0.536) differ from the committed run by one
  sample. `results/finetune/probs_by_condition.jsonl` (5.6 MB) holds the val/test probs for every
  length condition.
- Perplexity fingerprint (`results/perplexity/`, Kaggle T4 x2, all 9 open models, both modes, no
  failures; local re-analysis matches Kaggle's metrics). 9-way author ID on test (1,287 open-model texts,
  chance 11%), **plain mode (primary): 91.6% acc, macro-F1 0.914** (raw argmin 82.9% / 0.786); first
  25/50/100/150 words: 29.9 / 59.4 / 81.6 / 87.6%. Weakest is Qwen3-8B (F1 0.74; raw argmin never
  picks it). Chat mode: 97.4% / 0.974. Unknown-author threshold (plain): false-rejects 5.4% of
  candidate texts and rejects human 93% (n=143), Claude 95% (n=43), Gemini 89% (n=45), AUROC
  0.97-0.98. I had expected fluent closed-model text to slip through; it mostly did not.
  **But an unseen open model is mostly accepted** (leave-one-model-out rejection 2-37% plain, 4-42%
  chat), so the threshold is not a general "none of these" detector. Caveats: this is white-box (the
  scoring weights are the generating weights, and it cannot name closed models or humans), 9-way, so
  it is NOT comparable to the 12-class baseline/ensemble numbers; chat mode roughly recreates the
  generation setup, so it flatters itself for a demo that only receives pasted text.

- Learning curve, closed models (`src/learning_curve.py`, `results/learning_curve/`, baseline only, full text,
  same test set, 5 random draws per size, other classes untouched). Claude has only 85 train samples after
  cleaning (Gemini 90), so the "90" point is "all". Test F1 for Claude / Gemini by training samples per
  closed model: 10: 0.05 / 0.00 (they are essentially never predicted); 25: 0.79 / 0.50; 50: 0.91 / 0.73;
  all: 0.94 / 0.85 (draw sd 0.01-0.05). Overall accuracy barely moves (50.8 / 52.3 / 54.8 / 54.7%)
  because closed texts are only 6% of the test set; macro-F1 0.43 / 0.52 / 0.57 / 0.58. Gemini is still
  rising at 90 (+12 pp F1 from 50), Claude is nearly flat (+3 pp): Gemini would probably gain from more
  samples, but we are not collecting more. Test noise is separate: 43 Claude and 45 Gemini texts, one text
  is ~2.3 pp of recall. No ensemble curve: its roberta member would need a GPU retrain per draw, and the
  committed roberta has seen all closed training samples, so reusing it would leak.
- Robustness (`src/robustness.py`, `results/robustness/metrics.json`; full text; paired prompt-level
  bootstrap CI of variant minus default on the same test rows). "Retrained" = baseline refit on that
  version of the text; "deployed" = the default model (trained on masked text; for the ensemble also the
  default roberta and calibration, nothing re-chosen) applied to it. The ensemble cannot be retrained on
  CPU, so it has deployed numbers only. Default: baseline 54.7%, ensemble 58.2% (reproduced exactly).
  - **raw vs masked text: no effect.** Baseline retrained on raw 54.2% (-0.4 pp, CI [-1.3, +0.4]);
    deployed on raw 54.7% (0.0); ensemble deployed on raw 58.0% (-0.2 pp, CI [-0.7, +0.3]). So the
    [LOC]/[DATE] masking neither helps nor hurts. (Side finding: the date mask is case-insensitive, so
    modal "may" became [DATE] in 826+ texts of every source; harmless for accuracy per this check.)
  - **location/date-leak rows removed (46 of 1,518 test rows; 13 are closed-model rows): no effect.**
    Baseline retrained without them 54.9% (default on the same rows 54.5%, +0.3 pp, CI [-1.0, +1.6]);
    deployed models score the same on the remaining rows (baseline 54.5%, ensemble 58.1%). Flagged closed
    rows are, if anything, a bit easier (13 rows: baseline 92%, ensemble 100%, vs 80% / 89% on the other 75
    closed rows), too few rows to say more. Leaks are not what the detectors rely on.
  - **markdown stripped: the one big effect.** Removing headings, bullets, bold, tables, links and code marks
    (leaves 4 of 10,291 texts with any markup) costs the baseline 3.6 pp when retrained (51.0%, CI
    [-5.3, -1.9]; Claude F1 0.94 -> 0.82, Gemini unchanged 0.85) and 9.5 pp when deployed without
    retraining (45.1%; Claude F1 0.44, Gemini 0.27). The ensemble deployed on stripped text drops 7.4 pp
    (50.7%, CI [-9.2, -5.6]; Claude F1 0.96 -> 0.82, Gemini 0.93 -> 0.64, macro-F1 0.617 -> 0.515).
    Formatting is a real part of the signal, especially for Claude. This matters for the demo: text copied
    out of a chat window often arrives without the ** and # marks. The retrained baseline suggests most of
    the accuracy can be recovered by training on stripped text; the ensemble would need a GPU retrain of
    roberta on stripped text to know (untried).
  Limits: full text only (not the 25-150 word conditions); one test split; the closed rows are small (43 /
  45), so per-class closed numbers carry roughly +-7 pp of sampling noise.

### Hypothesis: "teacher tree, not vendor tree" (post hoc, INCONCLUSIVE)
Observation (family tree above): Llama 3.1 8B / 3.2 3B are the closest pair; Qwen2.5 3B / 7B are
close but Qwen3-8B is not near them; Phi-4 mini and OLMo2 pair up with no shared vendor.
Hypothesis: a model's writing style is shaped more by what taught it (distillation or the
synthetic-data teacher) than by who built it. It was formed AFTER seeing the tree, so it is not a
finding. Sources read on 2026-12-16 (primary documents only; they document training-data provenance,
none says anything about writing style):
- **Llama 3.2 3B <- Llama 3.1 8B/70B (strong).** Llama 3.2 model card (github.com/meta-llama/
  llama-models, models/llama3_2/MODEL_CARD.md): for the 1B/3B models "we incorporated logits from the
  Llama 3.1 8B and 70B models into the pretraining stage ... as token-level targets. Knowledge
  distillation was used after pruning"; post-training used "a similar recipe as Llama 3.1". Llama 3
  paper (arXiv 2407.21783): the 8B and 70B show "significant performance improvements when trained on
  data generated by a larger, more competent model" (405B; said in the code-data section).
  Caveat: the Llama 3.2 distillation is in pre-training; chat style comes from post-training.
- **Qwen3-8B <- bigger Qwen3 models (partial, cuts both ways).** Qwen3 report (arXiv 2505.09388,
  sec. 4.5): small models are post-trained by strong-to-weak distillation, off-policy then on-policy
  against teacher Qwen3-32B or Qwen3-235B-A22B. So its chat behaviour is taught by larger Qwen3, not by
  Qwen2.5-Instruct, consistent with it sitting away from Qwen2.5. But the same report says Qwen2.5,
  Qwen2.5-Math and Qwen2.5-Coder generated trillions of synthetic pre-training tokens (Qwen2.5 report,
  arXiv 2412.15115, likewise used Qwen2-72B-Instruct), a Qwen2.5 -> Qwen3 lineage that the sources
  neither tie to style nor rule out. Our Qwen3 outputs were generated with thinking switched off.
- **Phi-4-mini (weak, indirect).** Phi-4-Mini report (arXiv 2503.01743): "trained on high-quality web
  and synthetic data"; reasoning data is synthetic chain-of-thought "from larger reasoning models" (not
  named); it incorporates Phi-4 synthetic data. Phi-4 report (arXiv 2412.08905): earlier Phi models
  "largely distill the capabilities of a teacher model (specifically GPT-4)", phi-4 names GPT-4o as its
  teacher and uses GPT-4o/GPT-4t responses (GPT-4o as judge) for DPO pairs. Phi-4-mini's own teacher is
  unnamed, so the GPT-4-family link is inherited through Phi-4.
- **OLMo 2 7B Instruct (partial).** Model card (huggingface.co/allenai/OLMo-2-1124-7B-Instruct): SFT on
  an OLMo variant of the Tulu 3 mix, then DPO and RLVR; "publicly available, synthetic and
  human-created datasets". OLMo 2 report (arXiv 2501.00656): post-training follows Tulu 3, with
  preference data regenerated by permissively-licensed models. Tulu 3 (arXiv 2411.15124): persona-driven
  prompts are synthesised with GPT-4o-2024-08-06, math solutions are written by GPT-4o and Python
  solutions by claude-3-5-sonnet. That is a documented GPT-4o contribution, but to the math, code and
  instruction-following slices, not necessarily to the open-ended answers our Dolly prompts elicit.
Status: **inconclusive** (decided after the perplexity run, see Outcome below). What IS supported:
Llama 3.2 3B was distilled from Llama 3.1 8B/70B (Meta's model card), and the two are each other's nearest
model in the confusion-based tree and in the perplexity leave-one-model-out table. That is all the
write-up may say, and it fits "same vendor, same recipe" just as well as "teacher". NOT supported or not
tested: Qwen3-8B (partial sources, and its perplexity-nearest model is a Phi, not a Qwen2.5, but only
weakly), Phi-4 mini and OLMo2 sharing a GPT-4-family teacher (second-hand sources; their pairing did not
reproduce under perplexity). Don't write it up as "models inherit their teacher's style": nobody has
measured that here, and closed-model teachers cannot be tested (no budget, no new closed-model data).
Pre-registered predictions for the perplexity run (written before it ran, so they can fail): in the
leave-one-model-out table (`results/perplexity/metrics.json`) P1: with Llama 3.2 3B held out the
nearest accepted model is Llama 3.1 8B (and the reverse); P2: Qwen3-8B's nearest model is not a
Qwen2.5 model; P3: Phi-4 mini and OLMo2 are each other's nearest model. If two or more fail, drop the
hypothesis from the write-up. Closed-model teachers (GPT-4o, Claude 3.5) cannot be tested: no budget,
and no new closed-model data.

**Outcome (plain mode, full text): P1 pass, P2 pass, P3 FAIL.** One failure, so the "two or more fail"
rule does not drop it, but the two passes cannot tell "teacher" from "vendor", so it is inconclusive.
- P1 pass: Llama 3.2 held out -> Llama 3.1 (74% of accepted texts); reverse 81% (chat 91% / 98%). Both
  "same vendor" and "teacher" predict this, so it does not tell them apart.
- P2 pass, weakly: Qwen3-8B's nearest is Phi-4 mini (32%), then Qwen2.5-3B (26%). Chat: Phi-4 mini 34%
  vs Qwen2.5-7B 32%, nearly tied. A "nearest is not Qwen2.5" prediction is easy to pass (6 of the 8
  other models are not Qwen2.5). In the other direction Qwen2.5-3B held out goes to Qwen3-8B (61%).
- P3 fail: OLMo2 held out -> Phi-4 mini (31%, barely ahead of Qwen2.5-3B 27%), but Phi-4 mini held out
  -> Qwen3-8B (39%), OLMo2 only 15%. Chat fails too. This was the prediction that best separated
  "teacher" from "vendor", and the Phi + OLMo pairing from the confusion tree did not reproduce.

## Next steps (in order)
1. (Done) Day 3 run. Optional: retry with more epochs / deberta-v3-base to see if it beats the baseline.
2. (Done, first pass) Family tree. Possible extras: perplexity-based distances (step 3) as an
   independent view; bootstrap the test set to put error bars on the pair ranks.
3. (Done) Perplexity fingerprint, see Results. Rerun: `notebooks/day4_kaggle_perplexity.ipynb` (T4 x2,
   HF_TOKEN secret), then `src/perplexity_fingerprint.py` on CPU from the committed scores.
4. (Done) Learning curve for the closed models, see Results.
5. (Done on CPU) Robustness, see Results. Open: roberta retrained on markdown-stripped text (Kaggle GPU) to see
   whether the ensemble recovers like the baseline does; 25-150 word versions of the robustness checks.
6. (Done) Demo: **static Hugging Face Space, everything runs in the browser** (free; Gradio Spaces need PRO, HTTP 402):
   https://huggingface.co/spaces/redorigins2/which-ai-wrote-this ; model repo `redorigins2/which-ai-wrote-this-roberta`
   (fp32 weights + `onnx/model_quantized.onnx`, int8, 125 MB). Full ensemble: n-gram model ported to JavaScript
   (`web/featurizer.js`), roberta via transformers.js 4.3.2 (WASM, ~2.5 s a text), per-word highlights from the
   n-gram model's coefficients, all warnings and limitations on the page (numbers read from `data/meta.json`).
   Checks: JS vs Python on 151 texts (masked text identical, baseline scores within 2e-8, per-word attribution within
   1e-8, `web/test/parity.html`); token ids equal on 40 texts; end-to-end page vs Python on 24 texts: same top class 24/24,
   probabilities within 0.02 (the browser's int8 kernels differ a little from onnxruntime's); live Space checked with
   `tests/live_check.py`. int8 roberta costs nothing at ensemble level on the test split: 58.23% / 0.6182 vs 58.17% /
   0.6172 fp32 (roberta alone 48.9 vs 49.6%; same ensemble answer on 96.5% of texts). Findings that shaped the page:
   the single full-text model is much worse on short text than the per-length ensembles (first 25/50/100/150 words:
   22.5 / 30.3 / 40.5 / 47.7% vs 33.7 / 38.9 / 46.2 / 52.1%; routing by length to per-length models would recover that,
   untried); top-score bins are well ordered on test (about 31% right below 0.3, 96% above 0.7), so the page quotes the
   bin instead of calling scores probabilities. Rebuild: fit/export with `build_demo.py`, `build_web.py`, then upload
   `web/` (index.html, js, css, `data/`, a static-sdk README) to the Space; run the browser tests with
   `tests/web_server.py` + `tests/run_web_test.sh parity|roberta|e2e` (headless Chrome, results POSTed back).
7. Write-up/README in first person; resume bullet with real numbers.

## Gotchas learned the hard way
- **Known issue: "may" becomes `[DATE]`.** `DATE_RE` in `src/clean.py` is case-insensitive and lists "May", so
  the ordinary verb "may" is masked as `[DATE]` in every source (at least 826 of 10,291 texts). Equal across
  sources and no measurable effect on accuracy (raw vs masked: baseline 54.7 vs 54.2%, ensemble 58.2 vs 58.0%), but it
  hides a real stylistic habit and makes `[DATE]` a very common token. Fixing it means re-running everything
  downstream, so it is only documented (also on the demo page).
- Hugging Face: Gradio/Docker Spaces need a PRO subscription on free accounts (HTTP 402 on repo creation);
  static Spaces and model repos are free.
- transformers.js (4.3.2) truncates to `max_length` but drops the closing `</s>`, unlike Python; `web/roberta.js`
  truncates by hand (511 tokens + `</s>`). sklearn lowercases the whole text BEFORE tokenising (matters for "İ"):
  the JS port and `demo/detector.py` lowercase each word first.
- Headless Chrome `--dump-dom --virtual-time-budget` does not wait for real network/WASM work: have test pages POST
  their result to `tests/web_server.py` instead (or drive Chrome over the DevTools protocol).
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
