# Which AI wrote this?

Given a piece of text, I'm building a system that identifies which language model wrote it (or whether a human did) and explains what gave it away. It covers open models, frontier closed models (GPT, Gemini, Claude) and human writing, compares three detection methods, and reconstructs a "family tree" of models from writing style alone.

**Status:** Day 2: dataset built, first baseline done (54.6% accuracy over 11 sources, chance 9%).

**Not included:** Gemma 3 (4B). On free Kaggle T4 GPUs, vLLM refuses it in float16, float32 needs more on-chip memory than a T4 has, and the plain transformers fallback was too slow and unreliable. The 20 test answers are kept in `data/excluded/` but are excluded from every experiment.

## The dataset design

Every model answers **the same ~1,000 prompts**, so the classifier has to learn *style*, not topic.

| Source | How | Volume | Cost |
|---|---|---|---|
| Open models (Qwen, Llama, Gemma, Mistral, Phi, OLMo, SmolLM) | vLLM on Kaggle T4 x2 | 1,000 per model | free |
| Gemini via API | Gemini API free tier | core 150, more if quota allows | free |
| Frontier models in their apps (Claude.ai, Gemini app, ChatGPT, …) | manual, with `collector/collector.html` | core 150 per model | free |
| Human | human answers to the same Dolly-15k prompts | 1,000 | free |

Choices that keep the experiment honest:
- **Prompt-level splits** (70/15/15). Every answer to a prompt, from every model, lands in the same split, so no topic leaks from train to test.
- **Same length instruction for everyone** ("Keep your answer under 250 words"), so wordiness alone can't identify a model.
- **No system prompts** for open models, and thinking mode switched off (Qwen3).
- **The core 150** is weighted 60/10/30 toward test, so the closed models have a real held-out set for the learning-curve experiment: *how many samples does it take to fingerprint a new model?*
- **Everything is logged:** model id, version, app, date, sampling settings, finish reason.

## Layout

```
configs/open_models.yaml      the open models (edit freely, labels must stay unique)
src/build_prompts.py          prompt set + human class from Dolly-15k
src/generate_open.py          one open model -> data/open/<label>.jsonl  (vllm | hf backends, resumable)
src/run_all_open.py           every model, one process each, logs in logs/
src/generate_gemini.py        Gemini free tier -> data/closed/<label>__api.jsonl  (rate-limited, resumable)
src/inspect_data.py           health check: truncation, tiny answers, <think> leftovers, duplicates
collector/collector.html      manual collection from chat apps (open in a browser, export JSONL)
notebooks/day1_kaggle_generate.ipynb   the Kaggle run, step by step
tests/                        offline tests (mock data, mock Gemini)
```

## Day 1

1. Push this repo to GitHub (or upload the zip as a Kaggle Dataset).
2. Open `notebooks/day1_kaggle_generate.ipynb` on Kaggle and follow the first cell: **GPU T4 x2**, Internet on, `HF_TOKEN` secret, and accept the Llama and Gemma licences on Hugging Face.
3. Run the smoke test and read the samples. Then **Save Version → Save & Run All** for the full run.
4. While it runs, start collecting from the apps:
   - Copy `data/prompts.jsonl` from the notebook output (or run `python src/build_prompts.py` locally).
   - Open `collector/collector.html` in Chrome, load the prompts, fill in the session details.
   - **In every app: memory and personalization off, no custom instructions, a new chat per prompt, copy with the app's own copy button.**
   - **Export after every session.** The browser's storage is a convenience, not a backup.

## Sample schema

Every JSONL row, from any source:

```
sample_id, prompt_id, split, category, source (open | closed_api | closed_app | human),
model_label, family, text, created_at
+ source-specific metadata (hf_id, size_b, finish_reason, n_tokens, temperature, top_p,
  model_version, app, model_shown, plan, ...)
```

## Licences

Prompts and human answers come from `databricks/databricks-dolly-15k` (CC BY-SA 3.0). Model outputs are subject to each provider's terms.
