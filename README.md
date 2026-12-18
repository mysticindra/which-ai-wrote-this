# Which AI wrote this?

Given a piece of text, can I tell which language model wrote it (or whether a person did), and can I explain what gave it away?
I built a 12-way classifier (a human, nine open models, Claude Sonnet 5.5 and Gemini Hydrogen), compared three ways of
detecting authorship, drew a "family tree" of the models from how a detector confuses them, and tested how fragile all of it is.

- **Live demo (runs entirely in your browser, nothing is uploaded):** <https://huggingface.co/spaces/redorigins2/which-ai-wrote-this>
- **Model repo (roberta-base fine-tune, fp32 + int8 ONNX):** <https://huggingface.co/redorigins2/which-ai-wrote-this-roberta>

The short version: the best detector picks the right source for **58.2%** of texts (chance is 8.3%), which is useful
as a research result and not good enough to accuse anyone of anything. It works much better with long, formatted text than
with short or plain text, a model fine-tuned end to end did *not* beat a classic n-gram baseline, and one of my own
pre-registered predictions failed. The details, including what didn't work, are below.

| 12 sources, test split (1,518 texts) | Accuracy | Macro-F1 |
|---|---|---|
| n-gram baseline (TF-IDF + linear SVM) | 54.7% | 0.581 |
| roberta-base fine-tuned | 49.7% | 0.537 |
| **Ensemble of the two** | **58.2%** | **0.617** |

## Contents
1. [The question](#the-question) · 2. [The dataset](#the-dataset) · 3. [Three methods and their results](#three-methods-and-their-results)
· 4. [Family tree](#family-tree) · 5. [Learning curve for the closed models](#learning-curve-for-the-closed-models)
· 6. [Robustness](#robustness) · 7. [Perplexity fingerprint](#perplexity-fingerprint-a-different-kind-of-detector)
· 8. [What didn't work](#what-didnt-work) · 9. [The demo](#the-demo) · 10. [Reproducing it](#reproducing-it)

## The question

Different language models have different habits: Claude opens answers one way, Llama always writes "Here are some...",
humans are blunter. How much of that is detectable from text alone, with no access to the model? And when a detector confuses
two models, is that telling me something about how they are related? I wanted answers I could defend, so every choice is made
on a validation split, the test split is scored once, and every number below is in a file under `results/`.

## The dataset

Every source answers **the same 1,000 prompts**, so a classifier has to learn style rather than topic. The prompts are
open-ended questions from Dolly-15k (four categories, 250 each: open Q&A, brainstorming, creative writing, general Q&A).

| Source | How I got it | Texts used |
|---|---|---|
| Human | the human answers to the same Dolly prompts | 1,000 |
| 9 open models: Qwen2.5 3B and 7B, Qwen3 8B, Llama 3.1 8B, Llama 3.2 3B, Mistral 7B, Phi-4 mini, OLMo 2 7B, SmolLM2 1.7B | vLLM on free Kaggle T4 GPUs, each model's own chat template, no system prompt, thinking switched off for Qwen3, temperature 0.7, top-p 0.95, at most 450 new tokens | 1,000 each |
| Claude Sonnet 5.5 | entered by hand in the Claude.ai app with memory and personalisation off, a new chat per prompt, using the app's copy button | 150 collected, 141 used |
| Gemini Hydrogen | the same, in the Gemini app | 150 |

Choices that keep it honest:
- **Prompt-level splits, 70/15/15.** Every answer to a prompt, from every source, lands in the same split, so no topic leaks from train to test.
- **The same length instruction for everyone** ("Keep your answer under 250 words"), so wordiness alone doesn't identify a model.
- **The closed models only cover 150 "core" prompts**, weighted 90 / 15 / 45 across train / val / test, so they have a real held-out set
  (43 Claude and 45 Gemini test texts after cleaning). That is small, and it limits how much I can say about them.
- **Cleaning** (`src/clean.py`): location and date words are masked as `[LOC]` / `[DATE]` in *every* source, because the chat apps leaked the
  collector's location and the date even in incognito. One Claude answer was dropped for leaking context from a previous turn, and 8 Claude
  answers that visibly used web search are excluded from every experiment.
- **Protocol, identical for every method:** web-search rows out; hyperparameters chosen on val; test scored once; reported on the full text and on the
  first 25 / 50 / 100 / 150 words (only texts at least that long); accuracy, macro-F1, per-class F1 and a row-normalised confusion matrix.

After cleaning there are 10,291 texts in 12 classes: 7,275 train, 1,498 validation, 1,518 test (143 test texts for each of the human and open-model classes).
Chance is 1/12 = 8.3%.

## Three methods and their results

### 1. n-gram baseline: 54.7% accuracy, macro-F1 0.581
TF-IDF over character 2-5-grams (spelling, punctuation, markdown habits) and word 1-2-grams (favourite words), fed to a linear SVM
(`src/baseline_ngram.py`). No neural network: it is the bar everything else has to clear, and it turned out to be a hard one.
The most Claude-like word n-grams include "tell me" and "if you tell"; Llama's include "here are some" and "it's essential to";
Phi-4 mini leans on "in summary" and "such as" (`results/baseline/tells.md`).

### 2. roberta-base fine-tuned: 49.7% accuracy, macro-F1 0.537
Fine-tuned for 4 epochs (learning rate 2e-5, batch 16, 512 tokens) on a Kaggle T4 pair (`src/finetune_classifier.py`).
**It did not beat the baseline.** It is better on Gemini (F1 0.955 vs 0.850), human (0.871 vs 0.764) and Llama 3.2 (0.522 vs 0.403),
and far worse on OLMo 2 (0.140 vs 0.463), Phi-4 mini (0.207 vs 0.388) and Qwen2.5-3B (0.316 vs 0.480). Validation macro-F1 was
still rising at the last epoch (0.455, 0.525, 0.507, 0.551), so it is probably under-trained; more epochs or a stronger encoder are untried.

### 3. Ensemble: 58.2% accuracy, macro-F1 0.617
I averaged the two detectors' probabilities after calibrating each on the validation split (`src/ensemble.py`): the SVM's scores through
a fitted softmax scale (calibration error on test 0.361 before, 0.037 after), roberta through a fitted temperature, and a weight on the baseline
chosen by validation macro-F1 (0.60). Everything was chosen on val only.
It beats both members at every length. A prompt-level bootstrap (143 test prompts, 1,000 resamples, because the 12 answers to one prompt are not independent)
puts the full-text gain over the baseline at **+3.5 points accuracy, 95% CI [+1.7, +5.1]**, and over roberta at +8.5 points, CI [+6.3, +10.9].

![Accuracy vs text length for the three detectors](results/length_curve.png)

| Words seen | Baseline | roberta | Ensemble |
|---|---|---|---|
| first 25 | 30.8% | 28.6% | 33.7% |
| first 50 | 36.8% | 34.3% | 38.9% |
| first 100 | 42.2% | 39.1% | 46.2% |
| first 150 | 47.9% | 42.6% | 52.1% |
| full text | 54.7% | 49.7% | 58.2% |

![Ensemble confusion matrix](results/ensemble/confusion_full.png)

The confusion matrix shows where the ensemble is strong and weak. Claude (F1 0.964), Gemini (0.930), human text (0.826) and Qwen3-8B (0.790) are
well separated. The weakest are Phi-4 mini (0.422), OLMo 2 (0.432), Llama 3.1 (0.441) and Llama 3.2 (0.449). The two Llamas are the clearest confusion:
36% of each is labelled as the other. Two caveats: the averaged probabilities are under-confident (calibration error 0.087, though log-loss is
the best of the three at 1.196), and choosing the weight on validation left some optimism (validation macro-F1 0.648 vs test 0.617).
The baseline's and roberta's own matrices are in `results/baseline/` and `results/finetune/`.

## Family tree

If two models write alike, a detector confuses them. I turned each detector's confusion matrix into a distance (1 minus mutual confusion)
and clustered with average linkage (`src/family_tree.py`), once from the baseline's hard confusions and once from roberta's soft ones.

![Family tree from the baseline detector's confusions](results/family_tree/dendrogram_baseline.png)

- **Llama 3.1 8B and Llama 3.2 3B are the closest pair of all 66**, under both detectors. (Their distance is exactly 0, which is partly an artefact of how I normalise: the maximum affinity maps to 0.)
- **Qwen2.5 3B and 7B** are the third closest pair under the baseline (distance 0.543) and the sixth under roberta (0.679).
- **Qwen3-8B does not join them**: its distance to the Qwen2.5 models ranks 40th and 41st of 66 under the baseline (28th and 32nd under roberta). In the baseline tree it sits next to Gemini Hydrogen instead.
  So "family" here means same generation or training recipe, not same company.
- Within-family pairs are closer than random pairs (mean distance 0.605 vs 0.865 for the baseline, 0.628 vs 0.881 for roberta; permutation p = 0.0097 and 0.0121).
  I treat those p-values as indicative only: there are just four within-family pairs and they share models.
- **Phi-4 mini and OLMo 2 pair up** with no family link: rank 2 of 66 under the baseline (distance 0.395), rank 7 under roberta. Claude is the outlier at the root of the baseline tree.

The roberta tree is in `results/family_tree/dendrogram_finetune.png`. Only Qwen and Llama have several members, so this is thin evidence for a family structure.

## Learning curve for the closed models

I collected Claude and Gemini by hand and won't do more, so how many samples does it take to fingerprint a model? I retrained the baseline with only
*n* training samples of each closed model (five random draws per size, everything else unchanged, scored on the same test set;
`src/learning_curve.py`). After cleaning there are only 85 Claude and 90 Gemini training texts, so "all" is the full data and reproduces the 54.7% above.

![Baseline learning curve for the closed models](results/learning_curve/learning_curve.png)

| Training texts per closed model | Claude F1 | Gemini F1 | Accuracy (12 classes) | Macro-F1 |
|---|---|---|---|---|
| 10 | 0.045 | 0.000 | 50.8% | 0.429 |
| 25 | 0.794 | 0.498 | 52.3% | 0.522 |
| 50 | 0.908 | 0.727 | 54.8% | 0.569 |
| all (85 / 90) | 0.938 | 0.850 | 54.7% | 0.581 |

With 10 samples each, neither model is recognised at all; by 25, Claude is. Claude flattens out near 50. Gemini is still rising at 90 (+12 points of F1 from 50), so more
samples would probably help it. Overall accuracy barely moves because closed-model texts are only 6% of the test set, and one test text is about 2 points of recall for either of them.
I did not do an ensemble version: its roberta half would need a GPU retrain for every draw.

## Robustness

How much of this is style, and how much is artefact? I changed the text in three ways and re-scored the full-text test set (`src/robustness.py`).
"Retrained" means the baseline was refit on the changed text; "deployed" means the model trained on the normal masked text was applied to it unchanged
(the only option for the ensemble, whose roberta half I can't retrain on a CPU). Deltas are against the same model on the same rows, with paired prompt-level bootstrap 95% intervals.

| Change | Baseline, retrained | Baseline, deployed | Ensemble, deployed |
|---|---|---|---|
| none (masked text) | 54.7% | 54.7% | 58.2% |
| **raw text** (no `[LOC]` / `[DATE]` masking) | 54.2% [-1.3, +0.4] | 54.7% [-0.2, +0.2] | 58.0% [-0.7, +0.3] |
| **leak rows removed** (46 flagged test rows; 1,472 left) | 54.9% [-1.0, +1.6] | 54.5% (same as unchanged on those rows) | 58.1% (same as unchanged on those rows) |
| **markdown stripped** | 51.0% [-5.3, -1.9] | 45.1% [-11.4, -7.7] | 50.7% [-9.2, -5.6] |

Brackets: 95% interval of the change versus the unchanged text on the same rows.

- **Masking and leaks don't matter.** Raw vs masked text and removing the rows that mention the collector's location or date change nothing I can measure, so the closed models are not being recognised by where I live.
- **Formatting matters a lot.** Stripping headings, bullets, bold, tables and code marks drops the ensemble from 58.2% to 50.7% (Gemini F1 0.930 to 0.636, Claude 0.964 to 0.822, macro-F1 0.617 to 0.516).
  Retraining the baseline on stripped text recovers most of it (Claude F1 0.938 to 0.820, Gemini unchanged at 0.854), so part of Claude's signal is formatting and
  part of the drop is simply a model meeting text it never saw. Text pasted out of a chat window often has no markdown, and that is exactly the demo's situation.
  Whether retraining roberta on stripped text would recover the ensemble is untried.

## Perplexity fingerprint: a different kind of detector

If I have the model itself, I can ask a different question: how surprising is this text to each of the nine open models? A model finds its own writing
least surprising. I scored every validation and test text under each of the nine models (`src/perplexity_score.py`, Kaggle T4 x2), z-scored each model's mean log-loss per token on the
validation texts so the models are comparable, and took the lowest as the author. I also tried a second mode that frames the text as the assistant's reply in each model's chat template.
Plain text is the primary result because the demo has no prompt.

- **9-way author identification on the 1,287 open-model test texts: 91.6% (macro-F1 0.914), chance 11.1%.** Without the per-model calibration the plain lowest-loss rule gets 82.9% (0.786).
  By length (first 25 / 50 / 100 / 150 words): 29.9 / 59.4 / 81.6 / 87.6%. The chat-template mode gets 97.4% (0.974).
  The weakest model is Qwen3-8B (F1 0.738; the uncalibrated rule never picks it).
- **Unknown authors.** I set a threshold so that 95% of the candidate models' own validation texts are accepted (no unknown-author text used). On test, it rejects human text 93.0% of the time (143 texts),
  Claude 95.4% (43) and Gemini 88.9% (45), with AUROC 0.966, 0.982 and 0.974, while falsely rejecting 5.4% of the nine models' own texts. I had expected fluent closed-model text to slip through; it mostly didn't.
- **But an unseen open model mostly gets accepted.** Holding each model out in turn, only 2.1% to 37.1% of its texts are rejected as unknown (3.5% to 42.0% in chat mode). So the threshold separates "one of these nine" from humans and from Claude and Gemini, not from "any language model".
- **Caveats.** This is white-box (the scoring weights are the generating weights), 9-way, and cannot name Claude, Gemini or a human, so its numbers are not comparable to the 12-class results above. The chat mode comes close to recreating how the texts were generated, so it flatters itself.

### A hypothesis I tested, and mostly couldn't confirm
Looking at the family tree, I guessed that a model's style might follow what *taught* it (distillation, synthetic data from a teacher) more than who built it, a "teacher tree, not vendor tree".
I formed that guess after seeing the tree, so I wrote three predictions down *before* running the perplexity experiment, with a rule to drop the idea if two or more failed
(leave-one-model-out, nearest accepted model, plain mode):

| Prediction | Result |
|---|---|
| **P1.** With Llama 3.2 3B held out, the nearest model is Llama 3.1 8B, and the reverse | **Pass:** 74.3% and 80.7% of accepted texts |
| **P2.** Qwen3-8B's nearest model is not a Qwen2.5 model | **Pass, weakly:** nearest is Phi-4 mini (32.4%), then Qwen2.5-3B (26.1%); a "not Qwen2.5" prediction is easy to pass |
| **P3.** Phi-4 mini and OLMo 2 are each other's nearest model | **Fail:** OLMo 2 goes to Phi-4 mini (30.7%), but Phi-4 mini goes to Qwen3-8B (39.0%), OLMo 2 only 15.2% |

One failure, so the rule didn't drop it, but P1 is predicted just as well by "same vendor" and P3 was the one that could separate the two ideas. I call the hypothesis **inconclusive**.
The one supported piece is Llama: Meta's model card for Llama 3.2 says the 1B and 3B models were trained with logits from Llama 3.1 8B and 70B as token-level targets during pre-training,
and those two are each other's nearest models here. Nothing in the sources I read measures writing style, and I can't test the closed models' teachers.

## What didn't work

- **Gemma 3 (4B) never made it into the experiments.** On free Kaggle T4 GPUs, vLLM refuses it in float16, float32 needs more on-chip memory than a T4 has, and the plain transformers fallback was too slow and unreliable.
  Its 20 test answers are kept in `data/excluded/` but are excluded from everything.
- **Fine-tuning roberta did not beat the n-gram baseline** (49.7% vs 54.7%). It probably needs more training, but I did not try it. The ensemble gains presumably because the two are wrong in different places, though I didn't measure that.
- **Prediction P3 failed**, and the "teacher tree" idea stays unproven (see above).
- **The detectors lean on formatting.** Remove markdown and the ensemble drops from 58.2% to 50.7%; Gemini suffers most.
- **The `may` quirk.** My date mask is case-insensitive and lists "May", so the ordinary verb "may" (as in "it may rain") became `[DATE]`: 1,422 of the 10,291 texts contain a lowercase "may"
  (`results/robustness/may_quirk.json`). The rule is the same for every source, but the habit isn't: 11 of the 12 sources use it (Qwen3-8B in 229 of its 1,000 texts, Mistral 200, humans 125, Claude 16 of 141)
  and **no Gemini text contains it at all**. The mask hides that word-frequency cue, and it makes `[DATE]` a very common token. It made no measurable difference to accuracy
  (raw vs masked: 54.2% vs 54.7% for the baseline, 58.0% vs 58.2% for the ensemble). I found it late, and fixing it would mean re-running everything, so I documented it instead.
- **Short text is much worse than long text** (about 34% on the first 25 words even for the best detector), and the demo's single model is worse still on short text than the per-length models (below).
- **Thin evidence on the closed models:** one model each, 43 and 45 test texts, collected by hand through the apps in two rounds, and some of those answers carry location or date leaks (masked) or used web search (removed).
- **The training distribution is narrow:** English, short answers to 1,000 open-ended prompts. I haven't tested essays, code, emails, translations or edited text.

## The demo

<https://huggingface.co/spaces/redorigins2/which-ai-wrote-this> is a static page: both models run in your browser (WebAssembly), the text you paste is never sent anywhere, and the first visit downloads about 140 MB.
It shows the ensemble's score for all 12 sources, highlights the words that pushed the n-gram model's linear score toward the top guess (that half only; roberta has no explanation here), and
warns about short text, missing markdown, non-English text, texts longer than roberta's 512 tokens, the two halves disagreeing, and weak scores.
The limitations listed here are on the page too (its count for the "may" quirk, 826 texts, is an older, lower figure than the exact 1,422 above).

How it differs from the experiments above:
- **int8 roberta.** The browser can't sensibly download a 499 MB model, so it runs an int8 ONNX version (125 MB). That cost nothing measurable: the ensemble scores 58.2% / macro-F1 0.6182 with it and 58.2% / 0.6172 without (the two agree on 96.5% of texts; roberta alone drops from 49.6% to 48.9%).
- **One model for every length.** The page uses the full-text ensemble on any input. On the first 25 / 50 / 100 / 150 words of the test texts it scores 22.5 / 30.3 / 40.5 / 47.7%, worse than the per-length ensembles' 33.7 / 38.9 / 46.2 / 52.1%. Routing short texts to per-length models would recover much of that; I haven't built it.
- **Scores aren't probabilities.** Instead of calling them confidence, the page says how often a top score in that range was right on the test split: 30.6% for scores below 0.3 (317 texts), 95.5% for 0.7 and above (291 texts).
- **Checked against Python.** The JavaScript port of the n-gram model gives the same masked text on all 151 reference texts, baseline scores within 2e-8 and per-word attributions within 1e-8 (`web/test/`); the deployed page returned the same top class as the Python code on every text I tried.

## Reproducing it

Python 3.12 or newer (I used 3.14 locally), plus a free Kaggle account (T4 x2) for the GPU steps. CPU steps need `numpy scipy scikit-learn matplotlib pyyaml`; the demo build also needs `torch transformers onnx onnxruntime joblib`.
Steps in order (each writes under `data/` or `results/`; the data and results are already committed, so you can start from any step):

```
python src/build_prompts.py                # prompts + human answers from Dolly-15k
# Kaggle (GPU T4 x2, Internet on, HF_TOKEN secret): notebooks/day1_kaggle_generate.ipynb -> data/open/*.jsonl
#   closed models: collector/collector.html in your browser (memory off, new chat per prompt), export the JSONL into data/closed/
python src/clean.py                        # merge, mask, flag -> data/clean/dataset.jsonl
python src/inspect_data.py                 # health check
python src/baseline_ngram.py               # method 1                       (CPU, ~5 min)
# Kaggle: notebooks/day3_kaggle_finetune.ipynb   # method 2 -> results/finetune/
python src/finetune_probs.py --model-dir results/finetune/model    # val/test probabilities (CPU, ~45 min)
python src/ensemble.py                     # method 3
python src/family_tree.py
python src/learning_curve.py               # CPU, ~25 min
python src/robustness.py --stage ft --model-dir results/finetune/model   # roberta on raw / stripped text (CPU, ~1 h)
python src/robustness.py --stage eval
# Kaggle: notebooks/day4_kaggle_perplexity.ipynb  -> results/perplexity/scores*; then
python src/perplexity_fingerprint.py       # CPU
python src/plot_length_curve.py            # the length-curve figure
python src/build_demo.py                   # demo artifacts and the numbers its page quotes
python src/web_q8_eval.py --model-dir results/finetune/model --onnx path/to/model_quantized.onnx
python src/build_web.py                    # n-gram model as browser files + reference vectors
```

Notes:
- Everything uses fixed seeds and prompt-level splits, but library versions matter a little: re-running the baseline under a different scikit-learn changed a confusion-matrix image and the n-gram list slightly, though `metrics.json` was identical.
- The fine-tuned model (about 499 MB) is not in git; it is on the model repo above. `results/finetune/probs_by_condition.jsonl` holds its validation and test probabilities, which is all the ensemble needs.
- Kaggle gotchas I hit: pick GPU **T4 x2** (never P100, vLLM doesn't support it); install with a single `pip install -r requirements.txt`; clear the Hugging Face caches between models.
- Tests: `tests/` has offline tests with mock data (the collector, the Gemini client); `tests/web_server.py` and `tests/run_web_test.sh` run the browser checks in headless Chrome; `tests/live_check.py` drives the deployed page.
- `CLAUDE.md` is the project's working log: every decision, number and open question, in more detail than here.

Sample schema: every JSONL row has `sample_id, prompt_id, split, category, source (open | closed_api | closed_app | human), model_label, family, text, created_at`, plus source-specific metadata (model id and version, sampling settings, finish reason, app, plan).

## Licences, and how this was built

Prompts and human answers come from `databricks/databricks-dolly-15k` (CC BY-SA 3.0). Model outputs are subject to each provider's terms.
Much of the code in this repository was written with Claude Code as a pair programmer; commits with a `Co-Authored-By` line are the ones it helped with. The experimental design, the data collection and the interpretation are mine, and
every number above is read from a file under `results/`.
