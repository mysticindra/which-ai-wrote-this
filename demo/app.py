"""Gradio app: paste a text -> ensemble probabilities over 12 sources, highlighted words, warnings.

Runs on CPU. The roberta half is loaded from a Hugging Face model repo (or a local folder via the
ROBERTA_ID environment variable); the baseline half and the calibration ship with the app.
"""
import json
import os
import re

import gradio as gr
import numpy as np

from detector import DATE_RE, LOCATION_RE, MARKDOWN_RE, Detector, mask

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
ROBERTA_ID = os.environ.get("ROBERTA_ID", "redorigins2/which-ai-wrote-this-roberta")
CHECK = json.load(open(os.path.join(ART, "artifact_check.json"), encoding="utf-8"))
PARAMS = CHECK["params"]
LOW_CONF = PARAMS["low_confidence_threshold"]
D = Detector(ART, roberta=ROBERTA_ID)
D._load_roberta()  # load once at start-up so the first request is not slow

NAMES = {
    "human": "Human (Dolly answers)",
    "claude-sonnet-5.5": "Claude Sonnet 5.5 (Claude.ai app)",
    "gemini-4-hydrogen": "Gemini Hydrogen (Gemini app)",
}
nice = lambda l: NAMES.get(l, l)  # noqa: E731

FT = CHECK["full_text_test"]
CURVE = {c["n_words"]: c for c in CHECK["length_curve_single_full_text_model"]}
pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731


def reliability(top):
    """How often a top score in this range was right on the test split (nothing was tuned on it)."""
    for b in CHECK["confidence_bins"]["test"]:
        lo, hi = (float(x) for x in b["top_prob"].split("-"))
        if lo <= top < hi + (1e-9 if hi >= 1 else 0):
            return b
    return CHECK["confidence_bins"]["test"][-1]


def analyse(raw):
    raw = (raw or "").strip()
    if not raw:
        return "Paste a text first.", None, "", "", ""
    n_words = len(raw.split())
    warnings = []
    if n_words < 25:
        warnings.append(f"**Very short ({n_words} words).** On the first 25 words of test texts this model was right "
                        f"{pct(CURVE[25]['accuracy'])} of the time (chance is 8%). Treat the result as a weak hint.")
    elif n_words < 50:
        warnings.append(f"**Short ({n_words} words).** At 25-49 words this model was right about {pct(CURVE[25]['accuracy'])}-"
                        f"{pct(CURVE[50]['accuracy'])} of the time on test texts.")
    elif n_words < 100:
        warnings.append(f"**Short ({n_words} words).** At 50-99 words it was right about {pct(CURVE[50]['accuracy'])}-"
                        f"{pct(CURVE[100]['accuracy'])} of the time.")
    elif n_words < 150:
        warnings.append(f"**Medium length ({n_words} words).** At 100-149 words it was right about "
                        f"{pct(CURVE[100]['accuracy'])}-{pct(CURVE[150]['accuracy'])} of the time.")
    if not MARKDOWN_RE.search(raw):
        warnings.append("**No markdown formatting found** (no `**`, `#`, bullets, tables). Claude and Gemini texts usually "
                        "carry formatting, and the detectors use it. When I removed markdown from the test texts, the ensemble "
                        "lost 7.4 points of accuracy and Gemini's F1 fell from 0.93 to 0.64 (Claude's from 0.96 to 0.82). "
                        "Text copied out of a chat window often arrives without it, so expect Claude and Gemini to be under-called.")
    letters = [c for c in raw if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.9:
        warnings.append("**This does not look like English.** Everything here was trained on English answers only.")

    res = D.predict(raw)
    probs = res["probs"]
    order = np.argsort(-probs)
    top = int(order[0])
    top_p = float(probs[top])
    if D.n_roberta_tokens(res["text"]) > 512:
        warnings.append("**Long text.** The roberta half reads only the first 512 tokens (roughly 350-400 words); "
                        "the n-gram half reads everything.")
    base_top, rob_top = int(res["base_probs"].argmax()), int(res["rob_probs"].argmax())
    if base_top != rob_top:
        warnings.append(f"**The two halves disagree:** the n-gram model says {nice(D.labels[base_top])}, "
                        f"roberta says {nice(D.labels[rob_top])}. The ensemble weighs them 60/40.")
    if top_p < LOW_CONF:
        warnings.append(f"**Weak result.** The top score is only {top_p:.2f}. In the test split, predictions with a top score "
                        f"below {LOW_CONF} were right {pct(CHECK['below_low_confidence']['test_n_acc'][1])} of the time.")
    masked_hits = [m.group(0) for m in list(LOCATION_RE.finditer(raw)) + list(DATE_RE.finditer(raw))]
    if masked_hits:
        shown = ", ".join(f"`{h}`" for h in list(dict.fromkeys(masked_hits))[:8])
        note = f"Before analysis, {len(masked_hits)} word(s) were masked as `[LOC]`/`[DATE]`, exactly as in training: {shown}."
        if any(h.lower() == "may" for h in masked_hits):
            note += (" This includes the ordinary verb \"may\": the date mask is case-insensitive, so it also hits "
                     "\"it may rain\". This is a known quirk (see below); it did not change accuracy in my check.")
        warnings.append(note)

    label = {nice(l): float(p) for l, p in zip(D.labels, probs)}
    rel = reliability(top_p)
    summary = (f"### Best guess: {nice(D.labels[top])}\n\n"
               f"Top score {top_p:.2f}. In the test split, a top score in the {rel['top_prob']} range was right "
               f"{pct(rel['accuracy'])} of the time ({rel['n']} texts). The scores are not calibrated probabilities (see below).")

    words, spans, scores, ngrams, lin = D.attribute(res["text"], top)
    page = D.render_html(res["text"], spans, scores)
    top_ngrams = [(g, v) for g, v, _ in ngrams if v > 0 and re.search(r"\w", g)][:8]
    explain = (f"**Words that pushed the n-gram model toward {nice(D.labels[top])}** (darker = stronger; hover for the number; "
               f"text shown after masking):\n\n")
    ng = "\n".join(f"- `{g}` ({v:+.2f})" for g, v in top_ngrams) or "- (no word n-gram stood out)"
    explain_tail = (f"\n\nStrongest word 1-2-grams:\n{ng}\n\n"
                    "This explains the **n-gram half only** (60% of the vote). The roberta half has no explanation here. "
                    "Highlights show what the linear model learned to associate with this source in the training data: "
                    "that is correlation, not proof of who wrote the text, and it is the n-gram model's score for this class "
                    f"even when the n-gram model alone would have picked something else.")
    return summary + ("\n\n" + "\n\n".join("- " + w for w in warnings) if warnings else ""), label, explain, page, explain_tail


LIMITS = f"""
## Read this before trusting a result

**What it is.** A research demo, not a verdict. It is an ensemble of two classifiers: a linear model on character and word
n-grams (60%) and a fine-tuned `roberta-base` (40%). On held-out prompts it picks the right one of **12 sources** for
**{pct(FT['accuracy'])} of texts** (accuracy {FT['accuracy']:.3f}, macro-F1 {FT['macro_f1']:.3f}, {FT['n']} test texts,
chance 8%). That is far from reliable. **Do not use it to accuse anyone of using AI** (homework, jobs, journalism).

**Only 12 possible answers.** Human (answers from the Dolly-15k dataset), nine open models (Qwen2.5 3B and 7B, Qwen3 8B, Llama 3.1 8B,
Llama 3.2 3B, Mistral 7B, Phi-4 mini, OLMo 2 7B, SmolLM2 1.7B), Claude Sonnet 5.5 and Gemini Hydrogen. Text from ChatGPT, DeepSeek,
other versions, or a human who is not like a Dolly annotator is still forced onto one of these twelve.

**Narrow training data.** One answer per prompt per source: 1,000 English prompts for the human and open-model classes, 150 of them for Claude and Gemini
(open Q&A, brainstorming, creative writing, general Q&A). Essays, code, emails, translations, rewritten or edited text were never tested. The open models were run by me
with one fixed setup. Claude and Gemini texts were collected by hand from their chat apps, so they have only 85 and 90 training
texts each and **43 and 45 test texts**: their per-class numbers carry roughly plus or minus 7 points of sampling noise.

**Length matters a lot.** This demo uses one model for every length. On the first 25 / 50 / 100 / 150 words of the test texts it
scored {pct(CURVE[25]['accuracy'])} / {pct(CURVE[50]['accuracy'])} / {pct(CURVE[100]['accuracy'])} / {pct(CURVE[150]['accuracy'])}.

**Formatting is part of the signal.** Stripping markdown from test texts dropped accuracy from 58.2% to 50.7% (Gemini F1 0.93 to 0.64,
Claude 0.96 to 0.82). Masking locations and dates, or removing the rows that leaked them, changed nothing measurable.

**Scores are not probabilities.** The averaged scores run under-confident (expected calibration error 0.087). The line under the best guess says
how often a score in that range was actually right on the test split.

**Highlights are only for the n-gram half,** they show learned correlations, and they are not evidence about any single text.

**Known quirk: "may" becomes `[DATE]`.** The masking step (identical in training and here) replaces month names with `[DATE]`, and
the pattern is case-insensitive, so the ordinary verb "may" is masked too (it happened in at least 826 of the 10,291 texts, and the mask treats every source alike).
It is applied equally everywhere and made no difference to accuracy when I compared with unmasked text (baseline 54.7% vs 54.2%, ensemble 58.2% vs 58.0%),
but it does hide a real stylistic habit.

**Privacy.** The app does not store what you paste. (Hugging Face may keep ordinary server logs.)

Code, results and the full write-up of how these numbers were measured: the project repository
(<https://github.com/mysticindra/which-ai-wrote-this>). Models: [roberta](https://huggingface.co/{ROBERTA_ID}).
"""

with gr.Blocks(title="Which AI wrote this?") as demo:
    gr.Markdown("# Which AI wrote this?\nPaste a text and see which of 12 sources (a human, nine open models, Claude, Gemini) it most resembles, "
                "and which words drove the guess. Please read the limits below the result.")
    inp = gr.Textbox(label="Text to analyse (English, ideally 150+ words, formatting kept)", lines=12, max_lines=30)
    btn = gr.Button("Analyse", variant="primary")
    summary = gr.Markdown()
    out_label = gr.Label(label="Ensemble scores over the 12 sources", num_top_classes=12)
    explain = gr.Markdown()
    page = gr.HTML()
    tail = gr.Markdown()
    btn.click(analyse, inp, [summary, out_label, explain, page, tail], api_name="analyse")
    gr.Markdown(LIMITS)

if __name__ == "__main__":
    demo.launch()
