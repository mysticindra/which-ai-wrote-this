// UI + ensemble logic. Port of demo/app.py: same warnings, same reliability lookup, same limitations text.
import { loadNgramModel, mask, softmax, renderHighlight, MARKDOWN_RE, LOCATION_RE, DATE_RE } from "./featurizer.js";
import { loadRoberta, robertaProbs } from "./roberta.js";

const qs = new URLSearchParams(location.search);
const MODEL_ID = qs.get("model") || "redorigins2/which-ai-wrote-this-roberta";
const LOCAL = qs.get("local");  // tests only: serve the model from a local folder
const $ = (id) => document.getElementById(id);
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const pct = (x) => `${Math.round(100 * x)}%`;
const NAMES = { "human": "Human (Dolly answers)", "claude-sonnet-5.5": "Claude Sonnet 5.5 (Claude.ai app)", "gemini-4-hydrogen": "Gemini Hydrogen (Gemini app)" };
const nice = (l) => NAMES[l] || l;

let ngram = null, rob = null, meta = null;

function setStatus(msg) { $("status").textContent = msg; }

function progressTracker() {
  const files = new Map();
  return (p) => {
    if (p && p.status === "progress" && p.total) {
      files.set(p.file, [p.loaded, p.total]);
      let l = 0, t = 0;
      for (const [a, b] of files.values()) { l += a; t += b; }
      $("bar").hidden = false;
      $("barfill").style.width = `${(100 * l) / t}%`;
      setStatus(`Downloading the roberta model: ${(l / 1e6).toFixed(0)} of ${(t / 1e6).toFixed(0)} MB (cached for next time)…`);
    }
  };
}

async function init() {
  try {
    setStatus("Loading the n-gram model (15 MB)…");
    ngram = await loadNgramModel("data");
    meta = ngram.meta;
    buildLimits();
    setStatus("Loading roberta…");
    rob = await loadRoberta({ modelId: MODEL_ID, localPath: LOCAL, onProgress: progressTracker() });
    await robertaProbs(rob, "warm up");
    $("bar").hidden = true;
    setStatus("Ready. Running on your device, nothing is uploaded.");
    $("input").disabled = false;
    $("go").disabled = false;
  } catch (e) {
    setStatus("Could not load the models: " + (e && e.message ? e.message : e) + ". This page needs a recent desktop browser with WebAssembly.");
    console.error(e);
  }
}

function reliability(top) {
  const bins = meta.check.confidence_bins.test;
  for (const b of bins) {
    const [lo, hi] = b.top_prob.split("-").map(Number);
    if (top >= lo && top < hi + (hi >= 1 ? 1e-9 : 0)) return b;
  }
  return bins[bins.length - 1];
}

export async function analyse(raw) {
  raw = (raw || "").trim();
  if (!raw) return null;
  const p = meta.params, check = meta.check;
  const curve = Object.fromEntries(check.length_curve_single_full_text_model.map((c) => [c.n_words, c]));
  const nWords = raw.split(/\s+/).filter(Boolean).length;
  const warnings = [];
  if (nWords < 25) warnings.push(`<b>Very short (${nWords} words).</b> On the first 25 words of test texts this model was right ${pct(curve[25].accuracy)} of the time (chance is 8%). Treat the result as a weak hint.`);
  else if (nWords < 50) warnings.push(`<b>Short (${nWords} words).</b> At 25-49 words this model was right about ${pct(curve[25].accuracy)}-${pct(curve[50].accuracy)} of the time on test texts.`);
  else if (nWords < 100) warnings.push(`<b>Short (${nWords} words).</b> At 50-99 words it was right about ${pct(curve[50].accuracy)}-${pct(curve[100].accuracy)} of the time.`);
  else if (nWords < 150) warnings.push(`<b>Medium length (${nWords} words).</b> At 100-149 words it was right about ${pct(curve[100].accuracy)}-${pct(curve[150].accuracy)} of the time.`);
  if (!MARKDOWN_RE.test(raw)) warnings.push("<b>No markdown formatting found</b> (no <code>**</code>, <code>#</code>, bullets, tables). Claude and Gemini texts usually carry formatting, and the detectors use it. When I removed markdown from the test texts, the ensemble lost 7.4 points of accuracy and Gemini's F1 fell from 0.93 to 0.64 (Claude's from 0.96 to 0.82). Text copied out of a chat window often arrives without it, so expect Claude and Gemini to be under-called.");
  const letters = Array.from(raw).filter((c) => /\p{L}/u.test(c));
  if (letters.length && letters.filter((c) => c.charCodeAt(0) < 128).length / letters.length < 0.9) warnings.push("<b>This does not look like English.</b> Everything here was trained on English answers only.");

  const text = mask(raw);
  const bs = ngram.scores(text);
  const r = await robertaProbs(rob, text);
  const pb = softmax(Array.from(bs, (v) => p.scale * v));
  const pf = softmax(r.probs.map((v) => Math.log(Math.max(v, 1e-12)) / p.temperature));
  const probs = pb.map((v, i) => p.weight_baseline * v + (1 - p.weight_baseline) * pf[i]);
  const argmax = (a) => a.indexOf(Math.max(...a));
  const top = argmax(probs), topP = probs[top];
  if (r.nTokens > 512) warnings.push("<b>Long text.</b> The roberta half reads only the first 512 tokens (roughly 350-400 words); the n-gram half reads everything.");
  const baseTop = argmax(pb), robTop = argmax(r.probs);
  if (baseTop !== robTop) warnings.push(`<b>The two halves disagree:</b> the n-gram model says ${esc(nice(ngram.labels[baseTop]))}, roberta says ${esc(nice(ngram.labels[robTop]))}. The ensemble weighs them 60/40.`);
  if (topP < p.low_confidence_threshold) warnings.push(`<b>Weak result.</b> The top score is only ${topP.toFixed(2)}. In the test split, predictions with a top score below ${p.low_confidence_threshold} were right ${pct(check.below_low_confidence.test_n_acc[1])} of the time.`);
  const hits = [...raw.matchAll(LOCATION_RE), ...raw.matchAll(DATE_RE)].map((m) => m[0]);
  if (hits.length) {
    const shown = [...new Set(hits)].slice(0, 8).map((h) => `<code>${esc(h)}</code>`).join(", ");
    let note = `Before analysis, ${hits.length} word(s) were masked as <code>[LOC]</code>/<code>[DATE]</code>, exactly as in training: ${shown}.`;
    if (hits.some((h) => h.toLowerCase() === "may")) note += " This includes the ordinary verb &ldquo;may&rdquo;: the date mask is case-insensitive, so it also hits &ldquo;it may rain&rdquo;. This is a known quirk (see below); it did not change accuracy in my check.";
    warnings.push(note);
  }

  const rel = reliability(topP);
  $("summary").innerHTML = `<h3>Best guess: ${esc(nice(ngram.labels[top]))}</h3><p>Top score ${topP.toFixed(2)}. In the test split, a top score in the ${rel.top_prob} range was right ${pct(rel.accuracy)} of the time (${rel.n} texts). The scores are not calibrated probabilities (see below).</p>`;
  $("warnings").innerHTML = warnings.map((w) => `<li>${w}</li>`).join("");
  const order = probs.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  $("bars").innerHTML = order.map(([v, i], k) => `<div class="row${k === 0 ? " top" : ""}"><div class="name">${esc(nice(ngram.labels[i]))}</div><div class="track"><div class="fill" style="width:${(100 * v).toFixed(1)}%"></div></div><div class="val">${v.toFixed(2)}</div></div>`).join("");

  const a = ngram.attribute(text, top);
  $("explain-head").innerHTML = `<b>Words that pushed the n-gram model toward ${esc(nice(ngram.labels[top]))}</b> (darker = stronger; hover for the number; text shown after masking):`;
  $("highlight").innerHTML = renderHighlight(text, a.spans, a.scores);
  const topNgrams = a.ngrams.filter(([g, v]) => v > 0 && /[\p{L}\p{N}_]/u.test(g)).slice(0, 8);
  $("explain-tail").innerHTML = `<p>Strongest word 1-2-grams:</p><ul>${topNgrams.map(([g, v]) => `<li><code>${esc(g)}</code> (+${v.toFixed(2)})</li>`).join("") || "<li>(no word n-gram stood out)</li>"}</ul>` +
    `<p>This explains the <b>n-gram half only</b> (60% of the vote). The roberta half has no explanation here. Highlights show what the linear model learned to associate with this source in the training data: that is correlation, not proof of who wrote the text, and it is the n-gram model's score for this class even when the n-gram model alone would have picked something else.</p>`;
  $("result").hidden = false;
  return { top: ngram.labels[top], topP, probs, warnings: warnings.length, nHighlighted: (document.querySelectorAll("#highlight .w") || []).length };
}

function buildLimits() {
  const c = meta.check, ft = c.full_text_test, w = meta.web_pipeline_check;
  const curve = Object.fromEntries(c.length_curve_single_full_text_model.map((x) => [x.n_words, x]));
  const acc = w ? w.int8.ensemble_accuracy : ft.accuracy, f1 = w ? w.int8.ensemble_macro_f1 : ft.macro_f1;
  $("limits").innerHTML = `
<h2>Read this before trusting a result</h2>
<p><b>What it is.</b> A research demo, not a verdict. It is an ensemble of two classifiers: a linear model on character and word n-grams (60%) and a fine-tuned <code>roberta-base</code> (40%). On held-out prompts it picks the right one of <b>12 sources</b> for <b>${pct(acc)} of texts</b> (accuracy ${acc.toFixed(3)}, macro-F1 ${f1.toFixed(3)}, ${ft.n} test texts, chance 8%). That is far from reliable. <b>Do not use it to accuse anyone of using AI</b> (homework, jobs, journalism).</p>
<p><b>About the numbers.</b> The browser runs roberta as a compressed int8 model (125 MB instead of 499 MB). ${w ? `On the same test texts the ensemble scores ${w.int8.ensemble_accuracy.toFixed(4)} accuracy with the int8 model and ${w.fp32.ensemble_accuracy.toFixed(4)} with the original (they give the same answer on ${pct(w.ensemble_argmax_agreement)} of texts). ` : ""}The by-length and by-score figures below were measured with the original model.</p>
<p><b>Only 12 possible answers.</b> Human (answers from the Dolly-15k dataset), nine open models (Qwen2.5 3B and 7B, Qwen3 8B, Llama 3.1 8B, Llama 3.2 3B, Mistral 7B, Phi-4 mini, OLMo 2 7B, SmolLM2 1.7B), Claude Sonnet 5.5 and Gemini Hydrogen. Text from ChatGPT, DeepSeek, other versions, or a human who is not like a Dolly annotator is still forced onto one of these twelve.</p>
<p><b>Narrow training data.</b> One answer per prompt per source: 1,000 English prompts for the human and open-model classes, 150 of them for Claude and Gemini (open Q&amp;A, brainstorming, creative writing, general Q&amp;A). Essays, code, emails, translations, rewritten or edited text were never tested. The open models were run by me with one fixed setup. Claude and Gemini texts were collected by hand from their chat apps, so they have only 85 and 90 training texts each and <b>43 and 45 test texts</b>: their per-class numbers carry roughly plus or minus 7 points of sampling noise.</p>
<p><b>Length matters a lot.</b> This demo uses one model for every length. On the first 25 / 50 / 100 / 150 words of the test texts it scored ${pct(curve[25].accuracy)} / ${pct(curve[50].accuracy)} / ${pct(curve[100].accuracy)} / ${pct(curve[150].accuracy)}.</p>
<p><b>Formatting is part of the signal.</b> Stripping markdown from test texts dropped accuracy from 58.2% to 50.7% (Gemini F1 0.93 to 0.64, Claude 0.96 to 0.82). Masking locations and dates, or removing the rows that leaked them, changed nothing measurable.</p>
<p><b>Scores are not probabilities.</b> The averaged scores run under-confident (expected calibration error 0.087). The line under the best guess says how often a score in that range was actually right on the test split.</p>
<p><b>Highlights are only for the n-gram half,</b> they show learned correlations, and they are not evidence about any single text.</p>
<p><b>Known quirk: &ldquo;may&rdquo; becomes <code>[DATE]</code>.</b> The masking step (identical in training and here) replaces month names with <code>[DATE]</code>, and the pattern is case-insensitive, so the ordinary verb &ldquo;may&rdquo; is masked too (it happened in at least 826 of the 10,291 texts, and the mask treats every source alike). It made no difference to accuracy when I compared with unmasked text (baseline 54.7% vs 54.2%, ensemble 58.2% vs 58.0%), but it does hide a real stylistic habit.</p>
<p><b>Privacy.</b> The page does not send what you paste anywhere: both models run in your browser. (It loads the transformers.js library and its WebAssembly runtime from the jsDelivr CDN, and the model files from Hugging Face.)</p>
<p>Code, results and the full write-up of how these numbers were measured: <a href="https://github.com/mysticindra/which-ai-wrote-this">the project repository</a>. Model: <a href="https://huggingface.co/${MODEL_ID}">${MODEL_ID}</a>.</p>`;
}

window.__app = { analyse, ready: init() };
$("go").addEventListener("click", async () => {
  $("go").disabled = true;
  const old = $("go").textContent;
  $("go").textContent = "Analysing…";
  try { await analyse($("input").value); } catch (e) { setStatus("Error: " + e.message); console.error(e); }
  $("go").textContent = old;
  $("go").disabled = false;
});
