// JavaScript port of demo/detector.py (n-gram half + masking + attribution). No dependencies.
// Checked against the Python implementation by web/test/ (see src/build_web.py for the reference vectors).

export const LOCATION_RE = /\b(India|Indian|Indians|rupees?|Rs\.?|lakhs?|crores?|SEBI|NSE|BSE|MCX|IRCTC|NCERT|EPF|PPF|NPS|ELSS|Amul|Delhi|Mumbai|Bengaluru|Bangalore|Chennai|Kolkata|Hyderabad|Pune|Goa|Kerala|Rajasthan|your timezone|where you are|since you're in)\b|₹/gi;
export const DATE_RE = /\b(January|February|March|April|May|June|July|August|September|October|November|December|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|mid-December|this weekend|right now|these days|this year|2025|2026|2027)\b/gi;
export const MARKDOWN_RE = /(\*\*|__|^#{1,6}\s|^\s*[-*+]\s|^\s*\d+[.)]\s|`|\[[^\]]*\]\([^)]*\)|^\s*>\s|^\s*\|)/m;
// Python's \b\w+\b|[^\w\s]  (\w = letters, numbers, underscore)
const WORD_TOKEN_RE = /[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]/gu;

export function mask(text) {
  return text.replace(LOCATION_RE, "[LOC]").replace(DATE_RE, "[DATE]");
}

export function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

// sklearn's char_wb analyzer for one (already lowercased) word, on code points
export function charWbNgrams(word, lo = 2, hi = 5) {
  const w = [" ", ...Array.from(word), " "];
  const out = [];
  for (let n = lo; n <= hi; n++) {
    let offset = 0;
    out.push(w.slice(0, n).join(""));
    while (offset + n < w.length) {
      offset += 1;
      out.push(w.slice(offset, offset + n).join(""));
    }
    if (offset === 0) break;
  }
  return out;
}

function percentile(sorted, q) {  // numpy "linear"
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export class NgramModel {
  constructor(meta, vocabChar, vocabWord, buffer) {
    this.meta = meta;
    this.labels = meta.labels;
    this.nc = meta.n_char;
    this.nw = meta.n_word;
    this.nClasses = this.labels.length;
    const F = this.nc + this.nw;
    const f32 = new Float32Array(buffer);
    let o = 0;
    this.idfChar = f32.subarray(o, (o += this.nc));
    this.idfWord = f32.subarray(o, (o += this.nw));
    this.coef = f32.subarray(o, (o += this.nClasses * F));
    this.intercept = f32.subarray(o, (o += this.nClasses));
    if (o !== f32.length) throw new Error("weights.bin has an unexpected size");
    this.F = F;
    this.vocabWordList = vocabWord;
    this.charIdx = new Map(vocabChar.map((g, i) => [g, i]));
    this.wordIdx = new Map(vocabWord.map((g, i) => [g, i]));
  }

  // raw occurrence lists, exactly as the vectorisers see them
  _occurrences(text) {
    const charOcc = [];  // [wordIndex, featureIndex]
    const spans = [];
    for (const m of text.matchAll(/\S+/gu)) spans.push([m.index, m.index + m[0].length]);
    const words = spans.map(([a, b]) => text.slice(a, b));
    words.forEach((w, wi) => {
      for (const g of charWbNgrams(w.toLowerCase())) {
        const j = this.charIdx.get(g);
        if (j !== undefined) charOcc.push([wi, j]);
      }
    });
    // exactly as the word vectoriser: lowercase first, then tokenise (tokens never span whitespace)
    const toks = [];  // [wordIndex, token]
    words.forEach((w, wi) => { for (const m of w.toLowerCase().matchAll(WORD_TOKEN_RE)) toks.push([wi, m[0]]); });
    return { spans, words, charOcc, toks };
  }

  // tf-idf vector as Map(featureIndex -> value); char block first, word block offset by nc
  _vector(charOcc, toks) {
    const cc = new Map(), wc = new Map();
    for (const [, j] of charOcc) cc.set(j, (cc.get(j) || 0) + 1);
    for (let i = 0; i < toks.length; i++) {
      let j = this.wordIdx.get(toks[i][1]);
      if (j !== undefined) wc.set(j, (wc.get(j) || 0) + 1);
      if (i + 1 < toks.length) {
        j = this.wordIdx.get(toks[i][1] + " " + toks[i + 1][1]);
        if (j !== undefined) wc.set(j, (wc.get(j) || 0) + 1);
      }
    }
    const x = new Map();
    const block = (counts, idf, offset) => {
      let norm = 0;
      const v = new Map();
      for (const [j, c] of counts) {
        const val = (1 + Math.log(c)) * idf[j];
        v.set(j, val);
        norm += val * val;
      }
      norm = Math.sqrt(norm) || 1;
      for (const [j, val] of v) x.set(offset + j, val / norm);
    };
    block(cc, this.idfChar, 0);
    block(wc, this.idfWord, this.nc);
    return x;
  }

  scores(text) {
    const { charOcc, toks } = this._occurrences(text);
    const x = this._vector(charOcc, toks);
    const s = new Float64Array(this.nClasses);
    for (let c = 0; c < this.nClasses; c++) {
      let acc = this.intercept[c];
      const base = c * this.F;
      for (const [j, v] of x) acc += this.coef[base + j] * v;
      s[c] = acc;
    }
    return s;
  }

  // per-word contribution to class c's linear score (sum = score - intercept)
  attribute(text, c) {
    const { spans, words, charOcc, toks } = this._occurrences(text);
    const x = this._vector(charOcc, toks);
    const base = c * this.F;
    const occ = [];  // [wordIndex, combinedFeature, share]
    const counts = new Map();
    const bump = (j) => counts.set(j, (counts.get(j) || 0) + 1);
    for (const [wi, j] of charOcc) { occ.push([wi, j, 1.0]); bump(j); }
    for (let ti = 0; ti < toks.length; ti++) {
      const [wi, tk] = toks[ti];
      let j = this.wordIdx.get(tk);
      if (j !== undefined) { occ.push([wi, this.nc + j, 1.0]); bump(this.nc + j); }
      if (ti + 1 < toks.length) {
        j = this.wordIdx.get(tk + " " + toks[ti + 1][1]);
        if (j !== undefined) {
          occ.push([wi, this.nc + j, 0.5]);
          occ.push([toks[ti + 1][0], this.nc + j, 0.5]);
          bump(this.nc + j);
        }
      }
    }
    const scores = new Float64Array(words.length);
    for (const [wi, j, share] of occ) scores[wi] += (this.coef[base + j] * x.get(j) * share) / counts.get(j);
    const ngrams = [];
    let linear = 0;
    for (const [j, v] of x) {
      const contrib = this.coef[base + j] * v;
      linear += contrib;
      if (j >= this.nc) ngrams.push([this.vocabWordList[j - this.nc], contrib]);
    }
    ngrams.sort((a, b) => b[1] - a[1]);
    return { words, spans, scores, ngrams, linear };
  }
}

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");

// Blue background on words that push toward the class; darker = more; tooltip = contribution
export function renderHighlight(text, spans, scores, strength = 0.6) {
  const pos = Array.from(scores).filter((v) => v > 0).sort((a, b) => a - b);
  if (!pos.length) return `<div class="hl">${esc(text)}</div>`;
  const ref = Math.max(percentile(pos, 0.95), 1e-9);
  const out = [];
  let last = 0;
  spans.forEach(([a, b], i) => {
    out.push(esc(text.slice(last, a)));
    const seg = esc(text.slice(a, b));
    const level = Math.min(Math.max(scores[i] / ref, 0), 1);
    const tip = (scores[i] >= 0 ? "+" : "") + scores[i].toFixed(3);
    if (level >= 0.2) out.push(`<span title="${tip}" style="background:rgba(37,125,224,${(0.12 + strength * level).toFixed(2)})" class="w">${seg}</span>`);
    else out.push(`<span title="${tip}">${seg}</span>`);
    last = b;
  });
  out.push(esc(text.slice(last)));
  return `<div class="hl">${out.join("")}</div>`;
}

export async function loadNgramModel(base) {
  const [meta, vc, vw, buf] = await Promise.all([
    fetch(`${base}/meta.json`).then((r) => r.json()),
    fetch(`${base}/vocab_char.json`).then((r) => r.json()),
    fetch(`${base}/vocab_word.json`).then((r) => r.json()),
    fetch(`${base}/weights.bin`).then((r) => r.arrayBuffer()),
  ]);
  return new NgramModel(meta, vc, vw, buf);
}
