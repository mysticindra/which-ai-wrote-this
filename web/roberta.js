// roberta (int8 ONNX) in the browser via transformers.js. Probabilities are a plain softmax of the logits.
import { AutoTokenizer, AutoModelForSequenceClassification, Tensor, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

export async function loadRoberta({ modelId, localPath = null, onProgress = () => {} }) {
  if (localPath) {            // used by the local tests only
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    env.localModelPath = localPath;
  }
  const tokenizer = await AutoTokenizer.from_pretrained(modelId, { progress_callback: onProgress });
  const model = await AutoModelForSequenceClassification.from_pretrained(modelId, { dtype: "q8", device: "wasm", progress_callback: onProgress });
  return { tokenizer, model };
}

export async function robertaProbs({ tokenizer, model }, text) {
  const full = Array.from(tokenizer(text, { truncation: false }).input_ids.data, Number);
  const nTokens = full.length;
  // transformers.js's own truncation drops the closing </s>; Python keeps it. Truncate by hand: 511 tokens + </s>.
  const ids = nTokens > 512 ? [...full.slice(0, 511), full[nTokens - 1]] : full;
  const mk = (arr) => new Tensor("int64", BigInt64Array.from(arr, BigInt), [1, arr.length]);
  const { logits } = await model({ input_ids: mk(ids), attention_mask: mk(ids.map(() => 1)) });
  const z = Array.from(logits.data);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return { probs: e.map((v) => v / s), ids, nTokens };
}
