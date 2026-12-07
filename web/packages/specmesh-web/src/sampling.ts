/**
 * Sparse draft distributions and logit processing, matching the Python reference
 * (`specmesh/sampling.py`) bit for bit where it matters: a draft distribution is defined by
 * u16 integer weights and its canonical probabilities are `w / sum(w)`.
 */

export const U16_MAX = 65535;

export interface SamplingParams {
  temperature: number;
  topK?: number;
  topP?: number;
  seed?: number | null;
  maxTokens: number;
  stopTokenIds?: number[];
  stop?: string[];
}

export function samplingToJson(p: SamplingParams): Record<string, unknown> {
  return {
    temperature: p.temperature,
    top_k: p.topK ?? 0,
    top_p: p.topP ?? 1.0,
    seed: p.seed ?? null,
    max_tokens: p.maxTokens,
    stop_token_ids: p.stopTokenIds ?? [],
    stop: p.stop ?? [],
  };
}

export class SparseDist {
  readonly probs: number[];

  constructor(
    readonly tokens: number[],
    readonly weights: number[],
  ) {
    if (tokens.length !== weights.length) throw new Error("tokens and weights differ in length");
    if (tokens.length === 0) throw new Error("empty distribution");
    if (new Set(tokens).size !== tokens.length) throw new Error("duplicate tokens in sparse distribution");
    for (const w of weights) {
      if (!Number.isInteger(w) || w < 1 || w > U16_MAX) throw new Error(`weight ${w} out of range 1..65535`);
    }
    const total = weights.reduce((a, b) => a + b, 0);
    this.probs = weights.map((w) => w / total);
  }

  prob(token: number): number {
    const i = this.tokens.indexOf(token);
    return i < 0 ? 0 : this.probs[i];
  }

  top(): [number, number] {
    let best = 0;
    for (let i = 1; i < this.probs.length; i++) if (this.probs[i] > this.probs[best]) best = i;
    return [this.tokens[best], this.probs[best]];
  }

  entropy(): number {
    return -this.probs.reduce((acc, p) => acc + p * Math.log(Math.max(p, 1e-300)), 0);
  }

  sample(rand: () => number): number {
    const u = rand();
    let acc = 0;
    for (let i = 0; i < this.tokens.length; i++) {
      acc += this.probs[i];
      if (u < acc) return this.tokens[i];
    }
    return this.tokens[this.tokens.length - 1];
  }

  static oneHot(token: number): SparseDist {
    return new SparseDist([token], [U16_MAX]);
  }

  /** Quantise positive masses to integer weights (largest becomes 65535), like Python. */
  static fromPairs(tokens: number[], probs: number[]): SparseDist {
    if (tokens.length === 0) throw new Error("empty distribution");
    const max = Math.max(...probs);
    if (!(max > 0)) throw new Error("all probabilities are zero");
    const merged = new Map<number, number>();
    tokens.forEach((t, i) => {
      const w = Math.floor((probs[i] / max) * U16_MAX + 0.5);
      if (w >= 1) merged.set(t, Math.min(U16_MAX, (merged.get(t) ?? 0) + w));
    });
    return new SparseDist([...merged.keys()], [...merged.values()]);
  }

  /** Top-k truncation of a dense distribution. */
  static fromDense(p: ArrayLike<number>, k = 8): SparseDist {
    const idx = Array.from({ length: p.length }, (_, i) => i);
    idx.sort((a, b) => p[b] - p[a] || a - b);
    const keep = idx.slice(0, Math.max(1, Math.min(k, p.length))).filter((i) => p[i] > 0);
    if (keep.length === 0) keep.push(idx[0]);
    return SparseDist.fromPairs(keep, keep.map((i) => p[i]));
  }
}

export function softmax(logits: ArrayLike<number>, temperature = 1): Float64Array {
  const n = logits.length;
  const out = new Float64Array(n);
  let m = -Infinity;
  for (let i = 0; i < n; i++) m = Math.max(m, logits[i] / temperature);
  let s = 0;
  for (let i = 0; i < n; i++) {
    out[i] = Math.exp(logits[i] / temperature - m);
    s += out[i];
  }
  for (let i = 0; i < n; i++) out[i] /= s;
  return out;
}

/** Distribution the drafter samples from (sampled mode) or ranks with (greedy mode). */
export function processLogits(logits: ArrayLike<number>, p: SamplingParams): Float64Array {
  if (p.temperature <= 0) return softmax(logits, 1);
  let probs = softmax(logits, p.temperature);
  const n = probs.length;
  if (p.topK && p.topK < n) {
    const sorted = Array.from(probs).sort((a, b) => b - a);
    const kth = sorted[p.topK - 1];
    probs = probs.map((x) => (x < kth ? 0 : x));
  }
  if (p.topP !== undefined && p.topP < 1) {
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
    const total = probs.reduce((a, b) => a + b, 0);
    let cum = 0;
    const keep = new Set<number>();
    for (const i of order) {
      keep.add(i);
      cum += probs[i] / total;
      if (cum >= p.topP) break;
    }
    probs = probs.map((x, i) => (keep.has(i) ? x : 0));
  }
  const s = probs.reduce((a, b) => a + b, 0);
  return probs.map((x) => x / s);
}

/** Small deterministic PRNG (mulberry32) for reproducible drafting. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
