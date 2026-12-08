/** Drafters for the browser: prompt/session lookup and neural models via transformers.js. */

import { processLogits, SamplingParams, SparseDist } from "./sampling.js";

export interface Drafter {
  readonly name: string;
  readonly id: number;
  /** Next-token draft distribution after `context`, or null when there is nothing to say. */
  dist(context: number[], params: SamplingParams): Promise<SparseDist | null>;
  reset?(): void;
  observe?(tokens: number[]): void;
}

/** Proposes the continuation of the longest earlier occurrence of the current suffix. */
export class LookupDrafter implements Drafter {
  readonly name = "lookup";
  readonly id = 2;
  private tokens: number[] = [];
  private index = new Map<string, number[]>();
  hits = 0;
  misses = 0;

  constructor(
    private maxNgram = 4,
    private minNgram = 1,
  ) {}

  reset(): void {
    this.tokens = [];
    this.index.clear();
  }

  observe(tokens: number[]): void {
    for (const t of tokens) {
      this.tokens.push(t);
      const end = this.tokens.length;
      for (let n = this.minNgram; n <= this.maxNgram; n++) {
        if (end - 1 >= n) {
          const key = `${n}:${this.tokens.slice(end - 1 - n, end - 1).join(",")}`;
          const list = this.index.get(key) ?? [];
          list.push(end - 1);
          this.index.set(key, list);
        }
      }
    }
  }

  async dist(context: number[]): Promise<SparseDist | null> {
    for (let n = this.maxNgram; n >= this.minNgram; n--) {
      if (context.length < n) continue;
      const list = this.index.get(`${n}:${context.slice(-n).join(",")}`);
      if (list && list.length) {
        const pos = list[list.length - 1];
        if (pos < this.tokens.length) {
          this.hits++;
          return SparseDist.oneHot(this.tokens[pos]);
        }
      }
    }
    this.misses++;
    return null;
  }
}

/**
 * Neural drafter running a small causal LM in the browser with transformers.js
 * (`@huggingface/transformers`, WebGPU when available, otherwise WASM).
 *
 * Status: written against transformers.js v3's model call API (`model({ input_ids })` returns
 * `logits`); needs a browser with a downloaded model to exercise, so CI covers it only by
 * type checking.
 */
export class TransformersDrafter implements Drafter {
  readonly name = "transformers";
  readonly id = 1;
  private model: any = null;
  private tf: any = null;

  constructor(
    private modelId: string,
    private opts: { device?: "webgpu" | "wasm"; dtype?: string; topK?: number } = {},
  ) {}

  static webgpuAvailable(): boolean {
    return typeof navigator !== "undefined" && "gpu" in navigator;
  }

  async load(onProgress?: (p: unknown) => void): Promise<void> {
    const moduleName = "@huggingface/transformers";
    this.tf = await import(/* @vite-ignore */ moduleName);
    this.model = await this.tf.AutoModelForCausalLM.from_pretrained(this.modelId, {
      device: this.opts.device ?? (TransformersDrafter.webgpuAvailable() ? "webgpu" : "wasm"),
      dtype: this.opts.dtype ?? "q4",
      progress_callback: onProgress,
    });
  }

  async dist(context: number[], params: SamplingParams): Promise<SparseDist | null> {
    if (!this.model) throw new Error("call load() first");
    const ids = BigInt64Array.from(context.map((t) => BigInt(t)));
    const input_ids = new this.tf.Tensor("int64", ids, [1, context.length]);
    const attention_mask = new this.tf.Tensor("int64", new BigInt64Array(context.length).fill(1n), [1, context.length]);
    const out = await this.model({ input_ids, attention_mask });
    const [, seq, vocab] = out.logits.dims as number[];
    const data = out.logits.data as Float32Array;
    const last = data.subarray((seq - 1) * vocab, seq * vocab);
    return SparseDist.fromDense(processLogits(last, params), this.opts.topK ?? 8);
  }
}

/**
 * An n-gram drafter trained on a token sequence: counts which token follows each context of
 * up to `order - 1` tokens and backs off to shorter contexts. Useful as a zero-download
 * drafter for a known domain (the demo server publishes its training text at `/v1/demo`).
 */
export class NGramDrafter implements Drafter {
  readonly name = "ngram";
  readonly id = 5;
  private tables: Map<string, Map<number, number>>[] = [];

  constructor(
    tokens: number[],
    private order = 3,
    private topK = 8,
  ) {
    for (let n = 0; n < order; n++) this.tables.push(new Map());
    for (let i = 0; i < tokens.length; i++) {
      for (let n = 0; n < order && i - n >= 0; n++) {
        const key = tokens.slice(i - n, i).join(",");
        const row = this.tables[n].get(key) ?? new Map<number, number>();
        row.set(tokens[i], (row.get(tokens[i]) ?? 0) + 1);
        this.tables[n].set(key, row);
      }
    }
  }

  async dist(context: number[], _params: SamplingParams): Promise<SparseDist | null> {
    for (let n = Math.min(this.order - 1, context.length); n >= 1; n--) {
      const row = this.tables[n].get(context.slice(context.length - n).join(","));
      if (!row) continue;
      const entries = [...row.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, this.topK);
      const total = entries.reduce((s, [, c]) => s + c, 0);
      return SparseDist.fromPairs(
        entries.map(([t]) => t),
        entries.map(([, c]) => c / total),
      );
    }
    return null;
  }
}
