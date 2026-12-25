/**
 * Draft tree builder (algorithm A2) for the browser, a port of
 * `specmesh/algorithms/tree_builder.py`: best-first growth by path value, stopping when a
 * node's path value is worth less than its time cost at the current throughput.
 */

import type { Drafter } from "./drafters.js";
import { mulberry32, SamplingParams, SparseDist } from "./sampling.js";
import { DraftTree } from "./tree.js";

const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);

/** Online logistic calibrator: P(accept) from draft probability, entropy and depth. */
export class Calibrator {
  w = [0, 1, 0, 0];
  private g2 = [1e-2, 1e-2, 1e-2, 1e-2];
  constructor(
    private lr = 0.3,
    readonly hi = 0.999,
    readonly lo = 0.01,
  ) {}
  static features(q: number, entropy: number, depth: number): number[] {
    const p = clamp(q, 1e-4, 1 - 1e-4);
    return [1, Math.log(p / (1 - p)), entropy, Math.min(depth, 16) / 8];
  }
  predict(x: number[]): number {
    const z = clamp(this.w.reduce((a, w, i) => a + w * x[i], 0), -30, 30);
    return clamp(1 / (1 + Math.exp(-z)), this.lo, this.hi);
  }
  update(x: number[], accepted: boolean): void {
    const z = clamp(this.w.reduce((a, w, i) => a + w * x[i], 0), -30, 30);
    const p = 1 / (1 + Math.exp(-z));
    for (let i = 0; i < this.w.length; i++) {
      const g = (p - (accepted ? 1 : 0)) * x[i];
      this.g2[i] += g * g;
      this.w[i] -= (this.lr * g) / Math.sqrt(this.g2[i]);
    }
  }
}

export interface CostModel {
  tEval: number; // seconds per drafter evaluation on this device
  tVnode: number; // server seconds per verified node (from the server's policy)
  rtt: number;
}

export interface BuildLimits {
  maxNodes: number;
  maxDepth: number;
  branching: number;
  draws: number;
  timeBudget: number; // seconds
}

export interface Built {
  tree: DraftTree;
  feats: number[][];
  seconds: number;
  evals: number;
}

export class TreeBuilder {
  calib = new Calibrator();
  limits: BuildLimits = { maxNodes: 32, maxDepth: 12, branching: 3, draws: 2, timeBudget: 0.15 };
  /** The target's vocabulary size; 0 = unknown. */
  vocabSize = 0;
  private rand = mulberry32(0x5eed);

  async build(context: number[], drafter: Drafter, params: SamplingParams, lam: number, cost: CostModel): Promise<Built> {
    const t0 = performance.now();
    const out: Built = { tree: new DraftTree(), feats: [], seconds: 0, evals: 0 };
    const lim = this.limits;
    const tree = out.tree;
    const sampled = params.temperature > 0;
    const evalAt = async (node: number): Promise<SparseDist | null> => {
      out.evals++;
      const ctx = node < 0 ? context : context.concat(tree.pathTokens(node));
      const q = await drafter.dist(ctx, params);
      if (!q || !this.vocabSize || q.tokens.every((t) => t < this.vocabSize)) return q;
      // a drafter with a larger vocabulary: condition on the tokens the target has, before
      // any draw, so this is still the distribution drafts come from
      const keep = q.tokens.map((_, i) => i).filter((i) => q.tokens[i] < this.vocabSize);
      return keep.length ? new SparseDist(keep.map((i) => q.tokens[i]), keep.map((i) => q.weights[i])) : null;
    };
    const elapsed = () => (performance.now() - t0) / 1000;
    // frontier of candidate nodes (greedy) or expansions (sampled), max-heap by value
    type Cand = { value: number; parent: number; token: number; feat: number[] };
    const heap: Cand[] = [];
    const push = (c: Cand) => {
      heap.push(c);
      heap.sort((a, b) => b.value - a.value);
    };
    if (!sampled) {
      const q0 = await evalAt(-1);
      if (!q0) return this.finish(out, t0);
      this.pushChildren(q0, -1, 1, 1, push, lim.branching);
      // the first draft is already paid for: a slow device must not throw it away
      while (heap.length && tree.length < lim.maxNodes && (!tree.length || elapsed() < lim.timeBudget)) {
        const c = heap.shift()!;
        if (c.value < lam * cost.tVnode) break;
        const i = tree.add(c.parent, c.token, { drafter: drafter.id, pathValue: c.value });
        out.feats.push(c.feat);
        const depth = tree.nodes[i].depth;
        if (depth >= lim.maxDepth || c.value * this.calib.hi < lam * (cost.tEval + cost.tVnode)) continue;
        if (elapsed() > lim.timeBudget) continue;
        const q = await evalAt(i);
        if (q) this.pushChildren(q, i, c.value, depth + 1, push, lim.branching);
      }
      return this.finish(out, t0);
    }
    // sampled: expand a node by drawing `draws` samples and adding them all at once
    const expand: { value: number; node: number }[] = [{ value: 1, node: -1 }];
    while (expand.length && elapsed() < lim.timeBudget) {
      expand.sort((a, b) => b.value - a.value);
      const { value, node } = expand.shift()!;
      const depth = node < 0 ? 0 : tree.nodes[node].depth;
      if (depth >= lim.maxDepth || tree.length + lim.draws > lim.maxNodes) continue;
      if (value * this.calib.hi < lam * (cost.tEval + cost.tVnode)) break;
      const q = await evalAt(node);
      if (!q) continue;
      const ent = q.entropy();
      const ests = q.probs.map((p) => this.calib.predict(Calibrator.features(p, ent, depth + 1)));
      const single = q.probs.reduce((a, p, i) => a + p * ests[i], 0);
      const pAny = 1 - Math.pow(1 - single, lim.draws);
      if (value * pAny < lam * lim.draws * cost.tVnode) continue;
      const counts = new Map<number, number>();
      for (let k = 0; k < lim.draws; k++) {
        const x = q.sample(this.rand);
        counts.set(x, (counts.get(x) ?? 0) + 1);
      }
      tree.setChildQ(node, q);
      for (const [x, mult] of counts) {
        const pv = (value * pAny * mult) / lim.draws;
        const i = tree.add(node, x, { multiplicity: mult, drafter: drafter.id, pathValue: pv });
        out.feats.push(Calibrator.features(q.prob(x), ent, depth + 1));
        expand.push({ value: pv, node: i });
      }
    }
    return this.finish(out, t0);
  }

  private pushChildren(q: SparseDist, parent: number, value: number, depth: number, push: (c: any) => void, branching: number) {
    const ent = q.entropy();
    const order = q.tokens.map((t, i) => [t, q.probs[i]] as const).sort((a, b) => b[1] - a[1]).slice(0, branching);
    for (const [tok, p] of order) {
      const feat = Calibrator.features(p, ent, depth);
      push({ value: value * this.calib.predict(feat), parent, token: tok, feat });
    }
  }

  private finish(out: Built, t0: number): Built {
    out.seconds = (performance.now() - t0) / 1000;
    return out;
  }

  /** Learn from a verdict (greedy mode: every child of every visited node was tested). */
  learn(built: Built, accepted: number[], sampled: boolean, bonus: boolean): void {
    const tree = built.tree;
    const visited = [-1, ...accepted];
    const acc = new Set(accepted);
    if (!sampled) {
      for (const v of visited) for (const c of tree.children(v)) this.calib.update(built.feats[c], acc.has(c));
    } else {
      for (const a of accepted) this.calib.update(built.feats[a], true);
      if (!bonus) for (const c of tree.children(visited[visited.length - 1])) this.calib.update(built.feats[c], false);
    }
  }
}
