/** Draft trees (see `specmesh/tree.py`): nodes in topological order, parent -1 = root. */

import { SparseDist } from "./sampling.js";

export interface DraftNode {
  parent: number;
  token: number;
  multiplicity: number;
  drafter: number;
  childQ: SparseDist | null;
  /** client-side bookkeeping (never sent) */
  pathValue: number;
  depth: number;
}

export class DraftTree {
  rootQ: SparseDist | null = null;
  nodes: DraftNode[] = [];

  add(parent: number, token: number, opts: Partial<Pick<DraftNode, "multiplicity" | "drafter" | "pathValue">> = {}): number {
    if (parent < -1 || parent >= this.nodes.length) throw new Error("parent must be -1 or an existing node");
    const depth = parent < 0 ? 1 : this.nodes[parent].depth + 1;
    this.nodes.push({
      parent,
      token,
      multiplicity: opts.multiplicity ?? 1,
      drafter: opts.drafter ?? 0,
      childQ: null,
      pathValue: opts.pathValue ?? 0,
      depth,
    });
    return this.nodes.length - 1;
  }

  setChildQ(node: number, q: SparseDist): void {
    if (node < 0) this.rootQ = q;
    else this.nodes[node].childQ = q;
  }

  childQ(node: number): SparseDist | null {
    return node < 0 ? this.rootQ : this.nodes[node].childQ;
  }

  get length(): number {
    return this.nodes.length;
  }

  children(node: number): number[] {
    const out: number[] = [];
    this.nodes.forEach((n, i) => {
      if (n.parent === node) out.push(i);
    });
    return out;
  }

  pathTokens(node: number): number[] {
    const out: number[] = [];
    while (node >= 0) {
      out.push(this.nodes[node].token);
      node = this.nodes[node].parent;
    }
    return out.reverse();
  }

  validate(sampled: boolean): void {
    const seen = new Set<string>();
    this.nodes.forEach((n, i) => {
      if (n.parent < -1 || n.parent >= i) throw new Error(`node ${i}: parent breaks topological order`);
      if (n.multiplicity < 1 || n.multiplicity > 255) throw new Error(`node ${i}: multiplicity out of range`);
      const key = `${n.parent}:${n.token}`;
      if (seen.has(key)) throw new Error(`node ${i}: duplicate sibling token`);
      seen.add(key);
      if (!sampled && n.multiplicity !== 1) throw new Error("multiplicity must be 1 in greedy mode");
    });
    if (sampled) {
      for (let p = -1; p < this.nodes.length; p++) {
        const kids = this.children(p);
        if (!kids.length) continue;
        const q = this.childQ(p);
        if (!q) throw new Error(`sampled tree: node ${p} has children but no childQ`);
        for (const k of kids) if (q.prob(this.nodes[k].token) <= 0) throw new Error("drafted token has zero mass");
      }
    }
  }

  static chain(tokens: number[]): DraftTree {
    const t = new DraftTree();
    let parent = -1;
    for (const tok of tokens) parent = t.add(parent, tok);
    return t;
  }
}
