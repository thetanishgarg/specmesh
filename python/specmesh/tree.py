"""Draft trees.

A draft tree hangs off the *root*, the position right after the committed sequence.
Nodes are stored in topological order (every parent index is smaller than its child's),
so a prefix of the node list is always a valid tree. This makes truncation to a node
budget trivial on the server.

Each node carries
* ``parent``        index of the parent node, or -1 for children of the root;
* ``token``         the drafted token;
* ``multiplicity``  how many i.i.d. draws produced this token (sampled mode only; >= 1);
* ``drafter``       small integer id of the drafter that proposed it (for statistics);
* ``child_q``       for sampled mode: the sparse distribution the node's children were
                    drawn from (``None`` for leaves and in greedy mode).

The root's children were drawn from ``root_q``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from .sampling import SparseDist

MAX_NODES = 1024
MAX_MULTIPLICITY = 255


@dataclass
class DraftNode:
    parent: int
    token: int
    multiplicity: int = 1
    drafter: int = 0
    child_q: SparseDist | None = None
    # client-side bookkeeping, never sent over the wire
    est_accept: float = 0.0
    path_value: float = 0.0
    depth: int = 1


@dataclass
class DraftTree:
    root_q: SparseDist | None = None
    nodes: list[DraftNode] = field(default_factory=list)

    # ------------------------------------------------------------------ construction
    def add(
        self,
        parent: int,
        token: int,
        *,
        multiplicity: int = 1,
        drafter: int = 0,
        est_accept: float = 0.0,
        path_value: float = 0.0,
    ) -> int:
        if parent >= len(self.nodes) or parent < -1:
            raise ValueError("parent must be -1 or an existing node index")
        if len(self.nodes) >= MAX_NODES:
            raise ValueError(f"tree exceeds {MAX_NODES} nodes")
        depth = 1 if parent < 0 else self.nodes[parent].depth + 1
        self.nodes.append(
            DraftNode(
                parent=parent,
                token=int(token),
                multiplicity=int(multiplicity),
                drafter=int(drafter),
                est_accept=float(est_accept),
                path_value=float(path_value),
                depth=depth,
            )
        )
        return len(self.nodes) - 1

    def set_child_q(self, node: int, q: SparseDist) -> None:
        if node < 0:
            self.root_q = q
        else:
            self.nodes[node].child_q = q

    def child_q(self, node: int) -> SparseDist | None:
        return self.root_q if node < 0 else self.nodes[node].child_q

    # ------------------------------------------------------------------ queries
    def __len__(self) -> int:
        return len(self.nodes)

    def children(self, node: int) -> list[int]:
        return [i for i, n in enumerate(self.nodes) if n.parent == node]

    def children_map(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {-1: []}
        for i in range(len(self.nodes)):
            out[i] = []
        for i, n in enumerate(self.nodes):
            out[n.parent].append(i)
        return out

    def path(self, node: int) -> list[int]:
        """Node indices from the root's child down to ``node``."""
        out: list[int] = []
        while node >= 0:
            out.append(node)
            node = self.nodes[node].parent
        return out[::-1]

    def path_tokens(self, node: int) -> list[int]:
        return [self.nodes[i].token for i in self.path(node)]

    def depth(self) -> int:
        return max((n.depth for n in self.nodes), default=0)

    def leaves(self) -> list[int]:
        has_child = {n.parent for n in self.nodes}
        return [i for i in range(len(self.nodes)) if i not in has_child]

    def iter_edges(self) -> Iterator[tuple[int, int]]:
        for i, n in enumerate(self.nodes):
            yield n.parent, i

    def ancestor_mask(self) -> np.ndarray:
        """Boolean ``[n, n]`` matrix: ``mask[i, j]`` is True when j is i or an ancestor of i."""
        n = len(self.nodes)
        mask = np.zeros((n, n), dtype=bool)
        for i, node in enumerate(self.nodes):
            if node.parent >= 0:
                mask[i] = mask[node.parent]
            mask[i, i] = True
        return mask

    # ------------------------------------------------------------------ validation
    def validate(self, *, sampled: bool) -> None:
        """Raise ``ValueError`` if the tree is malformed for the given mode."""
        if len(self.nodes) > MAX_NODES:
            raise ValueError("too many nodes")
        seen: dict[tuple[int, int], int] = {}
        for i, n in enumerate(self.nodes):
            if not (-1 <= n.parent < i):
                raise ValueError(f"node {i}: parent {n.parent} breaks topological order")
            if n.token < 0:
                raise ValueError(f"node {i}: negative token")
            if not (1 <= n.multiplicity <= MAX_MULTIPLICITY):
                raise ValueError(f"node {i}: multiplicity out of range")
            key = (n.parent, n.token)
            if key in seen:
                raise ValueError(f"node {i}: duplicate sibling token {n.token}")
            seen[key] = i
            if not sampled and n.multiplicity != 1:
                raise ValueError("multiplicity must be 1 in greedy mode")
        if sampled:
            cmap = self.children_map()
            for parent, kids in cmap.items():
                if not kids:
                    continue
                q = self.child_q(parent)
                if q is None:
                    raise ValueError(f"sampled tree: node {parent} has children but no child_q")
                for k in kids:
                    if q.prob(self.nodes[k].token) <= 0.0:
                        raise ValueError(
                            f"sampled tree: token {self.nodes[k].token} has zero mass in its q"
                        )

    # ------------------------------------------------------------------ transforms
    def truncated(
        self, max_nodes: int, max_depth: int | None = None, *, sampled: bool = False
    ) -> DraftTree:
        """A valid sub-tree within ``max_nodes`` and ``max_depth``.

        Greedy mode keeps nodes individually in topological order.

        Sampled mode must keep or drop each *sibling group* (all draws taken at one node)
        as a unit, and charges a group its number of draws (the sum of multiplicities),
        which the drafter fixed before sampling. Keeping only some of a group's draws, or
        letting a group's own draws decide whether it fits, would bias the verifier.
        """
        out = DraftTree(root_q=self.root_q)
        remap: dict[int, int] = {-1: -1}
        group_cost: dict[int, int] = {}
        for n in self.nodes:
            group_cost[n.parent] = group_cost.get(n.parent, 0) + (n.multiplicity if sampled else 1)
        group_keep: dict[int, bool] = {}
        used = 0
        for i, n in enumerate(self.nodes):
            if n.parent not in remap:
                continue
            if max_depth is not None and n.depth > max_depth:
                continue
            if sampled:
                if n.parent not in group_keep:
                    cost = group_cost[n.parent]
                    keep = used + cost <= max_nodes
                    group_keep[n.parent] = keep
                    if keep:
                        used += cost
                if not group_keep[n.parent]:
                    continue
            else:
                if used >= max_nodes:
                    break
                used += 1
            j = out.add(
                remap[n.parent],
                n.token,
                multiplicity=n.multiplicity,
                drafter=n.drafter,
                est_accept=n.est_accept,
                path_value=n.path_value,
            )
            out.nodes[j].child_q = n.child_q
            remap[i] = j
        if sampled:
            # a kept node whose child group was dropped must not advertise a child_q
            kept_parents = {n.parent for n in out.nodes}
            for j, node in enumerate(out.nodes):
                if j not in kept_parents:
                    node.child_q = None
            if -1 not in kept_parents:
                out.root_q = None
        return out

    @staticmethod
    def chain(tokens: list[int], drafter: int = 0) -> DraftTree:
        """A linear (non-branching) greedy draft."""
        t = DraftTree()
        parent = -1
        for tok in tokens:
            parent = t.add(parent, tok, drafter=drafter)
        return t
