//! Draft trees and sparse draft distributions.

use std::collections::HashSet;

pub const MAX_NODES: usize = 1024;

/// A distribution on a few tokens defined by u16 integer weights: `p_i = w_i / sum(w)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseDist {
    pub tokens: Vec<u32>,
    pub weights: Vec<u16>,
}

impl SparseDist {
    pub fn new(tokens: Vec<u32>, weights: Vec<u16>) -> Result<Self, String> {
        if tokens.len() != weights.len() {
            return Err("tokens and weights differ in length".into());
        }
        if tokens.is_empty() {
            return Err("empty distribution".into());
        }
        let mut seen = HashSet::new();
        for t in &tokens {
            if !seen.insert(*t) {
                return Err("duplicate tokens in sparse distribution".into());
            }
        }
        if weights.contains(&0) {
            return Err("weights must be in 1..=65535".into());
        }
        Ok(SparseDist { tokens, weights })
    }

    pub fn prob(&self, token: u32) -> f64 {
        let total: f64 = self.weights.iter().map(|&w| w as f64).sum();
        self.tokens
            .iter()
            .position(|&t| t == token)
            .map(|i| self.weights[i] as f64 / total)
            .unwrap_or(0.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftNode {
    pub parent: i32,
    pub token: u32,
    pub multiplicity: u8,
    pub drafter: u8,
    pub child_q: Option<SparseDist>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftTree {
    pub root_q: Option<SparseDist>,
    pub nodes: Vec<DraftNode>,
}

impl DraftTree {
    pub fn add(&mut self, parent: i32, token: u32) -> usize {
        self.nodes.push(DraftNode {
            parent,
            token,
            multiplicity: 1,
            drafter: 0,
            child_q: None,
        });
        self.nodes.len() - 1
    }

    pub fn chain(tokens: &[u32]) -> Self {
        let mut t = DraftTree::default();
        let mut parent = -1;
        for &tok in tokens {
            parent = t.add(parent, tok) as i32;
        }
        t
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn children(&self, node: i32) -> Vec<usize> {
        (0..self.nodes.len())
            .filter(|&i| self.nodes[i].parent == node)
            .collect()
    }

    pub fn depth(&self, node: usize) -> usize {
        let mut d = 1;
        let mut p = self.nodes[node].parent;
        while p >= 0 {
            d += 1;
            p = self.nodes[p as usize].parent;
        }
        d
    }

    pub fn path_tokens(&self, node: usize) -> Vec<u32> {
        let mut out = vec![self.nodes[node].token];
        let mut p = self.nodes[node].parent;
        while p >= 0 {
            out.push(self.nodes[p as usize].token);
            p = self.nodes[p as usize].parent;
        }
        out.reverse();
        out
    }

    /// Same rules as the Python `DraftTree.validate`.
    pub fn validate(&self, sampled: bool) -> Result<(), String> {
        if self.nodes.len() > MAX_NODES {
            return Err("too many nodes".into());
        }
        let mut siblings = HashSet::new();
        for (i, n) in self.nodes.iter().enumerate() {
            if n.parent < -1 || n.parent >= i as i32 {
                return Err(format!(
                    "node {i}: parent {} breaks topological order",
                    n.parent
                ));
            }
            if n.multiplicity == 0 {
                return Err(format!("node {i}: multiplicity out of range"));
            }
            if !siblings.insert((n.parent, n.token)) {
                return Err(format!("node {i}: duplicate sibling token {}", n.token));
            }
            if !sampled && n.multiplicity != 1 {
                return Err("multiplicity must be 1 in greedy mode".into());
            }
        }
        if sampled {
            for parent in std::iter::once(-1).chain(0..self.nodes.len() as i32) {
                let kids = self.children(parent);
                if kids.is_empty() {
                    continue;
                }
                let q = if parent < 0 {
                    self.root_q.as_ref()
                } else {
                    self.nodes[parent as usize].child_q.as_ref()
                };
                let q = q.ok_or_else(|| {
                    format!("sampled tree: node {parent} has children but no child_q")
                })?;
                for k in kids {
                    if q.prob(self.nodes[k].token) <= 0.0 {
                        return Err(format!(
                            "sampled tree: token {} has zero mass in its q",
                            self.nodes[k].token
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}
