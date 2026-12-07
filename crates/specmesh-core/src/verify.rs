//! Greedy tree verification (the deterministic half of algorithm A1).
//!
//! Accept the longest root-to-node path whose tokens equal the target's arg max at each
//! position, then append the target's own next token. Identical to plain greedy decoding.

use crate::tree::DraftTree;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyResult {
    pub accepted: Vec<usize>,
    pub tokens: Vec<u32>,
    pub bonus: bool,
}

/// `node_argmax[i]` is the target's arg max after node `i`.
pub fn verify_greedy(tree: &DraftTree, root_argmax: u32, node_argmax: &[u32]) -> VerifyResult {
    let mut cur: i32 = -1;
    let mut target = root_argmax;
    let mut accepted = Vec::new();
    loop {
        let kids = tree.children(cur);
        match kids
            .iter()
            .copied()
            .find(|&c| tree.nodes[c].token == target)
        {
            Some(c) => {
                accepted.push(c);
                cur = c as i32;
                target = node_argmax[c];
            }
            None => {
                let mut tokens: Vec<u32> = accepted.iter().map(|&i| tree.nodes[i].token).collect();
                tokens.push(target);
                return VerifyResult {
                    accepted,
                    tokens,
                    bonus: kids.is_empty(),
                };
            }
        }
    }
}
