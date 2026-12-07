//! Chain hash of a token sequence: `h0 = [0; 16]`, `h(n+1) = BLAKE2b-128(h(n) || u32_le(token))`.

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;

pub const HASH_LEN: usize = 16;
pub type Digest = [u8; HASH_LEN];

pub fn step(h: &Digest, token: u32) -> Digest {
    let mut hasher = Blake2bVar::new(HASH_LEN).expect("valid output size");
    hasher.update(h);
    hasher.update(&token.to_le_bytes());
    let mut out = [0u8; HASH_LEN];
    hasher
        .finalize_variable(&mut out)
        .expect("output size matches");
    out
}

pub fn of(tokens: &[u32]) -> Digest {
    tokens.iter().fold([0u8; HASH_LEN], |h, &t| step(&h, t))
}

/// Incrementally maintained chain hash plus length.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChainHash {
    pub digest: Digest,
    pub length: usize,
}

impl ChainHash {
    pub fn new(tokens: &[u32]) -> Self {
        let mut c = ChainHash::default();
        c.extend(tokens);
        c
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.digest = step(&self.digest, t);
            self.length += 1;
        }
    }
}
