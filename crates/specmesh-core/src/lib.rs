//! SpecMesh core: the SMP/1 wire format, draft trees, the chain hash and greedy verification.
//!
//! This crate is the Rust implementation of the protocol specified in `proto/SMP1.md`. It is
//! byte-for-byte compatible with the Python and TypeScript implementations; all three are
//! checked against the shared vectors in `proto/testvectors/smp1.json`.

pub mod chainhash;
pub mod frames;
pub mod tree;
pub mod verify;

pub use frames::{
    decode, encode, frame_stream, FinishReason, Frame, FrameType, ProtocolError, StreamDecoder,
};
pub use tree::{DraftNode, DraftTree, SparseDist};
