"""SpecMesh: serve more users per GPU by letting client devices draft tokens.

Clients draft trees of candidate tokens; the server verifies them against the target
model with lossless speculative verification, so output is identical to running the
target alone.
"""

from ._version import __version__
from .sampling import SamplingParams, SparseDist
from .tree import DraftTree

__all__ = ["DraftTree", "SamplingParams", "SparseDist", "__version__"]
