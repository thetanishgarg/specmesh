"""A readable demo model: real English text, no download, runs anywhere.

The target is an interpolated 6-gram word model over a short bundled corpus; the drafter
is a trigram model of the same text, so it is right on the easy stretches and wrong at the
branch points, the way a small draft model is. Greedy decoding from a prompt that appears
in the corpus continues the corpus, so demos print readable sentences.
"""

from .lm import DemoBackend, DemoDrafter, DemoTokenizer, NGramLM, corpus_tokens, load_corpus

__all__ = [
    "DemoBackend",
    "DemoDrafter",
    "DemoTokenizer",
    "NGramLM",
    "corpus_tokens",
    "load_corpus",
]
