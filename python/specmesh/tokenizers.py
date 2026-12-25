"""Tokenizers and chat formatting.

* :class:`ToyTokenizer` - readable synthetic words for the toy model and the demo.
* :class:`ByteTokenizer` - UTF-8 bytes plus a few specials; exact round trips.
* :class:`HFTokenizer`  - a Hugging Face tokenizer with its chat template.

Every tokenizer exposes a ``fingerprint`` so client and server can check they agree
before speculation starts: drafts in another vocabulary would simply never be accepted.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any, Protocol, cast

_SYLLABLES = [
    "ka",
    "lo",
    "mi",
    "ne",
    "ru",
    "sa",
    "ti",
    "vo",
    "ze",
    "ba",
    "do",
    "fe",
    "gu",
    "hi",
    "jo",
    "pa",
]


class Tokenizer(Protocol):
    vocab_size: int
    eos_token_ids: tuple[int, ...]

    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: Sequence[int]) -> str: ...

    def chat(self, messages: list[dict[str, Any]]) -> list[int]: ...

    @property
    def fingerprint(self) -> str: ...


def _fp(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:32]


class ToyTokenizer:
    """Word-level tokenizer over a deterministic synthetic vocabulary.

    Token 0 is ``<eos>``; tokens 1..vocab_size-1 are pronounceable words.
    """

    def __init__(self, vocab_size: int = 512) -> None:
        if vocab_size < 8:
            raise ValueError("vocab too small")
        self.vocab_size = vocab_size
        self.eos_token_ids: tuple[int, ...] = (0,)
        self.words = ["<eos>"]
        n = len(_SYLLABLES)
        for i in range(1, vocab_size):
            a, b, c = i % n, (i // n) % n, (i // (n * n)) % n
            w = _SYLLABLES[a] + _SYLLABLES[b] + (_SYLLABLES[c] if i >= n * n else "")
            self.words.append(w)
        self.index = {w: i for i, w in enumerate(self.words)}

    def encode(self, text: str) -> list[int]:
        out = []
        for w in text.split():
            if w in self.index:
                out.append(self.index[w])
            else:
                h = int(hashlib.blake2b(w.encode(), digest_size=4).hexdigest(), 16)
                out.append(1 + h % (self.vocab_size - 1))
        return out

    def decode(self, tokens: Sequence[int]) -> str:
        return " ".join(self.words[t] for t in tokens if 0 < t < self.vocab_size)

    def chat(self, messages: list[dict[str, Any]]) -> list[int]:
        text = " ".join(str(m.get("content", "")) for m in messages)
        toks = self.encode(text)
        return toks or [1]

    @property
    def fingerprint(self) -> str:
        return "toy-" + _fp(["toy", self.vocab_size])


class ByteTokenizer:
    """UTF-8 bytes (0..255) plus specials 256 ``<eos>``, 257 ``<bos>``, 258 ``<sep>``."""

    EOS, BOS, SEP = 256, 257, 258

    def __init__(self) -> None:
        self.vocab_size = 259
        self.eos_token_ids: tuple[int, ...] = (self.EOS,)

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: Sequence[int]) -> str:
        return bytes(t for t in tokens if 0 <= t < 256).decode("utf-8", errors="replace")

    def chat(self, messages: list[dict[str, Any]]) -> list[int]:
        out = [self.BOS]
        for m in messages:
            out += self.encode(f"{m.get('role', 'user')}: {m.get('content', '')}")
            out.append(self.SEP)
        out += self.encode("assistant: ")
        return out

    @property
    def fingerprint(self) -> str:
        return "byte-" + _fp(["byte", 259])


class HFTokenizer:
    """Wrapper over ``transformers.AutoTokenizer`` (imported lazily)."""

    def __init__(self, name_or_path: str, **kwargs: Any) -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name_or_path, **kwargs)
        self.name = name_or_path
        self.vocab_size = len(self.tok)
        eos = self.tok.eos_token_id
        ids = {eos} if isinstance(eos, int) else set(eos or [])
        gen_cfg_eos = getattr(self.tok, "eos_token_ids", None)
        if gen_cfg_eos:
            ids |= set(gen_cfg_eos)
        self.eos_token_ids = tuple(sorted(i for i in ids if i is not None))

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def decode(self, tokens: Sequence[int]) -> str:
        return str(self.tok.decode(list(tokens), skip_special_tokens=True))

    def chat(self, messages: list[dict[str, Any]]) -> list[int]:
        if getattr(self.tok, "chat_template", None):
            out = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
            if isinstance(out, dict):
                out = out["input_ids"]
            return list(cast("list[int]", out))
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        return self.tok.encode(text)

    @property
    def fingerprint(self) -> str:
        vocab = self.tok.get_vocab()
        return "hf-" + _fp(sorted(vocab.items(), key=lambda kv: kv[1]))


def load_tokenizer(spec: str, vocab_size: int = 512) -> Tokenizer:
    """``toy`` | ``byte`` | ``demo`` | a Hugging Face model id or local path."""
    if spec == "demo":
        from .demo import DemoTokenizer

        return DemoTokenizer()
    if spec == "toy":
        return ToyTokenizer(vocab_size)
    if spec == "byte":
        return ByteTokenizer()
    return HFTokenizer(spec)


class IncrementalDecoder:
    """Turns a growing token list into text deltas without breaking multi-byte characters."""

    def __init__(self, tok: Tokenizer) -> None:
        self.tok = tok
        self.tokens: list[int] = []
        self.emitted = ""

    def push(self, tokens: Sequence[int]) -> str:
        self.tokens.extend(tokens)
        text = self.tok.decode(self.tokens)
        if text.endswith("�"):
            return ""  # wait for the rest of a multi-byte character
        if not text.startswith(self.emitted):
            # tokenizers may rewrite earlier text (rare); emit the new tail conservatively
            common = 0
            for a, b in zip(text, self.emitted, strict=False):
                if a != b:
                    break
                common += 1
            delta = text[common:]
        else:
            delta = text[len(self.emitted) :]
        self.emitted = text
        return delta
