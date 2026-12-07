"""Grammar-guided drafting for structured output (JSON objects with known keys).

When a request carries a JSON schema, much of the output is fixed text: braces, quotes,
key names and separators. This drafter tracks where generation is inside the expected
object and proposes the next token of the fixed text with near certainty. Value content is
left to other drafters (it returns ``None`` inside values).

Tokenisation of the literal may not match how the target would tokenise the whole output;
that only lowers acceptance, never correctness, because every draft is verified.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ..sampling import SparseDist
from .base import SparseDrafter


class TextTokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: Sequence[int]) -> str: ...


class JsonObjectScanner:
    """Finds the fixed text that must come next in a JSON object with ordered keys."""

    def __init__(self, keys: Sequence[str]) -> None:
        if not keys:
            raise ValueError("need at least one key")
        self.keys = list(keys)

    def _key_literal(self, i: int) -> str:
        prefix = "{" if i == 0 else ", "
        return f'{prefix}"{self.keys[i]}": '

    def forced(self, text: str) -> str | None:
        """The literal text that must follow ``text``, or ``None`` if it is free."""
        i = 0  # index into text
        n = len(text)
        for k in range(len(self.keys)):
            lit = self._key_literal(k)
            # match the literal (or be inside it)
            j = 0
            while j < len(lit) and i < n:
                if text[i] != lit[j]:
                    return None  # output departed from the template; stop guiding
                i += 1
                j += 1
            if j < len(lit):
                return lit[j:]
            # scan one value
            end = self._scan_value(text, i)
            if end is None:
                return None  # inside a value
            i = end
            # after the value: numbers/literals end only when a separator appears
        if i >= n:
            return "}"
        return None

    @staticmethod
    def _scan_value(text: str, i: int) -> int | None:
        """Index just after a complete value starting at ``i``, or None if incomplete."""
        n = len(text)
        if i >= n:
            return None
        ch = text[i]
        if ch == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    return j + 1
                j += 1
            return None
        if ch in "[{":
            depth = 0
            j = i
            in_str = False
            while j < n:
                c = text[j]
                if in_str:
                    if c == "\\":
                        j += 2
                        continue
                    if c == '"':
                        in_str = False
                elif c == '"':
                    in_str = True
                elif c in "[{":
                    depth += 1
                elif c in "]}":
                    depth -= 1
                    if depth == 0:
                        return j + 1
                j += 1
            return None
        # number / true / false / null: complete only once a separator follows
        j = i
        while j < n and text[j] not in ",}":
            j += 1
        if j < n and text[j] == ",":
            return j  # the ", " of the next key literal starts here
        return None


class StructuredDrafter(SparseDrafter):
    name = "structured"
    calibration_prior = (1.5, 0.0, 0.0, 0.0, 0.0)  # fixed text is usually right

    def __init__(self, tokenizer: TextTokenizer, keys: Sequence[str], drafter_id: int = 3) -> None:
        super().__init__()
        self.tok = tokenizer
        self.scanner = JsonObjectScanner(keys)
        self.drafter_id = drafter_id
        self.prompt_len = 0

    def start(self, prompt_len: int) -> None:
        self.prompt_len = prompt_len

    def propose(self, context: Sequence[int]) -> SparseDist | None:
        out = list(context[self.prompt_len :])
        text = self.tok.decode(out) if out else ""
        lit = self.scanner.forced(text)
        if not lit:
            return None
        ids = self.tok.encode(lit)
        if not ids:
            return None
        return SparseDist.one_hot(ids[0])
