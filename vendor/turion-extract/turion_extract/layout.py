"""Request -> token ids, with the positions the heads read.

    <chat user turn>
    Extract these fields from the document. ...
    Fields:
    - total (number, 2 decimals, USD): Amount due including shipping
    ...
    Reference date: 2026-09-02
    Document:
    <state>
    <end of user turn, start of the model turn>
    total (number) =            <- query position: the last token of the line, per field
    ...

The field list comes before the state, so state tokens are computed knowing the fields; each
query line comes after it and sees the fields and the whole document. Pieces are tokenised
separately and concatenated, so positions are exact and identical in training and serving.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

from .parse import Mention, find_numbers, find_temporals

LAYOUT_VERSION = 1
_MARK = "⁣FIELDS⁣"


class TooLong(Exception):
    pass


def describe(name: str, spec: dict) -> str:
    t = spec["type"]
    bits = [t if t != "list" else f"list of {spec.get('items', 'text')}"]
    if spec.get("decimals") is not None:
        bits.append(f"{spec['decimals']} decimals")
    if spec.get("integer"):
        bits.append("integer")
    if spec.get("unit"):
        bits.append(str(spec["unit"]))
    line = f"- {name} ({', '.join(bits)})"
    if spec.get("instructions"):
        line += f": {spec['instructions']}"
    return line


@dataclass
class Encoded:
    input_ids: list[int]
    state_start: int                  # token index of the first state token
    state_offsets: list[tuple[int, int]]  # char span of each state token
    query_pos: list[int]              # one per field, in `names` order
    names: list[str]
    specs: list[dict]
    numbers: list[Mention] = field(default_factory=list)
    temporals: list[Mention] = field(default_factory=list)
    number_tok: list[int] = field(default_factory=list)    # absolute token index per number mention
    temporal_tok: list[int] = field(default_factory=list)

    @property
    def n_state(self) -> int:
        return len(self.state_offsets)

    def char_to_tok(self, c: int) -> int:
        """State token (relative) containing character c, or the next one."""
        ends = self.__dict__.get("_ends")
        if ends is None:
            ends = self.__dict__["_ends"] = [e for _, e in self.state_offsets]
        i = bisect.bisect_right(ends, c)
        return min(i, self.n_state - 1)

    def span_to_toks(self, s: int, e: int) -> tuple[int, int]:
        return self.char_to_tok(s), self.char_to_tok(max(s, e - 1))

    def char_span(self, ts: int, te: int) -> tuple[int, int]:
        return self.state_offsets[ts][0], self.state_offsets[te][1]


class Layout:
    def __init__(self, tokenizer, max_len: int = 4096):
        self.tok = tokenizer
        self.max_len = max_len
        head, tail = "", "\n\n"
        if getattr(tokenizer, "chat_template", None):
            s = tokenizer.apply_chat_template([{"role": "user", "content": _MARK}], tokenize=False,
                                              add_generation_prompt=True)
            if _MARK in s:
                head, tail = s.split(_MARK, 1)
        self.head, self.tail = head, tail
        self._cache: dict[str, list[int]] = {}

    def _ids(self, text: str) -> list[int]:
        if text not in self._cache or len(self._cache) > 4096:
            if len(self._cache) > 4096:
                self._cache.clear()
            self._cache[text] = self.tok(text, add_special_tokens=False)["input_ids"]
        return self._cache[text]

    def encode(self, request: dict, names: list[str] | None = None) -> Encoded:
        state = request.get("state") or ""
        fields = request["fields"]
        names = list(names or fields)
        specs = [fields[n] for n in names]
        lines = ["Extract these fields from the document. Answer each from the document only; "
                 "leave a field empty when the document does not say.", "Fields:"]
        lines += [describe(n, s) for n, s in zip(names, specs)]
        if request.get("reference_date"):
            lines.append(f"Reference date: {request['reference_date']}")
        lines.append("Document:\n")
        ids: list[int] = []
        bos = getattr(self.tok, "bos_token_id", None)
        head = self.head
        if bos is not None and not (getattr(self.tok, "bos_token", None) and head.startswith(self.tok.bos_token)):
            ids.append(bos)
        ids += self._ids(head + "\n".join(lines))
        enc = self.tok(state, add_special_tokens=False, return_offsets_mapping=True)
        state_start = len(ids)
        ids += enc["input_ids"]
        offsets = [tuple(o) for o in enc["offset_mapping"]]
        if not offsets:                      # an empty state still needs one position
            ids += self._ids(" ")
            offsets = [(0, 0)]
        ids += self._ids("\n" + self.tail)
        query_pos = []
        for n, s in zip(names, specs):
            ids += self._ids(f"{n} ({s['type']}) =")
            query_pos.append(len(ids) - 1)
            ids += self._ids("\n")
        if len(ids) > self.max_len:
            raise TooLong(f"request of {len(ids)} tokens exceeds max_len {self.max_len}")
        e = Encoded(ids, state_start, offsets, query_pos, names, specs)
        ref = request.get("reference_date")
        e.numbers = find_numbers(state)
        e.temporals = find_temporals(state, ref)
        e.number_tok = [state_start + e.char_to_tok(max(m.start, m.end - 1)) for m in e.numbers]
        e.temporal_tok = [state_start + e.char_to_tok(max(m.start, m.end - 1)) for m in e.temporals]
        return e
