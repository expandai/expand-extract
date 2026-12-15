"""Candidate tokens for the writer to check, besides the heads' draft: where a value ends, and text copied from the document.

A guess is checked like any draft token, in the same pass that gives the model's next token, so a wrong guess costs no
pass and the reply stays the model's own greedy reply.

End of a value (value_end): while the model writes a value of its own, every pass also carries the guess that the value
ends right there: the closing quote or bracket, the separator and the next field's key, and the start of the heads' draft
for that next field.

Copied from the document (Copier.propose): a text value is almost always a piece of the document, so once the model is
writing a string, the document says how the string probably goes on.
- When: as soon as the string holds one character of the model's own.
- Where in the document: the occurrence of the string so far that overlaps one of the heads' spans for the field (the heads'
  answer gives character offsets into the document); else the one nearest to such a span; else the first one.
- How far: if a heads' span covers the place where the string stands and ends later, the document's text up to that end,
  and for a single text value the end of the value after it. Otherwise the guess is that the value ends here; once that has
  been refused for this string, the document's next `window` tokens, a short window first and a long one after a window was
  accepted whole.
- Matching is on text: the string so far is read back from the reply with its escapes decoded; the copied text is written as
  json.dumps writes it (escaped quotes, backslashes and newlines).
- In a list, a copied item is not followed by a closing guess: whether another item follows is the model's choice.
"""
import json
from dataclasses import dataclass

LEADS = ('{', ', ')  # what stands before a field's key in a one-line reply: the first field, the later ones


def keys(fields: dict) -> dict[str, str]:
    """Each field's key with what stands before it and its colon, as the reply writes it."""
    return {name: f'{LEADS[i > 0]}{json.dumps(name, ensure_ascii=False)}:' for i, name in enumerate(fields)}


def value_end(reply: str, fields: dict) -> tuple[str, str | None] | None:
    """For a one-line reply cut off inside or just after a field's value: the text that would end the value here and write
    the next field's key and colon, with that field's name; for the last field the text that ends the value and the object,
    with None. Inside a string that is the closing quote, inside a list its bracket too; once the comma after the value is
    written, what is left of the separator and key. None when the reply is not there yet (no key written, no token of the
    value written) or the object is closed."""
    names, at, current = list(fields), 0, None
    for i, key in enumerate(keys(fields).values()):
        found = reply.find(key, at)
        if found < 0:
            break
        at, current = found + len(key), i
    value = reply[at:]
    if current is None or not value.strip():
        return None
    following = names[current + 1] if current + 1 < len(names) else None
    separator = '}' if following is None else f', {json.dumps(following, ensure_ascii=False)}:'
    in_string = escaped = False
    depth = 0
    for i, ch in enumerate(value):
        if in_string:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == '[':
            depth += 1
        elif ch == ']':
            depth -= 1
        elif depth == 0 and ch in ',}':  # the value is over: what is written of the separator and key, if it is theirs
            written = value[i:]
            return (separator[len(written):], following) if separator.startswith(written) and written != separator else None
    return '"' * in_string + ']' * (depth > 0) + separator, following


def value_starts(tok, draft_text: str, draft: list[int], fields: dict) -> dict[str, int]:
    """Per field, the index in the draft's tokens (ending with the end-of-turn token) of the first token of its value: the
    token that starts right after the key's colon. A field whose value does not start at a token boundary is left out."""
    enc = tok(draft_text, add_special_tokens=False, return_offsets_mapping=True)
    assert enc['input_ids'] == draft[:-1]
    token_at = {start: i for i, (start, _) in reversed(list(enumerate(enc['offset_mapping'])))}
    out, at = {}, 0
    for name, key in keys(fields).items():
        at = draft_text.index(key, at) + len(key)
        if at in token_at:
            out[name] = token_at[at]
    return out


def open_string(reply: str) -> tuple[int, str] | None:
    """(where the string the reply is inside of opens, its content so far with JSON escapes decoded); None when the reply
    is not inside a string, or ends in the middle of an escape."""
    start, escaped = None, False
    for i, ch in enumerate(reply):
        if start is None:
            if ch == '"':
                start = i
        elif escaped:
            escaped = False
        elif ch == '\\':
            escaped = True
        elif ch == '"':
            start = None
    if start is None:
        return None
    try:
        return start, json.loads(reply[start:] + '"')
    except json.JSONDecodeError:  # cut inside an escape: nothing to match yet
        return None


def escaped(text: str) -> str:
    """Text as it stands inside a JSON string written by json.dumps(ensure_ascii=False)."""
    return json.dumps(text, ensure_ascii=False)[1:-1]


def occurrences(document: str, value: str, limit: int = 64) -> list[int]:
    """Start positions of `value` in the document, the first `limit` of them."""
    assert value
    out, at = [], document.find(value)
    while at >= 0 and len(out) < limit:
        out.append(at)
        at = document.find(value, at + 1)
    return out


def choose(positions: list[int], length: int, spans: list[tuple[int, int]]) -> int:
    """The occurrence to copy from: one that overlaps a span, else the one nearest to a span, else the first."""
    assert positions
    if not spans:
        return positions[0]

    def distance(p: int) -> int:
        return min(max(0, a - (p + length), p - b) for a, b in spans)  # 0 when [p, p + length] touches or overlaps a span
    return min(positions, key=lambda p: (distance(p), p))


@dataclass
class Proposal:
    text: str  # the document's text to append inside the string, already escaped; '' for a bare end-of-value guess
    closes: bool  # the value is guessed to end right after `text`
    tokens: int | None  # for a window of the document: how many tokens of it to offer


class Copier:
    """One request's document and the heads' spans per field ({field: [(start, end), ...]}, every field of the request),
    and what the guesses at the current string have met."""

    def __init__(self, document: str, spans: dict[str, list[tuple[int, int]]], short: int = 30, long: int = 126):
        self.document, self.spans, self.short, self.long = document, spans, short, long
        self.string, self.refused, self.whole = None, False, False

    def propose(self, reply: str, field: str, in_list: bool) -> Proposal | None:
        """What to guess while the reply stands inside a string of `field`; None when there is nothing to go by."""
        found = open_string(reply)
        if found is None:
            return None
        start, value = found
        if start != self.string:  # another string than at the last call
            self.string, self.refused, self.whole = start, False, False
        positions = occurrences(self.document, value) if value else []
        if not positions:
            return Proposal('', True, None) if value else None  # not from the document: only the end can be guessed
        spans = self.spans[field]
        at = choose(positions, len(value), spans) + len(value)
        ends = [b for a, b in spans if a - 1 <= at < b]  # spans the string so far has reached (or stops a character short of)
        if ends:  # the heads' span goes on: copy to its end
            return Proposal(escaped(self.document[at:max(ends)]), not in_list, None)
        if not self.refused:
            return Proposal('', True, None)
        tokens = self.long if self.whole else self.short
        window = self.document[at:at + 8 * tokens]
        return Proposal(escaped(window), False, tokens) if window else Proposal('', True, None)

    def observe(self, proposal: Proposal, copied: int, offered: int, accepted: int):
        """What the check pass said: `copied` of the `offered` candidate tokens were the copied text, `accepted` were taken."""
        if proposal.closes and accepted == copied < offered:
            self.refused = True  # the model went on where the value was guessed to end
        self.whole = not proposal.closes and offered > 0 and accepted == offered


def heads_spans(answers: dict) -> dict[str, list[tuple[int, int]]]:
    """Per field, the character ranges of the document the heads' answer points at (a text value's span, a list's spans;
    none for other answers)."""
    out = {}
    for name, answer in answers.items():
        found = ([answer['span']] if answer.get('span') else []) + list(answer.get('spans') or [])
        out[name] = [(a, b) for a, b in found]
    return out
