"""What the text of a one-line JSON reply already determines, so the model is never asked for those tokens.

A reply is `{"k1": v1, "k2": v2}` (reply.target_json). Determined, as text (Scanner.determined):
- at the start, the brace and the first key with its colon: `{"k1":`;
- once a value is certainly over (the quote that closes a text value, the bracket that closes a list, the word null), the
  separator and the next key with its colon, `, "k2":`, or the closing brace after the last field;
- once the model itself has written the comma after a value (the only way a number ends; also inside tokens such as `",`),
  what is left of ` "k2":`;
- after the closing brace, the end of the turn.
Not determined: anything inside a value, whether a number goes on, and the token that opens a value. That token carries the
space after the colon (` "`, ` null`, ` ["`, ` [],`, a digit), so the space is not forced on its own, and a list field's
bracket is not either: both would change how the model's own tokenizer writes the value.

As tokens (Forcing): the forced tokens are the tokenizer's own encoding of the determined text, fed with the model's last
token in one pass, so the model gets a pass only where it has a choice. A draft token counts as forced when the draft has
exactly those tokens at that point; a draft that has others there is cut at that point. A reply that leaves the grammar is
determined no further and is decoded freely from there.
"""
import json
from dataclasses import dataclass, replace

NUMBER = set('-+.0123456789eE')
ESCAPES = set('"\\/bfnrt')  # after a backslash in a JSON string (and u with four hex digits)
HEX = set('0123456789abcdefABCDEF')


def string_step(esc: str, ch: str) -> str | None:
    """One character inside a JSON string that is not its closing quote: the escape state after it ('' none, '\\' after a
    backslash, 'u<n>' n hex digits of a \\u escape still to come); None for a character JSON does not allow there."""
    if esc == '':
        return '\\' if ch == '\\' else '' if ch >= ' ' else None  # a control character must be escaped
    if esc == '\\':
        return 'u4' if ch == 'u' else '' if ch in ESCAPES else None
    if ch not in HEX:
        return None
    left = int(esc[1:]) - 1
    return f'u{left}' if left else ''


@dataclass(frozen=True)
class Scanner:
    """Where a reply's text stands in `{"k1": v1, "k2": v2}`. feed() returns the scanner after more text.
    phase: key (matching keys[field] from `at`), space (after a colon), start (of a value), string, list, null, number,
    close (the brace after the last value), done, broken (the text left the grammar: decoded freely from there), refused (a
    string holds a character JSON does not allow there). depth: open brackets around the place (0 or 1 in a valid reply)."""
    keys: tuple[str, ...]  # per field what the reply writes before its value's space: `{"k1":`, then `, "k2":`
    field: int = 0
    phase: str = 'key'
    at: int = 0
    depth: int = 0
    escaped: str = ''  # in a string: the escape state (string_step)

    @staticmethod
    def of(fields: dict) -> 'Scanner':
        """The scanner at the start of a reply with these fields."""
        assert fields
        return Scanner(tuple(('{' if i == 0 else ', ') + json.dumps(name, ensure_ascii=False) + ':' for i, name in enumerate(fields)))

    def over(self) -> 'Scanner':
        """A value has ended: on to the next key, or to the closing brace."""
        last = self.field + 1 == len(self.keys)
        return replace(self, field=self.field + (not last), phase='close' if last else 'key', at=0, depth=0, escaped='')

    def step(self, ch: str) -> 'Scanner':
        phase = self.phase
        if phase == 'key':
            if self.keys[self.field][self.at] != ch:
                return replace(self, phase='broken')
            return replace(self, at=self.at + 1) if self.at + 1 < len(self.keys[self.field]) else replace(self, phase='space')
        if phase == 'space':
            return replace(self, phase='start' if ch == ' ' else 'broken')
        if phase == 'start':
            if ch == '"':
                return replace(self, phase='string')
            if ch == '[':
                return replace(self, phase='list', depth=1)
            if ch == 'n':
                return replace(self, phase='null', at=1)
            return replace(self, phase='number' if ch in NUMBER else 'broken')
        if phase == 'string':
            if ch == '"' and self.escaped == '':
                return replace(self, phase='list') if self.depth else self.over()
            esc = string_step(self.escaped, ch)
            if esc is None:
                return replace(self, phase='refused')
            return replace(self, escaped=esc) if esc != self.escaped else self
        if phase == 'list':
            if ch == '"':
                return replace(self, phase='string')
            if ch == '[':
                return replace(self, depth=self.depth + 1)
            if ch == ']':
                return replace(self, depth=self.depth - 1) if self.depth > 1 else self.over()
            return self
        if phase == 'null':
            if 'null'[self.at] != ch:
                return replace(self, phase='broken')
            return replace(self, at=self.at + 1) if self.at < 3 else self.over()
        if phase == 'number':
            return self if ch in NUMBER else self.over().step(ch)  # a number ends at the first character that is not its own
        if phase == 'close':
            return replace(self, phase='done' if ch == '}' else 'broken')
        if phase == 'refused':
            return self
        return replace(self, phase='broken')  # done: nothing may follow

    def feed(self, text: str) -> 'Scanner':
        scanner = self
        for ch in text:
            if scanner.phase in ('broken', 'refused'):
                break
            scanner = scanner.step(ch)
        return scanner

    def determined(self) -> tuple[str, bool] | None:
        """(the text that must come next, whether the reply is complete after it); None where the model has a choice or
        the reply has left the grammar. ('', True): the reply is complete, only the end of the turn follows."""
        if self.phase == 'key':
            return self.keys[self.field][self.at:], False
        if self.phase == 'close':
            return '}', True
        if self.phase == 'done':
            return '', True
        return None


def token_texts(text: str, offsets: list[tuple[int, int]]) -> list[str]:
    """The piece of `text` each token of its encoding writes, from the encoding's character offsets: from the end of the
    token before to the token's own end, so a space that the offsets leave out of a token still belongs to it."""
    ends = [end for _, end in offsets]
    assert ends == sorted(ends) and (not ends or ends[-1] == len(text)), (text, offsets)
    return [text[start:end] for start, end in zip([0] + ends, ends)]


class Forcing:
    """The determined text of one reply as tokens. `encode(text)` -> (token ids, character offsets) is the tokenizer's own
    encoding without special tokens; `end` is the end-of-turn token."""

    def __init__(self, fields: dict, encode, end: int):
        self.start, self.encode, self.end, self.memo = Scanner.of(fields), encode, end, {}

    def tokens(self, text: str) -> list[int]:
        if text not in self.memo:
            self.memo[text] = list(self.encode(text)[0])
        return self.memo[text]

    def pieces(self, text: str) -> list[tuple[int, str]]:
        """A text as (token id, the piece of the text the token writes) pairs."""
        ids, offsets = self.encode(text)
        return list(zip(ids, token_texts(text, offsets), strict=True))

    def forced(self, scanner: Scanner) -> tuple[list[int], Scanner, bool]:
        """(the tokens that must come next, the scanner after them, whether they end the reply with the end-of-turn token)."""
        found = scanner.determined()
        if found is None:
            return [], scanner, False
        text, complete = found
        return self.tokens(text) + [self.end] * complete, scanner.feed(text), complete

    def mask(self, scanner: Scanner, candidate: list[tuple[int, str]]) -> tuple[int, list[bool]]:
        """How a candidate continuation (a draft, as (token, piece of text) pairs; the end-of-turn token with an empty
        piece) stands to the determined text: (how many of its tokens to keep, which of those are forced). A forced token is
        accepted without asking the model. The candidate is cut where the reply's determined tokens are not the candidate's
        own next tokens: there the forced tokens go in, not the draft."""
        mask, j = [], 0
        while j < len(candidate):
            tokens, after, _ = self.forced(scanner)
            if tokens:
                if [token for token, _ in candidate[j:j + len(tokens)]] != tokens:
                    break
                mask += [True] * len(tokens)
                j, scanner = j + len(tokens), after
            else:
                mask.append(False)
                scanner = scanner.feed(candidate[j][1])
                j += 1
        return j, mask
