"""Parallel fields: each field's value is written as its own continuation of the shared prompt, independent of the other
fields' written values, so every unfinished field advances in the same forward pass.

A field's continuation is the one-field reply `{"k": v}` (reply.target_json of the request with that field alone), so the
grammar, the forced tokens and the guesses of a whole reply apply to a field unchanged. A continuation attends to the prompt
and to itself, at the positions right after the prompt; training reads all of a request's continuations in one sequence
(parallel_sequence) and decoding writes them into one KV cache (decode.Branches).
"""
import json
from dataclasses import dataclass

from expand_extract.grammar import NUMBER, Scanner
from expand_extract.reply import target_json

VALUE_PHASES = ('space', 'start', 'string', 'list', 'null')
PROMPT, PAD = -1, -2  # owner of a prompt token and of a padding token (a continuation's tokens are owned by their field's index)


@dataclass
class FieldValue:
    name: str
    text: str  # the value as the reply writes it after the key's colon, its leading space included: ` "a"`, ` null`, ` [1, 2]`
    complete: bool  # the reply went on past this value (False: the reply was cut off inside it, or never reached it)


def field_values(fields: dict, reply: str) -> tuple[list[FieldValue], bool]:
    """(per field of the request, its value's text in the reply; whether the reply is a whole reply of the grammar).
    A reply that leaves the grammar or is cut off gives the values up to there; later fields have an empty text."""
    scanner, broken = Scanner.of(fields), False
    texts = [''] * len(fields)
    for ch in reply:
        after = scanner.step(ch)
        if after.phase in ('broken', 'refused'):
            broken = True
            break
        if scanner.phase in VALUE_PHASES or (scanner.phase == 'number' and ch in NUMBER):
            texts[scanner.field] += ch
        scanner = after
    whole = scanner.phase == 'done' and not broken
    reached = len(fields) if scanner.phase in ('close', 'done') else scanner.field  # fields the reply went past
    return [FieldValue(name, texts[i], i < reached) for i, name in enumerate(fields)], whole


def key_text(name: str) -> str:
    """What a field's continuation starts with, given to the model: the one-field reply up to its value."""
    return '{' + json.dumps(name, ensure_ascii=False) + ':'


def field_reply(name: str, value_text: str, complete: bool = True) -> str:
    """A field's continuation as a one-field reply: what target_json writes for a request with this field alone."""
    return key_text(name) + value_text + '}' * complete


def read_value(name: str, spec: dict, text: str) -> tuple[bool, object]:
    """(whether a field's continuation holds a whole value, the value) for a text that starts as the one-field reply
    `{"k": v` and may stop or go on in any way after the value."""
    values, _ = field_values({name: spec}, text)
    try:
        return True, json.loads(field_reply(name, values[0].text))[name]
    except json.JSONDecodeError:  # no whole value: the caller lists the field as missing
        return False, None


def value_over(scanner: Scanner) -> bool:
    """Whether a one-field reply's value has ended (or the text has left the grammar): nothing more of the value can come."""
    return scanner.phase in ('close', 'done', 'broken', 'refused')


def one_field(request: dict, name: str) -> dict:
    """The request as one field's continuation sees it: the same document, that field alone."""
    return {**request, 'fields': {name: request['fields'][name]}}


def parallel_sequence(prompt_ids: list[int], continuations: list[tuple[list[int], int]]) -> dict:
    """One request as one sequence with every field's continuation after the shared prompt. `continuations`: per field
    (the token ids of its one-field reply and its closing end-of-turn token, how many of its leading tokens are given to
    the model, i.e. the key's). Returns
      ids        the prompt's tokens, then each continuation's;
      owner      per token PROMPT or its field's index: a token attends to the prompt and to its own field's earlier tokens;
      pos        per token its position: a prompt token's index; every continuation counts on from the prompt's length;
      positions  the indices whose hidden states predict a token of the loss, and
      targets    those tokens: every continuation token after the given ones. The given tokens are not predicted: which
                 field a continuation is for is not something the model can know before it reads the key;
      field_targets  how many of the targets are each field's, in order."""
    n = len(prompt_ids)
    ids, owner, pos, positions, targets = list(prompt_ids), [PROMPT] * n, list(range(n)), [], []
    for f, (tokens, given) in enumerate(continuations):
        assert 1 <= given < len(tokens), (given, len(tokens))
        start = len(ids)
        ids += tokens
        owner += [f] * len(tokens)
        pos += range(n, n + len(tokens))
        positions += range(start + given - 1, start + len(tokens) - 1)
        targets += tokens[given:]
    return {'ids': ids, 'owner': owner, 'pos': pos, 'positions': positions, 'targets': targets, 'field_targets': [len(tokens) - given for tokens, given in continuations]}


def continuations(tok, rows: list[dict], answers: list[dict], whole_as_int: bool, close_ids: list[int]) -> list[list[tuple[list[int], int]]]:
    """Per request, per field: (the tokens of its continuation, how many of them are the key's). A continuation is what
    target_json writes for a request with that field alone, as the tokenizer `tok` writes it, then `close_ids` (the end of
    the turn). `answers`: per request {field: {'value': ...}} (the gold, or a model's own)."""
    ones = [({'fields': {name: spec}}, {name: a[name]}) for row, a in zip(rows, answers, strict=True) for name, spec in row['request']['fields'].items()]
    replies = tok([target_json(one, answer, whole_as_int) for one, answer in ones], add_special_tokens=False)['input_ids']
    keys = tok([key_text(name) for _, answer in ones for name in answer], add_special_tokens=False)['input_ids']
    out, at = [], 0
    for row in rows:
        n = len(row['request']['fields'])
        fields = []
        for reply, key in zip(replies[at:at + n], keys[at:at + n], strict=True):
            assert reply[:len(key)] == key and len(reply) > len(key), (row['id'], reply[:len(key) + 2], key)  # the key's own tokens start the reply
            fields.append((reply + close_ids, len(key)))
        at += n
        out.append(fields)
    assert at == len(replies)
    return out


def alone_sequence(prompt_ids: list[int], tokens: list[int], given: int) -> dict:
    """One field's continuation after the prompt as an ordinary sequence: what parallel_sequence must equal, field by field."""
    return parallel_sequence(prompt_ids, [(tokens, given)])
