"""The reply the model writes: one JSON object with every field of the request, in the request's field order.

`json.dumps(..., ensure_ascii=False)` with default separators, no code fence; nothing is `null` for a single value and `[]`
for a list. Whole numbers are written as integers (738.0 -> 738), so a value has one spelling whichever way the gold
data or the heads wrote it. Training writes the gold answers this way and decoding writes the heads' drafts this way, so a
draft the model agrees with is accepted to its last token.
"""
import json


def whole_as_integer(value):
    """A number without a fractional part as an int (738.0 -> 738), also inside a list; everything else unchanged."""
    if isinstance(value, list):
        return [whole_as_integer(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def target_value(spec: dict, gold: dict, whole_as_int: bool = False):
    """The value the model writes for one field: the gold value, with nothing as [] for a list field."""
    value = gold['value']
    if spec['type'] == 'list':
        assert value is None or isinstance(value, list), (spec, value)
        value = [] if value is None else value
    else:
        assert not isinstance(value, list), (spec, value)
    return whole_as_integer(value) if whole_as_int else value


def target_json(request: dict, gold: dict, whole_as_int: bool = False) -> str:
    """The reply for `gold` ({field: {'value': ...}}, the gold answers or the heads' own): one JSON object with every
    field of the request, in the request's field order."""
    assert set(gold) == set(request['fields']), set(gold) ^ set(request['fields'])
    return json.dumps({name: target_value(spec, gold[name], whole_as_int) for name, spec in request['fields'].items()}, ensure_ascii=False)
