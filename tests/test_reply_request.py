"""The reply's JSON (reply.py) and the request schema (request.py)."""
import pytest
from pydantic import ValidationError

from expand_extract.reply import target_json, whole_as_integer
from expand_extract.request import ExtractRequest, value_fits


def test_target_json_in_field_order_whole_numbers_as_integers_nothing_as_empty_list():
    request = {'fields': {'b': {'type': 'number'}, 'a': {'type': 'list', 'items': 'text'}, 'c': {'type': 'text'}}}
    gold = {'a': {'value': None}, 'b': {'value': 7758.0}, 'c': {'value': 'Zürich'}}
    assert target_json(request, gold, whole_as_int=True) == '{"b": 7758, "a": [], "c": "Zürich"}'
    assert whole_as_integer([1.0, 2.5, 'x']) == [1, 2.5, 'x']
    with pytest.raises(AssertionError):
        target_json(request, {'a': {'value': None}})


def test_request_round_trip_and_refusals():
    raw = {'state': 'doc', 'fields': {'n': {'type': 'number', 'unit': 'USD', 'decimals': 2}, 'l': {'type': 'list', 'items': 'date'}}, 'reference_date': '2026-10-20'}
    assert ExtractRequest.model_validate(raw).as_request() == raw
    for bad in ({'state': 'doc', 'fields': {'l': {'type': 'list'}}}, {'state': 'doc', 'fields': {'x': {'type': 'text', 'unit': 3}}},
                {'state': 'doc', 'fields': {'x"y': {'type': 'text'}}}, {'state': '', 'fields': {'x': {'type': 'text'}}}):
        with pytest.raises(ValidationError):
            ExtractRequest.model_validate(bad)


def test_value_fits_its_type():
    assert value_fits({'type': 'date'}, '2026-02-28') and not value_fits({'type': 'date'}, '2026-02-30')
    assert value_fits({'type': 'time'}, '09:30:15') and not value_fits({'type': 'time'}, '9:30')
    assert value_fits({'type': 'number'}, 3) and not value_fits({'type': 'number'}, True) and not value_fits({'type': 'duration'}, '3')
    assert value_fits({'type': 'list', 'items': 'text'}, ['a']) and not value_fits({'type': 'list', 'items': 'text'}, ['a', None])
    assert value_fits({'type': 'text'}, None)
