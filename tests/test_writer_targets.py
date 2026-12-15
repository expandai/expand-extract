"""The heads' training rows from the writer's answers (train/writer_targets.py)."""
import pytest

from expand_extract.train.writer_targets import build, kind_ok, same, writer_row

ROW = {'id': 'r1', 'source': 'docs', 'request': {'state': 'x', 'fields': {'total': {'type': 'number', 'decimals': 2}, 'names': {'type': 'list', 'items': 'text'}, 'city': {'type': 'text'}}},
       'gold': {'total': {'value': 7758.0}, 'names': {'value': None}, 'city': {'value': 'Oslo'}}}


def record(answers: dict, **changes) -> dict:
    return {'id': 'r1', 'status': 'ok', 'hit_limit': False, 'missing': [], 'extra': [], 'answers': {name: {'value': value} for name, value in answers.items()}} | changes


def test_a_row_takes_the_writers_values_as_gold():
    new, outcome = writer_row(ROW, record({'total': 7758, 'names': [], 'city': 'Oslo, Norway'}))
    assert outcome == 'kept' and new['gold'] == {'total': {'value': 7758}, 'names': {'value': []}, 'city': {'value': 'Oslo, Norway'}}
    assert {key: new[key] for key in ('id', 'source', 'request')} == {key: ROW[key] for key in ('id', 'source', 'request')} and set(new) == set(ROW)


def test_rows_the_writer_did_not_answer_cleanly_are_left_out():
    good = {'total': 1, 'names': ['a'], 'city': None}
    assert writer_row(ROW, record(good, hit_limit=True)) == (None, 'ran to the token limit')
    assert writer_row(ROW, record({}, status='invalid json', missing=list(good)))[1] == 'not a JSON object with exactly the fields'
    assert writer_row(ROW, record({'total': 1, 'names': ['a']}, missing=['city']))[1] == 'not a JSON object with exactly the fields'
    assert writer_row(ROW, record(good, extra=['other']))[1] == 'not a JSON object with exactly the fields'
    assert writer_row(ROW, record(good | {'city': ['Oslo']}))[1] == 'a value of the wrong kind'
    assert writer_row(ROW, record(good | {'names': 'a'}))[1] == 'a value of the wrong kind'
    with pytest.raises(KeyError):
        build([ROW], {})  # every row needs its reply


def test_kinds_and_equality_with_the_gold_value():
    text_list, number_list = {'type': 'list', 'items': 'text'}, {'type': 'list', 'items': 'number'}
    assert kind_ok(text_list, None) and kind_ok(text_list, []) and kind_ok(text_list, ['a']) and not kind_ok(text_list, 'a')
    assert not kind_ok(text_list, ['a', None]) and not kind_ok(text_list, [3]) and kind_ok(number_list, [3, 2.5]) and not kind_ok(number_list, ['3'])
    assert kind_ok({'type': 'text'}, None) and kind_ok({'type': 'number'}, 3.5) and not kind_ok({'type': 'text'}, {'a': 1})
    assert not kind_ok({'type': 'number'}, '3') and not kind_ok({'type': 'duration'}, True) and not kind_ok({'type': 'date'}, 20260101) and kind_ok({'type': 'time'}, '10:30')
    assert same({'type': 'number'}, 7758, 7758.0) and not same({'type': 'number'}, 7758.5, 7758.0)
    assert same({'type': 'list'}, [], None) and same({'type': 'list'}, [3, 'a'], [3.0, 'a']) and not same({'type': 'text'}, 'Oslo, Norway', 'Oslo')


def test_counts_of_a_build():
    rows = [ROW, ROW | {'id': 'r2'}]
    built, counts = build(rows, {'r1': record({'total': 7758, 'names': [], 'city': 'Bergen'}), 'r2': record({}, status='invalid json', missing=['total', 'names', 'city']) | {'id': 'r2'}})
    assert [row['id'] for row in built] == ['r1']
    assert counts == {'rows: kept': 1, 'rows: not a JSON object with exactly the fields': 1, 'fields': 3, 'fields where the writer wrote the gold value': 2}
