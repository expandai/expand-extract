"""Parallel fields (fields.py)."""
from expand_extruct.fields import PROMPT, field_values, parallel_sequence, read_value


def test_read_value_takes_the_first_whole_value():
    assert read_value('x', {'type': 'text'}, '{"x": "hi", "y": 3}') == (True, 'hi')
    assert read_value('x', {'type': 'list'}, '{"x": ["a", "b"]}') == (True, ['a', 'b'])
    assert read_value('x', {'type': 'number'}, '{"x": 12.5}') == (True, 12.5)
    assert read_value('x', {'type': 'text'}, '{"x": "cut') == (False, None)


def test_field_values_of_a_whole_reply():
    values, whole = field_values({'a': {}, 'b': {}}, '{"a": "x", "b": [1, 2]}')
    assert whole and [v.text for v in values] == [' "x"', ' [1, 2]'] and all(v.complete for v in values)


def test_parallel_sequence_positions_and_targets():
    seq = parallel_sequence([10, 11, 12], [([20, 21, 22], 1), ([30, 31], 1)])
    assert seq['ids'] == [10, 11, 12, 20, 21, 22, 30, 31]
    assert seq['owner'] == [PROMPT] * 3 + [0] * 3 + [1] * 2 and seq['pos'] == [0, 1, 2, 3, 4, 5, 3, 4]
    assert seq['positions'] == [3, 4, 6] and seq['targets'] == [21, 22, 31] and seq['field_targets'] == [2, 1]
