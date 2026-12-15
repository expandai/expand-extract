"""Guesses checked with the drafts (guesses.py)."""
from expand_extract.guesses import Copier, Proposal, choose, heads_spans, open_string, value_end

FIELDS = {'a': {}, 'b': {}}


def test_value_end_closes_strings_lists_and_writes_the_next_key():
    assert value_end('{"a": "hel', FIELDS) == ('", "b":', 'b')
    assert value_end('{"a": ["x", "y', FIELDS) == ('"], "b":', 'b')
    assert value_end('{"a": 12', FIELDS) == (', "b":', 'b')
    assert value_end('{"a": 12, "b": nul', FIELDS) == ('}', None)  # inside the word null: the guess is the end of the reply
    assert value_end('{"a": 12, "b', FIELDS) == ('":', 'b')  # what is left of the separator and key
    assert value_end('{"a":', FIELDS) is None  # nothing of the value written yet
    assert value_end('{"a": 1, "b": 2}', FIELDS) is None


def test_open_string_reads_escapes():
    assert open_string('{"a": "x\\"y') == (6, 'x"y')
    assert open_string('{"a": "x"') is None and open_string('{"a": "x\\') is None


def test_choose_prefers_the_occurrence_at_a_heads_span():
    assert choose([3, 40, 90], 5, []) == 3
    assert choose([3, 40, 90], 5, [(41, 50)]) == 40
    assert choose([3, 40, 90], 5, [(60, 70)]) == 40  # the nearest


def test_copier_copies_to_the_end_of_the_heads_span_then_windows_after_a_refused_end():
    doc = 'Customer: Dana Ruiz, Springfield. Order 42.'
    copier = Copier(doc, heads_spans({'who': {'value': 'Dana Ruiz', 'span': [10, 19]}, 'n': {'value': 42}}))
    assert copier.propose('{"who": "Da', 'who', False) == Proposal('na Ruiz', True, None)
    other = Copier(doc, heads_spans({'who': {'value': None}}))
    assert other.propose('{"who": "Da', 'who', False) == Proposal('', True, None)  # first: the value ends here
    other.observe(Proposal('', True, None), copied=0, offered=3, accepted=0)
    assert other.refused
    window = other.propose('{"who": "Da', 'who', False)
    assert window.text.startswith('na Ruiz, Springfield') and not window.closes and window.tokens == 30
    assert other.propose('{"who": "Zq', 'who', False) == Proposal('', True, None)  # not in the document: only the end
