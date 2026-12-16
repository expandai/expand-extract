"""What a one-line JSON reply determines (grammar.py)."""
from expand_extruct.grammar import Forcing, Scanner, string_step, token_texts

FIELDS = {'total': {'type': 'number'}, 'names': {'type': 'list', 'items': 'text'}, 'city': {'type': 'text'}}


def test_keys_braces_and_the_end_are_determined_values_are_not():
    s = Scanner.of(FIELDS)
    assert s.determined() == ('{"total":', False)
    s = s.feed('{"total": 12')
    assert s.phase == 'number' and s.determined() is None  # whether the number goes on is the model's choice
    s = s.feed(',')
    assert s.determined() == (' "names":', False)
    s = s.feed(' "names": ["a", "b"]')
    assert s.determined() == (', "city":', False)
    s = s.feed(', "city": null')
    assert s.determined() == ('}', True)
    assert s.feed('}').determined() == ('', True)


def test_leaving_the_grammar_and_refused_characters():
    assert Scanner.of(FIELDS).feed('{"totl"').phase == 'broken'
    assert Scanner.of(FIELDS).feed('{"total": {').phase == 'broken'
    assert Scanner.of(FIELDS).feed('{"total": 1, "names": ["a\x01').phase == 'refused'  # an unescaped control character
    assert Scanner.of(FIELDS).feed('{"total": 1, "names": ["a\\q').phase == 'refused'  # an escape JSON does not have
    assert Scanner.of(FIELDS).feed('{"total": 1, "names": ["\\u00e9"], "city": "x"}').phase == 'done'


def test_string_escapes():
    assert string_step('', 'a') == '' and string_step('', '\\') == '\\' and string_step('\\', 'u') == 'u4'
    assert string_step('u4', 'f') == 'u3' and string_step('u1', '0') == '' and string_step('u2', 'g') is None


def char_encode(text: str):
    """One token per character (the token id is the character's code point)."""
    return [ord(ch) for ch in text], [(i, i + 1) for i in range(len(text))]


def test_forcing_feeds_the_determined_tokens_and_cuts_a_draft_that_disagrees():
    forcing = Forcing(FIELDS, char_encode, end=-7)
    tokens, after, complete = forcing.forced(forcing.start)
    assert tokens == [ord(c) for c in '{"total":'] and not complete and after.phase == 'space'
    draft = forcing.pieces('{"total": 3, "names": [], "city": "Oslo"}') + [(-7, '')]
    kept, mask = forcing.mask(forcing.start, draft)
    # forced: the first key, the rest of the second key after the comma the model writes after its number, the third key
    # after the closing bracket, the closing brace and the end of the turn
    assert kept == len(draft) and sum(mask) == len('{"total":') + len(' "names":') + len(', "city":') + len('}') + 1
    bad = forcing.pieces('{"total": 3, "nmes": []}')
    kept, _ = forcing.mask(forcing.start, bad)
    assert kept == len('{"total": 3,')  # cut where the determined key is not the draft's


def test_token_texts_give_spaces_to_the_token_that_follows():
    assert token_texts('a  b', [(0, 1), (3, 4)]) == ['a', '  b']
