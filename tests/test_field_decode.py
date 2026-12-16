"""The field decoding loop against a scripted model (no torch, no model weights; the medium model's tokenizer): whatever the
heads' drafts and the guesses propose, every field's reply is exactly what the model writes (its script), and decoding the
fields together takes, pass for pass, what each field takes alone."""
import random
from types import SimpleNamespace

import pytest

from expand_extruct.data import synth
from expand_extruct.field_decode import drive, field_loops
from expand_extruct.fields import one_field
from expand_extruct.models import MODELS, TOKENIZER_FILES, released_weights
from expand_extruct.reply import target_json

OFF_SCRIPT = 5  # what the scripted model writes once it has been fed a token that is not its script's


@pytest.fixture(scope='module')
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(released_weights(MODELS['medium'], TOKENIZER_FILES))


class ScriptedBranches:
    """Stands in for the model: field f's choice after its tokens so far is the next token of its script while they are the
    script's, and off the script for good otherwise."""

    def __init__(self, scripts: dict[int, list[int]]):
        self.scripts, self.held = scripts, {field: [] for field in scripts}

    def advance(self, drops: dict[int, int], feeds: dict[int, list[int]]) -> dict[int, list[int]]:
        for field, n in drops.items():
            if n:
                del self.held[field][-n:]
        out = {}
        for field, ids in feeds.items():
            script, held, out[field] = self.scripts[field], self.held[field], []
            for token in ids:
                held.append(token)
                out[field].append(script[len(held)] if held == script[:len(held)] and len(held) < len(script) else OFF_SCRIPT)
        return out


def changed(spec: dict, value, rng: random.Random):
    """Another answer of the field's type than `value`."""
    kind = spec['items'] if spec['type'] == 'list' else spec['type']
    other = 7 if kind in ('number', 'duration') else '2026-01-02' if kind == 'date' else '10:30' if kind == 'time' else '2026-01-02T10:30' if kind == 'datetime' else 'zz top'
    if spec['type'] == 'list':
        return rng.choice([value[:-1], value + [other], [other] + value, None]) if value else [other]
    if value is None:
        return other
    return rng.choice([None, other, value[:len(value) // 2] or other]) if isinstance(value, str) else rng.choice([None, value + 1])


def heads_answer(state: str, spec: dict, value) -> dict:
    """An answer as the heads give it: the value, and the document's span of a text value (or of a list's text items)."""
    answer = {'type': spec['type'], 'value': value}
    if spec['type'] == 'text' and isinstance(value, str) and value in state:
        answer['span'] = [state.index(value), state.index(value) + len(value)]
    if spec['type'] == 'list' and value and all(isinstance(v, str) and v in state for v in value):
        answer['spans'] = [[state.index(v), state.index(v) + len(v)] for v in value]
    return answer


def lockstep(per_field: list[list[int]]) -> list[int]:
    """Tokens fed per pass when every field advances in the same passes."""
    return [sum(widths[t] for widths in per_field if t < len(widths)) for t in range(max(map(len, per_field), default=0))]


def test_every_field_writes_its_script_and_a_request_takes_its_slowest_fields_passes(tok):
    rng = random.Random(0)
    end = tok.convert_tokens_to_ids('<turn|>')
    model = SimpleNamespace(tok=tok, stop={end}, end_of_turn=end)
    rows = synth.generate(40, seed=0)
    seen = 0
    for row in rows:
        request, gold = row['request'], row['gold']
        names = list(request['fields'])
        for share in (0.0, 0.3, 1.0):  # of the heads' answers that are not what the model writes
            answers = {name: heads_answer(request['state'], request['fields'][name],
                                          changed(request['fields'][name], gold[name]['value'], rng) if rng.random() < share else gold[name]['value'])
                       for name in names}
            scripts = {i: tok(target_json(one_field(request, name), {name: gold[name]}, True), add_special_tokens=False)['input_ids'] + [end]
                       for i, name in enumerate(names)}
            done, widths = drive(ScriptedBranches(scripts), field_loops(model, request, answers, 4096))
            per_field = []
            for i in scripts:
                assert done[i]['done'] and done[i]['reply'] == scripts[i][:-1], (row['id'], names[i], tok.decode(done[i]['reply']))
                one, alone = drive(ScriptedBranches({i: scripts[i]}), {i: field_loops(model, request, answers, 4096)[i]})
                assert one[i]['reply'] == done[i]['reply'] and one[i]['passes'] == done[i]['passes'] == len(alone)
                per_field.append(alone)
            assert widths == lockstep(per_field), row['id']
            seen += 1
    assert seen == 120


def test_right_drafts_take_one_pass_per_field(tok):
    """A draft that is the model's own reply is accepted whole in the first pass."""
    end = tok.convert_tokens_to_ids('<turn|>')
    model = SimpleNamespace(tok=tok, stop={end}, end_of_turn=end)
    request = {'state': 'Invoice INV-0042 dated 3 March 2026, total 1,250.00 EUR.',
               'fields': {'invoice_number': {'type': 'text'}, 'total': {'type': 'number', 'decimals': 2}, 'due': {'type': 'date'}}}
    gold = {'invoice_number': {'value': 'INV-0042'}, 'total': {'value': 1250.0}, 'due': {'value': None}}
    answers = {name: heads_answer(request['state'], request['fields'][name], gold[name]['value']) for name in gold}
    scripts = {i: tok(target_json(one_field(request, name), {name: gold[name]}, True), add_special_tokens=False)['input_ids'] + [end]
               for i, name in enumerate(gold)}
    done, widths = drive(ScriptedBranches(scripts), field_loops(model, request, answers, 4096))
    assert len(widths) == 1 and all(d['passes'] == 1 and d['whole'] for d in done.values())
    assert [tok.decode(done[i]['reply']) for i in range(3)] == ['{"invoice_number": "INV-0042"}', '{"total": 1250}', '{"due": null}']


def test_a_reply_cut_at_max_new_is_not_done(tok):
    end = tok.convert_tokens_to_ids('<turn|>')
    model = SimpleNamespace(tok=tok, stop={end}, end_of_turn=end)
    request = {'state': 'a b c', 'fields': {'x': {'type': 'text'}}}
    script = tok('{"x": "' + 'word ' * 50 + '"}', add_special_tokens=False)['input_ids'] + [end]
    done, _ = drive(ScriptedBranches({0: script}), field_loops(model, request, {'x': {'type': 'text', 'value': None}}, 12))
    assert done[0]['done'] is False and len(done[0]['reply']) >= 12
