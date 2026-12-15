"""Converters of the public sources to Extract Index requests (expand_extract/data/sources.py), on small hand-made records."""
import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from expand_extract.data import sources as S


# --------------------------------------------------------------------------- SQuAD 2.0
def squad_record(i, title, context, question, answers):
    return {'id': str(i), 'title': title, 'context': context, 'question': question, 'answers': answers}


SQUAD_RECORDS = [
    squad_record(0, 'Paris', 'Paris is the capital of France.', 'What is  the capital?', ['Paris', 'Paris ']),
    squad_record(1, 'Paris', 'Paris is the capital of France.', 'what is the capital?', ['Paris is']),
    squad_record(2, 'Paris', 'Paris is the capital of France.', 'Of which country?', ['France']),
    squad_record(3, 'Paris', 'Paris is the capital of France.', 'Who founded it?', []),
    squad_record(4, 'Paris', 'Paris is the capital of France.', 'When?', ['1200']),
    squad_record(5, 'Paris', 'Paris is the capital of France.', 'when?', []),  # answered once, unanswerable once: skipped
    squad_record(6, 'Paris', 'The Seine flows through it.', 'Which river?', ['The Seine']),
]


def test_squad_order_is_a_seeded_permutation():
    order = S.squad_order(1, 'Paris/p0', 10)
    assert sorted(order) == list(range(10))
    assert order == S.squad_order(1, 'Paris/p0', 10)
    assert order != S.squad_order(2, 'Paris/p0', 10) or order != S.squad_order(1, 'Paris/p1', 10)


def test_candidates_squad2():
    cands = S.candidates_squad2(SQUAD_RECORDS, shuffle_seed=1)
    assert [(c.source, c.source_id, c.state) for c in cands] == [
        ('squad2', 'Paris/p0', 'Paris is the capital of France.'), ('squad2', 'Paris/p1', 'The Seine flows through it.')]
    in_file_order = [('What is the capital?', {'value': 'Paris', 'alternatives': ['Paris is']}),
                     ('Of which country?', {'value': 'France'}), ('Who founded it?', {'value': None})]
    expected = [in_file_order[i] for i in S.squad_order(1, 'Paris/p0', 3)]
    fields = cands[0].fields
    assert list(fields) == ['q01', 'q02', 'q03']
    assert [(spec['instructions'], gold) for spec, gold in fields.values()] == expected
    assert all(spec == {'type': 'text', 'instructions': spec['instructions']} for spec, _ in fields.values())


def test_load_squad2(tmp_path):
    table = pa.Table.from_pylist([{**{k: r[k] for k in ('id', 'title', 'context', 'question')},
                                   'answers': {'text': r['answers'], 'answer_start': [0] * len(r['answers'])}} for r in SQUAD_RECORDS])
    pq.write_table(table, tmp_path / 'squad.parquet')
    assert S.load_squad2(str(tmp_path / 'squad.parquet')) == SQUAD_RECORDS


# --------------------------------------------------------------------------- DROP
@pytest.mark.parametrize('spans, types, expected', [
    (['12'], ['number'], ({'type': 'number'}, {'value': 12})),
    (['1,250.5'], ['number'], ({'type': 'number'}, {'value': 1250.5})),
    (['3 March 2010'], ['date'], ({'type': 'date'}, {'value': '2010-03-03'})),
    (['1998'], ['date'], ({'type': 'number'}, {'value': 1998})),
    (['7', '7'], ['span', 'span'], ({'type': 'number'}, {'value': 7})),
    (['the Bears', 'Bears'], ['span', 'span'], ({'type': 'text'}, {'value': 'the Bears', 'alternatives': ['Bears']})),
    (['Smith', 'Jones', 'Smith', 'Jones'], ['span'] * 4, ({'type': 'list', 'items': 'text'}, {'value': ['Smith', 'Jones']})),
    (['Smith', 'Jones'], ['span', 'span'], None),
    (['31 February 2010'], ['date'], None),
])
def test_drop_answer(spans, types, expected):
    assert S.drop_answer(spans, types) == expected


def test_candidates_drop_and_select():
    def rec(q, spans, types, passage='The Bears scored 12 points.'):
        return {'section_id': 'nfl_1', 'query_id': q, 'passage': passage, 'question': q, 'spans': spans, 'types': types}
    records = [rec('How many points?', ['12'], ['number']), rec('how many  points?', ['13'], ['number']),
               rec('Who scored?', ['the Bears'], ['span']), rec('Who lost?', ['Smith', 'Jones'], ['span', 'span']),
               rec('Which year?', ['2001'], ['number'], passage='Another passage.')]
    cands = S.candidates_drop(records)
    assert [(c.source_id, c.state) for c in cands] == [('nfl_1', 'The Bears scored 12 points.'), ('nfl_1', 'Another passage.')]
    assert cands[0].fields == {'How many points?': ({'type': 'number', 'instructions': 'How many points?'}, {'value': 12}),
                               'Who scored?': ({'type': 'text', 'instructions': 'Who scored?'}, {'value': 'the Bears'})}
    fields, gold = S.select(cands[0], random.Random(0))
    assert list(fields) == ['q1', 'q2'] and {s['instructions'] for s in fields.values()} == {'How many points?', 'Who scored?'}
    assert list(gold) == list(fields)


# --------------------------------------------------------------------------- TAT-QA
TATQA_DOC = {
    'table': {'uid': 'u1', 'table': [['', '2019', '2018'], ['Revenue', '1,200', ' 1,000 '], ['', '', '']]},
    'paragraphs': [{'order': 2, 'text': 'Second  paragraph.'}, {'order': 1, 'text': 'First paragraph.'}],
    'questions': [
        {'order': 1, 'question': 'What is the change?', 'answer_type': 'arithmetic', 'answer': 200, 'scale': 'thousand'},
        {'order': 2, 'question': 'What is the ratio?', 'answer_type': 'arithmetic', 'answer': 1.2, 'scale': 'percent'},
        {'order': 3, 'question': 'How many years?', 'answer_type': 'count', 'answer': '2', 'scale': ''},
        {'order': 4, 'question': 'Which item?', 'answer_type': 'span', 'answer': ['Revenue'], 'scale': ''},
        {'order': 5, 'question': 'Which years?', 'answer_type': 'multi-span', 'answer': ['2019', '2018'], 'scale': ''},
        {'order': 6, 'question': 'Is it up?', 'answer_type': 'boolean', 'answer': 'Yes', 'scale': ''},
    ],
}


def test_tatqa_state():
    assert S.tatqa_state(TATQA_DOC) == '|  | 2019 | 2018 |\n| Revenue | 1,200 | 1,000 |\n\nFirst paragraph.\n\nSecond paragraph.'


def test_candidates_tatqa():
    [c] = S.candidates_tatqa([TATQA_DOC])
    assert c.source_id == 'u1'
    assert c.fields == {
        'q1': ({'type': 'number', 'instructions': 'What is the change? Answer in thousands, the scale the document uses.',
                'unit': 'thousands'}, {'value': 200}),
        'q2': ({'type': 'number', 'instructions': 'What is the ratio? Answer as a percentage.', 'decimals': 2, 'unit': '%'},
               {'value': 1.2}),
        'q3': ({'type': 'number', 'instructions': 'How many years?', 'integer': True}, {'value': 2}),
        'q4': ({'type': 'text', 'instructions': 'Which item?'}, {'value': 'Revenue'}),
        'q5': ({'type': 'list', 'items': 'text', 'instructions': 'Which years?'}, {'value': ['2019', '2018']}),
    }


# --------------------------------------------------------------------------- CUAD
CUAD_CATEGORIES = [('Document Name', 'The name of the contract'), ('Parties', 'The two or more parties who signed the contract'),
                   ('Governing Law', 'Which state/country law governs the contract?'),
                   ('Non-Compete', 'Is there a non-compete?'), ('Audit Rights', 'Can a party audit?')]


def cuad_contract() -> tuple[str, dict]:
    lines = [f'Clause {i}. ' + 'The parties agree to the terms set out in this section. ' * 3 for i in range(80)]
    text = 'SUPPLY AGREEMENT\nBetween Acme Inc. and Beta LLC.\n' + '\n'.join(lines)
    law = 'This Agreement is governed by the laws of Delaware.'
    text += '\n' + law + '\n' + 'Final words. ' * 40
    answers = {'Document Name': [['SUPPLY AGREEMENT', 0]], 'Parties': [['Acme Inc.', text.index('Acme')], ['Beta LLC', text.index('Beta')]],
               'Governing Law': [[law, text.index(law)]], 'Non-Compete': []}
    return text, answers


def cuad_table(rows) -> pa.Table:
    return pa.Table.from_pylist([{'title': t, 'context': ctx, 'question': f'Highlight the parts (if any) of this contract related to "{cat}" '
                                  f'that should be reviewed by a lawyer. Details: {details}',
                                  'answers': {'text': [a[0] for a in ans], 'answer_start': [a[1] for a in ans]}}
                                 for t, ctx, cat, details, ans in rows])


def test_load_cuad_files_merges_a_contract_split_across_shards(tmp_path):
    text, answers = cuad_contract()
    rows = [('C1', text, cat, details, answers.get(cat, [])) for cat, details in CUAD_CATEGORIES]
    other = [('C2', 'Another contract.', cat, details, []) for cat, details in CUAD_CATEGORIES]
    pq.write_table(cuad_table(rows[:2] + other), tmp_path / 'a.parquet')
    pq.write_table(cuad_table(rows[2:]), tmp_path / 'b.parquet')
    source = S.load_cuad_files([str(tmp_path / 'a.parquet'), str(tmp_path / 'b.parquet')])
    assert [c['name'] for c in source['categories']] == [name for name, _ in CUAD_CATEGORIES]
    c1, c2 = source['contracts']
    assert (c1['title'], c2['title']) == ('C1', 'C2') and c2['answers'] == {}
    assert set(c1['answers']) == {'Document Name', 'Parties', 'Governing Law'}
    pq.write_table(cuad_table([('C1', text + ' changed', 'Governing Law', 'x', [])]), tmp_path / 'c.parquet')
    with pytest.raises(AssertionError):  # a category the first file does not have
        S.load_cuad_files([str(tmp_path / 'a.parquet'), str(tmp_path / 'c.parquet')])


def test_cuad_windows_and_candidates():
    text, answers = cuad_contract()
    contract = {'title': 'C1', 'context': text, 'answers': answers}
    windows = S.cuad_windows(contract)
    assert len(windows) > 1 and all(b - a <= S.CUAD_MAX_CHARS for a, b in windows)
    spans = [(s, s + len(t)) for v in answers.values() for t, s in v]
    assert not any(a < s < b < e or s < a < e < b for a, b in windows for s, e in spans), 'a window cuts an answer'
    source = {'categories': [{'name': n, 'details': d} for n, d in CUAD_CATEGORIES], 'contracts': [contract]}
    cands = S.candidates_cuad(source)
    first, last = cands[0], cands[-1]
    assert first.source_id == f'C1@{windows[0][0]}-{windows[0][1]}' and first.state == text[slice(*windows[0])]
    assert first.fields['document_name'] == ({'type': 'text', 'instructions': 'The name of the contract'}, {'value': 'SUPPLY AGREEMENT'})
    assert first.fields['parties'][1] == {'value': ['Acme Inc.', 'Beta LLC']}
    assert first.fields['governing_law'][1] == {'value': None}  # answered elsewhere in the contract
    assert first.fields['non_compete'] == ({'type': 'list', 'items': 'text', 'instructions': 'Passages of the contract on this '
                                            'point, quoted exactly: Is there a non-compete?'}, {'value': None})
    assert 'governing_law' in last.extra['answered']
    fields, gold = S.select(last, random.Random(0))
    assert 'governing_law' in fields and list(fields) == [n for n in last.extra['order'] if n in fields]


# --------------------------------------------------------------------------- CORD
@pytest.mark.parametrize('text, value', [('60.000', 60000), ('Rp 60,000', 60000), ('60000.00', 60000), ('60 000', 60000),
                                         ('(1.500)', -1500), ('-25,000', -25000), ('12.50', None), ('abc', None), (None, None)])
def test_cord_amount(text, value):
    assert S.cord_amount(text) == value


@pytest.mark.parametrize('text, value', [('Qty 3', 3), ('3 items', 3), ('(4)', 4), ('2.00', 2), ('two', None)])
def test_cord_count(text, value):
    assert S.cord_count(text) == value


def word(text, row, x0, y0, w=40, h=10):
    return {'text': text, 'row_id': row, 'quad': {'x1': x0, 'y1': y0, 'x2': x0 + w, 'y2': y0, 'x3': x0 + w, 'y3': y0 + h, 'x4': x0, 'y4': y0 + h}}


def cord_record(image_id, total='60.000', items=(('Tea', '20.000'), ('Rice', '40.000'))):
    words = [word(name, i, 10, 20 * i) for i, (name, _) in enumerate(items)] + [word(price, i, 200, 20 * i) for i, (_, price) in enumerate(items)]
    words += [word('TOTAL', 99, 10, 500), word(total, 99, 200, 500)]
    gt = {'meta': {'image_id': image_id}, 'valid_line': [{'words': words}],
          'gt_parse': {'menu': [{'nm': n, 'price': p} for n, p in items], 'total': {'total_price': total}}}
    return gt


def test_cord_conversion(tmp_path):
    path = tmp_path / 'train.ground_truth.jsonl'
    gts = [cord_record(7), cord_record(3, items=(('Coffee', '30.000'), ('Cake', '30.000'))), cord_record(9)]
    path.write_text(''.join(json.dumps({'ground_truth': json.dumps(gt)}) + '\n' for gt in gts))
    records = S.load_cord(str(path), 'train')
    assert [r['image_id'] for r in records] == [3, 7, 9]
    cands = S.candidates_cord(records)
    assert [c.source_id for c in cands] == ['train/3', 'train/7']  # receipt 9 repeats receipt 7's text
    assert cands[1].state == 'Tea 20.000\nRice 40.000\nTOTAL 60.000'
    golds = {name: gold['value'] for name, (_, gold) in cands[1].fields.items()}
    assert golds['total'] == 60000 and golds['item_names'] == ['Tea', 'Rice'] and golds['item_prices'] == [20000, 40000]
    assert golds['tax'] is None and 'subtotal' in golds  # no tax line, no subtotal line: both known to be absent
    fields, gold = S.select(cands[1], random.Random(0))
    assert {'total', 'item_names', 'item_prices'} <= set(fields) and list(fields) == [f for f in S.CORD_ORDER if f in fields]
    assert S.CORD_MIN_FIELDS <= len(fields) <= S.CORD_MAX_FIELDS


# --------------------------------------------------------------------------- Few-NERD
def test_detokenise():
    text, offsets = S.detokenise(['He', 'said', '``', 'hi', "''", 'and', 'did', "n't", 'stop', '(', 'really', ')', '.'])
    assert text == 'He said "hi" and didn\'t stop (really).'
    assert [text[a:b] for a, b in offsets][2:5] == ['"', 'hi', '"']


def fewnerd_sentence(i, tokens, coarse, fine):
    return {'id': str(i), 'tokens': tokens, 'ner_tags': coarse, 'fine_ner_tags': fine}


def fewnerd_records():
    person, team = S.COARSE_LABELS.index('person'), S.COARSE_LABELS.index('organization')
    athlete, sports_team = S.FINE_LABELS.index('person-athlete'), S.FINE_LABELS.index('organization-sportsteam')
    out = []
    for i in range(12):
        if i == 6:
            continue  # a gap: runs never cross it
        out.append(fewnerd_sentence(i, ['John', 'Smith', 'joined', 'Leeds', 'United', '.'], [person, person, 0, team, team, 0],
                                    [athlete, athlete, 0, sports_team, sports_team, 0]))
    return out


def test_fewnerd_runs_and_candidates():
    records = fewnerd_records()
    runs = S.fewnerd_runs(records, random.Random(0))
    for run in runs:
        ids = [int(s['id']) for s in run]
        assert 2 <= len(run) <= 4 and ids == list(range(ids[0], ids[0] + len(run)))
    cands = S.candidates_fewnerd(records, random.Random(0))
    assert [c.source_id for c in cands] == [','.join(s['id'] for s in run) for run in runs]
    c = cands[0]
    assert c.state.startswith('John Smith joined Leeds United. John Smith')
    assert c.fields['people'][1] == {'value': ['John Smith']} and c.fields['athletes'][1] == {'value': ['John Smith']}
    assert c.fields['locations'][1] == {'value': None}
    fields, gold = S.select(c, random.Random(1))
    assert S.FEWNERD_MIN_FIELDS <= len(fields) <= S.FEWNERD_MAX_FIELDS and list(gold) == list(fields)


def test_load_fewnerd_checks_the_label_names(tmp_path):
    records = fewnerd_records()
    features = {'ner_tags': {'feature': {'names': S.COARSE_LABELS}}, 'fine_ner_tags': {'feature': {'names': S.FINE_LABELS}}}
    table = pa.Table.from_pylist(records[::-1]).replace_schema_metadata({'huggingface': json.dumps({'info': {'features': features}})})
    pq.write_table(table, tmp_path / 'f.parquet')
    assert S.load_fewnerd(str(tmp_path / 'f.parquet')) == records
    features['ner_tags']['feature']['names'] = S.COARSE_LABELS[::-1]
    pq.write_table(table.replace_schema_metadata({'huggingface': json.dumps({'info': {'features': features}})}), tmp_path / 'g.parquet')
    with pytest.raises(AssertionError):
        S.load_fewnerd(str(tmp_path / 'g.parquet'))
