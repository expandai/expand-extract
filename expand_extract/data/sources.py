"""Turn the training splits of the six public sources into Extract Index requests with their gold answers.

The conversion rules are a rewrite of the suite builders of the Extract Index kit (MIT License), github.com/balys/extract-index,
`extract_index/suite/{squad2,cuad,cord,drop,tatqa,fewnerd}.py`: the same states, field names, specs, instructions and
gold rules, so training requests look like the benchmark's. What differs for training: every usable document of a training
split is a candidate (no sampling of a fixed number of documents), our own random generator draws the per-document field
choice (CUAD, CORD, Few-NERD, DROP) and Few-NERD's sentence runs, and a SQuAD 2.0 paragraph's questions are shuffled before
they are numbered (`squad_order`).

Each source has `load_<source>(path) -> records` (pyarrow / json only) and `candidates_<source>(records) -> [Candidate]`
(every field the document can be asked); `select(candidate, rng) -> (fields, gold)` draws the fields of one request the
way the benchmark does.
"""
from __future__ import annotations

import datetime as dt
import json
import random
import re
import statistics
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


def dedupe(values) -> list:
    seen, out = set(), []
    for v in values:
        marker = json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
        if marker not in seen:
            seen.add(marker)
            out.append(v)
    return out


@dataclass
class Candidate:
    """One document and every field it can be asked: key -> (spec, gold). Keys are the benchmark's field names where those
    do not depend on the draw (SQuAD q01.., TAT-QA q1.., CUAD category field names, CORD, Few-NERD), else the question
    (DROP). `source_id` identifies the document within its source (Few-NERD: its sentence ids joined by commas)."""
    source: str
    source_id: str
    state: str
    fields: dict[str, tuple[dict, dict]]
    extra: dict = field(default_factory=dict)


# =============================================================== SQuAD 2.0

def load_squad2(path: str) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=['id', 'title', 'context', 'question', 'answers'])
    return [{'id': r['id'], 'title': r['title'], 'context': r['context'], 'question': r['question'],
             'answers': list(r['answers']['text'])} for r in table.to_pylist()]


def _squad_paragraphs(records: list[dict]) -> list[dict]:
    by_key: dict[tuple[str, str], dict] = {}
    per_title: dict[str, int] = {}
    for r in records:
        key = (r['title'], r['context'])
        if key not in by_key:
            n = per_title.setdefault(r['title'], 0)
            per_title[r['title']] = n + 1
            by_key[key] = {'title': r['title'], 'p': n, 'context': r['context'], 'questions': []}
        by_key[key]['questions'].append(r)
    return list(by_key.values())


def _squad_fields(questions: list[dict]) -> list[tuple[str, list[str]]]:
    merged: dict[str, dict] = {}
    for q in questions:
        text = ' '.join(q['question'].split())
        answers = [a.strip() for a in q['answers'] if a.strip()]
        m = merged.setdefault(text.lower(), {'question': text, 'groups': []})
        m['groups'].append(answers)
    out = []
    for m in merged.values():
        answered = [bool(g) for g in m['groups']]
        if any(answered) and not all(answered):
            continue
        out.append((m['question'], dedupe(a for g in m['groups'] for a in g)))
    return out


def squad_order(seed: int, source_id: str, n: int) -> list[int]:
    """The order of a paragraph's questions: a permutation of range(n) drawn from (seed, the paragraph's source id).
    SQuAD 2.0's files list a paragraph's original questions first and the unanswerable ones, written later, after them;
    numbered in that order, a field's name and place would say whether it has an answer. Shuffling the questions before
    they are numbered removes that cue (the released models were trained with seed 1)."""
    order = list(range(n))
    random.Random(f'squad2-order:{seed}:{source_id}').shuffle(order)
    return order


def candidates_squad2(records: list[dict], shuffle_seed: int) -> list[Candidate]:
    """One candidate per paragraph; its questions are numbered q01.. in the order of squad_order(shuffle_seed)."""
    out = []
    for para in _squad_paragraphs(records):
        fields = {}
        questions = _squad_fields(para['questions'])
        questions = [questions[i] for i in squad_order(shuffle_seed, f"{para['title']}/p{para['p']}", len(questions))]
        for i, (question, answers) in enumerate(questions, 1):
            gold = {'value': answers[0] if answers else None}
            if len(answers) > 1:
                gold['alternatives'] = answers[1:]
            fields[f'q{i:02d}'] = ({'type': 'text', 'instructions': question}, gold)
        if fields:
            out.append(Candidate('squad2', f"{para['title']}/p{para['p']}", para['context'], fields))
    return out


# =============================================================== DROP

_MONTHS = {m: i for i, m in enumerate(['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september',
                                       'october', 'november', 'december'], 1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS['sept'] = 9
_NUMBER_RE = re.compile(r'^-?(\d+(\.\d*)?|\.\d+)$')
_YEAR_RE = re.compile(r'^\d{3,4}$')
_ARTICLES = {'a', 'an', 'the'}
DROP_PER_PASSAGE = 5


def load_drop(path: str) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=['section_id', 'query_id', 'passage', 'question', 'answers_spans'])
    return [{'section_id': r['section_id'], 'query_id': r['query_id'], 'passage': r['passage'], 'question': r['question'],
             'spans': list(r['answers_spans']['spans']), 'types': list(r['answers_spans']['types'])} for r in table.to_pylist()]


def _drop_number(s: str):
    s = s.strip().replace(',', '').replace('−', '-')
    if not _NUMBER_RE.match(s):
        return None
    x = float(s)
    return int(x) if x.is_integer() else x


def _is_date(iso: str) -> bool:
    try:
        dt.date.fromisoformat(iso)
    except ValueError:
        return False
    return True


def _drop_date(s: str):
    parts = s.split()
    if len(parts) == 1 and _YEAR_RE.match(parts[0]):
        return 'number', int(parts[0])
    if len(parts) != 3:
        return None
    day, month, year = parts
    m = _MONTHS.get(month.lower().rstrip('.'))
    if not (day.isdigit() and m and _YEAR_RE.match(year)):
        return None
    iso = f'{int(year):04d}-{m:02d}-{int(day):02d}'
    return ('date', iso) if _is_date(iso) else None


def _words(s: str) -> set[str]:
    return {w for w in re.sub(r'[\W_]+', ' ', s.lower()).split() if w not in _ARTICLES}


def _ranked(values: list) -> list:
    counts = Counter(values)
    return sorted(dedupe(values), key=lambda v: -counts[v])


def _wordings(spans: list[str]):
    ranked = _ranked(spans)
    top = _words(ranked[0])
    if not top:
        return None
    for other in ranked[1:]:
        w = _words(other)
        if not w or not (w <= top or top <= w):
            return None
    return ranked


def drop_answer(spans: list[str], types: list[str]):
    """(spec without instructions, gold) for one DROP question's answers, or None to skip it (the kit's rules)."""
    typed: list[tuple[str, Any]] = []
    texts: list[str] = []
    for s, t in zip(spans, types, strict=True):
        if t == 'span':
            if s.strip():
                texts.append(s.strip())
        elif t == 'number':
            x = _drop_number(s)
            typed.append(('number', x) if x is not None else ('bad', s))
        elif t == 'date':
            typed.append(_drop_date(s) or ('bad', s))
        else:
            typed.append(('bad', s))
    numeric = [_drop_number(s) for s in texts]
    if texts and all(x is not None for x in numeric) and len(set(numeric)) == 1 and not typed:
        typed, texts = [('number', numeric[0])] * len(texts), []
    elif typed:
        typed = typed + [('number', x) for x in numeric if x is not None]
        texts = [s for s, x in zip(texts, numeric) if x is None]
    if len(typed) > len(texts):
        kinds = Counter(k for k, _ in typed).most_common()
        if len(kinds) > 1 and kinds[0][1] == kinds[1][1]:
            return None
        kind = kinds[0][0]
        if kind == 'bad':
            return None
        ranked = _ranked([v for k, v in typed if k == kind])
        gold = {'value': ranked[0]}
        if len(ranked) > 1:
            gold['alternatives'] = ranked[1:]
        return {'type': kind}, gold
    if len(texts) > len(typed):
        wordings = _wordings(texts)
        if wordings is not None:
            gold = {'value': wordings[0]}
            if len(wordings) > 1:
                gold['alternatives'] = wordings[1:]
            return {'type': 'text'}, gold
        distinct = dedupe(texts)
        reps = len(texts) // len(distinct)
        if not typed and reps >= 2 and texts == distinct * reps:
            return {'type': 'list', 'items': 'text'}, {'value': distinct}
    return None


def candidates_drop(records: list[dict]) -> list[Candidate]:
    """One candidate per passage (whitespace-normalised text) with every question drop_answer keeps; a question asked
    twice (case-insensitive) counts once."""
    out: dict[str, dict] = {}
    for r in records:
        key = ' '.join(r['passage'].split())
        p = out.setdefault(key, {'section_id': r['section_id'], 'passage': r['passage'], 'fields': {}, 'seen': set()})
        question = ' '.join(r['question'].split())
        if not question or question.lower() in p['seen']:
            continue
        typed = drop_answer(r['spans'], r['types'])
        if typed is not None:
            p['seen'].add(question.lower())
            spec, gold = typed
            p['fields'][question] = ({**spec, 'instructions': question}, gold)
    return [Candidate('drop', p['section_id'], p['passage'], p['fields']) for p in out.values() if p['fields']]


def _select_drop(c: Candidate, r: random.Random):
    """Up to DROP_PER_PASSAGE questions, date and list questions first, numbered q1.. in the passage's order."""
    keys = list(c.fields)
    order = list(range(len(keys)))
    r.shuffle(order)
    order.sort(key=lambda i: c.fields[keys[i]][0]['type'] not in ('date', 'list'))
    picked = [keys[i] for i in sorted(order[:DROP_PER_PASSAGE])]
    return ({f'q{i}': c.fields[k][0] for i, k in enumerate(picked, 1)}, {f'q{i}': c.fields[k][1] for i, k in enumerate(picked, 1)})


# =============================================================== TAT-QA

TATQA_SCALES = {
    '': None,
    'thousand': ('thousands', 'Answer in thousands, the scale the document uses.'),
    'million': ('millions', 'Answer in millions, the scale the document uses.'),
    'billion': ('billions', 'Answer in billions, the scale the document uses.'),
    'percent': ('%', 'Answer as a percentage.'),
}
TATQA_MAX_QUESTIONS = 6


def load_tatqa(path: str) -> list[dict]:
    with open(path, encoding='utf-8') as f:
        docs = json.load(f)
    return sorted(docs, key=lambda d: d['table']['uid'])


def _clean(s: Any) -> str:
    return ' '.join(str(s).split())


def tatqa_state(doc: dict) -> str:
    """The table as pipe-separated rows (empty rows dropped), then the paragraphs in their order."""
    lines = []
    for row in doc['table']['table']:
        cells = [_clean(c) for c in row]
        if any(cells):
            lines.append('| ' + ' | '.join(cells) + ' |')
    paragraphs = sorted(doc['paragraphs'] or [], key=lambda p: int(p['order']))
    parts = ['\n'.join(lines)] + [t for t in (_clean(p['text']) for p in paragraphs) if t]
    return '\n\n'.join(p for p in parts if p)


def tatqa_field(q: dict):
    """(spec, gold) of one question, or None for a kind the benchmark does not ask (e.g. yes/no)."""
    kind, answer, question = q['answer_type'], q['answer'], _clean(q['question'])
    if not question:
        return None
    if kind in ('arithmetic', 'count'):
        if kind == 'count':
            try:
                value: Any = int(str(answer).strip())
            except ValueError:
                return None
        elif isinstance(answer, bool) or not isinstance(answer, (int, float)):
            return None
        else:
            value = answer
        spec: dict = {'type': 'number', 'instructions': question}
        if isinstance(value, float):
            spec['decimals'] = 2
        if kind == 'count':
            spec['integer'] = True
        scale_key = q['scale'] or ''
        if scale_key not in TATQA_SCALES:
            return None
        scale = TATQA_SCALES[scale_key]
        if scale:
            spec['unit'] = scale[0]
            spec['instructions'] = f'{question} {scale[1]}'
        return spec, {'value': value}
    if kind in ('span', 'multi-span'):
        items = [a for a in (_clean(a) for a in (answer if isinstance(answer, list) else [answer])) if a]
        if not items:
            return None
        if kind == 'span':
            if len(items) != 1:
                return None
            return {'type': 'text', 'instructions': question}, {'value': items[0]}
        return {'type': 'list', 'items': 'text', 'instructions': question}, {'value': items}
    return None


def candidates_tatqa(records: list[dict]) -> list[Candidate]:
    """One candidate per document with its first TATQA_MAX_QUESTIONS usable questions, numbered q1.."""
    out = []
    for doc in records:
        state = tatqa_state(doc)
        fields = {}
        for q in sorted(doc['questions'], key=lambda q: int(q['order'])):
            if len(fields) == TATQA_MAX_QUESTIONS:
                break
            made = tatqa_field(q)
            if made is not None:
                fields[f'q{len(fields) + 1}'] = made
        if fields and state.strip():
            out.append(Candidate('tatqa', doc['table']['uid'], state, fields))
    return out


# =============================================================== CUAD

CUAD_MAX_CHARS, CUAD_MIN_CHARS = 6000, 400
CUAD_TEXT = {'Document Name', 'Agreement Date', 'Effective Date', 'Expiration Date', 'Renewal Term',
             'Notice Period To Terminate Renewal', 'Governing Law'}
CUAD_NEVER_NULL = {'Document Name', 'Parties'}
CUAD_NULLS = {3: (1, 1, 2), 4: (1, 1, 2), 5: (1, 2, 2)}
CUAD_SHORT = {'Document Name', 'Parties', 'Agreement Date', 'Effective Date'}
CUAD_DETAIL_FIXES = {'Competitive Restriction Exception':
                     'Exceptions or carve-outs to non-compete, exclusivity or no-solicit of customers clauses.'}
_CATEGORY_RE = re.compile(r'related to "(.+?)"')
_DETAILS_RE = re.compile(r'Details:\s*(.+)', re.S)


def cuad_instructions(category: str, details: str) -> str:
    details = CUAD_DETAIL_FIXES.get(category, details)
    if category in CUAD_SHORT:
        return details
    if category in CUAD_TEXT:
        return f'The passage of the contract that answers this, quoted exactly: {details}'
    return f'Passages of the contract on this point, quoted exactly: {details}'


def cuad_field_name(category: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', category.lower()).strip('_')


def cuad_spec(category: str, details: str) -> dict:
    if category in CUAD_TEXT:
        return {'type': 'text', 'instructions': cuad_instructions(category, details)}
    return {'type': 'list', 'items': 'text', 'instructions': cuad_instructions(category, details)}


def load_cuad(path: str) -> dict:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=['title', 'context', 'question', 'answers'], read_dictionary=['context'])
    titles, questions = table.column('title').to_pylist(), table.column('question').to_pylist()
    answers, contexts = table.column('answers').to_pylist(), table.column('context')
    categories: dict[str, str] = {}
    contracts: dict[str, dict] = {}
    for i, (title, question, ans) in enumerate(zip(titles, questions, answers, strict=True)):
        cat, details = _CATEGORY_RE.search(question), _DETAILS_RE.search(question)
        assert cat and details, question[:120]
        categories.setdefault(cat[1], ' '.join(details[1].split()))
        c = contracts.get(title)
        if c is None:
            c = contracts[title] = {'title': title, 'context': contexts[i].as_py(), 'answers': {}}
        spans = [[t, s] for t, s in zip(ans['text'], ans['answer_start'], strict=True)]
        if spans:
            c['answers'][cat[1]] = spans
    return {'categories': [{'name': n, 'details': d} for n, d in categories.items()], 'contracts': list(contracts.values())}


def load_cuad_files(paths: list[str]) -> dict:
    """Several cuad-qa parquet files (the training split's three shards) as one source in load_cuad's form, one contract
    per title even when its rows span two shards. The categories, which give the field order, are the first file's
    (shard 0000 lists them in the same order as the test split the benchmark was built from)."""
    parts = [load_cuad(p) for p in paths]
    categories = parts[0]['categories']
    known = {(c['name'], c['details']) for c in categories}
    contracts: dict[str, dict] = {}
    for part in parts:
        assert {(c['name'], c['details']) for c in part['categories']} <= known
        for c in part['contracts']:
            if c['title'] in contracts:
                assert contracts[c['title']]['context'] == c['context'], c['title']
                assert not set(contracts[c['title']]['answers']) & set(c['answers']), c['title']
                contracts[c['title']]['answers'].update(c['answers'])
            else:
                contracts[c['title']] = c
    return {'categories': categories, 'contracts': list(contracts.values())}


def _cuad_cut_points(text: str) -> list[int]:
    points = [0] + [m.end() for m in re.finditer(r'\n', text)] + [len(text)]
    for finer in (r'[.;:]\s+', r'\s+'):
        out = []
        for a, b in zip(points, points[1:]):
            out.append(a)
            if b - a > CUAD_MAX_CHARS:
                out += [a + m.end() for m in re.finditer(finer, text[a:b]) if a + m.end() < b]
        points = sorted(set(out + [len(text)]))
    return points


def cuad_windows(contract: dict) -> list[tuple[int, int]]:
    """Consecutive windows of at most CUAD_MAX_CHARS characters, cut at line ends, else sentence ends, else spaces, and
    where possible never inside an answer span; whitespace at the edges trimmed."""
    text = contract['context']
    spans = [(s, s + len(t)) for v in contract['answers'].values() for t, s in v]
    points = _cuad_cut_points(text)
    clean = [p for p in points if not any(a < p < b for a, b in spans)]
    out, start = [], 0
    while start < len(text):
        limit = start + CUAD_MAX_CHARS
        end = None
        for pool in (clean, points):
            i = bisect_right(pool, limit) - 1
            if i >= 0 and pool[i] > start:
                end = pool[i]
                break
        if end is None:
            end = min(limit, len(text))
        a, b = start, end
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            out.append((a, b))
        start = end
    return out


def candidates_cuad(source: dict) -> list[Candidate]:
    """One candidate per window that fully contains at least one answer. A category answered in the window is a field
    with its quoted spans; one with no answer in the contract, or answered only outside the window, is a null field
    (Document Name and Parties never are); one cut by the window's edge is left out."""
    names = [c['name'] for c in source['categories']]
    details = {c['name']: c['details'] for c in source['categories']}
    out = []
    for contract in sorted(source['contracts'], key=lambda c: c['title']):
        for a, b in cuad_windows(contract):
            if b - a < CUAD_MIN_CHARS and len(contract['context'].strip()) >= CUAD_MIN_CHARS:
                continue
            answered, absent, elsewhere = {}, [], []
            for cat in names:
                spans = sorted((s, t) for t, s in contract['answers'].get(cat, []))
                overlap = [(s, t) for s, t in spans if s < b and s + len(t) > a]
                if not overlap:
                    if cat not in CUAD_NEVER_NULL:
                        (elsewhere if spans else absent).append(cat)
                elif all(s >= a and s + len(t) <= b for s, t in overlap):
                    answered[cat] = dedupe(t for _, t in overlap)
            if not answered:
                continue
            fields = {}
            for cat in names:
                if cat in answered:
                    spans = answered[cat]
                    gold = ({'value': spans[0], **({'alternatives': spans[1:]} if len(spans) > 1 else {})} if cat in CUAD_TEXT
                            else {'value': spans})
                elif cat in absent or cat in elsewhere:
                    gold = {'value': None}
                else:
                    continue
                fields[cuad_field_name(cat)] = (cuad_spec(cat, details[cat]), gold)
            out.append(Candidate('cuad', f"{contract['title']}@{a}-{b}", contract['context'][a:b], fields,
                                 {'answered': [cuad_field_name(c) for c in answered], 'absent': [cuad_field_name(c) for c in absent],
                                  'elsewhere': [cuad_field_name(c) for c in elsewhere], 'order': [cuad_field_name(c) for c in names]}))
    return out


def _select_cuad(c: Candidate, r: random.Random):
    """3 to 5 fields: at least one answered, the others nulls, in the categories' order."""
    order = {n: i for i, n in enumerate(c.extra['order'])}
    k = r.choice(sorted(CUAD_NULLS))
    want_null = r.choice(CUAD_NULLS[k])
    answered = c.extra['answered']
    absent, elsewhere = list(c.extra['absent']), list(c.extra['elsewhere'])
    r.shuffle(absent)
    r.shuffle(elsewhere)
    n_ans = max(1, min(len(answered), k - want_null))
    chosen = r.sample(answered, n_ans)
    nulls = []
    while len(chosen) + len(nulls) < k and (absent or elsewhere):
        pool = elsewhere if (elsewhere and (not absent or r.random() < 0.5)) else absent
        nulls.append(pool.pop())
    names = sorted(chosen + nulls, key=order.__getitem__)
    return {n: c.fields[n][0] for n in names}, {n: c.fields[n][1] for n in names}


# =============================================================== CORD v2

CORD_AMOUNT_NOTE = 'Amounts are whole rupiah: 60.000, 60,000 and 60000.00 all mean 60000.'
CORD_ORDER = ['total', 'subtotal', 'tax', 'service_charge', 'discount', 'cash_paid', 'change', 'total_quantity', 'item_names', 'item_prices']
CORD_CORE = ('total', 'item_names', 'item_prices')
CORD_MIN_FIELDS, CORD_MAX_FIELDS = 5, 7


def _money(instructions: str) -> dict:
    return {'type': 'number', 'decimals': 0, 'instructions': f'{instructions} {CORD_AMOUNT_NOTE}'}


CORD_SPECS: dict[str, dict] = {
    'total': _money('Total amount due on the receipt.'),
    'subtotal': _money('Subtotal as printed (before tax and service charge); null if the receipt has no subtotal line.'),
    'tax': _money('Tax amount (e.g. PB1, PPN or VAT); null if the receipt has no tax line, 0 if it shows 0.'),
    'service_charge': _money('Service charge amount; null if the receipt has no service charge line, 0 if it shows 0.'),
    'discount': _money('Discount on the bill, as a positive amount; null if the receipt has no discount line, 0 if it shows 0.'),
    'cash_paid': _money('Cash handed over by the customer; null if the receipt shows no cash payment, 0 if it shows 0.'),
    'change': _money('Change given back to the customer; null if the receipt has no change line, 0 if it shows 0.'),
    'total_quantity': {'type': 'number', 'decimals': 0, 'instructions': "Total quantity of items bought, as printed on the receipt "
                                                                        "(e.g. 'Qty 3' or '3 items'); null if the receipt prints none."},
    'item_names': {'type': 'list', 'items': 'text', 'instructions': 'Name of each item line, in receipt order (repeated if an item '
                                                                     'has two lines); not quantities, codes, prices or modifiers.'},
    'item_prices': {'type': 'list', 'items': 'number', 'decimals': 0,
                    'instructions': f'Line amount of each item line (not the unit price), in receipt order. {CORD_AMOUNT_NOTE}'},
}
CORD_SCALARS = {'total': ('total', 'total_price'), 'subtotal': ('sub_total', 'subtotal_price'), 'tax': ('sub_total', 'tax_price'),
                'service_charge': ('sub_total', 'service_price'), 'discount': ('sub_total', 'discount_price'),
                'cash_paid': ('total', 'cashprice'), 'change': ('total', 'changeprice'), 'total_quantity': ('total', 'menuqty_cnt')}
CORD_HINTS = {
    'subtotal': re.compile(r'sub|jumlah', re.I),
    'tax': re.compile(r'tax|pajak|ppn|pb\s*-?\s*1|vat', re.I),
    'service_charge': re.compile(r'serv|svc|\bs\s*/\s*c\b|\bsc\b', re.I),
    'discount': re.compile(r'disc|diskon|potong|voucher|hemat', re.I),
    'cash_paid': re.compile(r'cash|tunai|tender', re.I),
    'change': re.compile(r'change|kembali|\bchg\b', re.I),
    'total_quantity': re.compile(r'qty|quantity|\bitems?\b|\bjml|jumlah', re.I),
}
_GROUPED_RE = re.compile(r'\d{1,3}([., ])\d{3}(?:\1\d{3})*')
_POINT_DECIMAL_RE = re.compile(r'(\d+|\d{1,3}(?:,\d{3})+)\.(\d{2})')
_COMMA_DECIMAL_RE = re.compile(r'(\d+|\d{1,3}(?:\.\d{3})+),(\d{2})')
_CURRENCY_RE = re.compile(r'^(?:rp\.?|idr)\s*', re.I)
_COUNT_RE = re.compile(r'\(?\s*(?:qty\s*[=:.]?\s*)?(\d+)(?:[.,]0{1,2})?\s*(?:x?\s*items?)?\s*\)?', re.I)


def _whole(t: str):
    if re.fullmatch(r'\d+', t):
        return int(t)
    if _GROUPED_RE.fullmatch(t):
        return int(re.sub(r'\D', '', t))
    for pattern, sep in ((_POINT_DECIMAL_RE, ','), (_COMMA_DECIMAL_RE, '.')):
        m = pattern.fullmatch(t)
        if m:
            return int(m[1].replace(sep, '')) if m[2] == '00' else None
    return None


def cord_amount(s: Any):
    if not isinstance(s, str):
        return None
    t = s.replace(' ', ' ').strip().strip('*:').strip()
    neg = False
    if t.startswith('(') and t.endswith(')'):
        neg, t = True, t[1:-1].strip()
    if t.startswith('-'):
        neg, t = True, t[1:].strip()
    t = _CURRENCY_RE.sub('', t).strip()
    if t.startswith('-') and not neg:
        neg, t = True, t[1:].strip()
    value = _whole(t)
    if value is None:
        return None
    return -value if neg else value


def cord_count(s: Any):
    if not isinstance(s, str):
        return None
    m = _COUNT_RE.fullmatch(s.strip())
    return int(m[1]) if m else None


def cord_lines(gt: dict) -> list[str]:
    """The receipt's text lines: words grouped by their annotated row, rows ordered top to bottom, and rows side by side
    on the same line merged."""
    rows: dict[Any, list[tuple]] = {}
    for line in gt['valid_line'] or []:
        for w in line['words'] or []:
            text = ' '.join(str(w['text']).split())
            if not text:
                continue
            q = w['quad']
            x0, x1 = min(q['x1'], q['x4']), max(q['x2'], q['x3'])
            yc = (q['y1'] + q['y2'] + q['y3'] + q['y4']) / 4
            h = max(q['y3'], q['y4']) - min(q['y1'], q['y2'])
            rows.setdefault(w['row_id'], []).append((x0, yc, x1, h, text))
    lines = [{'y': statistics.fmean(w[1] for w in ws), 'h': max(1.0, statistics.median(w[3] for w in ws)),
              'x0': min(w[0] for w in ws), 'x1': max(w[2] for w in ws), 'words': sorted(ws)} for ws in rows.values()]
    lines.sort(key=lambda ln: (ln['y'], ln['x0']))
    merged: list[dict] = []
    for ln in lines:
        prev = merged[-1] if merged else None
        if (prev and abs(ln['y'] - prev['y']) < 0.5 * min(ln['h'], prev['h'])
                and (ln['x0'] >= prev['x1'] or ln['x1'] <= prev['x0'])):
            prev['words'] = sorted(prev['words'] + ln['words'])
            prev['x0'], prev['x1'] = min(prev['x0'], ln['x0']), max(prev['x1'], ln['x1'])
            continue
        merged.append(dict(ln))
    return [' '.join(w[4] for w in ln['words']) for ln in merged]


def _cord_menu(gp: dict) -> list[dict]:
    menu = (gp['menu'] if 'menu' in gp else None) or []
    menu = menu if isinstance(menu, list) else [menu]
    return [m for m in menu if isinstance(m, dict)]


def _cord_scalar(name: str, gp: dict, text: str):
    section, key = CORD_SCALARS[name]
    sec = gp[section] if section in gp else None
    raw = sec[key] if isinstance(sec, dict) and key in sec else None
    if raw is None:
        if name == 'total':
            return False, None
        if name == 'discount' and any('discountprice' in m for m in _cord_menu(gp)):
            return False, None
        if name == 'total_quantity' and isinstance(gp['total'] if 'total' in gp else None, dict) and 'menutype_cnt' in gp['total']:
            return False, None
        if CORD_HINTS[name].search(text):
            return False, None
        return True, None
    if not isinstance(raw, str):
        return False, None
    value = cord_count(raw) if name == 'total_quantity' else cord_amount(raw)
    if value is None:
        return False, None
    if name == 'discount':
        value = abs(value)
    elif value < 0:
        return False, None
    return True, value


def cord_golds(gt: dict, text: str) -> dict[str, Any]:
    """Gold value per field the receipt can be asked: a scalar is null when no annotation and no hint word in the text
    say it exists; it is left out when the annotation is missing but the text suggests it, or cannot be read."""
    gp = gt['gt_parse'] or {}
    out: dict[str, Any] = {}
    for name in CORD_SCALARS:
        ok, value = _cord_scalar(name, gp, text)
        if ok:
            out[name] = value
    menu = _cord_menu(gp)
    if menu and not any('sub' in m for m in menu):
        names = [m['nm'] if 'nm' in m else None for m in menu]
        if all(isinstance(n, str) for n in names):
            names = [' '.join(n.split()) for n in names]
            if all(names):
                out['item_names'] = names
        prices = [cord_amount(m['price'] if 'price' in m else None) for m in menu]
        if prices and all(p is not None for p in prices):
            out['item_prices'] = prices
    return out


def load_cord(path: str, split: str) -> list[dict]:
    """Ground truths of one split (download.py's `<split>.ground_truth.jsonl`), sorted by image id; a receipt's
    source id is `<split>/<image_id>`."""
    with open(path) as f:
        gts = [json.loads(json.loads(line)['ground_truth']) for line in f]
    return sorted(({'split': split, 'image_id': int(gt['meta']['image_id']), 'ground_truth': gt} for gt in gts),
                  key=lambda r: r['image_id'])


def candidates_cord(records: list[dict]) -> list[Candidate]:
    """Receipts in the given order; a receipt whose text repeats an earlier one is skipped (as the kit does)."""
    out, seen = [], set()
    for rec in records:
        state = '\n'.join(cord_lines(rec['ground_truth']))
        if not state.strip() or state in seen:
            continue
        seen.add(state)
        golds = cord_golds(rec['ground_truth'], state)
        fields = {f: (dict(CORD_SPECS[f]), {'value': golds[f]}) for f in CORD_ORDER if f in golds}
        if fields:
            out.append(Candidate('cord', f"{rec['split']}/{rec['image_id']}", state, fields))
    return out


def _select_cord(c: Candidate, r: random.Random):
    """The core fields the receipt has (total, item names and prices) plus random others, 5 to 7 in all, in CORD_ORDER."""
    core = [f for f in CORD_CORE if f in c.fields]
    extras = [f for f in CORD_ORDER if f in c.fields and f not in CORD_CORE]
    k = r.randint(CORD_MIN_FIELDS, CORD_MAX_FIELDS)
    chosen = set(core) | set(r.sample(extras, min(len(extras), max(0, k - len(core)))))
    names = [f for f in CORD_ORDER if f in chosen]
    return {f: c.fields[f][0] for f in names}, {f: c.fields[f][1] for f in names}


# =============================================================== Few-NERD

COARSE_LABELS = ['O', 'art', 'building', 'event', 'location', 'organization', 'other', 'person', 'product']
FINE_LABELS = [
    'O', 'art-broadcastprogram', 'art-film', 'art-music', 'art-other', 'art-painting', 'art-writtenart', 'building-airport',
    'building-hospital', 'building-hotel', 'building-library', 'building-other', 'building-restaurant', 'building-sportsfacility',
    'building-theater', 'event-attack/battle/war/militaryconflict', 'event-disaster', 'event-election', 'event-other',
    'event-protest', 'event-sportsevent', 'location-GPE', 'location-bodiesofwater', 'location-island', 'location-mountain',
    'location-other', 'location-park', 'location-road/railway/highway/transit', 'organization-company', 'organization-education',
    'organization-government/governmentagency', 'organization-media/newspaper', 'organization-other', 'organization-politicalparty',
    'organization-religion', 'organization-showorganization', 'organization-sportsleague', 'organization-sportsteam',
    'other-astronomything', 'other-award', 'other-biologything', 'other-chemicalthing', 'other-currency', 'other-disease',
    'other-educationaldegree', 'other-god', 'other-language', 'other-law', 'other-livingthing', 'other-medical', 'person-actor',
    'person-artist/author', 'person-athlete', 'person-director', 'person-other', 'person-politician', 'person-scholar',
    'person-soldier', 'product-airplane', 'product-car', 'product-food', 'product-game', 'product-other', 'product-ship',
    'product-software', 'product-train', 'product-weapon',
]
FEWNERD_MAX_CHARS, FEWNERD_MIN_FIELDS, FEWNERD_MAX_FIELDS = 1500, 4, 6
FEWNERD_NULL_RATE, FEWNERD_FINE_RATE = 0.33, 0.3
EACH = 'Each distinct name once, as written.'
COARSE = {
    'person': ('people', 'Names of people, real or fictional.'),
    'organization': ('organizations', 'Names of organizations: companies, government bodies, political parties, schools and '
                     'universities, sports teams and leagues, bands, media outlets, religious groups and the like.'),
    'location': ('locations', 'Names of places: countries, cities and regions, rivers, lakes and seas, islands, mountains, parks, '
                 'roads and railways.'),
    'building': ('buildings', 'Names of buildings and facilities: airports, hospitals, hotels, libraries, restaurants, stadiums, '
                 'theatres and others.'),
    'art': ('works_of_art', 'Titles of creative works: films, TV and radio programmes, songs and albums, books and other writing, '
            'paintings.'),
    'product': ('products', 'Names of products: cars, aircraft, ships, trains, weapons, software, games, foods and other products.'),
    'event': ('events', 'Names of events: wars, battles and attacks, disasters, elections, protests, sports events and others.'),
    'other': ('other_entities', 'Other named things that are not people, organizations, places, buildings, works, products or '
              'events: awards, laws, languages, currencies, diseases and medical terms, gods, academic degrees, astronomical '
              'objects, species and chemical names.'),
}
FINE = {
    'organization-sportsteam': ('sports_teams', 'Names of sports teams and clubs.'),
    'person-athlete': ('athletes', 'Names of athletes and sportspeople.'),
    'person-politician': ('politicians', 'Names of politicians.'),
    'organization-company': ('companies', 'Names of companies and businesses.'),
    'organization-politicalparty': ('political_parties', 'Names of political parties.'),
    'organization-education': ('schools_and_universities', 'Names of schools, colleges and universities.'),
    'location-GPE': ('countries_and_cities', 'Names of countries, states and provinces, cities and towns.'),
    'location-bodiesofwater': ('bodies_of_water', 'Names of rivers, lakes, seas and oceans.'),
    'event-attack/battle/war/militaryconflict': ('wars_and_battles', 'Names of wars, battles, attacks and other military conflicts.'),
    'event-sportsevent': ('sports_events', 'Names of sports events, competitions and seasons.'),
    'art-film': ('films', 'Titles of films.'),
    'other-award': ('awards', 'Names of awards and prizes.'),
    'other-language': ('languages', 'Names of languages.'),
    'product-software': ('software', 'Names of software products.'),
}
_NO_SPACE_BEFORE = {',', '.', ';', ':', '!', '?', ')', ']', '}', '%', '...', '..', '…', '”', '»'}
_NO_SPACE_AFTER = {'(', '[', '{', '$', '£', '€', '#', '“', '«'}
_DOUBLE_QUOTES = {'``', "''", '"'}
_APOSTROPHES = {"'", '’', '`', '‘'}
_CONTRACTION_RE = re.compile(r"(?i)'(?:s|m|d|re|ve|ll)|n't|n’t|’(?:s|m|d|re|ve|ll)")
_FRAGMENT_RE = re.compile(r'[a-z]{1,3}')
_WORD_END_RE = re.compile(r'\w$')
_EDGE_TRIM = {'``', "''", '"', "'", '’', '‘', '`', '“', '”', '«', '»', ',', ';', ':'}
_HAS_WORD_RE = re.compile(r'\w')


def detokenise(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Few-NERD's tokens as running text (no space before punctuation, quotes and contractions glued), with the
    character offsets of every token."""
    out: list[str] = []
    offsets: list[tuple[int, int]] = []
    pos = 0
    quote_open = single_open = glue_next = False
    for i, tok in enumerate(tokens):
        text = tok
        space = bool(out) and not glue_next
        glue_next = False
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ''
        prev = tokens[i - 1] if i else ''
        if tok in _DOUBLE_QUOTES:
            text = '"'
            if quote_open:
                space = False
            else:
                glue_next = True
            quote_open = not quote_open
        elif tok in _APOSTROPHES and _WORD_END_RE.search(prev) and _FRAGMENT_RE.fullmatch(nxt):
            space, glue_next = False, True
        elif tok == "'":
            plural = prev[-1:] in ('s', 'S')
            if single_open:
                space, single_open = False, False
            elif plural and (nxt[:1].islower() or "'" not in tokens[i + 1:]):
                space = False
            else:
                glue_next, single_open = True, True
        elif tok == '‘':
            glue_next = True
        elif tok == '’':
            space = False
        elif tok in _NO_SPACE_BEFORE or _CONTRACTION_RE.fullmatch(tok):
            space = False
        if tok in _NO_SPACE_AFTER:
            glue_next = True
        if space:
            out.append(' ')
            pos += 1
        out.append(text)
        offsets.append((pos, pos + len(text)))
        pos += len(text)
    return ''.join(out), offsets


def _fewnerd_trim(tokens: list[str], a: int, b: int) -> tuple[int, int]:
    while True:
        if a < b and tokens[a] in _EDGE_TRIM:
            a += 1
        elif a < b and tokens[b - 1] in _EDGE_TRIM:
            b -= 1
        elif a < b and tokens[b - 1] == ')' and '(' not in tokens[a:b - 1]:
            b -= 1
        elif a < b and tokens[a] == '(' and ')' not in tokens[a + 1:b]:
            a += 1
        else:
            return a, b


def fewnerd_passage(sentences: list[dict]) -> dict:
    """Consecutive sentences as one passage: its text and its entity mentions (coarse label, fine label, text)."""
    parts, spans, base = [], [], 0
    for s in sentences:
        tokens, fine, coarse = list(s['tokens']), list(s['fine_ner_tags']), list(s['ner_tags'])
        text, offsets = detokenise(tokens)
        i = 0
        while i < len(tokens):
            if not fine[i]:
                i += 1
                continue
            j = i
            while j < len(tokens) and fine[j] == fine[i]:
                j += 1
            a, b = _fewnerd_trim(tokens, i, j)
            if a < b:
                spans.append((COARSE_LABELS[coarse[i]], FINE_LABELS[fine[i]], base + offsets[a][0], base + offsets[b - 1][1]))
            i = j
        parts.append(text)
        base += len(text) + 1
    state = ' '.join(parts)
    mentions = [(c, f, state[a:b]) for c, f, a, b in spans if _HAS_WORD_RE.search(state[a:b])]
    return {'ids': [str(s['id']) for s in sentences], 'sentences': parts, 'state': state, 'mentions': mentions}


def load_fewnerd(path: str) -> list[dict]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    features = json.loads(pf.schema_arrow.metadata[b'huggingface'])['info']['features']
    assert features['ner_tags']['feature']['names'] == COARSE_LABELS
    assert features['fine_ner_tags']['feature']['names'] == FINE_LABELS
    records = pf.read(columns=['id', 'tokens', 'ner_tags', 'fine_ner_tags']).to_pylist()
    return sorted(records, key=lambda s: int(s['id']))


def fewnerd_runs(sentences: list[dict], r: random.Random) -> list[list[dict]]:
    """The sentences cut into runs of 2 to 4 consecutive ids (each run's length drawn from `r`; a run stops at a gap in
    the ids, and a run of one sentence is dropped)."""
    out, i = [], 0
    while i < len(sentences):
        n = r.randint(2, 4)
        run = [sentences[i]]
        while len(run) < n and i + len(run) < len(sentences) and int(sentences[i + len(run)]['id']) == int(run[-1]['id']) + 1:
            run.append(sentences[i + len(run)])
        i += len(run)
        if len(run) >= 2:
            out.append(run)
    return out


def fewnerd_candidate(p: dict) -> Candidate:
    """Every coarse and the selected fine entity types as list fields: the distinct mentions, or null if none."""
    coarse: dict[str, list[str]] = {}
    fine: dict[str, list[str]] = {}
    for c, f, m in p['mentions']:
        coarse.setdefault(c, []).append(m)
        fine.setdefault(f, []).append(m)
    fields = {}
    for label, (name, instr) in COARSE.items():
        fields[name] = ({'type': 'list', 'items': 'text', 'instructions': f'{instr} {EACH}'},
                        {'value': dedupe(coarse[label]) if label in coarse else None})
    for label, (name, instr) in FINE.items():
        fields[name] = ({'type': 'list', 'items': 'text', 'instructions': f'{instr} {EACH}'},
                        {'value': dedupe(fine[label]) if label in fine else None})
    return Candidate('fewnerd', ','.join(p['ids']), p['state'], fields)


def candidates_fewnerd(records: list[dict], r: random.Random) -> list[Candidate]:
    """Passages of sentence runs, kept when at most FEWNERD_MAX_CHARS long and mentioning two coarse types or more."""
    passages = [fewnerd_passage(run) for run in fewnerd_runs(sorted(records, key=lambda s: int(s['id'])), r)]
    passages = [p for p in passages if len(p['state']) <= FEWNERD_MAX_CHARS and len({c for c, _, _ in p['mentions']}) >= 2]
    return [fewnerd_candidate(p) for p in passages]


def _select_fewnerd(c: Candidate, r: random.Random):
    """4 to 6 coarse-type fields, about a third of them absent from the passage, sometimes with one fine-type field."""
    present = [lab for lab, (name, _) in COARSE.items() if c.fields[name][1]['value'] is not None]
    absent = [lab for lab in COARSE if lab not in present]
    n = r.randint(FEWNERD_MIN_FIELDS, FEWNERD_MAX_FIELDS)
    fine_label = None
    if r.random() < FEWNERD_FINE_RATE:
        here = [f for f, (name, _) in FINE.items() if c.fields[name][1]['value'] is not None]
        away = [f for f in FINE if f not in here]
        pool = here if (here and r.random() < 0.5) or not away else away
        fine_label = r.choice(pool)
        n -= 1
    n_null = sum(r.random() < FEWNERD_NULL_RATE for _ in range(n))
    n_null = max(n - len(present), min(n_null, len(absent)))
    n_present = min(n - n_null, len(present))
    chosen = set(r.sample(present, n_present)) | set(r.sample(absent, min(n_null, len(absent))))
    names = [COARSE[lab][0] for lab in COARSE if lab in chosen] + ([FINE[fine_label][0]] if fine_label else [])
    return {n: c.fields[n][0] for n in names}, {n: c.fields[n][1] for n in names}


# =============================================================== selection

def _select_all(c: Candidate, r: random.Random):
    return {k: s for k, (s, _) in c.fields.items()}, {k: g for k, (_, g) in c.fields.items()}


SELECT = {'squad2': _select_all, 'tatqa': _select_all, 'drop': _select_drop, 'cuad': _select_cuad, 'cord': _select_cord,
          'fewnerd': _select_fewnerd}


def select(c: Candidate, r: random.Random) -> tuple[dict, dict]:
    """The fields of one request drawn from a candidate, as the benchmark draws them."""
    fields, gold = SELECT[c.source](c, r)
    assert fields and list(fields) == list(gold), c.source_id
    return fields, gold
