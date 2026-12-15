"""Step 4 of the recipe: training rows whose gold answers are the writer's own answers (step 3), for the heads (step 5).

A row keeps its id, source and request; its gold becomes {field: {'value': what the writer wrote}}. A row is left out when
the writer's reply is not a JSON object with exactly the request's fields, ran to the token limit, or gives a value of the
wrong kind (a string for a number, a list for a single value), and when the heads' target derivation
(turion_extract.derive) cannot read a value the writer wrote (say a date that is none). Fields the heads cannot reach from
the document are kept: the heads' loss leaves them out (not learnable), as it does for gold values. The counts printed
compare how many fields are learnable with the writer's answers and with the gold ones.

Usage:
  python -m expand_extract.train.writer_targets --rows <data>/train.jsonl.gz --labels '[<runs>/labels/train-0/results.jsonl, ...]' \
      --tokenizer <runs>/joint/final --out <runs>/heads-data/train.jsonl.gz
"""
import json
from collections import Counter
from pathlib import Path

from jsonargparse import CLI

from expand_extract.data.rows import read_rows, write_rows
from expand_extract.reply import whole_as_integer

NUMERIC = ('number', 'duration')


def kind_ok(spec: dict, value) -> bool:
    """Whether a written value has the kind its field asks for: nothing, or a number for a number or duration field, a
    string for the other single-value fields, and for a list field a list of such items."""
    if value is None:
        return True
    if spec['type'] == 'list':
        return isinstance(value, list) and all(item is not None and kind_ok({'type': spec['items']}, item) for item in value)
    if spec['type'] in NUMERIC:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, str)


def writer_row(row: dict, record: dict) -> tuple[dict | None, str]:
    """(the row with the writer's answers as gold, 'kept') or (None, why it is left out)."""
    fields = row['request']['fields']
    if record['hit_limit']:
        return None, 'ran to the token limit'
    if record['status'] != 'ok' or record['missing'] or record['extra']:
        return None, 'not a JSON object with exactly the fields'
    values = {name: record['answers'][name]['value'] for name in fields}
    if not all(kind_ok(fields[name], value) for name, value in values.items()):
        return None, 'a value of the wrong kind'
    return {'id': row['id'], 'source': row['source'], 'request': row['request'], 'gold': {name: {'value': value} for name, value in values.items()}}, 'kept'


def same(spec: dict, written, gold) -> bool:
    """Whether the writer's value is the gold value as the reply writes it (whole numbers as integers, nothing as [] in a list)."""
    def shown(value):
        value = whole_as_integer(value)
        return [] if spec['type'] == 'list' and value is None else value
    return shown(written) == shown(gold)


def build(rows: list[dict], records: dict[str, dict]) -> tuple[list[dict], Counter]:
    """The writer-target rows of `rows` in their order, and counts: rows by outcome, fields, fields equal to the gold value."""
    out, counts = [], Counter()
    for row in rows:
        new, outcome = writer_row(row, records[row['id']])
        counts[f'rows: {outcome}'] += 1
        if new is None:
            continue
        out.append(new)
        for name, spec in row['request']['fields'].items():
            counts['fields'] += 1
            counts['fields where the writer wrote the gold value'] += same(spec, new['gold'][name]['value'], row['gold'][name]['value'])
    return out, counts


def read_labels(paths: list[Path]) -> dict[str, dict]:
    records = {}
    for path in paths:
        for line in path.open():
            record = json.loads(line)
            assert record['id'] not in records, record['id']
            records[record['id']] = record
    return records


def derivable(rows: list[dict], originals: dict[str, dict], tokenizer: Path, max_len: int) -> tuple[list[dict], Counter, list[dict]]:
    """The rows whose targets the heads' derivation reads, the counts of learnable fields (writer's answer against gold),
    and up to 10 examples of rows left out."""
    from turion_extract.derive import derive
    from turion_extract.layout import Layout
    from turion_extract.model import load_tokenizer

    layout = Layout(load_tokenizer(str(tokenizer)), max_len=max_len)
    counts, errors, kept = Counter(), [], []
    for row in rows:
        enc = layout.encode(row['request'])
        try:
            targets = derive(enc, row['request'], row['gold'])
        except Exception as error:  # a value the derivation cannot read: the row cannot be a target; counted and listed
            counts[f'rows left out: {type(error).__name__}'] += 1
            if len(errors) < 10:
                errors.append({'id': row['id'], 'error': repr(error)[:200]})
            continue
        kept.append(row)
        counts['rows kept'] += 1
        for (name, spec), mine, theirs in zip(row['request']['fields'].items(), targets, derive(enc, row['request'], originals[row['id']]['gold']), strict=True):
            kind = spec['type'] if spec['type'] != 'list' else f'list of {spec["items"]}'
            counts[f'fields: {kind}'] += 1
            counts[f"learnable with the writer's answer: {kind}"] += bool(mine.learnable)
            counts[f'learnable with the gold answer: {kind}'] += bool(theirs.learnable)
    return kept, counts, errors


def main(rows: Path, labels: list[Path], tokenizer: Path, out: Path, max_len: int = 4096):
    """Write the heads' training rows and print the counts.

    Args:
        rows: Training or validation rows (with the gold answers).
        labels: results.jsonl files of label.py that together hold every row's answers.
        tokenizer: The joint model's directory (its tokenizer).
        out: New gzip JSON-lines file.
        max_len: The layout's token limit, as in training.
    """
    assert not out.exists(), out
    originals = read_rows(rows)
    built, counts = build(originals, read_labels(labels))
    kept, derived, errors = derivable(built, {row['id']: row for row in originals}, tokenizer, max_len)
    out.parent.mkdir(parents=True, exist_ok=True)
    digest = write_rows(out, kept)
    totals = {key: sum(n for name, n in derived.items() if name.startswith(key)) for key in ('fields: ', "learnable with the writer's answer: ", 'learnable with the gold answer: ')}
    print(json.dumps({'rows_in': len(originals), 'rows_out': len(kept), 'sha256': digest, **dict(counts), **dict(sorted(derived.items())), 'totals': totals,
                      'share_of_fields_equal_to_gold': round(counts['fields where the writer wrote the gold value'] / counts['fields'], 4), 'errors': errors},
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    CLI(main, as_positional=False)
