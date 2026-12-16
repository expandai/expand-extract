"""Command line: `expand-extruct extract` answers one request, `expand-extruct evaluate` decodes a suite.

    expand-extruct extract --model medium --request request.json
    expand-extruct evaluate --model medium --suite <dir of *.jsonl.gz> --out <new dir> [--limit 100]

A request file holds one request in the Extract Index format: {"state": "...", "fields": {"name": {"type": "text"}, ...},
"reference_date": "2026-10-20"}. A suite is a directory of gzip JSON-lines files with one {"id", "request", ...} per line;
evaluate writes one result per line to <out>/results.jsonl (with "id" and "status": "ok", the record format the Extract
Index scorers read) and a summary.
"""
import gzip
import json
import logging
import time
from pathlib import Path

from jsonargparse import CLI

from expand_extruct.models import ModelName


def extract(request: Path, model: ModelName = 'medium', weights: Path | None = None):
    """Answer one request and print {field: value} and the fields with no readable value.

    Args:
        request: JSON file with one request.
        model: small (Gemma 4 E2B), medium (Gemma 4 E4B) or large (Gemma 4 12B).
        weights: Another weights directory for the same base (default: the released weights of `model`).
    """
    from expand_extruct.api import ExtractModel

    loaded = ExtractModel.load(model, weights)
    result = loaded.extract(json.loads(request.read_text()))
    print(json.dumps({'answers': {name: a['value'] for name, a in result['answers'].items()}, 'missing': result['missing']}, ensure_ascii=False, indent=1))


def suite_rows(suite: Path) -> list[dict]:
    rows = []
    for path in sorted(suite.glob('*.jsonl.gz')):
        with gzip.open(path, 'rt') as f:
            rows += [json.loads(line) for line in f]
    assert rows, f'no *.jsonl.gz rows in {suite}'
    assert len({row['id'] for row in rows}) == len(rows), 'duplicate request ids'
    return rows


def evaluate(suite: Path, out: Path, model: ModelName = 'medium', weights: Path | None = None, limit: int | None = None):
    """Decode every request of a suite and write <out>/results.jsonl and <out>/summary.json.

    Args:
        suite: Directory of gzip JSON-lines files with {"id", "request", ...} per line.
        out: New or empty output directory.
        model: small, medium or large.
        weights: Another weights directory for the same base (default: the released weights of `model`).
        limit: Only the first this many requests (in file order).
    """
    from expand_extruct.api import ExtractModel

    assert limit is None or limit > 0, limit
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), f'{out} must be empty'  # checked before minutes of loading
    rows = suite_rows(suite)[:limit]
    loaded = ExtractModel.load(model, weights)
    started = time.perf_counter()
    with (out / 'results.jsonl').open('w') as f:
        for i, row in enumerate(rows):
            result = loaded.extract(row['request'])
            f.write(json.dumps({'id': row['id'], 'status': 'ok', **result}, ensure_ascii=False) + '\n')
            if (i + 1) % 100 == 0:
                logging.info('%d/%d requests, %.0f s', i + 1, len(rows), time.perf_counter() - started)
    seconds = [sum(json.loads(line)['seconds'].values()) for line in (out / 'results.jsonl').open()]
    summary = {'model': model, 'weights': str(weights or f'{loaded.spec.weights_repo}@{loaded.spec.weights_revision}'), 'requests': len(rows), 'wall_seconds': time.perf_counter() - started,
               'mean_seconds_per_request': sum(seconds) / len(seconds), 'startup': loaded.startup}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
    CLI([extract, evaluate], as_positional=False)


if __name__ == '__main__':
    main()
