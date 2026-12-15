"""Training and validation rows on disk: gzip JSON lines, one Extract Index request with its gold answer per line.

Every row is exactly {"id", "source", "request", "gold"}: `request` is {"state", "fields"[, "reference_date"]} and `gold`
holds {"value"[, "alternatives"]} per field, in the request's field order. Files are written deterministically (gzip
header without file name and with mtime 0), so the same rows always give the same bytes and the same sha256.
"""
import gzip
import hashlib
import json
from pathlib import Path

ROW_KEYS = {'id', 'source', 'request', 'gold'}


def check_row(row: dict):
    assert set(row) == ROW_KEYS, (row.get('id'), set(row) ^ ROW_KEYS)


def read_rows(path: Path) -> list[dict]:
    """Rows of a gzip JSON-lines training or validation file; every row has exactly ROW_KEYS and a unique id."""
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    assert rows, path
    for row in rows:
        check_row(row)
    assert len({r['id'] for r in rows}) == len(rows), f'duplicate ids in {path}'
    return rows


def write_rows(path: Path, rows: list[dict]) -> str:
    """Write rows as gzip JSON lines (json.dumps(ensure_ascii=False), one per line); returns the file's sha256."""
    assert rows, path
    for row in rows:
        check_row(row)
    assert len({r['id'] for r in rows}) == len(rows), f'duplicate ids for {path}'
    with open(path, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as f:
        for row in rows:
            f.write((json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8'))
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
