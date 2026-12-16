"""The synthetic document generator: deterministic output (pinned by hash), valid rows, the CLI."""
import gzip
import hashlib
import json

from expand_extruct.data import synth

# sha256 of the concatenated json.dumps(row, ensure_ascii=False) of synth.generate(200, 0). The released models' training
# data holds generate(15000, 0); any change to the generator that changes its output changes this hash.
SYNTH_200_SEED_0 = 'ee6e96868bd4f717429a108432015191df5c04aba3bda8bf2db17bc0b52d8236'


def digest(rows: list[dict]) -> str:
    return hashlib.sha256(''.join(json.dumps(r, ensure_ascii=False) for r in rows).encode('utf-8')).hexdigest()


def test_generate_is_pinned():
    assert digest(synth.generate(200, 0)) == SYNTH_200_SEED_0


def test_row_depends_only_on_seed_and_index():
    rows = synth.generate(30, 3)
    assert [synth.make_row(i, 3) for i in (0, 17, 29)] == [rows[0], rows[17], rows[29]]
    assert synth.make_row(5, 3) != synth.make_row(5, 4)


def test_rows_are_valid_requests():
    rows = synth.generate(300, 1)
    kinds = set()
    for i, row in enumerate(rows):
        assert row['id'] == f'synth-{i:06d}' and row['source'] == 'synth'
        assert set(row) == {'id', 'source', 'request', 'gold', 'meta'}
        assert set(row['request']) <= {'state', 'fields', 'reference_date'}
        assert list(row['request']['fields']) == list(row['gold'])
        synth.check_row(row)
        kinds.add(row['meta']['kind'])
    assert kinds == set(synth.KINDS)
    nulls = sum(g['value'] is None for r in rows for g in r['gold'].values())
    fields = sum(len(r['gold']) for r in rows)
    assert 0.1 < nulls / fields < 0.3, nulls / fields


def test_cli_writes_gzip_jsonl(tmp_path):
    out = tmp_path / 'synth.jsonl.gz'
    synth.main(n=5, seed=0, out=str(out))
    with gzip.open(out, 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    assert rows == synth.generate(5, 0)
