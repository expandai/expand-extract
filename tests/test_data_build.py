"""The data build without its tokenizer step (that needs torch and turion_extract): row files, the shipped exclusions,
and the candidate + exclusion stage on a small fake download of all six sources."""
import gzip
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from expand_extract.data import build as B
from expand_extract.data.download import SOURCES as DOWNLOADS
from expand_extract.data.rows import ROW_KEYS, read_rows, write_rows
from tests.test_data_sources import (CUAD_CATEGORIES, SQUAD_RECORDS, TATQA_DOC, cord_record, cuad_contract, cuad_table,
                               fewnerd_records)


# --------------------------------------------------------------------------- rows
def rows(n=3):
    return [{'id': f'x-{i}', 'source': 'x', 'request': {'state': f'Total: {i} €', 'fields': {'total': {'type': 'number', 'instructions': 'Total'}}},
             'gold': {'total': {'value': i}}} for i in range(n)]


def test_write_rows_is_deterministic_and_read_back(tmp_path):
    a, b = tmp_path / 'a.jsonl.gz', tmp_path / 'b.jsonl.gz'
    sha = write_rows(a, rows())
    assert write_rows(b, rows()) == sha and a.read_bytes() == b.read_bytes()
    assert read_rows(a) == rows()
    assert gzip.decompress(a.read_bytes()).decode('utf-8') == ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows())


def test_rows_are_checked(tmp_path):
    with pytest.raises(AssertionError):
        write_rows(tmp_path / 'x.jsonl.gz', [{**rows(1)[0], 'meta': {}}])
    with pytest.raises(AssertionError):
        write_rows(tmp_path / 'x.jsonl.gz', rows(2) + rows(1))
    path = tmp_path / 'y.jsonl.gz'
    with gzip.open(path, 'wt') as f:
        f.write(json.dumps({k: v for k, v in rows(1)[0].items() if k != 'gold'}) + '\n')
    with pytest.raises(AssertionError):
        read_rows(path)
    assert ROW_KEYS == {'id', 'source', 'request', 'gold'}


# --------------------------------------------------------------------------- shipped exclusions
def test_shipped_exclusions():
    ex = B.load_exclusions()
    assert set(ex) == set(B.REASONS) and all(set(ex[r]) == set(B.SOURCES) for r in B.REASONS)
    counts = {r: {s: len(keys) for s, keys in ex[r].items() if keys} for r in B.REASONS}
    assert counts == {'benchmark_overlap': {'cord': 21, 'drop': 7, 'fewnerd': 93}, 'dev_holdout': {'cuad': 100, 'cord': 100}}
    assert all(k.startswith('train/') for k in ex['benchmark_overlap']['cord'] | ex['dev_holdout']['cord'])
    assert all(k.isdigit() for k in ex['benchmark_overlap']['fewnerd'])


def test_exclusion_keys():
    def cand(source, source_id):
        return B.S.Candidate(source, source_id, 'text', {})
    assert B.exclusion_keys('benchmark_overlap', cand('fewnerd', '4,5,6')) == {'4', '5', '6'}
    assert B.exclusion_keys('dev_holdout', cand('fewnerd', '4,5,6')) == {'4,5,6'}
    assert B.exclusion_keys('benchmark_overlap', cand('cuad', 'Title@0-100')) == {'Title@0-100'}
    assert B.exclusion_keys('dev_holdout', cand('cuad', 'Title@0-100')) == {'Title'}
    assert B.exclusion_keys('dev_holdout', cand('cord', 'train/7')) == {'train/7'}


def test_val_ids():
    rs = rows(200)
    held = B.val_ids(rs, 0, 'x', 2.0, 150)
    assert len(held) == 4 and held == B.val_ids(rs, 0, 'x', 2.0, 150) and held != B.val_ids(rs, 1, 'x', 2.0, 150)
    assert len(B.val_ids(rows(20000), 0, 'x', 2.0, 150)) == 150


# --------------------------------------------------------------------------- candidates + exclusions on a fake download
def write_source(raw, name, train_files: list[str]):
    repo, revision, _ = DOWNLOADS[name]
    (raw / name).mkdir(parents=True, exist_ok=True)
    (raw / name / 'source.json').write_text(json.dumps({'repo': repo, 'revision': revision, 'files': {'train': train_files}}))


def write_parquet(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


@pytest.fixture
def raw(tmp_path):
    raw = tmp_path / 'raw'
    [squad_file], [drop_file], [tatqa_file], cuad_files, [fewnerd_file], _ = (DOWNLOADS[s][2] for s in DOWNLOADS)
    write_parquet(raw / 'squad2/raw' / squad_file, pa.Table.from_pylist(
        [{**{k: r[k] for k in ('id', 'title', 'context', 'question')}, 'answers': {'text': r['answers'], 'answer_start': [0] * len(r['answers'])}}
         for r in SQUAD_RECORDS]))
    write_source(raw, 'squad2', [squad_file])
    write_parquet(raw / 'drop/raw' / drop_file, pa.Table.from_pylist(
        [{'section_id': sid, 'query_id': f'{sid}-q', 'passage': f'Passage {sid}: 12 points.', 'question': 'How many points?',
          'answers_spans': {'spans': ['12'], 'types': ['number']}} for sid in ('nfl_1', 'nfl_2', 'history_3')]))
    write_source(raw, 'drop', [drop_file])
    (raw / 'tatqa/raw').mkdir(parents=True)
    (raw / 'tatqa/raw' / tatqa_file).write_text(json.dumps([TATQA_DOC]))
    write_source(raw, 'tatqa', [tatqa_file])
    text, answers = cuad_contract()
    for title, f in zip(('C1', 'C2', 'C3'), cuad_files, strict=True):
        write_parquet(raw / 'cuad/raw' / f, cuad_table([(title, text, cat, details, answers.get(cat, [])) for cat, details in CUAD_CATEGORIES]))
    write_source(raw, 'cuad', cuad_files)
    features = {'ner_tags': {'feature': {'names': B.S.COARSE_LABELS}}, 'fine_ner_tags': {'feature': {'names': B.S.FINE_LABELS}}}
    write_parquet(raw / 'fewnerd/raw' / fewnerd_file, pa.Table.from_pylist(fewnerd_records()).replace_schema_metadata(
        {'huggingface': json.dumps({'info': {'features': features}})}))
    write_source(raw, 'fewnerd', [fewnerd_file])
    gts = [cord_record(i, total=f'{i}0.000', items=((f'Item {i}', f'{i}0.000'), ('Water', '0'))) for i in range(1, 6)]
    (raw / 'cord').mkdir()
    (raw / 'cord/train.ground_truth.jsonl').write_text(''.join(json.dumps({'ground_truth': json.dumps(gt)}) + '\n' for gt in gts))
    write_source(raw, 'cord', ['data/train-00000-of-00001.parquet'])
    return raw


def no_exclusions() -> dict:
    return {r: {s: set() for s in B.SOURCES} for r in B.REASONS}


def build_rows(raw, exclusions, max_documents_per_source=None):
    manifest = {'sources': {}}
    return B.public_rows(raw, exclusions, 0, 1, max_documents_per_source, manifest), manifest


def test_public_rows(raw):
    out, manifest = build_rows(raw, no_exclusions())
    counts = {s: len(r) for s, r in out.items()}
    assert list(out) == list(B.SOURCES)
    assert counts['squad2'] == 2 and counts['drop'] == 3 and counts['tatqa'] == 1 and counts['cord'] == 5 and counts['fewnerd'] > 0
    assert counts['cuad'] == 3 * (counts['cuad'] // 3) > 0  # the same contract under three titles
    for source, rs in out.items():
        for r in rs:
            assert set(r) == ROW_KEYS and r['source'] == source and r['id'].startswith(f'{source}-train-')
            assert list(r['request']['fields']) == list(r['gold'])
    assert out == build_rows(raw, no_exclusions())[0], 'the build is deterministic'
    assert manifest['sources']['cuad']['train_candidates'] == counts['cuad']
    assert {s: len(r) for s, r in build_rows(raw, no_exclusions(), 1)[0].items()} == {s: 1 for s in B.SOURCES}


def test_exclusions_drop_documents(raw):
    ex = no_exclusions()
    ex['dev_holdout']['cuad'] = {'C2'}
    ex['dev_holdout']['cord'] = {'train/2'}
    ex['benchmark_overlap']['drop'] = {'nfl_2'}
    ex['benchmark_overlap']['fewnerd'] = {'0', '6'}  # sentence 6 is not in the fake data's training split ...
    with pytest.raises(AssertionError, match='fewnerd: 1 benchmark_overlap'):
        build_rows(raw, ex)
    ex['benchmark_overlap']['fewnerd'] = {'0'}
    out, manifest = build_rows(raw, ex)
    full, _ = build_rows(raw, no_exclusions())
    assert not any(r['id'].startswith('cuad-train-C2@') for r in out['cuad']) and len(out['cuad']) == 2 * len(full['cuad']) // 3
    assert [r['id'] for r in out['cord']] == [f'cord-train-train/{i}' for i in (1, 3, 4, 5)]
    assert [r['id'] for r in out['drop']] == ['drop-train-nfl_1', 'drop-train-history_3']
    assert not any('0' in r['id'].removeprefix('fewnerd-train-').split(',') for r in out['fewnerd'])
    assert len(out['fewnerd']) == len(full['fewnerd']) - 1
    assert manifest['sources']['cuad']['excluded'] == {'benchmark_overlap': 0, 'dev_holdout': len(full['cuad']) // 3}


def test_download_must_match_the_pinned_revision(raw):
    info = json.loads((raw / 'drop/source.json').read_text())
    (raw / 'drop/source.json').write_text(json.dumps({**info, 'revision': 'main'}))
    with pytest.raises(AssertionError):
        B.load_train(raw, 'drop')


def test_release_tokenizer_files(tmp_path):
    release = B.release_tokenizer()
    assert B.tokenizer_hashes(release, release=True) == B.RELEASE_TOKENIZER_SHA256
    for name in B.RELEASE_TOKENIZER_SHA256:
        (tmp_path / name).write_bytes((release / name).read_bytes())
    (tmp_path / 'tokenizer_config.json').write_text('{}')
    with pytest.raises(AssertionError):
        B.tokenizer_hashes(tmp_path, release=True)
    assert B.tokenizer_hashes(tmp_path, release=False)['tokenizer_config.json'] != B.RELEASE_TOKENIZER_SHA256['tokenizer_config.json']
