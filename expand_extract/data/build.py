"""Build the training file and the held-out validation file of the extraction models.

Steps (each recorded in `manifest.json` next to the two files):
1. Candidates: every usable document of each public source's TRAINING split, converted to an Extract Index request with
   its gold answers (sources.py; input: the directory of download.py).
2. Exclusions (exclusions.json): training documents whose text also appears in the Extract Index benchmark, and the
   documents held out for the development set. Every excluded document must be found in the training split and none may
   reach a row; the build fails otherwise.
3. Fields drawn per document as the benchmark draws them (seeded), then synthetic business documents added (synth.py).
4. Every request is encoded with the models' prompt layout and tokenizer (turion_extract's Layout, Gemma 4 12B's
   tokenizer); requests longer than max_len tokens are dropped. The fields whose gold value the pointer heads cannot
   reach (turion_extract.derive) are counted per type; this is reported only, the rows are kept as they are.
5. Validation: per source val_pct% of its documents, at most val_max_per_source, drawn with the seed; the rest is the
   training file, shuffled with the seed.

The defaults are the released models' recipe. Only step 4 needs torch and the vendored turion_extract package, and only
`main` imports them.

Usage: python -m expand_extract.data.build --raw <download dir> --out <new dir>
       smoke: add --max_documents_per_source 50 --synth_n 100
"""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from jsonargparse import CLI

from expand_extract.data import sources as S
from expand_extract.data import synth
from expand_extract.data.download import CUAD_TRAIN, SOURCES as DOWNLOADS
from expand_extract.data.rows import ROW_KEYS, write_rows
from expand_extract.models import MODELS, TOKENIZER_FILES, released_weights

SOURCES = ('squad2', 'cuad', 'cord', 'drop', 'tatqa', 'fewnerd')  # row order before the shuffle
EXCLUSIONS = Path(__file__).with_name('exclusions.json')
REASONS = ('benchmark_overlap', 'dev_holdout')
# The tokenizer the released models were trained with (Gemma 4 12B's, as shipped with the large model's weights).
RELEASE_TOKENIZER_SHA256 = {name: MODELS['large'].sha256[name] for name in TOKENIZER_FILES}


# --------------------------------------------------------------------------- candidates
def check_download(raw: Path, source: str) -> dict:
    """The download's source.json, checked against download.py's repo, revision and training files."""
    info = json.loads((raw / source / 'source.json').read_text())
    repo, revision, files = DOWNLOADS[source]
    assert (info['repo'], info['revision']) == (repo, revision), (source, info)
    assert files is None or info['files']['train'] == files, (source, info['files'])
    return info


def load_train(raw: Path, source: str) -> list[dict] | dict:
    """The records of a source's training split, as sources.load_<source> returns them."""
    d = raw / source
    files = [str(d / 'raw' / f) for f in check_download(raw, source)['files']['train']]
    if source == 'cuad':
        assert len(files) == len(CUAD_TRAIN), files
        return S.load_cuad_files(files)
    if source == 'cord':
        return S.load_cord(str(d / 'train.ground_truth.jsonl'), 'train')
    assert len(files) == 1, files
    return {'squad2': S.load_squad2, 'drop': S.load_drop, 'tatqa': S.load_tatqa, 'fewnerd': S.load_fewnerd}[source](files[0])


def train_candidates(source: str, records, rng: random.Random, squad2_seed: int) -> list[S.Candidate]:
    if source == 'squad2':
        return S.candidates_squad2(records, squad2_seed)
    if source == 'fewnerd':  # its sentence runs are drawn with the source's generator
        return S.candidates_fewnerd(records, rng)
    return {'cuad': S.candidates_cuad, 'cord': S.candidates_cord, 'drop': S.candidates_drop, 'tatqa': S.candidates_tatqa}[source](records)


def to_row(c: S.Candidate, rng: random.Random) -> dict:
    fields, gold = S.select(c, rng)
    return {'id': f'{c.source}-train-{c.source_id}', 'source': c.source, 'request': {'state': c.state, 'fields': fields}, 'gold': gold}


# --------------------------------------------------------------------------- exclusions
def load_exclusions(path: Path = EXCLUSIONS) -> dict[str, dict[str, set[str]]]:
    """reason -> source -> the keys of the training documents excluded for that reason (every source listed)."""
    data = json.loads(path.read_text())
    out = {}
    for reason in REASONS:
        documents = data[reason]['documents']
        assert set(documents) == set(SOURCES), (reason, set(documents) ^ set(SOURCES))
        out[reason] = {source: set(keys) for source, keys in documents.items()}
        assert all(len(out[reason][s]) == len(documents[s]) for s in SOURCES), f'duplicate keys in {path} ({reason})'
    return out


def exclusion_keys(reason: str, c: S.Candidate) -> set[str]:
    """The keys a candidate is excluded by: a Few-NERD passage's sentence ids for the benchmark overlap (the benchmark
    shares sentences, not whole passages), a CUAD window's contract title for the dev holdout (whole contracts are held
    out), else the candidate's source id."""
    if reason == 'benchmark_overlap':
        return set(c.source_id.split(',')) if c.source == 'fewnerd' else {c.source_id}
    assert reason == 'dev_holdout', reason
    return {c.source_id.rsplit('@', 1)[0]} if c.source == 'cuad' else {c.source_id}


def known_keys(reason: str, source: str, records, cands: list[S.Candidate]) -> set[str]:
    """The keys an exclusion must be found among: every training sentence id for Few-NERD's benchmark overlap (a
    sentence need not be part of a candidate passage), else the keys of the candidates."""
    if reason == 'benchmark_overlap' and source == 'fewnerd':
        return {str(r['id']) for r in records}
    return set().union(*(exclusion_keys(reason, c) for c in cands))


def apply_exclusions(source: str, records, cands: list[S.Candidate], exclusions: dict) -> tuple[list[S.Candidate], dict]:
    """(the candidates no exclusion names, per reason the number of candidates it dropped); fails when an excluded key is
    not in the training split."""
    kept, dropped = cands, {}
    for reason in REASONS:
        excluded = exclusions[reason][source]
        missing = excluded - known_keys(reason, source, records, cands)
        assert not missing, f'{source}: {len(missing)} {reason} documents of exclusions.json are not in the training split, e.g. {sorted(missing)[:3]}'
        before = len(kept)
        kept = [c for c in kept if not exclusion_keys(reason, c) & excluded]
        dropped[reason] = before - len(kept)
    return kept, dropped


def check_excluded(source: str, cands: list[S.Candidate], exclusions: dict):
    for reason in REASONS:
        leaked = [c.source_id for c in cands if exclusion_keys(reason, c) & exclusions[reason][source]]
        assert not leaked, f'{source}: excluded documents ({reason}) reached the rows: {leaked[:3]}'


# --------------------------------------------------------------------------- tokenizer
def release_tokenizer() -> Path:
    return released_weights(MODELS['large'], TOKENIZER_FILES)


def tokenizer_hashes(d: Path, release: bool) -> dict[str, str]:
    """sha256 of the tokenizer files in `d`; the release's directory must hold exactly the released files."""
    hashes = {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in RELEASE_TOKENIZER_SHA256}
    assert not release or hashes == RELEASE_TOKENIZER_SHA256, f'{d} does not hold the released tokenizer files: {hashes}'
    return hashes


def val_ids(rows: list[dict], seed: int, source: str, val_pct: float, val_max_per_source: int) -> set[str]:
    n_val = min(val_max_per_source, round(len(rows) * val_pct / 100))
    return {r['id'] for r in random.Random(f'{seed}:val:{source}').sample(rows, n_val)}


# --------------------------------------------------------------------------- build
def public_rows(raw: Path, exclusions: dict, seed: int, squad2_seed: int, max_documents_per_source: int | None,
                manifest: dict) -> dict[str, list[dict]]:
    """Per public source its rows, after the exclusions (load_exclusions); fills manifest['sources']."""
    rows = {}
    for source in SOURCES:
        records = load_train(raw, source)
        rng = random.Random(f'{seed}:{source}')
        cands = train_candidates(source, records, rng, squad2_seed)
        kept, dropped = apply_exclusions(source, records, cands, exclusions)
        if max_documents_per_source is not None:
            kept = kept[:max_documents_per_source]
        check_excluded(source, kept, exclusions)
        rows[source] = [to_row(c, rng) for c in kept]
        manifest['sources'][source] = {'download': check_download(raw, source), 'train_candidates': len(cands),
                                       'excluded': dropped, 'documents_after_exclusions': len(rows[source])}
        print(source, json.dumps({k: v for k, v in manifest['sources'][source].items() if k != 'download'}), flush=True)
    return rows


def main(raw: Path, out: Path, tokenizer: Path | None = None, synth_n: int = 15000, seed: int = 0, squad2_seed: int = 1,
         max_len: int = 4096, val_pct: float = 2.0, val_max_per_source: int = 150, max_documents_per_source: int | None = None):
    """
    Args:
        raw: Directory of download.py (one subdirectory per source).
        out: New output directory: train.jsonl.gz, val.jsonl.gz, manifest.json.
        tokenizer: Directory with the tokenizer files (tokenizer.json, tokenizer_config.json, chat_template.jinja);
            default: the released models' (the large model's released weights).
        synth_n: Synthetic business documents (synth.generate(synth_n, seed)).
        seed: Seed of every draw.
        squad2_seed: Seed of the order of a SQuAD 2.0 paragraph's questions (sources.squad_order).
        max_len: Requests whose encoding is longer are dropped.
        val_pct: Percent of each source's documents in the validation file ...
        val_max_per_source: ... but at most this many.
        max_documents_per_source: Keep only the first this many documents of each public source (for a quick smoke
            build); None: all.
    """
    from turion_extract.derive import derive
    from turion_extract.layout import Layout, TooLong
    from turion_extract.model import load_tokenizer

    out.mkdir(parents=True)
    tok_dir = tokenizer or release_tokenizer()
    manifest: dict = {'seed': seed, 'squad2_seed': squad2_seed, 'max_len': max_len, 'synth_n': synth_n, 'val_pct': val_pct,
                      'val_max_per_source': val_max_per_source, 'max_documents_per_source': max_documents_per_source,
                      'exclusions_sha256': hashlib.sha256(EXCLUSIONS.read_bytes()).hexdigest(),
                      'tokenizer': {'path': str(tok_dir), 'sha256': tokenizer_hashes(tok_dir, release=tokenizer is None)},
                      'sources': {}}
    rows = public_rows(raw, load_exclusions(), seed, squad2_seed, max_documents_per_source, manifest)
    rows['synth'] = [{k: r[k] for k in ('id', 'source', 'request', 'gold')} for r in synth.generate(synth_n, seed)]
    manifest['sources']['synth'] = {'n': synth_n, 'seed': seed}

    layout = Layout(load_tokenizer(str(tok_dir)), max_len=max_len)
    train, val, tokens = [], [], {}
    for source, src_rows in rows.items():
        kept, too_long, field_count, unlearnable = [], 0, Counter(), Counter()
        for r in src_rows:
            try:
                e = layout.encode(r['request'])
            except TooLong:
                too_long += 1
                continue
            tokens[r['id']] = len(e.input_ids)
            for spec, target in zip(e.specs, derive(e, r['request'], r['gold']), strict=True):
                field_count[spec['type']] += 1
                unlearnable[spec['type']] += not target.learnable
            kept.append(r)
        held = val_ids(kept, seed, source, val_pct, val_max_per_source)
        val += [r for r in kept if r['id'] in held]
        train += [r for r in kept if r['id'] not in held]
        manifest['sources'][source].update({'too_long_dropped': too_long, 'documents': len(kept), 'val_documents': len(held),
                                            'train_documents': len(kept) - len(held), 'tokens': sum(tokens[r['id']] for r in kept),
                                            'fields_by_type': dict(field_count), 'fields_unlearnable_by_type': dict(unlearnable)})
        print(source, json.dumps({k: v for k, v in manifest['sources'][source].items() if k != 'download'}), flush=True)
    random.Random(f'{seed}:shuffle').shuffle(train)
    assert len({r['id'] for r in train + val}) == len(train) + len(val), 'duplicate ids'
    assert all(set(r) == ROW_KEYS for r in train + val)
    for name, part in (('train', train), ('val', val)):
        manifest[name] = {'documents': len(part), 'tokens': sum(tokens[r['id']] for r in part),
                          'sha256': write_rows(out / f'{name}.jsonl.gz', part)}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({'train': manifest['train'], 'val': manifest['val']}))


if __name__ == '__main__':
    CLI(main, as_positional=False)
