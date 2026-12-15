"""Download the training splits of the six public sources the extraction models were trained on, at pinned revisions.

Sources: SQuAD 2.0, DROP, TAT-QA, CUAD (all three training shards of cuad-qa), CORD v2 and Few-NERD (supervised). The
revisions are those of the Extract Index benchmark's manifest, so training and benchmark documents come from the same
dataset versions. Only data files (parquet / JSON) are fetched: no loading scripts, no remote code. CORD's parquet files
hold the receipt images; only their `ground_truth` column is kept (as JSON lines) and each parquet is deleted right after
it is read.

Each source goes into its own directory `<root>/<source>/`: the files under `raw/` at their paths in the dataset repo
(CORD: `train.ground_truth.jsonl` instead) and `source.json` with the repo, revision and file list.

Usage: python -m expand_extract.data.download --root <dir>
"""
import json
import os
from pathlib import Path

from jsonargparse import CLI

CUAD_TRAIN = ['default/train/0000.parquet', 'default/train/0001.parquet', 'default/train/0002.parquet']
CORD_REPO, CORD_REVISION = 'naver-clova-ix/cord-v2', '7f0115a4b758a71d6473b8d085751692da2fef98'
# source -> (dataset repo, revision, training files; CORD's are listed at run time)
SOURCES = {
    'squad2': ('rajpurkar/squad_v2', '3ffb306f725f7d2ce8394bc1873b24868140c412', ['squad_v2/train-00000-of-00001.parquet']),
    'drop': ('ucinlp/drop', '95cda593fae71b60b5b19f82de3fcf3298c1239c', ['data/train-00000-of-00001.parquet']),
    'tatqa': ('next-tat/TAT-QA', 'c96247f5077eac447f63527fd3dcfdc58bb56d6a', ['tatqa_dataset_train.json']),
    'cuad': ('theatticusproject/cuad-qa', 'd9c4ee0250ae2eb97bdb5b50773ab14ea62d0631', CUAD_TRAIN),
    'fewnerd': ('DFKI-SLT/few-nerd', '205f3e9c9f3577ea2561d43f2f62dc249ab92d5b', ['supervised/train-00000-of-00001.parquet']),
    'cord': (CORD_REPO, CORD_REVISION, None),
}


def cord_train_files() -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(CORD_REPO, repo_type='dataset', revision=CORD_REVISION)
    train = sorted(f for f in files if f.startswith('data/train-') and f.endswith('.parquet'))
    assert train, files
    return train


def cord_ground_truth(parquet: Path, out: Path) -> int:
    """Append the `ground_truth` column of one CORD parquet file to `out` as JSON lines; returns the receipt count."""
    import pyarrow.parquet as pq

    column = pq.read_table(parquet, columns=['ground_truth']).column('ground_truth').to_pylist()
    with out.open('a') as f:
        for raw in column:
            f.write(json.dumps({'ground_truth': raw}) + '\n')
    return len(column)


def main(root: Path, only: list[str] = list(SOURCES)):
    """
    Args:
        root: Directory to download into; one new subdirectory per source (an existing one is an error).
        only: Sources to download (default: all six).
    """
    from huggingface_hub import hf_hub_download

    for name in only:
        repo, revision, files = SOURCES[name]
        d = root / name
        d.mkdir(parents=True, exist_ok=False)
        files = files or cord_train_files()
        for f in files:
            path = Path(hf_hub_download(repo, f, repo_type='dataset', revision=revision, local_dir=d / 'raw'))
            if name == 'cord':
                n = cord_ground_truth(path, d / 'train.ground_truth.jsonl')
                os.remove(path)
                print(name, f, n, 'receipts', flush=True)
            else:
                print(name, f, path.stat().st_size, 'bytes', flush=True)
        (d / 'source.json').write_text(json.dumps({'repo': repo, 'revision': revision, 'files': {'train': files}}, indent=1))


if __name__ == '__main__':
    CLI(main, as_positional=False)
