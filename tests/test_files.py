"""The released files: every model's small files (configuration, model card, tokenizer) download from its Hugging Face
repository at the pinned commit and match their digests (the safetensors are checked the same way when a model loads),
and the vendored package is byte for byte its pinned copy (read as bytes, never imported here)."""
import hashlib
from pathlib import Path

import pytest

from expand_extruct.models import MODELS, WEIGHT_FILES, released_weights

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('name', sorted(MODELS))
def test_released_files_match_their_digests(name):
    released_weights(MODELS[name], tuple(f for f in WEIGHT_FILES if not f.endswith('.safetensors')))


def test_vendored_package_matches_its_digests():
    directory = ROOT / 'vendor' / 'turion-extract'
    listed = dict(reversed(line.split('  ', 1)) for line in (directory / 'SHA256SUMS').read_text().splitlines())
    on_disk = {str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS', 'README.md')
               and '__pycache__' not in p.parts and 'build' not in p.parts and '.egg-info' not in str(p)}
    assert on_disk == set(listed)
    for name, digest in listed.items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest, name
