# Vendored: Turion Extract's inference package

`turion_extract/`, `pyproject.toml`, `LICENSE` and `NOTICE` are copied unmodified from the `code/` directory and the
root of the Hugging Face model repo `turion-ai/turion-extract-alpha`, commit `5060d5f90f5ea5be0db8908874c5267433430496`
(Apache License 2.0; see `LICENSE` and `NOTICE`). `SHA256SUMS` lists every copied file; `tests/test_files.py` checks
them.

Expand Extract uses the package's prompt layout (`layout.Layout`), extraction heads (`model.ExtractHeads`), their
decoding (`model.decode`), loss (`model.field_losses`), target derivation (`derive.derive`), validation score
(`score.score_rows`) and the Gemma 4 12B loader (`model.load_model`), as the released models were trained and measured.
Do not change these files; changes belong in `expand_extract/`.
