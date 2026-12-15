"""Engine for the SystemOne Extract Index kit (github.com/balys/extract-index).

    python -m extract_index pipeline --engine turion_extract.engine:TurionExtract \
        --option model_dir=/models/turion-extract-alpha --out runs/turion-extract-alpha

Alternatively start `python -m turion_extract.serve` and use the kit's `--engine http`.
"""
from __future__ import annotations

try:
    from extract_index.engines import Engine, Unsupported
except ImportError:                       # usable without the kit installed
    class Engine:                         # type: ignore[no-redef]
        def __init__(self, **options):
            self.options = options

    class Unsupported(Exception):         # type: ignore[no-redef]
        pass

from .predict import Extractor, TooLong


class TurionExtract(Engine):
    name = "turion-extract"

    def __init__(self, model_dir: str, max_len: str | int | None = None, device: str | None = None, **options):
        super().__init__(**options)
        self.model_dir = model_dir
        self.extractor = Extractor.from_dir(model_dir, device=device, max_len=int(max_len) if max_len else None)

    def __call__(self, request: dict) -> dict:
        try:
            return self.extractor.extract(request)
        except TooLong as e:
            raise Unsupported(str(e))

    def info(self) -> dict:
        return {"name": self.name, "model_dir": self.model_dir, "max_len": self.extractor.layout.max_len,
                "one_pass": True}
