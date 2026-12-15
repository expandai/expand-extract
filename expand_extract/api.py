"""The Python API: load a released model once, then extract any number of requests.

    from expand_extract import ExtractModel
    model = ExtractModel.load('medium')
    result = model.extract({'state': 'Invoice INV-001 ...', 'fields': {'invoice_number': {'type': 'text'}}})
    result['answers']  # {'invoice_number': {'value': 'INV-001'}}

Loading compiles every pass shape before the first request (several minutes; torch's compile cache makes later starts
faster). Everything that touches the GPU runs on one thread owned by the model: the compiled passes are CUDA graphs, which
torch records per thread, so `extract` may be called from any thread but runs one request at a time.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from expand_extract.models import MODELS, ModelName, ModelSpec, check_weights
from expand_extract.request import ExtractRequest, value_fits

log = logging.getLogger(__name__)
MAX_NEW_TOKENS = 1024  # per field, as the models were measured
FIELD_ROOM = 32  # KV slots kept per field beyond the prompt and the headroom (a reply that runs past them still fails loudly)

# A request for the startup checks: the shared prompt pass against a whole pass, and a full decode through every compiled path.
SAMPLE_REQUEST = {
    'state': 'Hi, I ordered the oak desk on 3 October. It came on 14 October with a cracked leg. The desk was $420.00. '
    'Please call me, Dana Ruiz, at +1 415 555 0142.',
    'fields': {
        'customer': {'type': 'text'},
        'ordered_on': {'type': 'date'},
        'price': {'type': 'number', 'unit': 'USD'},
        'days_to_deliver': {'type': 'duration', 'unit': 'days'},
        'tracking_number': {'type': 'text'},
        'people': {'type': 'list', 'items': 'text'},
    },
    'reference_date': '2026-10-20',
}


class TooLong(Exception):
    """The request's prompt leaves too little of the KV cache for its replies."""


def base_snapshot(spec: ModelSpec) -> Path:
    """The base model at its pinned commit in the Hugging Face cache (downloaded the first time; gated: accept Gemma's
    terms on the hub and log in first)."""
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(spec.base, revision=spec.revision))
    assert snapshot.name == spec.revision, (snapshot, spec.revision)
    return snapshot


def checked_answers(result: dict, fields: dict) -> dict:
    """The result with every answer that is not a whole value of its field's type (a reply cut off at the token limit, or
    a value of another type) moved from `answers` to `missing`."""
    answers, rejected = {}, []
    for name, answer in result['answers'].items():
        if result['fields'][name]['ended'] and value_fits(fields[name], answer['value']):
            answers[name] = answer
        else:
            rejected.append(name)
    if rejected:
        log.warning('answers moved to missing: %s', rejected)
    return result | {'answers': answers, 'missing': result['missing'] + rejected}


class ExtractModel:
    def __init__(self, spec: ModelSpec, loaded, branches, startup: dict, gpu: ThreadPoolExecutor, cache_len: int, max_new_tokens: int):
        self.spec, self.loaded, self.branches, self.startup, self.gpu = spec, loaded, branches, startup, gpu
        self.cache_len, self.max_new_tokens = cache_len, max_new_tokens

    @classmethod
    def load(cls, name: ModelName = 'medium', weights: Path | None = None, cache_len: int = 8192, max_new_tokens: int = MAX_NEW_TOKENS) -> 'ExtractModel':
        """Load a released model on GPU 0 (`weights`: another directory of weights for the same base, e.g. one you trained)."""
        spec = MODELS[name]
        if weights is None:
            weights = spec.weights
            check_weights(spec, weights)
        snapshot = base_snapshot(spec)
        gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix='expand-extract-gpu')
        loaded, branches, startup = gpu.submit(prepare, spec, snapshot, weights, cache_len, max_new_tokens).result()
        return cls(spec, loaded, branches, startup, gpu, cache_len, max_new_tokens)

    def extract(self, request: dict) -> dict:
        """One request (the Extract Index request format, validated by request.ExtractRequest). The result holds `answers`
        ({field: {'value': ...}}, null when the document does not say), `missing` (fields with no readable value of their
        type), token counts, passes, seconds per phase and the heads' drafts."""
        request = ExtractRequest.model_validate(request).as_request()
        return self.gpu.submit(self._extract, request).result()

    def _extract(self, request: dict) -> dict:
        from expand_extract.decode import decode

        prompt = len(self.loaded.prompt_ids(request))  # the layout refuses a prompt past its max_len (turion_extract.layout.TooLong)
        if prompt + self.loaded.headroom + FIELD_ROOM * len(request['fields']) > self.cache_len:
            raise TooLong(f'{prompt} prompt tokens and {len(request["fields"])} fields do not fit {self.cache_len} KV slots')
        result = decode(self.loaded, self.branches, request, self.max_new_tokens)
        return checked_answers(result, request['fields'])


def prepare(spec: ModelSpec, snapshot: Path, weights: Path, cache_len: int, max_new_tokens: int):
    """On the GPU thread: load and compile (model.build), check the shared prompt pass on SAMPLE_REQUEST, compile the
    parallel passes on every cache size (Branches.warm), then decode SAMPLE_REQUEST once."""
    import torch

    import turion_extract
    from expand_extract.decode import Branches, decode
    from expand_extract.model import build, check_shared_pass

    log.info('turion_extract from %s', turion_extract.__file__)
    loaded = build(spec, snapshot, weights, cache_len)
    shared = check_shared_pass(loaded, SAMPLE_REQUEST)
    branches = Branches(loaded)
    started = time.perf_counter()
    branches.warm()
    log.info('parallel passes compiled in %.0f s', time.perf_counter() - started)
    started = time.perf_counter()
    result = decode(loaded, branches, SAMPLE_REQUEST, max_new_tokens)
    assert not result['missing'], result['missing']
    startup = {'shared_pass': shared, 'sample_answers': {k: v['value'] for k, v in result['answers'].items()},
               'sample_seconds': round(time.perf_counter() - started, 3), 'gpu': torch.cuda.get_device_name(0),
               'gpu_memory_gib': round(torch.cuda.max_memory_allocated() / 2**30, 1), 'torch': torch.__version__}
    log.info('ready: %s', startup)
    return loaded, branches, startup
