"""The three released models: a base Gemma 4 checkpoint pinned to its commit, and our files (LoRA adapter, heads, model
card, tokenizer) in the model's Hugging Face repository pinned to its commit, every file checked against its digest."""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ModelName = Literal['small', 'medium', 'large']
HUB_ORG = 'expandaix'
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')
# The LoRA adapter, the heads, the model card the loader reads, and the tokenizer the model was trained with
WEIGHT_FILES = ('adapter_config.json', 'adapter_model.safetensors', 'heads.safetensors', 'turion_extract.json', *TOKENIZER_FILES)


@dataclass(frozen=True)
class ModelSpec:
    name: ModelName
    base: str  # Hugging Face repo id of the base model
    revision: str  # its commit
    # How the base is loaded, as the model was trained and measured: Gemma 4 12B through AutoModelForCausalLM (the text
    # model; the vendored package's loader), E2B/E4B through AutoModelForImageTextToText (their audio tower has no sdpa
    # attention and gets eager attention; it never runs on text requests).
    text_only: bool
    weights_revision: str  # the commit of our files in weights_repo
    sha256: dict[str, str]  # of those files

    @property
    def weights_repo(self) -> str:
        return f'{HUB_ORG}/expand-extract-{self.name}'


MODELS: dict[str, ModelSpec] = {
    'small': ModelSpec('small', 'google/gemma-4-E2B-it', '4adf15748de9e1a0097b6274cee9c15836c41c37', text_only=False, weights_revision='6491fa9f21f5454e353931d869013ca7ac03c88d', sha256={
        'adapter_config.json': '6590a9a32536c85c80171d7f25b8ddc4feb503519ae85ffa5bf1e30cd8a02750',
        'adapter_model.safetensors': '7a76bc0c990a962e77f40267f667a8c1b4c83bb54c17c4f778649dbb26966c6f',
        'chat_template.jinja': '0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5',
        'heads.safetensors': '37b4f1caaaf1b028ed671144e884baf14107da64bd6a81dd7d5bb369ab798ac2',
        'tokenizer.json': 'ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2',
        'tokenizer_config.json': '9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633',
        'turion_extract.json': 'e79e6eaadf0061ccb47d80020dc77cbccc107a5021e3d7ade6305693a9ae6f97',
    }),
    'medium': ModelSpec('medium', 'google/gemma-4-E4B-it', '4ecc2ba63bcac23ba4a767fc87025b1450f84c9c', text_only=False, weights_revision='ae3d2fcce5e6dfad02710ac5de87ce402d4ca0d1', sha256={
        'adapter_config.json': 'f409d25c611fc0b79c2a4c18b221f40c11fb561b81edd20524f00bf80dd775aa',
        'adapter_model.safetensors': 'b7b91f7dcfc5bc5da7610b72c6e8a855b8e8910c1492afe7ab8476db6f491637',
        'chat_template.jinja': '0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5',
        'heads.safetensors': '5aae25a576c9c6b99d0f15f471c5843050ce29491e5932045942d2c6c2ffedf6',
        'tokenizer.json': '91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc',
        'tokenizer_config.json': '9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633',
        'turion_extract.json': '62379025db14107b2b5386af8c67c6fc2d42669ed867607373fe4d55568c4b6e',
    }),
    'large': ModelSpec('large', 'google/gemma-4-12B-it', '43c9d014b231474fa7212dbb48a762566c2b255d', text_only=True, weights_revision='efcfc33e79a35adb471a0a494031b54a6b49d364', sha256={
        'adapter_config.json': 'f99e9ae4f710bc27bf8a5e79e21314d467dd97b8cae17eb11bc409a393b15d80',
        'adapter_model.safetensors': '03f0f4252179859cf9d9e592f415203ed663e4d75d59c056ad0cf34161b2b096',
        'chat_template.jinja': 'ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4',
        'heads.safetensors': 'ea4003389b50829ee1c104d40aefbb274ea595a755f8916c634f5c5480e9e16d',
        'tokenizer.json': 'cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f',
        'tokenizer_config.json': '0d3d2c904796614c746e7907bd0015836eb439c062a49cc9a49aec83a52e4a40',
        'turion_extract.json': 'a9495860b6189062d20eb2ea78be7d72e21f58c5cfa3f4d0578565ad07c62b8a',
    }),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            digest.update(chunk)
    return digest.hexdigest()


def hub_snapshot(repo: str, revision: str, files: tuple[str, ...] | None = None) -> Path:
    """`files` (default: all) of a Hugging Face repository at a pinned commit, in the Hugging Face cache (downloaded the
    first time)."""
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(repo, revision=revision, allow_patterns=None if files is None else list(files)))
    assert snapshot.name == revision, (snapshot, revision)
    return snapshot


def released_weights(spec: ModelSpec, files: tuple[str, ...] = WEIGHT_FILES) -> Path:
    """The directory holding `files` of the model's released weights, each checked against its digest."""
    directory = hub_snapshot(spec.weights_repo, spec.weights_revision, files)
    check_weights(spec, directory, files)
    return directory


def check_weights(spec: ModelSpec, directory: Path, files: tuple[str, ...] = WEIGHT_FILES):
    assert set(spec.sha256) == set(WEIGHT_FILES), spec.sha256.keys()
    for name in files:
        actual = sha256(directory / name)
        assert actual == spec.sha256[name], f'{directory / name}: sha256 {actual}, expected {spec.sha256[name]}'
