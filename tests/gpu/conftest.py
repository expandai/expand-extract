"""Tests that need torch and transformers (and, for some, the vendored turion_extract): run them on a GPU machine with the
repo's environment (`python -m pytest tests`). They run on the CPU, on a small random Gemma 4 text model built from the
large model's base config (its Hugging Face snapshot must be in the cache), with a sliding window of 8 tokens, shorter than
the prompts, so the window matters."""
import json

import pytest

WINDOW = 8


def tiny_config():
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig

    from expand_extruct.api import base_snapshot
    from expand_extruct.models import MODELS

    real = json.loads((base_snapshot(MODELS['large']) / 'config.json').read_text())['text_config']
    small = {'hidden_size': 64, 'intermediate_size': 128, 'head_dim': 16, 'global_head_dim': 32, 'num_attention_heads': 4, 'num_key_value_heads': 2,
             'num_global_key_value_heads': 1, 'num_hidden_layers': 6, 'layer_types': ['sliding_attention'] * 5 + ['full_attention'],
             'sliding_window': WINDOW, 'vocab_size': 300, 'vocab_size_per_layer_input': 300}
    assert set(small) <= set(real), set(small) - set(real)
    config = Gemma4UnifiedTextConfig(**{key: value for key, value in {**real, **small}.items() if key != 'model_type'})
    config._attn_implementation = 'sdpa'
    return config


@pytest.fixture(scope='session')
def config():
    return tiny_config()


@pytest.fixture(scope='session')
def lm(config):
    import torch
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

    torch.manual_seed(0)
    return Gemma4UnifiedForCausalLM(config).double().eval()


def tokens(n: int, seed: int) -> list[int]:
    import torch

    return torch.randint(6, 300, (n,), generator=torch.Generator().manual_seed(seed)).tolist()
