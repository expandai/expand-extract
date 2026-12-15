"""train/layout.py: one forward pass reads a request's prompt and every field's continuation, each field seeing the prompt and
itself only, as if alone."""
import pytest
import torch

from expand_extract.fields import PAD, alone_sequence, parallel_sequence
from expand_extract.train import layout
from tests.gpu.conftest import WINDOW, tokens


@pytest.fixture(scope='module')
def model(lm):
    return lm.model


def run(model, seqs: list[dict]) -> torch.Tensor:
    with torch.no_grad():
        return layout.hidden_states(model, layout.collate(seqs, 0, 'cpu'), WINDOW)


def test_on_an_ordinary_sequence_the_masks_give_the_models_own_output(model):
    prompt, reply = tokens(21, 1), tokens(9, 2)
    seq = alone_sequence(prompt, reply, 3)
    ids = torch.tensor([seq['ids']])
    with torch.no_grad():
        own = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
    assert torch.allclose(run(model, [seq]), own, atol=1e-12, rtol=0)


def test_the_masks_are_the_librarys_on_an_ordinary_padded_batch(model):
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    seqs = [alone_sequence(tokens(21, 1), tokens(9, 2), 3), alone_sequence(tokens(12, 3), tokens(5, 4), 2)]
    batch = layout.collate(seqs, 0, 'cpu')
    mine = layout.masks(batch['owner'], batch['pos'], WINDOW)
    real = batch['owner'] != PAD
    embeds = torch.zeros(*batch['ids'].shape, 64, dtype=torch.float64)
    kwargs = {'config': model.config, 'inputs_embeds': embeds, 'attention_mask': real.long(), 'cache': None, 'position_ids': batch['pos']}
    for name, theirs in (('full_attention', create_causal_mask(**kwargs)), ('sliding_attention', create_sliding_window_causal_mask(**kwargs))):
        assert theirs.dtype == torch.bool and theirs.shape == mine[name].shape, (theirs.dtype, theirs.shape)
        for b in range(len(seqs)):  # on the rows of real tokens; a padding token's row is nobody's input
            assert torch.equal(mine[name][b, 0, real[b]], theirs[b, 0, real[b]]), name


def test_a_field_in_the_parallel_sequence_is_the_field_alone(model):
    prompt = tokens(23, 5)  # longer than the window: a continuation's first tokens see the prompt's last ones only, in the sliding layers
    fields = [(tokens(6, 6), 2), (tokens(14, 7), 3), (tokens(3, 8), 1), (tokens(11, 9), 4)]  # some longer than the window
    together = parallel_sequence(prompt, fields)
    h = run(model, [together])[0]
    at = len(prompt)
    for cont, given in fields:
        alone = run(model, [alone_sequence(prompt, cont, given)])[0]
        assert torch.allclose(h[at:at + len(cont)], alone[len(prompt):], atol=1e-10, rtol=0), (h[at:at + len(cont)] - alone[len(prompt):]).abs().max()
        at += len(cont)
    assert torch.allclose(h[:len(prompt)], alone[:len(prompt)], atol=1e-10, rtol=0)  # the prompt does not see the continuations
    # and the fields do depend on their own tokens: another field's continuation in the same place is something else
    other = run(model, [parallel_sequence(prompt, [(tokens(6, 60), 2), *fields[1:]])])[0]
    assert not torch.allclose(other[len(prompt):len(prompt) + 6], h[len(prompt):len(prompt) + 6], atol=1e-6)
    assert torch.allclose(other[len(prompt) + 6:], h[len(prompt) + 6:], atol=1e-10, rtol=0)


def test_a_padded_batch_is_its_sequences_alone(model):
    a = parallel_sequence(tokens(23, 5), [(tokens(6, 6), 2), (tokens(14, 7), 3)])
    b = parallel_sequence(tokens(9, 10), [(tokens(4, 11), 1)])
    both = run(model, [a, b])
    assert torch.allclose(both[0, :len(a['ids'])], run(model, [a])[0], atol=1e-10, rtol=0)
    assert torch.allclose(both[1, :len(b['ids'])], run(model, [b])[0], atol=1e-10, rtol=0)
    assert torch.isfinite(both).all()  # the padding tokens' rows too
