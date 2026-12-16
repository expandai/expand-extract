"""Parallel fields as tensors: the attention masks and position ids with which one forward pass of Gemma 4 reads a request's
shared prompt and every field's continuation (fields.parallel_sequence), each continuation seeing the prompt and itself
only, at the positions it would have right after the prompt.

Gemma 4 takes prepared masks as `attention_mask={'full_attention': m, 'sliding_attention': m}` (boolean [batch, 1, query,
key], True: attend) and explicit `position_ids`; its own sliding rule is `key > query - sliding_window`, applied here to
positions, so a continuation's window reaches back into the prompt exactly as far as it would alone.
"""
import torch

from expand_extruct.fields import PAD, PROMPT


def masks(owner: torch.Tensor, pos: torch.Tensor, window: int) -> dict[str, torch.Tensor]:
    """owner, pos: [batch, length] (PAD for padding). A token attends to the tokens before it in the sequence that are the
    prompt's or its own field's, and to itself (so that a padding token's row is never empty); in the sliding layers only
    as far back as `window` positions."""
    length = owner.shape[1]
    index = torch.arange(length, device=owner.device)
    key, query = owner[:, None, :], owner[:, :, None]
    full = (index[:, None] >= index[None, :])[None] & ((key == PROMPT) | (key == query)) & (key != PAD)
    full = full | torch.eye(length, dtype=torch.bool, device=owner.device)[None]
    sliding = full & (pos[:, None, :] > pos[:, :, None] - window)
    return {'full_attention': full[:, None], 'sliding_attention': sliding[:, None]}


def collate(seqs: list[dict], pad_id: int, device) -> dict:
    """A right-padded batch of parallel sequences: ids, owner, pos [batch, length], and the loss positions with their
    batch rows and targets."""
    width = max(len(s['ids']) for s in seqs)

    def padded(key: str, fill: int) -> torch.Tensor:
        return torch.tensor([s[key] + [fill] * (width - len(s[key])) for s in seqs], device=device)
    return {'ids': padded('ids', pad_id), 'owner': padded('owner', PAD), 'pos': padded('pos', 0),
            'rows': torch.tensor([b for b, s in enumerate(seqs) for _ in s['positions']], device=device),
            'positions': torch.tensor([p for s in seqs for p in s['positions']], device=device),
            'targets': torch.tensor([t for s in seqs for t in s['targets']], device=device)}


def hidden_states(model, batch: dict, window: int) -> torch.Tensor:
    """The last hidden states of a collated batch of parallel sequences; `model` is the decoder (lm.model)."""
    return model(input_ids=batch['ids'], attention_mask=masks(batch['owner'], batch['pos'], window), position_ids=batch['pos'], use_cache=False).last_hidden_state
