"""The trained model and its losses: the base Gemma 4 with a LoRA on every linear layer of its language model, the written
answer's loss (the LM head run only where a target token is predicted), and the checks that these compute what the model
itself computes.
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CLOSE = '<turn|>'  # what the chat template writes after an assistant message: the token generation stops at
HEAD_CHUNK = 2048  # target positions per LM-head chunk (the 262k-token vocabulary over all positions would not fit)
# The LoRA: rank 32, alpha 64, no dropout, on every linear layer of the language model (not the vision or audio towers)
LORA = {'r': 32, 'lora_alpha': 64, 'lora_dropout': 0.0, 'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        'exclude_modules': '.*(vision|audio|multi_modal_projector|embed_vision|embed_audio).*'}


def pad_right(seqs: list[list[int]], pad_id: int) -> tuple[list[list[int]], list[list[int]]]:
    """(ids, attention mask) of sequences padded on the right to the longest."""
    width = max(map(len, seqs))
    return [s + [pad_id] * (width - len(s)) for s in seqs], [[1] * len(s) + [0] * (width - len(s)) for s in seqs]


def collate(examples: list[dict], pad_id: int, device) -> dict:
    """A right-padded batch of ordinary sequences ({ids, positions, targets}) with their loss positions as tensors."""
    ids, mask = pad_right([e['ids'] for e in examples], pad_id)
    rows = [b for b, e in enumerate(examples) for _ in e['positions']]
    return {'ids': torch.tensor(ids, device=device), 'mask': torch.tensor(mask, device=device),
            'rows': torch.tensor(rows, device=device), 'positions': torch.tensor([p for e in examples for p in e['positions']], device=device),
            'targets': torch.tensor([t for e in examples for t in e['targets']], device=device)}


def softcapped_logits(lm, hidden):
    """What Gemma 4's forward does to the decoder's output: the LM head, then the final logit softcapping."""
    logits = lm.lm_head(hidden)
    cap = lm.config.get_text_config().final_logit_softcapping
    assert cap is not None
    return torch.tanh(logits / cap) * cap


def chunk_nll(lm, hidden, targets):
    return F.cross_entropy(softcapped_logits(lm, hidden).float(), targets, reduction='sum')


def answer_nll(lm, hidden, targets):
    """Summed NLL of `targets` given the hidden states that predict them ([n, d]), the LM head run in chunks."""
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, len(targets), HEAD_CHUNK):
        end = start + HEAD_CHUNK
        total = total + checkpoint(chunk_nll, lm, hidden[start:end], targets[start:end], use_reentrant=False)
    return total


def check_head(lm, ids: list[int]):
    """softcapped_logits gives exactly the model's own logits on a short input."""
    x = torch.tensor([ids], device=lm.device)
    with torch.no_grad():
        own = lm(input_ids=x, use_cache=False).logits[0]
        mine = softcapped_logits(lm, lm.model(input_ids=x, use_cache=False).last_hidden_state[0])
    assert torch.equal(own, mine), (own - mine).abs().max().item()


def check_trainable(model, targets: list[str]) -> int:
    """Only LoRA matrices of the language model's linear layers train, in float32; returns their parameter count."""
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names
    for n in names:
        parts = n.split('.')
        assert '.language_model.layers.' in n and parts[-2] == 'default' and parts[-3] in ('lora_A', 'lora_B') and parts[-4] in targets, n
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(snapshot, device, attn: str):
    """The base (bf16) with a new LoRA (float32 parameters), and the LoRA's target module names."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    from expand_extract.model import attention

    lm = AutoModelForImageTextToText.from_pretrained(snapshot, dtype=torch.bfloat16, attn_implementation=attention(snapshot) if attn == 'sdpa' else attn,
                                                     device_map={'': device})
    config = LoraConfig(**LORA, bias='none')
    peft_model = get_peft_model(lm, config)
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return peft_model, sorted(config.target_modules)


@torch.no_grad()
def greedy_tokens(lm, hidden: torch.Tensor, suppress: list[int]) -> list[int]:
    """The model's greedy next token at each hidden state ([n, d]), with the tokens generation suppresses left out."""
    out = []
    for start in range(0, len(hidden), HEAD_CHUNK):
        logits = softcapped_logits(lm, hidden[start:start + HEAD_CHUNK]).float()
        logits[:, suppress] = float('-inf')
        out += logits.argmax(-1).tolist()
    return out
