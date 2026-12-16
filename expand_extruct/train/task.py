"""What is trained: one Gemma 4 that is both the pointer model (the heads on the prompt's hidden states) and the writer (the
same weights writing every field's value), trained on both objectives on the same documents.

Layout of a training sequence: the heads' prompt (turion_extract.layout.Layout: the field list, the document, the model's
turn, one query line `name (type) =` per field), then every field's continuation, each the one-field reply `{"k": v}` and the
end of the turn, attending to the prompt and to itself only, at the positions right after the prompt (fields.py,
layout.py). One causal pass over the prompt serves both: the heads read only the prompt's positions, and its KV cache is
what the writer continues from at decoding.

Losses of a step: (heads_weight * summed field NLL + answer_weight * summed NLL of the continuations' tokens after their keys)
/ learnable fields of the step over all ranks. The field NLL is turion_extract.model.field_losses: -log of the total
probability of every derivation of the gold value from the document (turion_extract.derive), a field whose value cannot be
derived being left out (not learnable). A continuation's key is given, not predicted.

HeadsOnlyTask trains the heads alone on hidden states computed without gradient: the LoRA gets no gradient, so the writer
stays the model that was measured.
"""
import dataclasses

import torch
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

from expand_extruct.fields import alone_sequence, continuations, parallel_sequence
from expand_extruct.train import layout
from expand_extruct.train.lm import CLOSE, answer_nll, check_head, collate, greedy_tokens, pad_right

BF16_NOISE = 0.25  # check(): a field's hidden states together against alone may differ by this share of their norm (bf16)


@pydantic_dataclass(config=ConfigDict(extra='forbid', strict=True))
class HParams:
    lr: float = 1e-4  # LoRA
    head_lr: float = 1e-3
    head_dim: int = 512
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0
    warmup_steps: int = 30  # then linear decay to 0 over the epoch
    grad_clip: float = 1.0
    max_len: int = 4096  # prompt tokens at most in training (the data build drops longer documents)
    serve_max_len: int = 16384  # the layout's limit in the saved model card
    micro_tokens: int = 16384  # padded tokens per micro-batch
    micro_per_step: int = 4  # micro-batches per optimizer step
    seed: int = 0
    log_every: int = 5
    eval_every: int = 100
    save_every: int = 100
    keep_checkpoints: int = 2  # 0: no checkpoints are written (the run cannot be resumed), only the final model
    attn_implementation: str = 'sdpa'
    max_steps: int | None = None  # stop after this many steps (smoke tests); the schedule still spans the whole epoch
    heads_weight: float = 1.0
    answer_weight: float = 1.0
    whole_as_int: bool = True  # write 738.0 as 738 in the answer and in the heads' draft (reply.whole_as_integer)
    probe_every: int = 20  # every this many steps each loss's gradient is measured apart (loop.backward_apart); 0: never


class Doc:
    """One request: its row, the heads' encoding, its parallel sequence and (lazily) its heads' training targets."""

    def __init__(self, row: dict, enc, seq: dict | None = None):
        self.row, self.enc, self.seq, self._targets = row, enc, seq, None

    def targets(self, derive):
        if self._targets is None:
            self._targets = derive.derive(self.enc, self.row['request'], self.row['gold'])
        return self._targets


def encode_rows(layout_, rows: list[dict]) -> list[Doc]:
    return [Doc(r, layout_.encode(r['request'])) for r in rows]  # raises TooLong: the data build already dropped those


def prompt_hidden_states(backbone, seqs: list[list[int]], pad_id: int, device):
    """The last hidden states of right-padded ordinary sequences (the prompts alone)."""
    ids, mask = pad_right(seqs, pad_id)
    out = backbone(input_ids=torch.tensor(ids, device=device), attention_mask=torch.tensor(mask, device=device), use_cache=False)
    return out.last_hidden_state


def fields_nll(heads, M, derive, docs: list[Doc], h: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Summed field NLL of a micro-batch given its hidden states, and the number of learnable fields."""
    total, n = h.new_zeros((), dtype=torch.float32), 0
    for b, d in enumerate(docs):
        loss, k = M.field_losses(heads(h[b, :len(d.enc.input_ids)], d.enc), d.enc, d.targets(derive))
        total, n = total + loss, n + k
    return total, n


@dataclasses.dataclass
class Parts:
    """What a task trains with; built once by loop.train_task."""
    hparams: HParams
    peft_model: object
    lm: object  # the causal LM under the adapter (LoRA layers injected)
    backbone: object  # its text decoder, which returns the normed last hidden states (what the heads read)
    heads: object
    tok: object
    layout: object
    D: object  # turion_extract.derive
    M: object  # turion_extract.model
    S: object  # turion_extract.score
    device: object
    rank: int
    world: int

    @property
    def pad_id(self) -> int:
        assert self.tok.pad_token_id is not None
        return self.tok.pad_token_id


def heads_answers(p: Parts, docs: list[Doc], h: torch.Tensor) -> tuple[dict, dict]:
    """The heads' decoded answers per document of a micro-batch, and its summed field NLL and learnable fields."""
    answers, nll, n = {}, 0.0, 0
    for b, d in enumerate(docs):
        out = p.heads(h[b, :len(d.enc.input_ids)], d.enc)
        loss, k = p.M.field_losses(out, d.enc, d.targets(p.D))
        nll, n = nll + loss.item(), n + k
        answers[d.row['id']] = {'answers': p.M.decode(out, d.enc, d.row['request'])}
    return answers, {'nll': nll, 'n': n}


def common_prefix(a: list, b: list) -> int:
    """Length of the longest common prefix of two sequences."""
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def no_thinking_tail(tok) -> str:
    """What the chat template writes after a user message to start a reply without thinking (Gemma 4 12B: the end of the
    turn, the model's turn and an empty thought channel; E2B/E4B write no thought channel when thinking is off)."""
    mark = '⁣FIELDS⁣'  # turion_extract.layout._MARK
    text = tok.apply_chat_template([{'role': 'user', 'content': mark}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return text.split(mark, 1)[1]


class JointTask:
    """The heads' loss and the written answer's loss, added in every step (see the module docstring)."""
    names = ('heads', 'answer')  # one name per loss, as the log prints them

    def __init__(self, parts: Parts):
        self.p = parts
        assert parts.layout.tail == no_thinking_tail(parts.tok), parts.layout.tail  # the answer starts where a reply without thinking starts
        self.close_ids = parts.tok(CLOSE, add_special_tokens=False)['input_ids']
        self.suppress = list(parts.lm.generation_config.suppress_tokens or [])  # None in Gemma 4 E2B/E4B's config: nothing suppressed
        assert len(self.close_ids) == 1 and self.close_ids[0] in parts.lm.generation_config.eos_token_id, self.close_ids
        self.window = parts.lm.config.get_text_config().sliding_window

    def continuations(self, rows: list[dict], answers: list[dict]) -> list[list[tuple[list[int], int]]]:
        """Per request, per field: (the tokens of its one-field reply and the end of the turn, how many are the key's)."""
        return continuations(self.p.tok, rows, answers, self.p.hparams.whole_as_int, self.close_ids)

    def sequences(self, prompts: list[list[int]], rows: list[dict], answers: list[dict]) -> list[dict]:
        """Per request, its prompt and every field's continuation for `answers` (the gold, or the heads' own as the drafts)."""
        return [parallel_sequence(prompt, fields) for prompt, fields in zip(prompts, self.continuations(rows, answers), strict=True)]

    def accepted(self, draft: dict, choices: list[int]) -> int:
        """Each field's draft is checked on its own: its leading tokens that are the model's greedy choices, added up."""
        total, at = 0, 0
        for n in draft['field_targets']:
            total += common_prefix(draft['targets'][at:at + n], choices[at:at + n])
            at += n
        assert at == len(choices)
        return total

    def docs(self, rows: list[dict]) -> list[Doc]:
        encoded = encode_rows(self.p.layout, rows)
        seqs = self.sequences([d.enc.input_ids for d in encoded], rows, [r['gold'] for r in rows])
        return [Doc(d.row, d.enc, seq) for d, seq in zip(encoded, seqs, strict=True)]

    def check(self, docs: list[Doc]):
        """Before training, on the loaded model: the answer's logits are the model's own; the decoder the heads read is the
        function the whole model computes; the heads read nothing at the prompt's last token; and the hidden states that
        predict a field's tokens in the parallel sequence are those of the field alone after the prompt, up to bf16 noise."""
        p = self.p
        ids = max((d.seq['ids'] for d in docs), key=len)[:256]
        check_head(p.lm, ids)
        # bit-equal on a padded batch (alone and unpadded the two calls take other attention kernels and differ by bf16 noise)
        b = collate([{'ids': ids, 'positions': [0], 'targets': [0]}, {'ids': ids[:200], 'positions': [0], 'targets': [0]}], p.pad_id, p.device)
        with torch.no_grad():
            direct = p.backbone(input_ids=b['ids'], attention_mask=b['mask'], use_cache=False).last_hidden_state
            whole = p.lm.model(input_ids=b['ids'], attention_mask=b['mask'], use_cache=False).last_hidden_state
        assert torch.equal(direct, whole), (direct - whole).abs().max().item()
        for d in docs:
            assert max(d.enc.query_pos) < len(d.enc.input_ids) - 1, d.row['id']
        doc = min((d for d in docs if len(d.row['request']['fields']) > 1), key=lambda d: len(d.seq['ids']))
        fields = self.continuations([doc.row], [doc.row['gold']])[0]
        prompt = doc.enc.input_ids
        assert parallel_sequence(prompt, fields) == doc.seq
        with torch.no_grad():
            together = self.forward([doc.seq])[0][0].float()
            alone = self.forward([alone_sequence(prompt, tokens, given) for tokens, given in fields])[0].float()
        at, worst = len(prompt), 0.0
        for f, (tokens, _) in enumerate(fields):
            mine, theirs = together[at:at + len(tokens)], alone[f, len(prompt):len(prompt) + len(tokens)]
            worst = max(worst, ((mine - theirs).norm() / theirs.norm()).item())
            at += len(tokens)
        if p.rank == 0:
            print(f'parallel sequence against each field alone ({doc.row["id"]}, {len(fields)} fields): largest difference {100 * worst:.2f}% of the hidden states\' norm', flush=True)
        assert worst < BF16_NOISE, worst

    def ids(self, doc: Doc) -> list[int]:
        """The token sequence the model reads for a document."""
        return doc.seq['ids']

    def counts(self, docs: list[Doc]) -> list[int]:
        """Per loss, its count over the micro-batch (summed over the step and the ranks): learnable fields, answer tokens."""
        return [sum(t.learnable for d in docs for t in d.targets(self.p.D)), sum(len(d.seq['targets']) for d in docs)]

    def weights(self, counts: list[float]) -> list[float]:
        """Per loss, the factor of its summed NLL in the step's loss: both over the step's learnable fields."""
        hp = self.p.hparams
        return [hp.heads_weight / counts[0], hp.answer_weight / counts[0]]

    def forward(self, seqs: list[dict]) -> tuple[torch.Tensor, dict]:
        """(hidden states of the padded batch of parallel sequences, its collated loss positions and targets)."""
        b = layout.collate(seqs, self.p.pad_id, self.p.device)
        return layout.hidden_states(self.p.lm.model, b, self.window), b

    def nll(self, docs: list[Doc]) -> list[torch.Tensor]:
        """Per loss, its summed NLL over a micro-batch (one forward pass)."""
        p = self.p
        h, b = self.forward([d.seq for d in docs])
        return [fields_nll(p.heads, p.M, p.D, docs, h)[0], answer_nll(p.lm, h[b['rows'], b['positions']], b['targets'])]

    def probe(self, step: int) -> bool:
        """Whether this step also measures each loss's gradient apart (loop.backward_apart)."""
        every = self.p.hparams.probe_every
        return every > 0 and step % every == 0

    def eval_batch(self, docs: list[Doc]) -> tuple[dict, dict]:
        """(answers per document id, sums to add up over the validation file) of one micro-batch: the heads' answers and
        losses, and the first check of the heads' drafts: how many leading tokens of each field's draft are the model's own
        greedy choices."""
        p = self.p
        h, b = self.forward([d.seq for d in docs])
        answers, sums = heads_answers(p, docs, h)
        sums |= {'answer_nll': answer_nll(p.lm, h[b['rows'], b['positions']], b['targets']).item(), 'answer_tokens': len(b['targets'])}
        drafts = self.sequences([d.enc.input_ids for d in docs], [d.row for d in docs], [answers[d.row['id']]['answers'] for d in docs])
        h, b = self.forward(drafts)
        choices = greedy_tokens(p.lm, h[b['rows'], b['positions']], self.suppress)
        sums |= dict.fromkeys(('drafts', 'whole', 'share', 'draft_tokens', 'accepted_tokens', 'draft_is_gold'), 0.0)
        at = 0
        for d, draft in zip(docs, drafts, strict=True):
            n = len(draft['targets'])
            accepted = self.accepted(draft, choices[at:at + n])
            at += n
            for key, value in (('drafts', 1), ('whole', accepted == n), ('share', accepted / n), ('draft_tokens', n), ('accepted_tokens', accepted),
                               ('draft_is_gold', draft['targets'] == d.seq['targets'])):
                sums[key] += value
        assert at == len(choices)
        return answers, sums

    def report(self, docs: list[Doc], answers: dict, sums: dict) -> dict:
        """Validation: the heads' loss per learnable field and their score (turion_extract.score.score_rows), the answer's
        loss per token, and how much of the heads' drafts the writer accepts."""
        result = self.p.S.score_rows([d.row for d in docs], answers)
        n = sums['drafts']
        return result | {'loss': sums['nll'] / sums['n'], 'learnable_fields': int(sums['n']), 'answer_loss': sums['answer_nll'] / sums['answer_tokens'],
                         'answer_tokens': int(sums['answer_tokens']),
                         'draft': {'accepted_whole': round(100 * sums['whole'] / n, 2), 'mean_share_accepted': round(100 * sums['share'] / n, 2),
                                   'pooled_share_accepted': round(100 * sums['accepted_tokens'] / sums['draft_tokens'], 2),
                                   'is_the_gold_answer': round(100 * sums['draft_is_gold'] / n, 2)}}


class HeadsOnlyTask(JointTask):
    """The heads alone, on hidden states of the prompt computed without gradient, so nothing the writer uses gets a
    gradient. Validation is the joint task's (the draft check included)."""
    names = ('heads',)

    def counts(self, docs: list[Doc]) -> list[int]:
        return [sum(t.learnable for d in docs for t in d.targets(self.p.D))]

    def weights(self, counts: list[float]) -> list[float]:
        return [1 / counts[0]]

    def nll(self, docs: list[Doc]) -> list[torch.Tensor]:
        p = self.p
        with torch.no_grad():
            h = prompt_hidden_states(p.lm.model, [d.enc.input_ids for d in docs], p.pad_id, p.device)
        return [fields_nll(p.heads, p.M, p.D, docs, h)[0]]

    def probe(self, step: int) -> bool:
        return False
