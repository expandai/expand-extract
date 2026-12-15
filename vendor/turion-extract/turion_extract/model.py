"""Backbone loading and the extraction heads (loss and decoding).

Every head reads the backbone's last hidden states: the query position of each field, the state
tokens, and the last token of each number or date/time mention the parsers found. Heads run in
fp32 on top of a bf16 backbone.
"""
from __future__ import annotations

import logging
import math

import torch
import torch.nn.functional as F
from torch import nn

from .derive import MAX_COUNT, MAX_SPAN_TOKENS, MODES, PICK_KINDS, VALID, Target, format_pick
from .layout import Encoded
from .parse import format_number, parse_value, temporal_diff, unit_of

log = logging.getLogger("turion_extract.model")
M = {m: i for i, m in enumerate(MODES)}
N_VARIANTS = 4


# --------------------------------------------------------------------------- backbone
def load_tokenizer(path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path: str, device: str | None = None, dtype=torch.bfloat16, attn: str = "sdpa"):
    from transformers import AutoModelForCausalLM

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kwargs = dict(dtype=dtype, attn_implementation=attn)
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    except ValueError as first:
        from transformers import AutoModelForImageTextToText   # Gemma 4 *-it checkpoints carry a vision tower

        try:
            model = AutoModelForImageTextToText.from_pretrained(path, **kwargs)
        except ValueError:
            raise first
    if device != "cuda":
        model.to(device)
    model.config.use_cache = False
    return model


def get_backbone(model):
    """The text decoder that returns the normed last_hidden_state (no LM head)."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    for getter in (lambda x: x.model.language_model, lambda x: x.language_model,
                   lambda x: x.get_decoder(), lambda x: x.model):
        try:
            b = getter(m)
        except Exception:
            continue
        if b is not None and b is not m and hasattr(b, "forward"):
            return b
    raise RuntimeError("could not locate the decoder backbone")


def hidden_size(model) -> int:
    c = model.config
    return getattr(getattr(c, "text_config", None), "hidden_size", None) or c.hidden_size


# --------------------------------------------------------------------------- heads
class ExtractHeads(nn.Module):
    def __init__(self, d: int, p: int = 512):
        super().__init__()
        self.d, self.p = d, p
        self.norm = nn.LayerNorm(d)
        self.mode = nn.Linear(d, len(MODES))
        self.count = nn.Linear(d, MAX_COUNT + 1)
        # query projections: span start, span end, sign, pick, diff a, diff b, tag O/B/I
        self.q = nn.Linear(d, p * 9)
        self.k_start = nn.Linear(d, p)
        self.k_end = nn.Linear(d, p)
        self.k_tag = nn.Linear(d, p)
        self.k_num = nn.Linear(d, p)
        self.k_tmp = nn.Linear(d, p)
        self.variant = nn.Embedding(N_VARIANTS, p)
        self.sign = nn.Sequential(nn.GELU(), nn.Linear(p, 3))       # 0, +1, -1
        self.tag_bias = nn.Parameter(torch.tensor([2.0, 0.0, 0.0]))  # start out predicting O

    def config(self) -> dict:
        return {"d": self.d, "p": self.p}

    def forward(self, h: torch.Tensor, e: Encoded) -> dict:
        """h: [T, d] hidden states of one encoded request (fp32)."""
        h = self.norm(h.float())
        hq = h[e.query_pos]                                   # [F, d]
        hs = h[e.state_start:e.state_start + e.n_state]       # [S, d]
        p, s = self.p, 1.0 / math.sqrt(self.p)
        q = self.q(hq).view(len(e.query_pos), 9, p)
        out = {
            "mode": self.mode(hq),
            "count": self.count(hq),
            "start": (q[:, 0] @ self.k_start(hs).T) * s,       # [F, S]
            "end": (q[:, 1] @ self.k_end(hs).T) * s,
            "tag": torch.einsum("fcp,sp->fsc", q[:, 6:9], self.k_tag(hs)) * s + self.tag_bias,
        }
        if e.numbers:
            kn = self.k_num(h[e.number_tok]) + self.variant(
                torch.tensor([min(m.variant, N_VARIANTS - 1) for m in e.numbers], device=h.device))
            out["sign"] = self.sign(q[:, 2, None, :] + kn[None])   # [F, Mn, 3]
        if e.temporals:
            kt = self.k_tmp(h[e.temporal_tok]) + self.variant(
                torch.tensor([min(m.variant, N_VARIANTS - 1) for m in e.temporals], device=h.device))
            out["pick"] = (q[:, 3] @ kt.T) * s                    # [F, Mt]
            out["diff_a"] = (q[:, 4] @ kt.T) * s
            out["diff_b"] = (q[:, 5] @ kt.T) * s
        return out


def _mode_logprobs(logits: torch.Tensor, types: list[str]) -> torch.Tensor:
    mask = torch.full_like(logits, float("-inf"))
    for i, t in enumerate(types):
        for m in VALID[t]:
            mask[i, M[m]] = 0.0
    return F.log_softmax(logits + mask, dim=-1)


def field_losses(out: dict, e: Encoded, targets: list[Target]) -> tuple[torch.Tensor, int]:
    """Sum of per-field negative log-likelihoods over learnable fields, and their count."""
    types = [s["type"] for s in e.specs]
    lm = _mode_logprobs(out["mode"], types)
    ls_start = F.log_softmax(out["start"], -1)
    ls_end = F.log_softmax(out["end"], -1)
    total, n = out["mode"].new_zeros(()), 0
    sign_lp = F.log_softmax(out["sign"], -1) if "sign" in out else None
    for i, (t, tg) in enumerate(zip(types, targets)):
        if not tg.learnable:
            continue
        if tg.is_null:
            total = total - lm[i, M["null"]]
            n += 1
            continue
        terms = []
        if tg.spans:
            idx_s = torch.tensor([a for a, _ in tg.spans], device=lm.device)
            idx_e = torch.tensor([b for _, b in tg.spans], device=lm.device)
            terms.append(lm[i, M["span"]] + torch.logsumexp(ls_start[i, idx_s] + ls_end[i, idx_e], 0))
        if tg.sums and sign_lp is not None:
            base = sign_lp[i, :, 0].sum()
            per = []
            for a in tg.sums:
                idx = torch.tensor(list(a), device=lm.device)
                cls = torch.tensor([1 if s > 0 else 2 for s in a.values()], device=lm.device)
                per.append(base + (sign_lp[i, idx, cls] - sign_lp[i, idx, 0]).sum())
            terms.append(lm[i, M["sum"]] + torch.logsumexp(torch.stack(per), 0))
        if tg.count is not None and "count" in VALID[t]:
            terms.append(lm[i, M["count"]] + F.log_softmax(out["count"][i], -1)[tg.count])
        if tg.picks and "pick" in out:
            lp = _masked_pick(out["pick"][i], e, t)
            terms.append(lm[i, M["pick"]] + torch.logsumexp(lp[torch.tensor(tg.picks, device=lm.device)], 0))
        if tg.diffs and "diff_a" in out:
            la, lb = F.log_softmax(out["diff_a"][i], -1), F.log_softmax(out["diff_b"][i], -1)
            ia = torch.tensor([a for a, _ in tg.diffs], device=lm.device)
            ib = torch.tensor([b for _, b in tg.diffs], device=lm.device)
            terms.append(lm[i, M["diff"]] + torch.logsumexp(la[ia] + lb[ib], 0))
        if tg.tags is not None:
            tags = torch.tensor(tg.tags, device=lm.device)
            terms.append(lm[i, M["list"]] - F.cross_entropy(out["tag"][i], tags))
        if not terms:
            continue
        total = total - torch.logsumexp(torch.stack(terms), 0)
        n += 1
    return total, n


def _masked_pick(logits: torch.Tensor, e: Encoded, t: str) -> torch.Tensor:
    kinds = PICK_KINDS.get(t, ())
    mask = torch.tensor([0.0 if m.kind in kinds else float("-inf") for m in e.temporals], device=logits.device)
    return F.log_softmax(logits + mask, -1)


# --------------------------------------------------------------------------- decoding
def _best_span(ls: torch.Tensor, le: torch.Tensor) -> tuple[int, int, float]:
    S = ls.shape[0]
    L = min(MAX_SPAN_TOKENS, S)
    # score[s, k] = ls[s] + le[s + k]
    idx = torch.arange(S, device=ls.device)[:, None] + torch.arange(L, device=ls.device)[None]
    valid = idx < S
    sc = ls[:, None] + torch.where(valid, le[idx.clamp(max=S - 1)], torch.full_like(idx, -1e9, dtype=ls.dtype))
    flat = int(torch.argmax(sc))
    s, k = divmod(flat, L)
    return s, s + k, float(sc[s, k].exp())


@torch.no_grad()
def decode(out: dict, e: Encoded, request: dict) -> dict:
    state = request.get("state") or ""
    ref = request.get("reference_date")
    types = [s["type"] for s in e.specs]
    lm = _mode_logprobs(out["mode"], types).exp()
    answers = {}
    for i, (name, spec, t) in enumerate(zip(e.names, e.specs, types)):
        probs = {m: float(lm[i, M[m]]) for m in VALID[t]}
        p_null = probs["null"]
        mode = max(probs, key=probs.get)
        ans = {"type": t, "value": None, "p_null": round(p_null, 6)}
        if mode != "null":
            val, extra = _value(mode, i, out, e, state, spec, t, ref)
            if val is None and len(probs) > 2:             # fall back to the other non-null mode
                for m2 in sorted((m for m in probs if m not in ("null", mode)), key=probs.get, reverse=True):
                    val, extra = _value(m2, i, out, e, state, spec, t, ref)
                    if val is not None:
                        break
            ans["value"] = val
            ans.update(extra)
        ans["confidence"] = round(p_null if ans["value"] is None else 1.0 - p_null, 6)
        answers[name] = ans
    return answers


def _value(mode, i, out, e: Encoded, state, spec, t, ref):
    if mode == "span":
        s, k, _ = _best_span(F.log_softmax(out["start"][i], -1), F.log_softmax(out["end"][i], -1))
        cs, ce = e.char_span(s, k)
        text = state[cs:ce]
        lead = len(text) - len(text.lstrip())
        text = text.strip()
        v = parse_value(t, text, spec, ref)
        return v, ({"span": [cs + lead, cs + lead + len(text)]} if v is not None and t == "text" else {})
    if mode == "sum" and "sign" in out:
        sg = out["sign"][i].argmax(-1).tolist()
        vals = [(1 if c == 1 else -1) * e.numbers[j].value for j, c in enumerate(sg) if c]
        if not vals:                                   # nothing selected: the most likely single number
            j = int(out["sign"][i][:, 1].argmax())
            vals = [e.numbers[j].value]
        return format_number(sum(vals), spec), {}
    if mode == "count":
        return format_number(float(out["count"][i].argmax()), spec), {}
    if mode == "pick" and "pick" in out:
        lp = _masked_pick(out["pick"][i], e, t)
        j = int(lp.argmax())
        if not math.isfinite(float(lp[j])):
            return None, {}
        return format_pick(t, e.temporals[j]), {}
    if mode == "diff" and "diff_a" in out:
        a, b = int(out["diff_a"][i].argmax()), int(out["diff_b"][i].argmax())
        d = temporal_diff(e.temporals[a], e.temporals[b], unit_of(spec))
        return (None, {}) if d is None else (format_number(abs(d), spec), {})
    if mode == "list":
        tags = out["tag"][i].argmax(-1).tolist()
        items, spans, cur = [], [], None
        for k, c in enumerate(tags + [0]):
            if c == 1 or (c == 2 and cur is None):
                if cur is not None:
                    spans.append(cur)
                cur = [k, k]
            elif c == 2:
                cur[1] = k
            else:
                if cur is not None:
                    spans.append(cur)
                cur = None
        seen = set()
        out_spans = []
        for a, b in spans:
            cs, ce = e.char_span(a, b)
            txt = state[cs:ce].strip()
            item_type = spec.get("items", "text")
            val = txt if item_type == "text" else parse_value(item_type, txt, {}, ref)
            if val is not None and txt and txt.lower() not in seen:
                seen.add(txt.lower())
                items.append(val)
                out_spans.append([cs, ce])
        return (items or None), ({"spans": out_spans} if items else {})
    return None, {}
