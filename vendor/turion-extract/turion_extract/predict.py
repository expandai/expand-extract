"""Inference: request -> {"answers": {...}} in one forward pass per group of fields.

A model directory holds `turion_extract.json` (base model, LoRA or merged, head sizes, max_len),
the LoRA adapter (or merged weights) and `heads.safetensors`.
"""
from __future__ import annotations

import json
import logging
import os

import torch

from .layout import Layout, TooLong
from .model import ExtractHeads, decode, get_backbone, hidden_size, load_model, load_tokenizer

log = logging.getLogger("turion_extract.predict")
CONFIG = "turion_extract.json"
FIELDS_PER_PASS = 24


class BadRequest(ValueError):
    pass


def check_request(req: dict) -> None:
    if not isinstance(req, dict) or not isinstance(req.get("fields"), dict) or not req["fields"]:
        raise BadRequest("a request needs a non-empty `fields` object")
    if not isinstance(req.get("state", ""), str):
        raise BadRequest("`state` must be a string")
    for name, spec in req["fields"].items():
        if not isinstance(spec, dict) or "type" not in spec:
            raise BadRequest(f"field {name!r} needs a `type`")


class Extractor:
    def __init__(self, model, tokenizer, heads: ExtractHeads, max_len: int = 16384, name: str = "turion-extract"):
        self.model, self.tok, self.heads = model, tokenizer, heads
        self.backbone = get_backbone(model)
        self.layout = Layout(tokenizer, max_len=max_len)
        self.name = name

    @property
    def device(self):
        return next(self.heads.parameters()).device

    @classmethod
    def from_dir(cls, path: str, device: str | None = None, max_len: int | None = None, merge: bool = True):
        with open(os.path.join(path, CONFIG)) as f:
            cfg = json.load(f)
        base = cfg["base_model"]
        tok = load_tokenizer(path if os.path.exists(os.path.join(path, "tokenizer_config.json")) else base)
        if cfg.get("adapter"):
            from peft import PeftModel

            model = load_model(base, device=device)
            model = PeftModel.from_pretrained(model, path)
            if merge:
                model = model.merge_and_unload()
        else:
            model = load_model(path, device=device)
        model.eval()
        heads = ExtractHeads(**cfg["heads"])
        from safetensors.torch import load_file

        heads.load_state_dict(load_file(os.path.join(path, "heads.safetensors")))
        dev = next(model.parameters()).device
        heads.to(dev).eval()
        return cls(model, tok, heads, max_len=max_len or cfg.get("max_len", 16384), name=cfg.get("name", "turion-extract"))

    @torch.no_grad()
    def hidden(self, input_ids: list[int]) -> torch.Tensor:
        ids = torch.tensor([input_ids], device=self.device)
        out = self.backbone(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        return out.last_hidden_state[0]

    @torch.no_grad()
    def extract(self, request: dict) -> dict:
        check_request(request)
        names = list(request["fields"])
        answers, usage = {}, {"input_tokens": 0, "passes": 0}
        for i in range(0, len(names), FIELDS_PER_PASS):
            e = self.layout.encode(request, names[i:i + FIELDS_PER_PASS])   # raises TooLong
            h = self.hidden(e.input_ids)
            answers.update(decode(self.heads(h, e), e, request))
            usage["input_tokens"] += len(e.input_ids)
            usage["passes"] += 1
        return {"model": self.name, "answers": answers, "usage": usage}


__all__ = ["Extractor", "TooLong", "BadRequest", "check_request", "hidden_size"]
