"""Field scoring with the Extract Index 0.1 rules, for evaluation during training.

The official numbers come from the index kit (github.com/balys/extract-index); this copy only has
to agree with it closely enough to pick checkpoints.
"""
from __future__ import annotations

import re
import string
from collections import Counter, defaultdict

from .parse import parse_iso, parse_number, same_number, same_temporal

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.I)
_PUNCT = set(string.punctuation)


def norm_text(s: str) -> str:
    s = "".join(ch for ch in str(s).lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", s).split())


def token_f1(a: str, g: str) -> float:
    at, gt = norm_text(a).split(), norm_text(g).split()
    if not at or not gt:
        return float(at == gt)
    common = sum((Counter(at) & Counter(gt)).values())
    if not common:
        return 0.0
    p, r = common / len(at), common / len(gt)
    return 2 * p * r / (p + r)


def _num(x):
    if isinstance(x, (int, float)):
        return float(x)
    return parse_number(str(x)) if x is not None else None


def _match_item(t: str, a, g) -> float:
    if t == "text":
        return float(token_f1(str(a), str(g)) >= 0.5)
    if t == "number":
        return float(same_number(_num(a), _num(g)))
    return float(same_temporal(t, parse_iso(t, str(a)), parse_iso(t, str(g))))


def _list_f1(t: str, ans: list, gold: list) -> float:
    if not ans and not gold:
        return 1.0
    if not ans or not gold:
        return 0.0
    used, hit = set(), 0
    for a in ans:
        for j, g in enumerate(gold):
            if j not in used and _match_item(t, a, g):
                used.add(j)
                hit += 1
                break
    if not hit:
        return 0.0
    p, r = hit / len(ans), hit / len(gold)
    return 2 * p * r / (p + r)


def score_field(spec: dict, gold: dict, answer: dict | None) -> float:
    t = spec["type"]
    if not isinstance(answer, dict) or "value" not in answer:
        return 0.0
    a = answer["value"]
    golds = [gold.get("value")] + list(gold.get("alternatives") or [])
    if gold.get("value") is None:
        return float(a is None or a == [])
    if a is None or a == []:
        return 0.0
    best = 0.0
    for g in golds:
        if g is None:
            continue
        if t == "text":
            s = token_f1(str(a), str(g))
        elif t in ("number", "duration"):
            s = float(same_number(_num(a), _num(g), spec.get("decimals")))
        elif t in ("date", "time", "datetime"):
            s = float(same_temporal(t, parse_iso(t, str(a)), parse_iso(t, str(g))))
        elif t == "list":
            s = _list_f1(spec.get("items", "text"), a if isinstance(a, list) else [a], g)
        else:
            s = 0.0
        best = max(best, s)
    return best


def score_rows(rows: list[dict], answers: dict[str, dict]) -> dict:
    """rows: suite/training rows; answers: row id -> {"answers": {...}} (missing = unanswered)."""
    by_source, by_type = defaultdict(list), defaultdict(list)
    null_tp = null_pred = null_gold = 0
    for r in rows:
        got = (answers.get(r["id"]) or {}).get("answers") or {}
        for name, spec in r["request"]["fields"].items():
            g = r["gold"][name]
            a = got.get(name)
            s = score_field(spec, g, a)
            by_source[r.get("source") or r.get("test")].append(s)
            by_type[spec["type"]].append(s)
            pn = isinstance(a, dict) and a.get("value") in (None, [])
            gn = g.get("value") is None
            null_pred += pn
            null_gold += gn
            null_tp += pn and gn
    mean = lambda xs: round(100 * sum(xs) / len(xs), 2) if xs else None
    src = {k: mean(v) for k, v in sorted(by_source.items())}
    return {"sources": src, "types": {k: mean(v) for k, v in sorted(by_type.items())},
            "fields": sum(len(v) for v in by_type.values()),
            "mean": round(sum(v for v in src.values() if v is not None) / max(1, len(src)), 2),
            "null": {"precision": round(null_tp / null_pred, 4) if null_pred else None,
                     "recall": round(null_tp / null_gold, 4) if null_gold else None}}
