"""Gold values -> training targets: every way the heads can produce the gold value.

The loss is -log of the total probability of all derivations (NAQANet-style), so a gold value
reachable in several ways (a number written twice, 7 = 10 - 3 and also written as "seven") does not
force one arbitrary choice. Fields with no derivation are left out of the loss and counted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .layout import Encoded
from .parse import (_DUR, format_date, format_datetime, format_time, parse_duration, parse_iso,
                    same_number, same_temporal, temporal_diff, unit_of)

MODES = ("null", "span", "sum", "count", "pick", "diff", "list")
VALID = {
    "text": ("null", "span"),
    "number": ("null", "sum", "count"),
    "duration": ("null", "span", "diff"),
    "date": ("null", "pick"),
    "time": ("null", "pick"),
    "datetime": ("null", "pick"),
    "list": ("null", "list"),
}
PICK_KINDS = {"date": ("date", "datetime"), "time": ("time", "datetime"), "datetime": ("datetime",)}
MAX_SPAN_TOKENS = 64
MAX_COUNT = 20
MAX_OCC = 20
MAX_SUMS = 64


@dataclass
class Target:
    is_null: bool = False
    spans: list[tuple[int, int]] = field(default_factory=list)          # state-relative token spans
    sums: list[dict[int, int]] = field(default_factory=list)            # number mention index -> +1 / -1
    count: int | None = None
    picks: list[int] = field(default_factory=list)                      # temporal mention indices
    diffs: list[tuple[int, int]] = field(default_factory=list)          # (earlier, later) temporal indices
    tags: list[int] | None = None                                       # per state token: 0 O, 1 B, 2 I

    @property
    def learnable(self) -> bool:
        return self.is_null or bool(self.spans or self.sums or self.count is not None or self.picks
                                    or self.diffs or self.tags)


def _occurrences(state: str, value: str) -> list[tuple[int, int]]:
    value = value.strip()
    if not value:
        return []
    out = [(m.start(), m.end()) for m in re.finditer(re.escape(value), state)]
    if not out:
        out = [(m.start(), m.end()) for m in re.finditer(re.escape(value), state, re.I)]
    return out[:MAX_OCC]


def _gold_values(g: dict) -> list:
    vals = [g.get("value")] + list(g.get("alternatives") or [])
    return [v for v in vals if v is not None]


def _text_spans(e: Encoded, state: str, values) -> list[tuple[int, int]]:
    spans = []
    for v in values:
        for s, t in _occurrences(state, str(v)):
            ts, te = e.span_to_toks(s, t)
            if te - ts < MAX_SPAN_TOKENS and (ts, te) not in spans:
                spans.append((ts, te))
    return spans


def _sum_targets(e: Encoded, gold: float, decimals) -> list[dict[int, int]]:
    """Sign assignments of up to 3 number mentions that give gold; the smallest ones only."""
    nums = e.numbers
    vals = [m.value for m in nums]
    ok = lambda v: same_number(v, gold, decimals)
    singles = [{i: 1} for i, v in enumerate(vals) if ok(v)]
    if singles:
        return singles[:MAX_SUMS]
    pairs = []
    by_value: dict[float, list[int]] = {}
    for i, v in enumerate(vals):
        by_value.setdefault(round(v, 4), []).append(i)
    for i, v in enumerate(vals):
        # v + w = gold, v - w = gold
        for w, sign in ((gold - v, 1), (v - gold, -1)):
            for j in by_value.get(round(w, 4), ()):
                if j == i or nums[i].start == nums[j].start or (sign == 1 and j < i):
                    continue
                if ok(v + sign * vals[j]):
                    pairs.append({i: 1, j: sign})
                    if len(pairs) >= MAX_SUMS:
                        return pairs
    if pairs or len(vals) > 40:
        return pairs
    triples = []
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            for k in range(j + 1, len(vals)):
                if len({nums[i].start, nums[j].start, nums[k].start}) < 3:
                    continue
                for si, sj, sk in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
                    if ok(si * vals[i] + sj * vals[j] + sk * vals[k]):
                        triples.append({i: si, j: sj, k: sk})
                        if len(triples) >= MAX_SUMS:
                            return triples
    return triples


def _item_occurrences(e: Encoded, state: str, item, item_type: str) -> list[tuple[int, int]]:
    """Character spans of an item: written number mentions for number items (any reading, since the
    written form rarely equals str(value)), date mentions for date items, else the text itself."""
    if item_type == "number":
        try:
            v = float(item)
        except (TypeError, ValueError):
            return []
        return sorted({(m.start, m.end) for m in e.numbers if same_number(m.value, v)})[:MAX_OCC]
    if item_type == "date":
        gv = parse_iso("date", str(item))
        return sorted({(m.start, m.end) for m in e.temporals
                       if m.kind == "date" and same_temporal("date", m.value, gv)})[:MAX_OCC]
    return _occurrences(state, str(item))


def _list_tags(e: Encoded, state: str, items, item_alts, item_type: str = "text") -> list[int] | None:
    tags = [0] * e.n_state
    found = 0
    for i, it in enumerate(items):
        forms = [it] + list((item_alts or [[]] * len(items))[i] if item_alts and i < len(item_alts) else [])
        occ = []
        for f in forms:
            occ = _item_occurrences(e, state, f, item_type)
            if occ:
                break
        for s, t in occ:
            ts, te = e.span_to_toks(s, t)
            if any(tags[k] for k in range(ts, te + 1)):
                continue
            tags[ts] = 1
            for k in range(ts + 1, te + 1):
                tags[k] = 2
            found += 1
    return tags if found else None


def derive(e: Encoded, request: dict, gold: dict) -> list[Target]:
    state = request.get("state") or ""
    ref = request.get("reference_date")
    out = []
    for name, spec in zip(e.names, e.specs):
        g = gold.get(name) or {}
        t, tg = spec["type"], Target()
        values = _gold_values(g)
        if not values or (t == "list" and not g.get("value")):
            tg.is_null = True
            out.append(tg)
            continue
        if t == "text":
            tg.spans = _text_spans(e, state, values)
        elif t == "number":
            for v in values:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    continue
                tg.sums = _sum_targets(e, v, spec.get("decimals"))
                if v == int(v) and 0 <= v <= MAX_COUNT:
                    tg.count = int(v)
                if tg.sums:
                    break
        elif t == "duration":
            unit = unit_of(spec)
            for v in values:
                v = float(v)
                for m in _DUR.finditer(state):
                    # a written duration ("4 days"), extended over a following unit ("2 hours 30 minutes")
                    s, x = m.start(), m.end()
                    nxt = _DUR.match(state, x + 1) if x + 1 < len(state) else None
                    for end in (x, nxt.end() if nxt else None):
                        if end and same_number(parse_duration(state[s:end], unit), v, spec.get("decimals")):
                            ts, te = e.span_to_toks(s, end)
                            if te - ts < MAX_SPAN_TOKENS:
                                tg.spans.append((ts, te))
                tm = e.temporals
                for i in range(len(tm)):
                    for j in range(len(tm)):
                        if i != j and tm[i].kind == tm[j].kind:
                            d = temporal_diff(tm[i], tm[j], unit)
                            if d is not None and d >= 0 and same_number(d, v, spec.get("decimals") if spec.get("decimals") is not None else 2):
                                tg.diffs.append((i, j))
                tg.diffs = tg.diffs[:MAX_SUMS]
                if tg.spans or tg.diffs:
                    break
        elif t in PICK_KINDS:
            for v in values:
                gv = parse_iso(t, str(v))
                tg.picks = [i for i, m in enumerate(e.temporals)
                            if m.kind in PICK_KINDS[t] and same_temporal(t, m.value, gv)]
                if tg.picks:
                    break
        elif t == "list":
            tg.tags = _list_tags(e, state, g["value"], g.get("item_alternatives"), spec.get("items", "text"))
        out.append(tg)
    return out


def format_pick(t: str, m) -> str:
    return {"date": format_date, "time": format_time, "datetime": format_datetime}[t](m.value)
