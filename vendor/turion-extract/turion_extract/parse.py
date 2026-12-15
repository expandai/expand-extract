"""Deterministic parsing shared by training and inference.

The model never writes characters: it points at spans and at mentions that these parsers find,
and plain code turns them into values. So every answer is well formed, and training targets are
built with exactly the code that decodes predictions.

- `find_numbers(state)`: every number in the text, with all plausible readings of ambiguous forms
  ("60.000" is 60 or 60,000; "(1,234)" may be negative).
- `find_temporals(state, reference_date)`: dates, times and date-times, including relative dates
  ("tomorrow", "next Friday") when a reference date is known.
- `parse_value(type, text, spec, reference_date)`: a span's value for a field type.
- `format_*` / `same_*`: the index's value forms and comparisons.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass

# --------------------------------------------------------------------------- numbers
WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
_NUM = re.compile(
    r"(?<![\w.,])(\(?[-−]?)"                      # sign or an opening accounting parenthesis
    r"((?:\d{1,3}(?:[,.']\d{3})+(?:[.,]\d+)?)|\d+(?:[.,]\d+)?)"
    r"(\)?%?)(?![\w])")
_WORD = re.compile(r"\b(" + "|".join(sorted(WORDS, key=len, reverse=True)) + r")\b", re.I)


@dataclass(frozen=True)
class Mention:
    start: int            # character offsets into the state
    end: int
    value: object         # float for numbers; date / time / datetime for temporals
    kind: str = "number"  # number | date | time | datetime
    variant: int = 0      # 0 = the preferred reading, 1+ = other readings of the same text


def _readings(body: str) -> list[float]:
    """All plausible values of a digit string with separators, preferred first."""
    if re.fullmatch(r"\d+", body):
        return [float(body)]
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", body):        # 1,234 or 1,234.56
        us = float(body.replace(",", ""))
        if body.count(",") == 1 and "." not in body:           # 1,500: thousands, or a decimal comma
            return [us, float(body.replace(",", "."))]
        return [us]
    if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", body):        # 1.234 or 1.234,56
        eu = float(body.replace(".", "").replace(",", "."))
        if body.count(".") == 1 and "," not in body:           # 60.000: a decimal point, or thousands
            # ".000" is nearly always a thousands separator (rupiah receipts); "1.500" stays ambiguous
            return [eu, float(body)] if body.endswith(".000") else [float(body), eu]
        return [eu]
    if re.fullmatch(r"\d{1,3}('\d{3})+(\.\d+)?", body):        # 1'234.50
        return [float(body.replace("'", ""))]
    if re.fullmatch(r"\d+\.\d+", body):
        return [float(body)]
    if re.fullmatch(r"\d+,\d+", body):                         # 12,5 (decimal comma)
        return [float(body.replace(",", "."))]
    try:
        return [float(body.replace(",", "").replace("'", ""))]
    except ValueError:
        return []


def find_numbers(state: str) -> list[Mention]:
    out: list[Mention] = []
    for m in _NUM.finditer(state):
        pre, body, post = m.group(1), m.group(2), m.group(3)
        neg = "-" in pre or "−" in pre
        paren = pre.startswith("(") and post.startswith(")")
        start = m.start(2) - (1 if neg else 0)
        end = m.end(2) + (1 if post.endswith("%") else 0)
        vals = _readings(body)
        variants: list[float] = []
        for v in vals:
            v = -v if neg else v
            variants.append(v)
            if paren:
                variants.append(-v)
        seen = set()
        for i, v in enumerate(x for x in variants if not (x in seen or seen.add(x))):
            out.append(Mention(start, end, v, "number", i))
    for m in _WORD.finditer(state):
        out.append(Mention(m.start(), m.end(), float(WORDS[m.group(1).lower()]), "number", 0))
    out.sort(key=lambda x: (x.start, x.variant))
    return out


def parse_number(text: str) -> float | None:
    ms = find_numbers(text)
    return ms[0].value if ms else None


def same_number(a, b, decimals: int | None = None) -> bool:
    if a is None or b is None:
        return False
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if decimals is not None:
        return abs(a - b) <= 0.5 * 10 ** -int(decimals) + 1e-9
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


def format_number(v: float, spec: dict) -> float | int:
    d = spec.get("decimals")
    if spec.get("integer") or d == 0:
        return int(round(v))
    if d is not None:
        return round(v, int(d))
    r = round(v, 6)
    return int(r) if r == int(r) and abs(r) < 1e15 else r


# --------------------------------------------------------------------------- dates and times
MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}
for _k, _v in list(MONTHS.items()):
    MONTHS[_k[:3]] = _v
MONTHS["sept"] = 9
DAYS = {d: i for i, d in enumerate("monday tuesday wednesday thursday friday saturday sunday".split())}
for _k, _v in list(DAYS.items()):
    DAYS[_k[:3]] = _v
_MON = r"(?P<mon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
_WD = r"(?:(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(?:day|nesday|rsday|urday|sday)?\.?,?\s+)?"
_YEAR = r"(?P<year>\d{4})"
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
DATE_PATTERNS = [
    re.compile(r"\b(?P<year>\d{4})-(?P<m>\d{1,2})-(?P<day>\d{1,2})\b"),
    re.compile(r"\b" + _WD + _DAY + r"\s+(?:of\s+)?" + _MON + r"(?:,?\s+" + _YEAR + r")?\b", re.I),
    re.compile(r"\b" + _WD + _MON + r"\s+" + _DAY + r"(?:,?\s+" + _YEAR + r")?\b", re.I),
    re.compile(r"\b(?P<a>\d{1,2})[/.](?P<b>\d{1,2})[/.](?P<year>\d{4}|\d{2})\b"),
]
_TIME = re.compile(
    r"\b(?P<h>\d{1,2})(?::(?P<mi>\d{2})(?::(?P<s>\d{2}))?)?\s*(?P<ap>a\.?m\.?|p\.?m\.?)?(?![\w:])", re.I)
_REL = re.compile(
    r"\b(?P<w>today|tonight|tomorrow|yesterday|(?:next|this|last|coming)\s+(?P<wd>monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"|in\s+(?P<n>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?P<u>days?|weeks?)"
    r"|(?P<n2>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?P<u2>days?|weeks?)\s+(?P<dir>ago|from\s+now|later))\b", re.I)


def _year(y: str | None, ref: dt.date | None) -> int | None:
    if y is None:
        return ref.year if ref else None
    y = int(y)
    return y + (2000 if y < 70 else 1900) if y < 100 else y


def _mk_date(y, m, d):
    try:
        return dt.date(int(y), int(m), int(d))
    except (TypeError, ValueError):
        return None


def _ref(reference_date) -> dt.date | None:
    if isinstance(reference_date, dt.date):
        return reference_date
    if isinstance(reference_date, str) and reference_date:
        try:
            return dt.date.fromisoformat(reference_date[:10])
        except ValueError:
            return None
    return None


def _num_word(s: str) -> int:
    return int(s) if s.isdigit() else WORDS[s.lower()]


def _dates(state: str, ref: dt.date | None) -> list[Mention]:
    out = []
    for pi, pat in enumerate(DATE_PATTERNS):
        for m in pat.finditer(state):
            g = m.groupdict()
            cands = []
            if pi == 0:
                cands = [_mk_date(g["year"], g["m"], g["day"])]
            elif pi in (1, 2):
                cands = [_mk_date(_year(g.get("year"), ref), MONTHS[g["mon"].lower().rstrip(".")[:3]], g["day"])]
            else:
                y = _year(g["year"], ref)
                a, b = int(g["a"]), int(g["b"])
                # day-first and month-first readings; the preferred one is the only valid one, else day-first
                cands = [_mk_date(y, b, a), _mk_date(y, a, b)] if a != b else [_mk_date(y, a, b)]
            seen = set()
            for i, d in enumerate(x for x in cands if x and not (x in seen or seen.add(x))):
                out.append(Mention(m.start(), m.end(), d, "date", i))
    if ref:
        for m in _REL.finditer(state):
            w = m.group("w").lower()
            d = None
            if w == "today" or w == "tonight":
                d = ref
            elif w == "tomorrow":
                d = ref + dt.timedelta(days=1)
            elif w == "yesterday":
                d = ref - dt.timedelta(days=1)
            elif m.group("wd"):
                target = DAYS[m.group("wd").lower()]
                delta = (target - ref.weekday()) % 7
                if w.startswith("last"):
                    delta = -((ref.weekday() - target) % 7 or 7)
                elif w.startswith("next") or w.startswith("coming"):
                    delta = delta or 7
                d = ref + dt.timedelta(days=delta)
            elif m.group("n"):
                k = _num_word(m.group("n")) * (7 if m.group("u").lower().startswith("week") else 1)
                d = ref + dt.timedelta(days=k)
            elif m.group("n2"):
                k = _num_word(m.group("n2")) * (7 if m.group("u2").lower().startswith("week") else 1)
                d = ref + dt.timedelta(days=-k if m.group("dir").lower() == "ago" else k)
            if d:
                out.append(Mention(m.start(), m.end(), d, "date", 0))
    return out


def _times(state: str) -> list[Mention]:
    out = []
    for m in _TIME.finditer(state):
        h, mi, s, ap = m.group("h"), m.group("mi"), m.group("s"), m.group("ap")
        if mi is None and ap is None:
            continue                                    # a bare number is not a time
        h = int(h)
        if ap:
            ap = ap.lower().replace(".", "")
            if not 1 <= h <= 12:
                continue
            h = (h % 12) + (12 if ap == "pm" else 0)
        if h > 23 or (mi and int(mi) > 59) or (s and int(s) > 59):
            continue
        # skip the time-looking parts of ISO dates and decimal numbers ("2026-10-03", "12.30")
        before = state[max(0, m.start() - 1):m.start()]
        if before in "-/." and before:
            continue
        t = dt.time(h, int(mi or 0), int(s or 0))
        out.append(Mention(m.start(), m.end(), t, "time", 0 if not s else 0))
    return out


def find_temporals(state: str, reference_date=None) -> list[Mention]:
    ref = _ref(reference_date)
    dates, times = _dates(state, ref), _times(state)
    out = dates + times
    # a date followed closely by a time (", at", " at ", "T", " ") is also one date-time mention
    for d in dates:
        if d.variant:
            continue
        for t in times:
            gap = state[d.end:t.start]
            if 0 <= t.start - d.end <= 6 and re.fullmatch(r"(?:,?\s*(?:at|@)?\s*|T)", gap, re.I):
                out.append(Mention(d.start, t.end, dt.datetime.combine(d.value, t.value), "datetime", 0))
    # ISO date-times written with T or a space
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})[T ](\d{1,2}):(\d{2})(?::(\d{2}))?", state):
        try:
            v = dt.datetime(*(int(x) for x in m.groups(default="0")))
        except ValueError:
            continue
        if not any(x.kind == "datetime" and x.start == m.start() for x in out):
            out.append(Mention(m.start(), m.end(), v, "datetime", 0))
    out.sort(key=lambda x: (x.start, -x.end, x.variant))
    return out


def format_date(v) -> str:
    return v.isoformat() if isinstance(v, dt.date) and not isinstance(v, dt.datetime) else v.date().isoformat()


def format_time(v) -> str:
    t = v.time() if isinstance(v, dt.datetime) else v
    return t.strftime("%H:%M:%S") if t.second else t.strftime("%H:%M")


def format_datetime(v) -> str:
    return v.strftime("%Y-%m-%dT%H:%M:%S") if v.second else v.strftime("%Y-%m-%dT%H:%M")


def parse_iso(type_: str, s: str):
    """A gold value string -> date / time / datetime (None if malformed)."""
    try:
        if type_ == "date":
            return dt.date.fromisoformat(s)
        if type_ == "time":
            return dt.time.fromisoformat(s)
        if type_ == "datetime":
            return dt.datetime.fromisoformat(s.replace("Z", "")[:19]).replace(tzinfo=None)
    except (TypeError, ValueError):
        return None
    return None


def same_temporal(type_: str, a, b) -> bool:
    if a is None or b is None:
        return False
    if type_ == "date":
        a = a.date() if isinstance(a, dt.datetime) else a
        b = b.date() if isinstance(b, dt.datetime) else b
        return a == b
    if type_ == "time":
        a = a.time() if isinstance(a, dt.datetime) else a
        b = b.time() if isinstance(b, dt.datetime) else b
        return (a.hour, a.minute) == (b.hour, b.minute) and (not b.second or a.second == b.second)
    if type_ == "datetime":
        return isinstance(a, dt.datetime) and isinstance(b, dt.datetime) and a.replace(second=0) == b.replace(second=0) \
            and (not b.second or a.second == b.second)
    return False


# --------------------------------------------------------------------------- durations
UNIT_SECONDS = {"seconds": 1, "minutes": 60, "hours": 3600, "days": 86400, "weeks": 604800,
                "months": 2629800, "years": 31557600}
_UNIT_WORDS = {"s": "seconds", "sec": "seconds", "secs": "seconds", "second": "seconds", "seconds": "seconds",
               "m": "minutes", "min": "minutes", "mins": "minutes", "minute": "minutes", "minutes": "minutes",
               "h": "hours", "hr": "hours", "hrs": "hours", "hour": "hours", "hours": "hours",
               "d": "days", "day": "days", "days": "days", "w": "weeks", "wk": "weeks", "wks": "weeks",
               "week": "weeks", "weeks": "weeks", "month": "months", "months": "months",
               "y": "years", "yr": "years", "yrs": "years", "year": "years", "years": "years"}
_DUR = re.compile(r"(\d+(?:\.\d+)?|" + "|".join(WORDS) + r")\s*(" + "|".join(sorted(_UNIT_WORDS, key=len, reverse=True)) + r")\b", re.I)


def unit_of(spec: dict) -> str:
    u = (spec.get("unit") or "seconds").lower()
    return _UNIT_WORDS.get(u, u if u in UNIT_SECONDS else "seconds")


def parse_duration(text: str, unit: str) -> float | None:
    """'2 hours 30 minutes' -> 2.5 in hours; None if no duration is written."""
    total, found = 0.0, False
    for m in _DUR.finditer(text):
        n = m.group(1)
        n = float(n) if n[0].isdigit() else float(WORDS[n.lower()])
        total += n * UNIT_SECONDS[_UNIT_WORDS[m.group(2).lower()]]
        found = True
    return total / UNIT_SECONDS[unit] if found else None


def temporal_diff(a: Mention, b: Mention, unit: str) -> float | None:
    """b - a in `unit`; dates count whole days, times wrap past midnight."""
    va, vb = a.value, b.value
    if isinstance(va, dt.datetime) and isinstance(vb, dt.datetime):
        sec = (vb - va).total_seconds()
    elif isinstance(va, dt.date) and isinstance(vb, dt.date) and not isinstance(va, dt.datetime) and not isinstance(vb, dt.datetime):
        sec = (vb - va).days * 86400.0
    elif isinstance(va, dt.time) and isinstance(vb, dt.time):
        sec = (dt.datetime.combine(dt.date(2000, 1, 1), vb) - dt.datetime.combine(dt.date(2000, 1, 1), va)).total_seconds()
        if sec < 0:
            sec += 86400
    else:
        return None
    return sec / UNIT_SECONDS[unit]


# --------------------------------------------------------------------------- a span's value
def parse_value(type_: str, text: str, spec: dict, reference_date=None):
    """The value of a pointed span for a field type, in the index's value form, or None."""
    text = text.strip()
    if not text:
        return None
    if type_ == "text":
        return text
    if type_ == "number":
        v = parse_number(text)
        return None if v is None else format_number(v, spec)
    if type_ == "duration":
        v = parse_duration(text, unit_of(spec))
        if v is None:
            v = parse_number(text)
        return None if v is None else format_number(v, spec)
    if type_ in ("date", "time", "datetime"):
        ms = [m for m in find_temporals(text, reference_date) if m.variant == 0]
        want = {"date": ("date", "datetime"), "time": ("time", "datetime"), "datetime": ("datetime",)}[type_]
        ms = [m for m in ms if m.kind in want]
        if not ms:
            return None
        m = max(ms, key=lambda x: x.end - x.start)
        return {"date": format_date, "time": format_time, "datetime": format_datetime}[type_](m.value)
    return None


def is_finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)
