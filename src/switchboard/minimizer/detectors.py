"""Regex detectors for sensitive values in free text, plus value transforms.

Detection runs on a normalised view of the text (format characters dropped, NFKC, one round
of percent-decoding) and spans are mapped back to the original string.

Phones need a phone-like cue: a leading ``+``, a parenthesised area code, separated digit
groups, or a keyword such as "call" or "tel". Bare unformatted digit runs are NOT phones
(a 13-19 digit run that passes Luhn is still a card). The one fail-safe: a run of 13 or more
digits that has separators and matches no other shape is emitted as a phone.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate

from switchboard.core import SensitiveDataType

DETECTED_TYPES: tuple[SensitiveDataType, ...] = (
    "secret",
    "email",
    "credit_card",
    "us_ssn",
    "date_of_birth",
    "ip_address",
    "phone",
    "street_address",
)


@dataclass(frozen=True)
class Detection:
    start: int
    end: int
    data_type: SensitiveDataType
    detector: str


_DATE = (
    r"(?:\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b"
    r"|\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b)"
)
_DATE_RE = re.compile(_DATE)
_DOB_RE = re.compile(
    r"\b(?:born(?: on)?|date of birth|dob|birthday|birthdate)\W{0,3}(?P<date>" + _DATE + ")",
    re.IGNORECASE,
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_DATETIME_RE = re.compile(
    r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
    r"T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
)
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")

_SECRET_RES = [
    re.compile(p)
    for p in (
        r"\bsk-[A-Za-z0-9_-]{16,}",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"\bgh[pousr]_[A-Za-z0-9]{36}\b",
        r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
        r"\bAIza[0-9A-Za-z_-]{35}\b",
        r"\beyJ[\w-]+\.[\w-]+\.[\w-]+",
        r"-----BEGIN [A-Z ]{0,20}PRIVATE KEY-----"
        r"[A-Za-z0-9+/=\s]*-----END [A-Z ]{0,20}PRIVATE KEY-----",
    )
]
_EMAIL_RE = re.compile(r"(?<![\w.%+-])[\w.%+-]{1,64}@[\w-]+(?:\.[\w-]+)*\.[^\W\d_]{2,}")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_IP_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_DIGIT_RE = re.compile(r"\d")
_PHONE_SHAPE_RES = (
    re.compile(r"(?<![\w+])\+\d(?:[ .-]?(?:\d|\(\d{1,4}\)))*"),
    re.compile(r"\(\d{2,4}\)\s?\d{3,4}[ .-]?\d{3,4}(?!\d)"),
    re.compile(
        r"(?<!\d)(?=\d)(?:\d{2,4}[.-]\d{3,4}[.-]\d{3,4}|\d{3} \d{3} \d{4}|\d{3}[ .-]\d{4})(?!\d)"
    ),
)
_PHONE_CUE_RE = re.compile(
    r"\b(?:phone|tel|mobile|cell|call|sms|whatsapp|fax)\b[^\w+(]{0,3}(?P<num>\+?[\d ().-]{6,}\d)",
    re.IGNORECASE,
)
_PHONE_RUN_RE = re.compile(r"(?<![\w+])\+?\d[\d ().-]{5,}\d(?!\w)")
_STREET_RE = re.compile(
    r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way)\b\.?"
)


def _digits(s: str) -> str:
    return "".join(c for c in s if c.isdigit())


def luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


_PHONE_DIGITS = (7, 15)
_CARD_DIGITS = (13, 19)
_FAILSAFE_DIGITS = 13


def _rescan(
    text: str, start: int, end: int, bounds: tuple[int, int], check_luhn: bool
) -> list[tuple[int, int]]:
    """Valid sub-windows of a failed candidate, starting at digit groups, longest first."""
    lo, hi = bounds
    groups = [m.span() for m in re.finditer(r"\d+", text[start:end])]
    groups = [(start + a, start + b) for a, b in groups]
    found: list[tuple[int, int]] = []
    i = 0
    while i < len(groups):
        total = 0
        reach: list[tuple[int, int]] = []  # (group index, digits) for windows within hi
        for j in range(i, len(groups)):
            total += groups[j][1] - groups[j][0]
            if total > hi:
                break
            reach.append((j, total))
        hit = None
        for j, n in reversed(reach):
            if n >= lo and (not check_luhn or luhn(_digits(text[groups[i][0] : groups[j][1]]))):
                hit = j
                break
        if hit is None:
            i += 1
        else:
            found.append((groups[i][0], groups[hit][1]))
            i = hit + 1
    return found


def _candidates(
    regex: re.Pattern[str], text: str, bounds: tuple[int, int], check_luhn: bool
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for m in regex.finditer(text):
        digits = _digits(m.group())
        if bounds[0] <= len(digits) <= bounds[1] and (not check_luhn or luhn(digits)):
            spans.append(m.span())
            continue
        spans.extend(_rescan(text, m.start(), m.end(), bounds, check_luhn))
    return spans


def _phone_spans(text: str) -> list[tuple[int, int]]:
    if _DIGIT_RE.search(text) is None:
        return []
    lo, hi = _PHONE_DIGITS
    found: list[tuple[int, int]] = []
    for regex in _PHONE_SHAPE_RES:
        for m in regex.finditer(text):
            if lo <= len(_digits(m.group())) <= hi:
                found.append(m.span())
    for m in _PHONE_CUE_RE.finditer(text):
        start, end = m.span("num")
        while text[start] == " ":
            start += 1
        if lo <= len(_digits(text[start:end])) <= hi:
            found.append((start, end))
    shapes = sorted(set(found))
    starts = [a for a, _ in shapes]
    reach = list(accumulate((b for _, b in shapes), max))  # furthest end among spans[:i]
    for m in _PHONE_RUN_RE.finditer(text):
        run = m.group()
        if len(_digits(run)) >= _FAILSAFE_DIGITS and any(c in " ().-" for c in run):
            i = bisect_right(starts, m.start())
            inside = i < len(starts) and starts[i] < m.end()
            if not inside and not (i and reach[i - 1] > m.start()):
                found.append(m.span())
    return found


def _spans(data_type: SensitiveDataType, text: str) -> list[tuple[int, int]]:
    if data_type == "secret":
        return [m.span() for r in _SECRET_RES for m in r.finditer(text)]
    if data_type == "email":
        return [m.span() for m in _EMAIL_RE.finditer(text)]
    if data_type == "credit_card":
        return _candidates(_CARD_RE, text, _CARD_DIGITS, check_luhn=True)
    if data_type == "us_ssn":
        return [m.span() for m in _SSN_RE.finditer(text)]
    if data_type == "date_of_birth":
        return [m.span("date") for m in _DOB_RE.finditer(text)]
    if data_type == "ip_address":
        return [m.span() for m in _IP_RE.finditer(text)]
    if data_type == "phone":
        return _phone_spans(text)
    if data_type == "street_address":
        return [m.span() for m in _STREET_RE.finditer(text)]
    return []


def _overlaps(span: tuple[int, int], starts: list[int], ends: list[int]) -> bool:
    """``starts``/``ends`` hold the accepted (disjoint) spans in start order."""
    i = bisect_right(starts, span[0])
    return (i > 0 and ends[i - 1] > span[0]) or (i < len(starts) and starts[i] < span[1])


_SPECIAL_RE = re.compile(r"[^\x00-\x7f]|%[0-9A-Fa-f]{2}")


def _normalise(text: str) -> tuple[str, list[int], list[int]]:
    """Normalised text plus, per normalised char, the original [start, end) it came from.

    Drops format (Cf) characters, applies NFKC per character and percent-decodes ``%XX`` once
    when it yields an ASCII char.
    """
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    pos = 0
    for m in _SPECIAL_RE.finditer(text):
        a, b = m.span()
        if a > pos:  # plain ASCII stretch: identity mapping
            out.append(text[pos:a])
            starts.extend(range(pos, a))
            ends.extend(range(pos + 1, a + 1))
        pos = b
        ch = m.group()
        if ch[0] == "%":
            code = int(ch[1:], 16)
            if code < 0x80:
                out.append(chr(code))
                starts.append(a)
                ends.append(b)
            else:  # not decodable: the percent sign stays literal, the hex digits follow
                out.append(ch)
                starts.extend(range(a, b))
                ends.extend(range(a + 1, b + 1))
        elif unicodedata.category(ch) != "Cf":
            for c in unicodedata.normalize("NFKC", ch):
                out.append(c)
                starts.append(a)
                ends.append(b)
    if pos < len(text):
        out.append(text[pos:])
        starts.extend(range(pos, len(text)))
        ends.extend(range(pos + 1, len(text) + 1))
    return "".join(out), starts, ends


_PERCENT_RE = re.compile(r"%[0-9A-Fa-f]{2}")


def _unchanged(text: str) -> bool:
    """True when normalisation would leave ``text`` as is (checks distinct chars only)."""
    if text.isascii() and "%" not in text:
        return True
    if _PERCENT_RE.search(text):
        return False
    return all(
        ch < "\x80"
        or (unicodedata.category(ch) != "Cf" and unicodedata.normalize("NFKC", ch) == ch)
        for ch in set(text)
    )


def _clean(text: str) -> str:
    return text if _unchanged(text) else _normalise(text)[0]


def detect(text: str) -> list[Detection]:
    """Detections on the normalised text, as non-overlapping spans of the ORIGINAL ``text``."""
    if _unchanged(text):
        return _detect(text)
    clean, starts, ends = _normalise(text)
    found: list[Detection] = []
    last = 0
    for d in _detect(clean):
        a, b = starts[d.start], ends[d.end - 1]
        if a >= last:  # a char that NFKC expanded can straddle two detections
            found.append(Detection(a, b, d.data_type, d.detector))
            last = b
    return found


def _detect(text: str) -> list[Detection]:
    """Non-overlapping detections sorted by start; earlier types in DETECTED_TYPES win."""
    dob_spans = set(_spans("date_of_birth", text))
    # Bare dates are masked (offsets preserved) so they are never read as part of a phone or
    # card, and never emitted themselves. Secrets scan the original text so a key survives.
    masked = text
    # UUIDs and ISO date-times are identifiers, not phone numbers or cards.
    for shape in (_UUID_RE, _DATETIME_RE):
        masked = shape.sub(lambda m: "\x00" * len(m.group()), masked)
    masked = _DATE_RE.sub(
        lambda m: m.group() if m.span() in dob_spans else "\x00" * len(m.group()), masked
    )
    starts: list[int] = []
    ends: list[int] = []
    found: list[Detection] = []
    for data_type in DETECTED_TYPES:
        source = text if data_type in ("secret", "date_of_birth") else masked
        accepted: list[tuple[int, int]] = []
        for span in sorted(set(_spans(data_type, source))):
            if _overlaps(span, starts, ends):
                continue
            i = bisect_right(starts, span[0])
            starts.insert(i, span[0])
            ends.insert(i, span[1])
            accepted.append(span)
            found.append(Detection(span[0], span[1], data_type, f"regex:{data_type}"))
        if accepted:  # later types must not build candidates across what is already claimed
            chars = list(masked)
            for a, b in accepted:
                chars[a:b] = "\x00" * (b - a)
            masked = "".join(chars)
    return sorted(found, key=lambda d: d.start)


def full_match(text: str) -> SensitiveDataType | None:
    """The data type if one detection spans all of ``text.strip()``."""
    stripped = text.strip()
    for d in detect(stripped):
        if d.start == 0 and d.end == len(stripped):
            return d.data_type
    return None


def generalize(data_type: str, value: str) -> str | None:
    value = _clean(value)
    if data_type == "date_of_birth":
        year = _YEAR_RE.search(value)
        return year.group() if year else None
    if data_type == "email" and "@" in value:
        return value.rsplit("@", 1)[1]
    return None


def truncate(data_type: str, value: str) -> str | None:
    value = _clean(value)
    if data_type in ("credit_card", "phone", "us_ssn"):
        digits = _digits(value)
        return digits[-4:] if len(digits) >= 4 else None
    return None
