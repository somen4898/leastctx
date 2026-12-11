"""Regex detectors for sensitive values in free text, plus value transforms."""

from __future__ import annotations

import re
from dataclasses import dataclass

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
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
    )
]
_EMAIL_RE = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[^\W\d_]{2,}")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_IP_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_PHONE_RE = re.compile(r"(?<![\w+])\+?\d[\d ().-]{5,}\d(?!\w)")
_STREET_RE = re.compile(
    r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way)\b\.?"
)


def _digits(s: str) -> str:
    return "".join(c for c in s if c.isdigit())


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _spans(data_type: SensitiveDataType, text: str) -> list[tuple[int, int]]:
    if data_type == "secret":
        return [m.span() for r in _SECRET_RES for m in r.finditer(text)]
    if data_type == "email":
        return [m.span() for m in _EMAIL_RE.finditer(text)]
    if data_type == "credit_card":
        return [m.span() for m in _CARD_RE.finditer(text) if _luhn(_digits(m.group()))]
    if data_type == "us_ssn":
        return [m.span() for m in _SSN_RE.finditer(text)]
    if data_type == "date_of_birth":
        return [m.span("date") for m in _DOB_RE.finditer(text)]
    if data_type == "ip_address":
        return [m.span() for m in _IP_RE.finditer(text)]
    if data_type == "phone":
        return [m.span() for m in _PHONE_RE.finditer(text) if 7 <= len(_digits(m.group())) <= 15]
    if data_type == "street_address":
        return [m.span() for m in _STREET_RE.finditer(text)]
    return []


def _overlaps(span: tuple[int, int], taken: list[tuple[int, int]]) -> bool:
    return any(span[0] < e and s < span[1] for s, e in taken)


def detect(text: str) -> list[Detection]:
    """Non-overlapping detections sorted by start; earlier types in DETECTED_TYPES win."""
    dob_spans = set(_spans("date_of_birth", text))
    # Bare dates are masked (offsets preserved) so they are never read as part of a phone or
    # card, and never emitted themselves. Secrets scan the original text so a key survives.
    masked = _DATE_RE.sub(
        lambda m: m.group() if m.span() in dob_spans else "\x00" * len(m.group()), text
    )
    taken: list[tuple[int, int]] = []
    found: list[Detection] = []
    for data_type in DETECTED_TYPES:
        source = text if data_type in ("secret", "date_of_birth") else masked
        for span in sorted(set(_spans(data_type, source))):
            if _overlaps(span, taken):
                continue
            taken.append(span)
            found.append(Detection(span[0], span[1], data_type, f"regex:{data_type}"))
    return sorted(found, key=lambda d: d.start)


def full_match(text: str) -> SensitiveDataType | None:
    """The data type if one detection spans all of ``text.strip()``."""
    stripped = text.strip()
    for d in detect(stripped):
        if d.start == 0 and d.end == len(stripped):
            return d.data_type
    return None


def generalize(data_type: str, value: str) -> str | None:
    if data_type == "date_of_birth":
        year = _YEAR_RE.search(value)
        return year.group() if year else None
    if data_type == "email" and "@" in value:
        return value.rsplit("@", 1)[1]
    return None


def truncate(data_type: str, value: str) -> str | None:
    if data_type in ("credit_card", "phone", "us_ssn"):
        digits = _digits(value)
        return digits[-4:] if len(digits) >= 4 else None
    return None
