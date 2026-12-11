"""Infer a field's purpose and sensitive data type from its name and JSON Schema."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, get_args

from switchboard.core import SensitiveDataType
from switchboard.minimizer.detectors import luhn

FieldPurpose = Literal[
    "recipient", "contact", "credential", "identifier", "date", "url", "free_text", "other"
]
FIELD_PURPOSES: tuple[FieldPurpose, ...] = get_args(FieldPurpose)


@dataclass(frozen=True)
class FieldInfo:
    purpose: FieldPurpose
    data_type: SensitiveDataType | None
    source: str  # "format", "name", "description" or "type"


_CREDENTIAL = frozenset(
    [
        "password",
        "passwd",
        "pwd",
        "token",
        "secret",
        "apikey",
        "auth",
        "authorization",
        "credential",
        "credentials",
    ]
)
_PURPOSE_SETS: tuple[tuple[FieldPurpose, frozenset[str]], ...] = (
    (
        "recipient",
        frozenset(
            [
                "to",
                "cc",
                "bcc",
                "recipient",
                "recipients",
                "attendee",
                "attendees",
                "invitee",
                "invitees",
            ]
        ),
    ),
    (
        "contact",
        frozenset(
            [
                "email",
                "emails",
                "phone",
                "mobile",
                "tel",
                "telephone",
                "sender",
                "from",
                "contact",
                "address",
                "street",
            ]
        ),
    ),
    ("identifier", frozenset(["id", "ids", "uuid", "guid", "ssn"])),
    (
        "date",
        frozenset(
            [
                "date",
                "dob",
                "birthday",
                "birthdate",
                "since",
                "after",
                "before",
                "until",
                "deadline",
            ]
        ),
    ),
    ("url", frozenset(["url", "uri", "link", "href"])),
    (
        "free_text",
        frozenset(
            [
                "query",
                "q",
                "text",
                "body",
                "message",
                "content",
                "prompt",
                "comment",
                "comments",
                "note",
                "notes",
                "description",
                "subject",
                "title",
                "search",
                "input",
                "tags",
                "keywords",
            ]
        ),
    ),
)
_RECIPIENT = _PURPOSE_SETS[0][1]
_DOB = frozenset({"dob", "birthday", "birthdate"})
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SEPARATORS = re.compile(r"[_\-. ]+")

_FORMATS: dict[str, tuple[FieldPurpose, SensitiveDataType | None]] = {
    "email": ("contact", "email"),
    "idn-email": ("contact", "email"),
    "date": ("date", None),
    "date-time": ("date", None),
    "time": ("date", None),
    "uri": ("url", None),
    "url": ("url", None),
    "iri": ("url", None),
    "uri-reference": ("url", None),
    "uuid": ("identifier", None),
    "ipv4": ("other", "ip_address"),
    "ipv6": ("other", "ip_address"),
}


def _tokens(name: str) -> set[str]:
    parts = [p.lower() for p in _SEPARATORS.split(_CAMEL.sub("_", name)) if p]
    tokens = set(parts)
    if parts and parts[-1] != "to":  # "to" names a recipient only as the whole name or last token
        tokens.discard("to")
    return tokens


def _name_purpose(tokens: set[str]) -> tuple[FieldPurpose, SensitiveDataType | None] | None:
    if tokens & _CREDENTIAL or {"api", "key"} <= tokens:
        return "credential", "secret"
    for purpose, words in _PURPOSE_SETS:
        if tokens & words:
            return purpose, None
    return None


def _type_hint(tokens: set[str]) -> SensitiveDataType | None:
    if tokens & {"email", "emails"}:
        return "email"
    if tokens & {"phone", "mobile", "tel", "telephone"}:
        return "phone"
    if tokens & _DOB or {"birth", "date"} <= tokens:
        return "date_of_birth"
    if "ssn" in tokens:
        return "us_ssn"
    if "card" in tokens and (tokens & {"number", "num", "no"} or tokens == {"card"}):
        return "credit_card"
    if "ip" in tokens:
        return "ip_address"
    if tokens & {"address", "street"}:
        return "street_address"
    return None


def _is_string(schema: Mapping[str, Any]) -> bool:
    if "enum" in schema or "const" in schema:
        return False
    declared = schema.get("type")
    if declared is None:
        return True
    kinds = declared if isinstance(declared, list) else [declared]
    return all(k in ("string", "null") for k in kinds)


def classify_field(name: str, schema: Mapping[str, Any]) -> FieldInfo:
    tokens = _tokens(name)
    hint = _type_hint(tokens)
    if not _is_string(schema):
        return FieldInfo("other", hint, "type")

    fmt = schema.get("format")
    if isinstance(fmt, str) and fmt in _FORMATS:
        purpose, data_type = _FORMATS[fmt]
        if fmt in ("date", "date-time", "time"):
            data_type = "date_of_birth" if hint == "date_of_birth" else None
        elif data_type is None:
            data_type = hint
        if tokens & _RECIPIENT:
            purpose = "recipient"
        return FieldInfo(purpose, data_type, "format")

    matched = _name_purpose(tokens)
    if matched is not None:
        purpose, data_type = matched
        return FieldInfo(purpose, data_type or hint, "name")
    if hint is not None:
        return FieldInfo("free_text", hint, "name")

    description = str(schema.get("description", "")).lower()
    is_recipient = "recipient" in description
    has_email = "email address" in description
    if is_recipient or has_email:
        return FieldInfo(
            "recipient" if is_recipient else "contact",
            "email" if has_email else None,
            "description",
        )
    return FieldInfo("free_text", None, "type")


def number_hint(data_type: SensitiveDataType | None, value: Any) -> SensitiveDataType | None:
    """A name-derived hint survives on a number only if the number has that type's shape."""
    if data_type is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    digits = "".join(c for c in str(value) if c.isdigit())
    if data_type == "us_ssn":
        plausible = len(digits) == 9
    elif data_type == "phone":
        plausible = 7 <= len(digits) <= 15
    elif data_type == "credit_card":
        plausible = 13 <= len(digits) <= 19 and luhn(digits)
    else:
        plausible = False
    return data_type if plausible else None
