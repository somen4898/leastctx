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
)
_FREE_TEXT = frozenset(
    [
        "body",
        "text",
        "notes",
        "note",
        "reason",
        "message",
        "comment",
        "comments",
        "description",
        "query",
        "q",
        "term",
        "search",
        "content",
        "prompt",
        "subject",
        "title",
        "input",
        "tags",
        "keywords",
        "summary",
        "details",
        "bio",
        "about",
        "instructions",
        "explanation",
    ]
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
    for word in ("to", "from"):  # these name a party only as the whole name or last token
        if parts and parts[-1] != word:
            tokens.discard(word)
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

    if tokens & _FREE_TEXT:
        return FieldInfo("free_text", None, "name")

    matched = _name_purpose(tokens)
    fmt = schema.get("format")
    if isinstance(fmt, str) and fmt in _FORMATS:
        purpose, data_type = _FORMATS[fmt]
        if (
            matched is not None
            and matched[0] != purpose
            and not {matched[0], purpose} <= {"recipient", "contact"}
        ):
            return FieldInfo("free_text", None, "name")  # conflicting signals: be conservative
        if fmt in ("date", "date-time", "time"):
            data_type = "date_of_birth" if hint == "date_of_birth" else None
        elif data_type is None:
            data_type = hint
        if tokens & _RECIPIENT:
            purpose = "recipient"
        return FieldInfo(purpose, data_type, "format")

    if matched is not None:
        purpose, data_type = matched
        return FieldInfo(purpose, data_type or hint, "name")
    if hint is not None:
        return FieldInfo("free_text", hint, "name")

    description = str(schema.get("description", "")).strip().lower()
    if description.startswith(("recipient", "the recipient")):
        return FieldInfo(
            "recipient", "email" if "email address" in description else None, "description"
        )
    if description.startswith("email address"):
        return FieldInfo("contact", "email", "description")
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
