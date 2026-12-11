from typing import Any

import pytest

from switchboard.minimizer.fields import FIELD_PURPOSES, classify_field


@pytest.mark.parametrize(
    "name,schema,purpose,dtype",
    [
        ("to", {"type": "string", "format": "email"}, "recipient", "email"),
        ("from_email", {"type": "string"}, "contact", "email"),
        ("shipping_address", {"type": "string"}, "contact", "street_address"),
        ("api_key", {"type": "string"}, "credential", "secret"),
        ("userId", {"type": "string"}, "identifier", None),
        ("ssn", {"type": "string"}, "identifier", "us_ssn"),
        ("after", {"type": "string", "format": "date"}, "date", None),
        ("date_of_birth", {"type": "string", "format": "date"}, "date", "date_of_birth"),
        ("homepage", {"type": "string", "format": "uri"}, "url", None),
        ("query", {"type": "string"}, "free_text", None),
        ("tags", {"type": "string"}, "free_text", None),
        ("x", {"type": "string"}, "free_text", None),
        ("x", {"type": "string", "description": "Recipient email address"}, "recipient", "email"),
        ("mode", {"type": "string", "enum": ["a", "b"]}, "other", None),
        ("ssn", {"type": "integer"}, "other", "us_ssn"),
        ("count", {"type": "integer"}, "other", None),
        ("x", {}, "free_text", None),
        ("adresse_é/ü", {"type": "string"}, "free_text", None),
        ("card", {"type": "string"}, "free_text", "credit_card"),
        ("cardNumber", {"type": "string"}, "free_text", "credit_card"),
        ("card_holder", {"type": "string"}, "free_text", None),
        ("server_ip", {"type": "string"}, "free_text", "ip_address"),
        ("x", {"type": "string", "format": "ipv4"}, "other", "ip_address"),
        ("id", {"type": "string", "format": "uuid"}, "identifier", None),
        ("x", {"type": "string", "description": "email address of the user"}, "contact", "email"),
        ("send_to", {"type": "string"}, "recipient", None),
        ("reply_to", {"type": "string"}, "recipient", None),
        ("text_to_translate", {"type": "string"}, "free_text", None),
        ("message_to_send", {"type": "string"}, "free_text", None),
        ("to_address", {"type": "string"}, "contact", "street_address"),
        ("email_body", {"type": "string"}, "free_text", None),
        ("contact_reason", {"type": "string"}, "free_text", None),
        ("from_date", {"type": "string"}, "date", None),
        ("from", {"type": "string"}, "contact", None),
        ("secret_message", {"type": "string"}, "free_text", None),
        ("password_hint_text", {"type": "string"}, "free_text", None),
        ("email_body", {"type": "string", "format": "email"}, "free_text", None),
        ("user_id", {"type": "string", "format": "email"}, "free_text", None),
        ("term", {"description": "Search term; must not be an email address"}, "free_text", None),
        ("x", {"description": "The recipient of the mail"}, "recipient", None),
        ("x", {"description": "Name of the recipient"}, "free_text", None),
        ("x", {"description": "Must be an email address"}, "free_text", None),
    ],
)
def test_classify(name: str, schema: dict[str, Any], purpose: str, dtype: str | None) -> None:
    info = classify_field(name, schema)
    assert (info.purpose, info.data_type) == (purpose, dtype)


def test_source_recorded() -> None:
    assert classify_field("to", {"format": "email"}).source == "format"
    assert classify_field("api_key", {}).source == "name"
    assert classify_field("x", {"description": "recipient"}).source == "description"
    assert classify_field("x", {}).source == "type"
    assert classify_field("count", {"type": "integer"}).source == "type"


def test_purposes_listed() -> None:
    assert len(FIELD_PURPOSES) == 8
