import itertools

import pytest

from switchboard.core import SENSITIVE_DATA_TYPES
from switchboard.minimizer.detectors import DETECTED_TYPES, detect, full_match, generalize, truncate


def test_contract_fixture_text_detections() -> None:
    text = "Call me on +1 415 555 0134, card 4111 1111 1111 1111."
    ds = detect(text)
    assert [d.data_type for d in ds] == ["phone", "credit_card"]
    assert text[ds[1].start : ds[1].end] == "4111 1111 1111 1111"


def test_dob_detected_plain_dates_ignored() -> None:
    ds = detect("flights for ana.lopez@example.com born 1990-05-12, back 2026-02-01")
    assert [d.data_type for d in ds] == ["email", "date_of_birth"]


def test_dob_span_is_date_only() -> None:
    text = "dob: 1990-05-12"
    (d,) = detect(text)
    assert text[d.start : d.end] == "1990-05-12"


def test_secret_key() -> None:
    assert full_match("sk-live-abcdef0123456789") == "secret"


def test_luhn_rejects_random_16_digits() -> None:
    assert all(d.data_type != "credit_card" for d in detect("1234 5678 9012 3456"))


def test_ssn() -> None:
    assert full_match("123-45-6789") == "us_ssn"
    assert full_match("000-12-3456") != "us_ssn"


def test_ip() -> None:
    assert full_match("192.168.1.20") == "ip_address"


def test_street() -> None:
    assert full_match("221 Baker Street") == "street_address"


def test_iso_date_is_not_phone() -> None:
    assert detect("after 2026-01-15") == []


def test_short_number_is_not_phone() -> None:
    assert detect("order 123456") == []


def test_full_match_requires_whole_value() -> None:
    assert full_match("mail ana@x.io now") is None


@pytest.mark.parametrize(
    "addr",
    ["ana+travel@example.com", "josé@exämple.com", "用户@例子.广告", "a.b-c@sub.example.co.uk"],
)
def test_idn_and_plus_emails(addr: str) -> None:
    assert full_match(addr) == "email"
    assert generalize("email", addr) == addr.split("@", 1)[1]


def test_every_emitted_type_is_core_vocabulary() -> None:
    assert set(DETECTED_TYPES) <= set(SENSITIVE_DATA_TYPES)


def test_non_overlapping_sorted() -> None:
    text = (
        "key sk-live-abcdef0123456789 mail ana@example.com card 4111 1111 1111 1111 "
        "ssn 123-45-6789 born 1990-05-12 ip 10.0.0.1 tel +44 20 7946 0958 at 221 Baker Street "
        "on 2026-01-15"
    )
    ds = detect(text)
    assert [d.data_type for d in ds] == [
        "secret",
        "email",
        "credit_card",
        "us_ssn",
        "date_of_birth",
        "ip_address",
        "phone",
        "street_address",
    ]
    assert all(a.end <= b.start for a, b in itertools.pairwise(ds))
    assert all(d.detector == f"regex:{d.data_type}" for d in ds)


@pytest.mark.parametrize(
    ("dt", "value", "out"),
    [
        ("date_of_birth", "1990-05-12", "1990"),
        ("date_of_birth", "5/12/1990", "1990"),
        ("email", "ana.lopez@example.com", "example.com"),
        ("phone", "+1 415 555 0134", "None"),
    ],
)
def test_generalize(dt: str, value: str, out: str) -> None:
    assert str(generalize(dt, value)) == out


@pytest.mark.parametrize(
    ("dt", "value", "out"),
    [
        ("credit_card", "4111 1111 1111 1111", "1111"),
        ("phone", "+1 415 555 0134", "0134"),
        ("us_ssn", "123-45-6789", "6789"),
        ("email", "a@b.co", "None"),
    ],
)
def test_truncate(dt: str, value: str, out: str) -> None:
    assert str(truncate(dt, value)) == out


def test_transform_outputs_not_redetected() -> None:
    for dt, v in [("date_of_birth", "1990-05-12"), ("email", "ana@example.com")]:
        assert detect(generalize(dt, v) or "") == []
    for dt, v in [
        ("credit_card", "4111111111111111"),
        ("phone", "+14155550134"),
        ("us_ssn", "123-45-6789"),
    ]:
        assert detect(truncate(dt, v) or "") == []


def test_phone_followed_by_date_is_still_detected() -> None:
    text = "call 555 1234 2026-01-15"
    (d,) = detect(text)
    assert d.data_type == "phone"
    assert text[d.start : d.end] == "555 1234"


def test_card_followed_by_date_is_still_detected() -> None:
    ds = detect("card 4111 1111 1111 1111 2026-01-15")
    assert [d.data_type for d in ds] == ["credit_card"]
