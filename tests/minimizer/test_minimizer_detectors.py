import itertools
import time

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


def _types(text: str) -> list[str]:
    return [d.data_type for d in detect(text)]


def _left_over(text: str) -> str:
    out = text
    for d in sorted(detect(text), key=lambda d: -d.start):
        out = out[: d.start] + out[d.end :]
    return out


@pytest.mark.parametrize(
    "text", ["card 4111 1111 1111 1111 123 thanks", "card 4111111111111111 12/28"]
)
def test_card_followed_by_digits_is_found(text: str) -> None:
    assert "credit_card" in _types(text)
    assert "4111" not in _left_over(text)


def test_two_phones_in_one_run_are_both_found() -> None:
    text = "call 415 555 0134 415 555 0199"
    assert _types(text) and set(_types(text)) == {"phone"}
    assert not any(c.isdigit() for c in _left_over(text))


def test_long_digit_run_failing_every_filter_is_phone() -> None:
    text = "ref 1234 5678 9012 3456 7890 end"
    (d,) = detect(text)
    assert d.data_type == "phone"
    assert text[d.start : d.end] == "1234 5678 9012 3456 7890"


def test_email_scan_is_linear() -> None:
    for blob in ("a1B2" * 12_500, "7" * 50_000, "a." * 25_000):
        start = time.perf_counter()
        detect(blob)
        assert time.perf_counter() - start < 0.015


def test_many_detections_are_fast() -> None:
    text = " ".join(f"10.0.{i // 250}.{i % 250}" for i in range(3000))
    detect(text)
    start = time.perf_counter()
    found = detect(text)
    assert time.perf_counter() - start < 0.015
    assert len(found) == 3000


@pytest.mark.parametrize(
    "text",
    [
        "id 123e4567-e89b-12d3-a456-426614174000",
        "12345678-1234-4123-8123-123456789012",
        "2024-01-15T10:30:00.123456+00:00",
        "2024-01-15T10:30Z",
    ],
)
def test_uuids_and_datetimes_are_not_detected(text: str) -> None:
    assert detect(text) == []


@pytest.mark.parametrize("text", ["Phone-415-555-0134", "Mobile-4155550134"])
def test_phone_after_a_hex_ending_word_is_found(text: str) -> None:
    assert _types(text) == ["phone"]


def test_private_key_scan_is_linear() -> None:
    blob = "-----BEGIN PRIVATE KEY-----" * 20000
    start = time.perf_counter()
    detect(blob)
    assert time.perf_counter() - start < 1.0


def test_private_key_still_detected() -> None:
    key = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow+/IBAAK==\nabc\n-----END RSA PRIVATE KEY-----"
    assert full_match(key) == "secret"


@pytest.mark.parametrize(
    "text",
    ["order 1234567", "prices 100 200 300 400", "INV-20231211-0042", "status/1734567890123456789"],
)
def test_bare_digit_runs_are_not_phones(text: str) -> None:
    assert "phone" not in _types(text)


def test_bare_long_digit_run_is_not_emitted() -> None:
    assert detect("ref 1234567890123 end") == []


@pytest.mark.parametrize(
    "phone",
    [
        "+1 415 555 1234",
        "(415) 555-1234",
        "415-555-1234",
        "415.555.1234",
        "415 555 1234",
        "call 555 1234",
        "Mobile-4155550134",
        "Phone-415-555-0134",
        "tel:+14155550134",
    ],
)
def test_phone_shapes(phone: str) -> None:
    assert _types(phone) == ["phone"]


def test_cue_span_is_the_number_only() -> None:
    text = "Mobile-4155550134"
    (d,) = detect(text)
    assert text[d.start : d.end] == "4155550134"


@pytest.mark.parametrize(
    "addr",
    [
        "alice%40example.com",
        "ali\u200bce@exam\u200bple.com",
        "\uff41\uff4c\uff49\uff43\uff45\uff20\uff45\uff58\uff41\uff4d\uff50\uff4c\uff45\uff0e\uff43\uff4f\uff4d",
    ],
)
def test_obfuscated_email_spans_whole_original(addr: str) -> None:
    (d,) = detect(addr)
    assert (d.data_type, d.start, d.end) == ("email", 0, len(addr))
    assert full_match(addr) == "email"


def test_percent_encoded_span_in_context() -> None:
    text = "mail alice%40example.com now"
    (d,) = detect(text)
    assert text[d.start : d.end] == "alice%40example.com"


def test_transforms_on_non_normalised_input() -> None:
    wide = "".join(chr(ord(c) + 0xFEE0) if c.isdigit() else c for c in "4111 1111 1111 1111")
    assert generalize("email", "alice%40example.com") == "example.com"
    assert truncate("credit_card", wide) == "1111"


def test_percent_decoding_happens_once() -> None:
    assert detect("alice%2540example.com") == []
