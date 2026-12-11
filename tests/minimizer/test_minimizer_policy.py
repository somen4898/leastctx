from pathlib import Path

import pytest

from switchboard.core import SENSITIVE_DATA_TYPES, Trust
from switchboard.minimizer.fields import FIELD_PURPOSES, FieldPurpose
from switchboard.minimizer.policy import Decision, PolicyError, load_policy


def test_default_has_about_20_rows() -> None:
    assert 18 <= len(load_policy().rules) <= 22


def test_design_examples() -> None:
    p = load_policy()
    assert p.decide("third_party", "email", "free_text").action == "remove"
    assert p.decide("internal", "email", "recipient").action == "keep"
    assert p.decide("partner", "date_of_birth", "date").action == "generalize"


def test_first_match_wins() -> None:
    assert load_policy().decide("third_party", "secret", "credential").action == "keep"


@pytest.mark.parametrize("trust", ["partner", "third_party"])
@pytest.mark.parametrize("purpose", FIELD_PURPOSES)
def test_untrusted_never_gets_full_ssn_or_card(trust: Trust, purpose: FieldPurpose) -> None:
    for dt in ("us_ssn", "credit_card"):
        assert load_policy().decide(trust, dt, purpose).action in {"remove", "truncate"}


@pytest.mark.parametrize("purpose", FIELD_PURPOSES)
def test_third_party_never_gets_dob_or_address(purpose: FieldPurpose) -> None:
    p = load_policy()
    assert p.decide("third_party", "date_of_birth", purpose).action == "remove"
    assert p.decide("third_party", "street_address", purpose).action == "remove"


@pytest.mark.parametrize("trust", ["internal", "partner", "third_party"])
@pytest.mark.parametrize("purpose", [p for p in FIELD_PURPOSES if p != "credential"])
def test_secret_only_in_credential_fields(trust: Trust, purpose: FieldPurpose) -> None:
    assert load_policy().decide(trust, "secret", purpose).action == "remove"


def test_unsure_defaults() -> None:
    p = load_policy()
    assert p.decide("internal", "street_address", "free_text") == Decision("keep", True)
    assert p.decide("third_party", "ip_address", "free_text") == Decision("remove", True)
    assert p.decide("partner", "ip_address", "free_text") == Decision("remove", True)


def test_default_rows_use_core_vocabulary() -> None:
    assert {r.data_type for r in load_policy().rules} - {"*"} <= set(SENSITIVE_DATA_TYPES)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_wildcards(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "rules:\n  - {trust: '*', data_type: '*', field_purpose: '*', action: truncate}\n",
    )
    assert load_policy(path).decide("partner", "email", "other") == Decision("truncate", False)


def test_custom_unsure(tmp_path: Path) -> None:
    p = load_policy(_write(tmp_path, "unsure: {third_party: keep}\n"))
    assert p.decide("third_party", "email", "other") == Decision("keep", True)
    assert p.decide("partner", "email", "other") == Decision("remove", True)


def test_empty_file_is_valid(tmp_path: Path) -> None:
    assert load_policy(_write(tmp_path, "")).rules == ()


@pytest.mark.parametrize(
    "row",
    [
        "{trust: '*', data_type: '*', field_purpose: '*', action: redact}",
        "{trust: '*', data_type: iban, field_purpose: '*', action: keep}",
        "{trust: '*', data_type: '*', field_purpose: '*', action: keep, reason: why}",
    ],
)
def test_bad_rows_rejected(tmp_path: Path, row: str) -> None:
    path = _write(tmp_path, f"rules:\n  - {row}\n")
    with pytest.raises(PolicyError, match=str(path)):
        load_policy(path)


def test_bad_yaml_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, "rules: [unclosed\n")
    with pytest.raises(PolicyError, match=str(path)):
        load_policy(path)


def test_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "nope.yaml"
    with pytest.raises(PolicyError, match=str(path)):
        load_policy(path)
