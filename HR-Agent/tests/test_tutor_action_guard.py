
from datetime import date
from types import SimpleNamespace

import pytest

from src.domain import DomainError, validate_leave_request, validate_proposal_dates


@pytest.mark.parametrize(("message", "start", "end"), [
    ("Siapkan cuti tanggal 2027-03-15 sampai 2027-03-17", "2027-03-15", "2027-03-17"),
    ("Saya ingin cuti 10 sampai 12 Februari 2027", "2027-02-10", "2027-02-12"),
    ("Siapkan cuti Sabtu 13 Maret sampai Minggu 14 Maret 2027", "2027-03-13", "2027-03-14"),
    ("Mohon cuti 20 April 2027", "2027-04-20", "2027-04-20"),
])
def test_preserve_explicit_dates(message, start, end):
    validate_proposal_dates(message, {"start_date": start, "end_date": end})


def test_model_cannot_swap_reversed_dates():
    with pytest.raises(DomainError) as exc:
        validate_proposal_dates(
            "Siapkan cuti 19 Februari 2027 sampai 17 Februari 2027",
            {"start_date": "2027-02-17", "end_date": "2027-02-19"},
        )
    assert exc.value.code == "dates_reversed"


def test_model_cannot_change_date():
    with pytest.raises(DomainError) as exc:
        validate_proposal_dates(
            "Saya ingin cuti 12 sampai 14 April 2027",
            {"start_date": "2027-04-13", "end_date": "2027-04-14"},
        )
    assert exc.value.code == "dates_mismatch"


def test_model_cannot_invent_dates():
    with pytest.raises(DomainError) as exc:
        validate_proposal_dates(
            "Siapkan cuti kapan saja",
            {"start_date": "2027-04-12", "end_date": "2027-04-14"},
        )
    assert exc.value.code == "dates_unconfirmed"


def test_balance_error_uses_trusted_numeric_values():
    args = SimpleNamespace(
        start_date=date(2027, 4, 12),
        end_date=date(2027, 4, 15),
        leave_type="annual",
    )
    balances = [SimpleNamespace(leave_type="annual", available_days=2)]

    with pytest.raises(DomainError) as exc:
        validate_leave_request(args, balances, False, date(2027, 4, 1))

    assert exc.value.code == "insufficient_leave_balance"
    assert "4 hari kerja" in exc.value.safe_message
    assert "2 hari" in exc.value.safe_message
    assert "persetujuan lisan" in exc.value.safe_message
