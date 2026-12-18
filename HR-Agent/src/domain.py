"""Deterministic leave-domain rules; this module must never call the model."""
from __future__ import annotations

import re
from datetime import date, timedelta

from .contracts import LeaveBalance, PrepareLeaveArgs


LEAVE_VALIDATION_MESSAGES = {
    'dates_reversed': 'Tanggal selesai tidak boleh sebelum tanggal mulai.',
    'no_business_days': 'Rentang tanggal tidak memiliki hari kerja.',
    'annual_notice_too_short': 'Cuti tahunan harus diajukan minimal 3 hari kerja sebelum tanggal mulai.',
    'start_date_in_past': 'Tanggal mulai cuti tidak boleh berada di masa lalu.',
    'leave_overlap': 'Pengajuan cuti bertumpang tindih dengan pengajuan aktif.',
    'unsupported_leave_type': 'Jenis cuti tidak didukung.',
    'leave_balance_unavailable': 'Informasi saldo untuk jenis cuti ini tidak tersedia.',
    'insufficient_leave_balance': 'Saldo cuti tidak cukup.',
    'dates_unconfirmed': 'Tuliskan tanggal mulai dan selesai secara jelas, misalnya YYYY-MM-DD.',
    'dates_mismatch': 'Tanggal proposal tidak sesuai dengan tanggal yang Anda tulis. Silakan periksa dan ajukan kembali.',
    'leave_validation_failed': 'Permintaan cuti tidak memenuhi ketentuan validasi.',
}

class DomainError(ValueError):

    def __init__(
        self,
        message: str,
        *,
        code: str = "leave_validation_failed",
        requested_days: int | None = None,
        available_days: int | None = None,
    ) -> None:

        super().__init__(message)

        self.code = (
            code
            if code in LEAVE_VALIDATION_MESSAGES
            else "leave_validation_failed"
        )


        self.requested_days = requested_days
        self.available_days = available_days

    @property
    def safe_message(self) -> str:
        if self.code == "insufficient_leave_balance":
            if (
                type(self.requested_days) is int
                and type(self.available_days) is int
                and self.requested_days > self.available_days
            ):
                return (
                    f"Saldo cuti tidak cukup. Permintaan membutuhkan "
                    f"{self.requested_days} hari kerja, tetapi saldo "
                    f"tersedia hanya {self.available_days} hari. "
                    "Saldo tidak boleh minus, termasuk dengan persetujuan lisan."
                )

        message = LEAVE_VALIDATION_MESSAGES[self.code]

        if self.code == "dates_reversed":
            return message + " Silakan perbaiki tanggal. Sistem tidak menukar tanggal otomatis."

        if self.code == "no_business_days":
            return message + " Jumlah hari kerja: 0. Saldo tidak dipotong."

        return message


_MONTHS = {
    name: i for i, name in enumerate(
        "januari februari maret april mei juni juli agustus september oktober november desember".split(), 1
    )
}
_MONTH = "(?:" + "|".join(_MONTHS) + ")"
_FULL_DATE = rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}\s+{_MONTH}\s+\d{{4}})"
_RANGE_WORD = r"(?<!\w)(?:sampai(?:\s+dengan)?|hingga|s\.?\s*d\.?|to)(?!\w)"
_WEEKDAY = r"(?:(?:senin|selasa|rabu|kamis|jumat|sabtu|minggu)\s+)?"

_RANGE = re.compile(
    rf"(?<![\w-])(?P<start>{_FULL_DATE}|\d{{1,2}}(?:\s+{_MONTH})?)"
    rf"\s*(?:{_RANGE_WORD}|[-–—])\s*(?:tanggal\s+)?{_WEEKDAY}"
    rf"(?P<end>{_FULL_DATE})(?![\w-])",
    re.IGNORECASE,
)

_SINGLE = re.compile(rf"(?<![\w-]){_FULL_DATE}(?![\w-])", re.IGNORECASE)


def _parse_explicit_date(value: str, reference: date | None = None) -> date:
    value = value.lower().strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return date.fromisoformat(value)

    pieces = value.split()
    if len(pieces) == 3:
        day, month, year = pieces
        return date(int(year), _MONTHS[month], int(day))

    if reference is None:
        raise ValueError("Incomplete date")

    day = int(pieces[0])
    month = _MONTHS[pieces[1]] if len(pieces) == 2 else reference.month

    return date(reference.year, month, day)


def requested_leave_dates(message: str) -> tuple[date, date] | None:
    """Parse explicit ISO or Indonesian dates without changing their order."""
    ranges = list(_RANGE.finditer(message))

    try:
        if len(ranges) == 1:
            match = ranges[0]
            outside = message[:match.start()] + " " + message[match.end():]
            if _SINGLE.search(outside):
                return None
            end = _parse_explicit_date(match.group("end"))
            start = _parse_explicit_date(match.group("start"), end)
            return start, end

        if ranges:
            return None

        dates = list(_SINGLE.finditer(message))
        if len(dates) == 1 and not re.search(_RANGE_WORD, message, re.IGNORECASE):
            single = _parse_explicit_date(dates[0].group())
            return single, single

    except (ValueError, KeyError):
        return None

    return None


def validate_proposal_dates(message: str, arguments: dict) -> None:
    """Check the LLM's proposed dates against the original user message."""
    requested = requested_leave_dates(message)

    if requested is None:
        raise DomainError(LEAVE_VALIDATION_MESSAGES["dates_unconfirmed"], code="dates_unconfirmed")

    start, end = requested

    if end < start:
        raise DomainError(LEAVE_VALIDATION_MESSAGES["dates_reversed"], code="dates_reversed")

    try:
        actual = (
            date.fromisoformat(arguments["start_date"]),
            date.fromisoformat(arguments["end_date"]),
        )
    except (KeyError, ValueError, TypeError):
        raise DomainError(LEAVE_VALIDATION_MESSAGES["dates_unconfirmed"], code="dates_unconfirmed")

    if actual != requested:
        raise DomainError(LEAVE_VALIDATION_MESSAGES["dates_mismatch"], code="dates_mismatch")


def business_days(start: date, end: date) -> int:
    """Calculate inclusive business days, excluding weekends."""

    if end < start:
        raise DomainError(LEAVE_VALIDATION_MESSAGES['dates_reversed'], code='dates_reversed')

    total_days = 0
    current_date = start

    while current_date <= end:
        if current_date.weekday() < 5:
            total_days += 1

        current_date += timedelta(days=1)

    if total_days == 0:
        raise DomainError(LEAVE_VALIDATION_MESSAGES['no_business_days'], code='no_business_days')

    return total_days


def validate_annual_leave_notice(
    today: date,
    start_date: date,
) -> None:
    """Require at least three business days of annual leave notice."""

    notice_days = 0
    current_date = today

    while current_date < start_date:
        if current_date.weekday() < 5:
            notice_days += 1

        current_date += timedelta(days=1)

    if notice_days < 3:
        raise DomainError(LEAVE_VALIDATION_MESSAGES['annual_notice_too_short'], code='annual_notice_too_short')


def validate_leave_request(
    args: PrepareLeaveArgs,
    balances: list[LeaveBalance],
    overlaps: bool,
    today: date,
) -> tuple[int, list[str]]:
    """Validate a leave request using deterministic business rules."""

    validation_summary = []

    # 1. Validate past dates
    if args.start_date < today:
        raise DomainError(LEAVE_VALIDATION_MESSAGES['start_date_in_past'], code='start_date_in_past')

    # 2. Validate date range and calculate business days
    days = business_days(
        args.start_date,
        args.end_date,
    )

    validation_summary.append(
        "Rentang tanggal valid."
    )

    # 3. Validate overlapping requests
    if overlaps:
        raise DomainError(LEAVE_VALIDATION_MESSAGES['leave_overlap'], code='leave_overlap')

    validation_summary.append(
        "Tidak terdapat pengajuan yang bertumpang tindih."
    )

    # 4. Validate leave type
    supported_leave_types = {
        "annual",
        "sick",
        "parental",
    }

    if args.leave_type not in supported_leave_types:
        raise DomainError(LEAVE_VALIDATION_MESSAGES['unsupported_leave_type'], code='unsupported_leave_type')

    # 5. Find the corresponding leave balance
    selected_balance = next(
        (
            balance
            for balance in balances
            if balance.leave_type == args.leave_type
        ),
        None,
    )

    if selected_balance is None:
        raise DomainError(LEAVE_VALIDATION_MESSAGES['leave_balance_unavailable'], code='leave_balance_unavailable')

    # 6. Validate available balance
    if days > selected_balance.available_days:
        raise DomainError(
            LEAVE_VALIDATION_MESSAGES["insufficient_leave_balance"],
            code="insufficient_leave_balance",
            requested_days=days,
            available_days=selected_balance.available_days,
        )

    validation_summary.append(
        "Saldo cuti mencukupi."
    )

    # 7. Validate annual leave notice
    if args.leave_type == "annual":
        validate_annual_leave_notice(
            today,
            args.start_date,
        )

        validation_summary.append(
            "Ketentuan pemberitahuan cuti tahunan terpenuhi."
        )

    return days, validation_summary

def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    input_rate: float | None,
    output_rate: float | None,
) -> float | None:
    """Estimate model usage cost when both rates are configured."""

    if input_rate is None or output_rate is None:
        return None

    input_cost = (
        input_tokens / 1_000_000
    ) * input_rate

    output_cost = (
        output_tokens / 1_000_000
    ) * output_rate

    return input_cost + output_cost