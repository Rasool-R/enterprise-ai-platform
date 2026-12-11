"""Deterministic Gregorian and Shamsi (Jalali) date parsing, conversion, and scoring."""

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

from app.ingestion.normalizer import normalize_text

CalendarType = Literal["gregorian", "shamsi"]

_GREGORIAN_MONTHS: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_SHAMSI_MONTHS: dict[str, int] = {
    "فروردین": 1,
    "اردیبهشت": 2,
    "خرداد": 3,
    "تیر": 4,
    "مرداد": 5,
    "امرداد": 5,
    "شهریور": 6,
    "مهر": 7,
    "آبان": 8,
    "آذر": 9,
    "دی": 10,
    "بهمن": 11,
    "اسفند": 12,
}

_ISO_OR_SLASH_RE = re.compile(
    r"(?<!\d)(?P<year>1[3-5]\d{2}|19\d{2}|20\d{2}|21\d{2})[-/.](?P<month>\d{1,2})[-/.](?P<day>\d{1,2})(?!\d)"
)
_EN_MONTH_DAY_YEAR_RE = re.compile(
    r"\b(?P<month>january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+"
    r"(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<year>19\d{2}|20\d{2}|21\d{2})\b",
    re.IGNORECASE,
)
_EN_DAY_MONTH_YEAR_RE = re.compile(
    r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(?P<month>january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?,?\s+"
    r"(?P<year>19\d{2}|20\d{2}|21\d{2})\b",
    re.IGNORECASE,
)
_FA_MONTH_PATTERN = "|".join(_SHAMSI_MONTHS.keys())
_FA_DAY_MONTH_YEAR_RE = re.compile(
    rf"(?<!\d)(?P<day>\d{{1,2}})\s+(?P<month>{_FA_MONTH_PATTERN})\s+(?P<year>1[3-5]\d{{2}})(?!\d)"
)

_EXPIRY_POSITIVE_MARKERS: tuple[tuple[str, int], ...] = (
    ("expires", 5),
    ("expiry", 5),
    ("expiration", 5),
    ("end date", 4),
    ("ends on", 4),
    ("terminates on", 4),
    ("termination date", 4),
    ("valid until", 4),
    ("valid through", 4),
    ("maturity date", 4),
    ("renewal date", 3),
    ("منقضی", 5),
    ("انقضا", 5),
    ("تاریخ انقضا", 6),
    ("پایان قرارداد", 5),
    ("اتمام قرارداد", 5),
    ("خاتمه قرارداد", 5),
    ("تا تاریخ", 4),
    ("معتبر تا", 4),
)

_START_NEGATIVE_MARKERS: tuple[tuple[str, int], ...] = (
    ("effective date", -3),
    ("effective from", -3),
    ("start date", -3),
    ("starts on", -3),
    ("signed on", -3),
    ("commences on", -3),
    ("از تاریخ", -3),
    ("تاریخ شروع", -3),
    ("تاریخ انعقاد", -3),
    ("تاریخ امضا", -3),
)

_NOTICE_EN_RE = re.compile(
    r"\b(?P<days>\d{1,3})[\s-]+days?\b[^.\n]{0,45}\b(?:notice|prior|advance|before|renewal)\b",
    re.IGNORECASE,
)
_NOTICE_EN_ALT_RE = re.compile(
    r"\b(?:notice|renewal)[^.\n]{0,45}\b(?P<days>\d{1,3})[\s-]+days?\b",
    re.IGNORECASE,
)
_NOTICE_FA_RE = re.compile(
    r"(?P<days>\d{1,3})\s*روز\s*(?:پیش|قبل|تقویمی|کاری)?[^.\n]{0,30}(?:انقضا|تمدید|اطلاع|اعلام)"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CONTRACT_CODE_RE = re.compile(r"\b[A-Z]{2,6}-\d{2,6}(?:-[A-Z0-9]{2,6})?\b")


@dataclass(frozen=True, slots=True)
class ParsedDateMatch:
    """Single validated Gregorian or Shamsi date extracted from normalized text."""

    raw_text: str
    calendar: CalendarType
    gregorian_date: date
    shamsi_date: str
    char_start: int
    char_end: int
    expiry_score: int


def jalali_to_gregorian(jy: int, jm: int, jd: int) -> date:
    """Convert a Shamsi (Jalali) year/month/day into a Python Gregorian date."""
    jy_adj = jy + 1595
    days = -355668 + (365 * jy_adj) + ((jy_adj // 33) * 8) + (((jy_adj % 33) + 3) // 4) + jd
    if jm < 7:
        days += (jm - 1) * 31
    else:
        days += ((jm - 7) * 30) + 186

    gy = 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        days -= 1
        gy += 100 * (days // 36524)
        days %= 36524
        if days >= 365:
            days += 1

    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365

    gd = days + 1
    is_leap = (gy % 4 == 0 and gy % 100 != 0) or (gy % 400 == 0)
    month_days = (0, 31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    gm = 1
    while gm <= 12 and gd > month_days[gm]:
        gd -= month_days[gm]
        gm += 1
    return date(gy, gm, gd)


def gregorian_to_jalali(gy: int, gm: int, gd: int) -> tuple[int, int, int]:
    """Convert a Gregorian year/month/day into a (year, month, day) Shamsi tuple."""
    cumulative_days = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
    gy2 = gy + 1 if gm > 2 else gy
    days = (
        355666
        + (365 * gy)
        + ((gy2 + 3) // 4)
        - ((gy2 + 99) // 100)
        + ((gy2 + 399) // 400)
        + gd
        + cumulative_days[gm - 1]
    )
    jy = -1595 + (33 * (days // 12053))
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365

    if days < 186:
        jm = 1 + (days // 31)
        jd = 1 + (days % 31)
    else:
        jm = 7 + ((days - 186) // 30)
        jd = 1 + ((days - 186) % 30)
    return jy, jm, jd


def format_shamsi(gregorian_val: date) -> str:
    """Format a Gregorian date as an ISO-ordered Shamsi YYYY/MM/DD string."""
    jy, jm, jd = gregorian_to_jalali(gregorian_val.year, gregorian_val.month, gregorian_val.day)
    return f"{jy:04d}/{jm:02d}/{jd:02d}"


def validate_and_convert_jalali(jy: int, jm: int, jd: int) -> date | None:
    """Validate Shamsi calendar bounds (including leap years) and return Gregorian date."""
    if not (1300 <= jy <= 1599 and 1 <= jm <= 12 and 1 <= jd <= 31):
        return None
    if jm >= 7 and jd > 30:
        return None
    try:
        gregorian_val = jalali_to_gregorian(jy, jm, jd)
    except ValueError:
        return None
    # Round-trip check rejects invalid non-leap Esfand 30 dates deterministically.
    if gregorian_to_jalali(gregorian_val.year, gregorian_val.month, gregorian_val.day) != (
        jy,
        jm,
        jd,
    ):
        return None
    return gregorian_val


def parse_single_date(
    raw_value: str,
    *,
    preferred_calendar: CalendarType | None = None,
) -> tuple[date, CalendarType, str] | None:
    """Parse one explicit Gregorian or Shamsi date string into validated calendar fields."""
    normalized = normalize_text(raw_value).strip()
    if not normalized:
        return None

    iso_match = _ISO_OR_SLASH_RE.fullmatch(normalized)
    if iso_match is not None:
        year = int(iso_match.group("year"))
        month = int(iso_match.group("month"))
        day = int(iso_match.group("day"))
        if preferred_calendar == "shamsi" or 1300 <= year <= 1599:
            greg = validate_and_convert_jalali(year, month, day)
            if greg is None:
                return None
            return greg, "shamsi", f"{year:04d}/{month:02d}/{day:02d}"
        try:
            greg = date(year, month, day)
        except ValueError:
            return None
        return greg, "gregorian", format_shamsi(greg)

    for regex in (_EN_MONTH_DAY_YEAR_RE, _EN_DAY_MONTH_YEAR_RE):
        en_match = regex.fullmatch(normalized)
        if en_match is not None:
            year = int(en_match.group("year"))
            month = _GREGORIAN_MONTHS[en_match.group("month").lower()]
            day = int(en_match.group("day"))
            try:
                greg = date(year, month, day)
            except ValueError:
                return None
            return greg, "gregorian", format_shamsi(greg)

    fa_match = _FA_DAY_MONTH_YEAR_RE.fullmatch(normalized)
    if fa_match is not None:
        year = int(fa_match.group("year"))
        month = _SHAMSI_MONTHS[fa_match.group("month")]
        day = int(fa_match.group("day"))
        greg = validate_and_convert_jalali(year, month, day)
        if greg is None:
            return None
        return greg, "shamsi", f"{year:04d}/{month:02d}/{day:02d}"

    return None


def _score_expiry_context(text: str, start: int, end: int) -> int:
    """Score how strongly surrounding text indicates an expiration rather than start date."""
    before = text[max(0, start - 90) : start].lower()
    after = text[end : min(len(text), end + 70)].lower()
    local_before = text[max(0, start - 40) : start].lower()
    local_after = text[end : min(len(text), end + 35)].lower()
    window = f"{before} {after}"

    score = 0
    for marker, weight in _EXPIRY_POSITIVE_MARKERS:
        if marker in local_before or marker in local_after:
            score += weight + 2
        elif marker in window:
            score += weight

    for marker, penalty in _START_NEGATIVE_MARKERS:
        if marker in local_before:
            score += penalty - 2
        elif marker in before:
            score += penalty

    return score


def extract_dates_from_text(text: str) -> list[ParsedDateMatch]:
    """Extract all valid Gregorian and Shamsi dates with expiry-context scores."""
    normalized = normalize_text(text)
    matches: list[ParsedDateMatch] = []
    occupied_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied_spans)

    def _record(
        start: int,
        end: int,
        raw: str,
        greg: date,
        cal: CalendarType,
        shamsi_str: str,
    ) -> None:
        if _overlaps(start, end):
            return
        occupied_spans.append((start, end))
        matches.append(
            ParsedDateMatch(
                raw_text=raw,
                calendar=cal,
                gregorian_date=greg,
                shamsi_date=shamsi_str,
                char_start=start,
                char_end=end,
                expiry_score=_score_expiry_context(normalized, start, end),
            )
        )

    for match in _ISO_OR_SLASH_RE.finditer(normalized):
        parsed = parse_single_date(match.group(0))
        if parsed is not None:
            greg, cal, shamsi_str = parsed
            _record(match.start(), match.end(), match.group(0), greg, cal, shamsi_str)

    for regex in (_EN_MONTH_DAY_YEAR_RE, _EN_DAY_MONTH_YEAR_RE):
        for match in regex.finditer(normalized):
            parsed = parse_single_date(match.group(0), preferred_calendar="gregorian")
            if parsed is not None:
                greg, cal, shamsi_str = parsed
                _record(match.start(), match.end(), match.group(0), greg, cal, shamsi_str)

    for match in _FA_DAY_MONTH_YEAR_RE.finditer(normalized):
        parsed = parse_single_date(match.group(0), preferred_calendar="shamsi")
        if parsed is not None:
            greg, cal, shamsi_str = parsed
            _record(match.start(), match.end(), match.group(0), greg, cal, shamsi_str)

    matches.sort(key=lambda item: item.char_start)
    return matches


def extract_renewal_notice_days(text: str) -> int | None:
    """Deterministically extract renewal advance-notice period in days from English or Persian."""
    normalized = normalize_text(text)
    for regex in (_NOTICE_EN_RE, _NOTICE_EN_ALT_RE, _NOTICE_FA_RE):
        match = regex.search(normalized)
        if match is not None:
            days = int(match.group("days"))
            if 1 <= days <= 365:
                return days
    return None


def extract_owner_email(text: str) -> str | None:
    """Extract the first contact/owner email address present in a contract excerpt."""
    match = _EMAIL_RE.search(text)
    return match.group(0) if match is not None else None


def extract_contract_reference(text: str) -> str | None:
    """Extract an uppercase contract/agreement reference code such as CNT-9042-IR or PRS-405."""
    match = _CONTRACT_CODE_RE.search(text)
    return match.group(0) if match is not None else None
