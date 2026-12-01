"""Fail-closed verification that a reminder proposal is grounded in the request."""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from app.reminders import (
    ReminderError,
    get_user_zone,
    normalize_reminder_text,
    normalize_reminder_time,
    reminder_display_time,
)

_WEEKDAYS = {
    "понедельник": 0,
    "вторник": 1,
    "среду": 2,
    "среда": 2,
    "четверг": 3,
    "пятницу": 4,
    "пятница": 4,
    "субботу": 5,
    "суббота": 5,
    "воскресенье": 6,
}
_MONTHS = {
    name: number
    for number, name in enumerate(
        (
            "января",
            "февраля",
            "марта",
            "апреля",
            "мая",
            "июня",
            "июля",
            "августа",
            "сентября",
            "октября",
            "ноября",
            "декабря",
        ),
        start=1,
    )
}
_NUMBERS = {"один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4}
_DATE = (
    r"послезавтра|завтра|сегодня|"
    + r"(?:в\s+)?(?:"
    + "|".join(_WEEKDAYS)
    + r")"
    + r"|\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4}"
    + r"|\d{1,2}\s+(?:"
    + "|".join(_MONTHS)
    + r")"
)
_RELATIVE = (
    r"через\s+(?P<count>\d{1,3}|один|одну|два|две|три|четыре)\s+"
    r"(?P<unit>час|часа|часов|минуту|минуты|минут)"
)
_PREFIX = r"(?:пожалуйста[, ]+)?(?:напомни|напомните)(?:\s+мне)?\s+"
_ABSOLUTE = re.compile(
    rf"^{_PREFIX}(?P<date>{_DATE})\s+в\s+(?P<hour>\d{{1,2}})(?::(?P<minute>\d{{2}}))?"
    r"(?:\s+(?P<offset>utc[+-]\d{2}:\d{2}))?\s+(?P<task>.+)$",
    re.IGNORECASE,
)
_RELATIVE_PREFIX = re.compile(rf"^{_RELATIVE}\s+{_PREFIX}(?P<task>.+)$", re.IGNORECASE)
_RELATIVE_AFTER = re.compile(rf"^{_PREFIX}{_RELATIVE}\s+(?P<task>.+)$", re.IGNORECASE)
_EXTRA_TIME = re.compile(
    rf"(?<!\w)(?:{_DATE}|через\s+\S+\s+(?:час\w*|минут\w*)|"
    r"\d{1,2}:\d{2}|в\s+\d{1,2}(?::\d{2})?|утром|днём|вечером|ночью)(?!\w)",
    re.IGNORECASE,
)


def _task_text(value: str) -> str:
    # Ignore final punctuation only for comparison; the original task is retained for the card.
    return value.strip().rstrip(".!").rstrip()


def _relative_match(query: str) -> re.Match[str] | None:
    """Recognize only a complete, unambiguous request for one relative reminder."""
    original = query.strip()
    if any(char in original for char in '?«»"“”'):
        return None
    if re.search(r"\b(?:не|нет|без|кроме|not|except)\b", original, re.IGNORECASE):
        return None
    match = _RELATIVE_PREFIX.fullmatch(original) or _RELATIVE_AFTER.fullmatch(original)
    if (
        match is None
        or not _task_text(match.group("task"))
        or _EXTRA_TIME.search(match.group("task"))
    ):
        return None
    return match


def relative_reminder_time(query: str, now: datetime) -> datetime | None:
    """Derive elapsed time from the user's request and trusted clock, not the model."""
    match = _relative_match(query)
    if match is None or now.utcoffset() is None:
        return None
    try:
        raw_count = match.group("count").casefold()
        count = int(raw_count) if raw_count.isdigit() else _NUMBERS[raw_count]
        if count < 1:
            return None
        delta = (
            timedelta(hours=count)
            if match.group("unit").casefold().startswith("час")
            else timedelta(minutes=count)
        )
        return now.astimezone(UTC) + delta
    except (ValueError, KeyError, OverflowError):
        return None


@dataclass(frozen=True)
class ParsedReminder:
    text: str
    remind_at: datetime
    timezone: str


def parse_reminder_request(
    query: str, now: datetime, timezone: str | None
) -> ParsedReminder | None:
    """Parse only a complete unambiguous user request using a trusted clock and zone.

    Unsupported or ambiguous wording returns None. A recognized request with an
    invalid/missing zone, non-existent or ambiguous wall time, or past time raises
    ReminderError so callers can ask for the specific missing information.
    """
    original = query.strip()
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ReminderError("invalid_time")
    if any(char in original for char in '?«»"“”') or re.search(
        r"\b(?:не|нет|без|кроме|not|except)\b", original, re.IGNORECASE
    ):
        return None

    relative = _relative_match(original)
    if relative is not None:
        if timezone is None:
            raise ReminderError("timezone_required")
        get_user_zone(timezone)
        instant = relative_reminder_time(original, now)
        if instant is None:
            return None
        return ParsedReminder(normalize_reminder_text(relative.group("task")), instant, timezone)

    match = _ABSOLUTE.fullmatch(original)
    if (
        match is None
        or not _task_text(match.group("task"))
        or _EXTRA_TIME.search(match.group("task"))
    ):
        return None
    raw_offset = match.group("offset")
    request_zone = raw_offset.upper() if raw_offset else timezone
    if request_zone is None:
        raise ReminderError("timezone_required")
    current = reminder_display_time(now, request_zone)
    marker = re.sub(r"^в\s+", "", match.group("date").casefold())
    try:
        if marker in {"сегодня", "завтра", "послезавтра"}:
            days = {"сегодня": 0, "завтра": 1, "послезавтра": 2}[marker]
            target = current.date() + timedelta(days=days)
        elif marker in _WEEKDAYS:
            target = current.date() + timedelta(days=(_WEEKDAYS[marker] - current.weekday()) % 7)
        elif "-" in marker:
            target = date.fromisoformat(marker)
        elif "." in marker:
            target = datetime.strptime(marker, "%d.%m.%Y").date()
        else:
            day, month = marker.split()
            target = date(current.year, _MONTHS[month], int(day))
            # A past day/month without a year does not unambiguously mean next year.
            if target < current.date():
                raise ReminderError("past")
        local = datetime.combine(
            target, time(int(match.group("hour")), int(match.group("minute") or 0))
        )
        value = local.isoformat() + (raw_offset[3:] if raw_offset else "")
        # A previously normalized fixed offset is a display zone, not an IANA zone.
        zone = None if timezone and re.fullmatch(r"UTC[+-]\d{2}:\d{2}", timezone) else timezone
        instant, display_zone = normalize_reminder_time(value, zone, now=now)
    except ReminderError:
        raise
    except (ValueError, KeyError, OverflowError):
        raise ReminderError("invalid_time") from None
    return ParsedReminder(normalize_reminder_text(match.group("task")), instant, display_zone)


def matches_reminder_request(
    query: str, text: str, proposed: str, now: datetime, zone: str
) -> bool:
    try:
        parsed = parse_reminder_request(query, now, zone)
        if parsed is None or _task_text(parsed.text) != _task_text(text):
            return False
        instant = datetime.fromisoformat(proposed)
        if instant.tzinfo is None or now.tzinfo is None:
            return False
        expected = parsed.remind_at
        if _relative_match(query.strip()) is not None:
            # Minute-level proposals are accepted when the user's request has minute precision.
            return instant.astimezone(UTC) in {expected, expected.replace(second=0, microsecond=0)}
        return instant.astimezone(UTC) == expected.astimezone(UTC)
    except (ValueError, TypeError, KeyError, OverflowError, ReminderError):
        return False


def verified_reminder_text(
    query: str, text: str, proposed: str, now: datetime, zone: str
) -> str | None:
    """Return the user's exact task when the proposal passes all checks."""
    if not matches_reminder_request(query, text, proposed, now, zone):
        return None
    original = query.strip()
    match = _ABSOLUTE.fullmatch(original) or _relative_match(original)
    return match.group("task").strip() if match else None
