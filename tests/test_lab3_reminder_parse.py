from datetime import UTC, datetime, timedelta

import pytest

from app.reminder_intent import parse_reminder_request, verified_reminder_text
from app.reminders import ReminderError

NOW = datetime(2026, 11, 24, 14, 24, 25, 114269, tzinfo=UTC)


@pytest.mark.parametrize(
    ("query", "instant", "zone"),
    [
        (
            "Напомни в пятницу в 17:00 отправить лабораторную.",
            datetime(2026, 11, 27, 14, tzinfo=UTC),
            "Europe/Moscow",
        ),
        (
            "Напомни завтра в 17:00 отправить лабораторную.",
            datetime(2026, 11, 25, 14, tzinfo=UTC),
            "Europe/Moscow",
        ),
        (
            "Напомни 27 ноября в 17:00 отправить лабораторную.",
            datetime(2026, 11, 27, 14, tzinfo=UTC),
            "Europe/Moscow",
        ),
        (
            "Напомни 27.11.2026 в 17:00 отправить лабораторную.",
            datetime(2026, 11, 27, 14, tzinfo=UTC),
            "Europe/Moscow",
        ),
        (
            "Напомни через 3 минуты отправить лабораторную.",
            NOW + timedelta(minutes=3),
            "Europe/Moscow",
        ),
        (
            "Через два часа напомни отправить лабораторную.",
            NOW + timedelta(hours=2),
            "Europe/Moscow",
        ),
    ],
)
def test_parse_request_derives_trusted_instant_and_exact_text(query, instant, zone):
    parsed = parse_reminder_request(query, NOW, zone)
    assert parsed is not None
    assert (parsed.text, parsed.remind_at, parsed.timezone) == (
        "отправить лабораторную.",
        instant,
        zone,
    )
    assert (
        verified_reminder_text(query, "отправить лабораторную", instant.isoformat(), NOW, zone)
        == parsed.text
    )


def test_parse_explicit_offset_without_user_zone_uses_its_local_calendar():
    now = datetime(2026, 11, 26, 22, 30, tzinfo=UTC)
    query = "Напомни завтра в 09:00 UTC-05:00 отправить лабораторную."
    parsed = parse_reminder_request(query, now, None)
    assert parsed is not None
    assert parsed.remind_at == datetime(2026, 11, 27, 14, tzinfo=UTC)
    assert parsed.timezone == "UTC-05:00"
    assert (
        verified_reminder_text(
            query, "отправить лабораторную", parsed.remind_at.isoformat(), now, parsed.timezone
        )
        == parsed.text
    )


@pytest.mark.parametrize(
    "query",
    [
        "Не напомни завтра в 17:00 отправить отчёт",
        "Напомни вечером отправить отчёт",
        "Напомни завтра в 17 отправить отчёт и послезавтра позвонить",
        "Что значит «Напомни завтра в 17 отправить отчёт»?",
        "Напомни завтра в 17 отправить отчёт в 18:00",
    ],
)
def test_parse_ignores_ambiguous_or_negated_requests(query):
    assert parse_reminder_request(query, NOW, "Europe/Moscow") is None


@pytest.mark.parametrize(
    ("query", "now", "zone", "code"),
    [
        ("Напомни в пятницу в 17 отправить отчёт", NOW, None, "timezone_required"),
        (
            "Напомни в пятницу в 17 отправить отчёт",
            datetime(2026, 11, 27, 15, tzinfo=UTC),
            "Europe/Moscow",
            "past",
        ),
        (
            "Напомни в воскресенье в 01:30 отправить отчёт",
            datetime(2026, 10, 27, 12, tzinfo=UTC),
            "America/New_York",
            "ambiguous_time",
        ),
        (
            "Напомни в воскресенье в 02:30 отправить отчёт",
            datetime(2026, 3, 3, 12, tzinfo=UTC),
            "America/New_York",
            "nonexistent_time",
        ),
        ("Напомни 2026-02-31 в 17 отправить отчёт", NOW, "Europe/Moscow", "invalid_time"),
        ("Напомни завтра в 17 " + "x" * 501, NOW, "Europe/Moscow", "invalid_text"),
    ],
)
def test_parse_rejects_past_invalid_unzoned_or_dst_wall_times(query, now, zone, code):
    with pytest.raises(ReminderError, match=code):
        parse_reminder_request(query, now, zone)
