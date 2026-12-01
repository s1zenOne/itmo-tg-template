import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.llm import LLMResult, NativeToolCall
from app.mcp_tools.contracts import WEATHER, ToolError, tool_definitions
from app.supervisor import (
    AgentRequest,
    KnowledgeFacts,
    RouteDecision,
    ScheduleFacts,
    SpecialistRouter,
    WeatherFacts,
    allowed_tools,
    require_resource,
    require_tool,
)


def test_specialist_facts_reject_invalid_dates_and_nonfinite_temperature():
    with pytest.raises(ValidationError):
        ScheduleFacts(dates=["not-a-date"])
    with pytest.raises(ValidationError):
        ScheduleFacts(dates=["20261123"])
    with pytest.raises(ValidationError):
        WeatherFacts(temperature_c=float("nan"))
    for invalid in ("", "../private", "x" * 101):
        with pytest.raises(ValidationError):
            KnowledgeFacts(source_ids=[invalid])


def proposal(value):
    return LLMResult("", "test", None, None, "test", (NativeToolCall("1", "select_route", value),))


@pytest.mark.parametrize(
    "value",
    [
        '{"target":"intruder","reason":"x","confidence":1.0}',
        '{"target":"schedule","reason":"x","confidence":2.0}',
        '{"target":"schedule","target":"lifestyle","reason":"x","confidence":1.0}',
        '{"target":"schedule","reason":"x","confidence":0.2}',
    ],
)
async def test_invalid_or_uncertain_route_clarifies(value):
    llm = SimpleNamespace(generate=AsyncMock(return_value=proposal(value)))
    decision = await SpecialistRouter(llm).decide("текст", "id")
    assert decision.target == "clarify"


async def test_route_model_receives_no_tools_other_than_choice():
    llm = SimpleNamespace(
        generate=AsyncMock(
            return_value=proposal(
                json.dumps({"target": "schedule", "reason": "schedule", "confidence": 0.9})
            )
        )
    )
    decision = await SpecialistRouter(llm).decide("расписание", "id")
    assert decision == RouteDecision(target="schedule", reason="schedule", confidence=0.9)
    assert [tool["function"]["name"] for tool in llm.generate.await_args.kwargs["tools"]] == [
        "select_route"
    ]


def test_authorization_intersects_discovery_and_exact_component():
    tools = tool_definitions()
    assert {t.name for t in allowed_tools("lifestyle", tools)} == {"get_weather"}
    require_tool("lifestyle", WEATHER, tools)
    require_tool("briefing_lifestyle", WEATHER, tools)
    assert not allowed_tools("router", tools)
    assert not allowed_tools("schedule-extra", tools)
    for component, name in [
        ("lifestyle", "add_reminder"),
        ("knowledge", "get_weather"),
        ("briefing_schedule", "add_reminder"),
        ("schedule", WEATHER),
        ("schedule", "unknown"),
    ]:
        with pytest.raises(ToolError):
            require_tool(component, name, tools)
    with pytest.raises(ToolError):
        require_tool("schedule", "get_schedule", ())
    with pytest.raises(ToolError):
        require_resource(
            "lifestyle", "materials://catalog", (SimpleNamespace(uri="materials://catalog"),)
        )


def test_request_contract_rejects_untrusted_fields_and_naive_time():
    fields = dict(
        request_id=uuid4(),
        trace_id=uuid4(),
        actor_id=123,
        text="x",
        intent="user_query",
        occurred_at=datetime.now(UTC),
        timezone="Europe/Moscow",
    )
    AgentRequest(**fields)
    with pytest.raises(ValidationError):
        AgentRequest(**fields, destination_chat_id=456)
    with pytest.raises(ValidationError):
        AgentRequest(**{**fields, "occurred_at": datetime(2026, 1, 1)})


@pytest.mark.parametrize(
    "query,text,proposed,expected",
    [
        (
            "Напомни завтра в 9:00 отправить отчёт",
            "отправить отчёт",
            "2026-10-13T09:00:00+00:00",
            True,
        ),
        (
            "Напомни завтра в 10:00 отправить отчёт, а не послезавтра",
            "отправить отчёт",
            "2026-10-14T10:00:00+00:00",
            False,
        ),
        (
            "В 10:00 я учусь. Напомни завтра в 12:00 отправить отчёт",
            "отправить отчёт",
            "2026-10-13T10:00:00+00:00",
            False,
        ),
        (
            "Что означает фраза «Напомни завтра в 10:00 отправить отчёт»?",
            "отправить отчёт",
            "2026-10-13T10:00:00+00:00",
            False,
        ),
        (
            "Не напомни завтра в 10:00 отправить отчёт",
            "отправить отчёт",
            "2026-10-13T10:00:00+00:00",
            False,
        ),
    ],
)
def test_reminder_is_bound_to_user_request(query, text, proposed, expected):
    from app.reminder_intent import matches_reminder_request

    assert (
        matches_reminder_request(
            query, text, proposed, datetime(2026, 10, 12, 6, tzinfo=UTC), "UTC"
        )
        is expected
    )


def test_reminder_accepts_explicit_utc_offset():
    from app.reminder_intent import matches_reminder_request

    assert matches_reminder_request(
        "Напомни 2026-10-13 в 17:00 UTC+03:00 отправить отчёт",
        "отправить отчёт",
        "2026-10-13T14:00:00+00:00",
        datetime(2026, 10, 12, 6, tzinfo=UTC),
        "UTC+03:00",
    )


@pytest.mark.parametrize(
    "query,text,proposed,expected",
    [
        (
            "Напомни завтра в 17:00 отправить лабораторную преподавателю Иванову",
            "лабораторную",
            "2026-10-13T17:00:00+00:00",
            False,
        ),
        (
            "Напомни завтра в 17:00 отправить лабораторную преподавателю Иванову",
            "отправить лабораторную преподавателю Иванову",
            "2026-10-13T17:00:00+00:00",
            True,
        ),
        (
            "Напомни завтра в 17 отправить отчёт.",
            "отправить отчёт",
            "2026-10-13T17:00:00+00:00",
            True,
        ),
        (
            "Напомни завтра в 17 отправить отчёт",
            "отправить отчёт",
            "2026-10-13T17:30:00+00:00",
            False,
        ),
        (
            "Напомни 15 октября в 09:00 проверить расписание.",
            "проверить расписание",
            "2026-10-15T09:00:00+00:00",
            True,
        ),
        (
            "Через два часа напомни сделать перерыв.",
            "сделать перерыв",
            "2026-10-12T08:00:00+00:00",
            True,
        ),
        (
            "Через два часа напомни сделать перерыв.",
            "сделать перерыв",
            "2026-10-12T09:00:00+00:00",
            False,
        ),
        (
            "Напомни через 30 минут отправить отчёт",
            "отправить отчёт",
            "2026-10-12T06:30:00+00:00",
            True,
        ),
        (
            "Напомни завтра в 17 отправить отчёт, а потом завтра позвонить",
            "отправить отчёт, а потом завтра позвонить",
            "2026-10-13T17:00:00+00:00",
            False,
        ),
        (
            "Напомни 11 октября в 17:00 отправить отчёт",
            "отправить отчёт",
            "2027-10-11T17:00:00+00:00",
            False,
        ),
        (
            "Напомни вечером отправить отчёт",
            "отправить отчёт",
            "2026-10-12T18:00:00+00:00",
            False,
        ),
        (
            "Напомни завтра в 17:00 отправить отчёт Иванову",
            "отправить отчёт Петрову",
            "2026-10-13T17:00:00+00:00",
            False,
        ),
    ],
)
def test_reminder_task_and_unambiguous_time_are_verified(query, text, proposed, expected):
    from app.reminder_intent import matches_reminder_request

    assert (
        matches_reminder_request(
            query, text, proposed, datetime(2026, 10, 12, 6, tzinfo=UTC), "UTC"
        )
        is expected
    )


def test_relative_reminder_uses_elapsed_time_across_dst_transition():
    from app.reminder_intent import matches_reminder_request

    assert matches_reminder_request(
        "Через два часа напомни сделать перерыв",
        "сделать перерыв",
        "2026-03-08T08:30:00+00:00",
        datetime(2026, 3, 8, 6, 30, tzinfo=UTC),
        "America/New_York",
    )


@pytest.mark.parametrize(
    "query,text,instant,zone,expected",
    [
        (
            "Напомни 2026-10-13 в 17:00 UTC+03:00 отправить отчёт",
            "отправить отчёт",
            "2026-10-13T14:00:00+00:00",
            "UTC+03:00",
            True,
        ),
        (
            "Напомни 2026-10-13 в 17:00 UTC+03:00 отправить отчёт",
            "отправить отчёт",
            "2026-10-13T17:00:00+00:00",
            "UTC",
            False,
        ),
        (
            "Напомни завтра в 17 отправить отчёт в 18",
            "отправить отчёт в 18",
            "2026-10-13T17:00:00+00:00",
            "UTC",
            False,
        ),
        (
            "Напомни завтра в 17 отправить отчёт вечером",
            "отправить отчёт вечером",
            "2026-10-13T17:00:00+00:00",
            "UTC",
            False,
        ),
        (
            "Напомни завтра в 17 отправить отчёт",
            "отправить отчёт",
            "2026-10-13T17:00:30+00:00",
            "UTC",
            False,
        ),
    ],
)
def test_reminder_explicit_offset_and_ambiguous_times(query, text, instant, zone, expected):
    from app.reminder_intent import matches_reminder_request

    assert (
        matches_reminder_request(query, text, instant, datetime(2026, 10, 12, 6, tzinfo=UTC), zone)
        is expected
    )


def test_relative_reminder_limits_rounding_to_the_expected_minute():
    from app.reminder_intent import matches_reminder_request

    now = datetime(2026, 10, 12, 6, 0, 42, tzinfo=UTC)
    args = ("Через два часа напомни сделать перерыв", "сделать перерыв")
    assert matches_reminder_request(*args, "2026-10-12T08:00:42+00:00", now, "UTC")
    assert matches_reminder_request(*args, "2026-10-12T08:00:00+00:00", now, "UTC")
    assert not matches_reminder_request(*args, "2026-10-12T08:01:00+00:00", now, "UTC")


def test_same_weekday_requires_clarification():
    from app.reminder_intent import matches_reminder_request

    assert not matches_reminder_request(
        "Напомни понедельник в 17 отправить отчёт",
        "отправить отчёт",
        "2026-10-19T17:00:00+00:00",
        datetime(2026, 10, 12, 6, tzinfo=UTC),
        "UTC",
    )


def test_weekday_with_preposition_uses_user_timezone_and_preserves_task():
    from app.reminder_intent import verified_reminder_text

    query = "Напомни в пятницу в 17:00 отправить лабораторную."
    now = datetime(2026, 11, 24, 14, 24, 25, tzinfo=UTC)
    proposed = "2026-11-27T14:00:00+00:00"
    actual = verified_reminder_text(query, "отправить лабораторную", proposed, now, "Europe/Moscow")
    assert actual == "отправить лабораторную."
    assert verified_reminder_text(query, "отправить отчёт", proposed, now, "Europe/Moscow") is None
    assert (
        verified_reminder_text(
            query, "отправить лабораторную", "2026-12-04T14:00:00+00:00", now, "Europe/Moscow"
        )
        is None
    )


def test_weekday_with_vo_preposition():
    from app.reminder_intent import matches_reminder_request

    assert matches_reminder_request(
        "Напомни во вторник в 17:00 отправить отчёт",
        "отправить отчёт",
        "2026-10-13T17:00:00+00:00",
        datetime(2026, 10, 12, 6, tzinfo=UTC),
        "UTC",
    )


@pytest.mark.parametrize(
    "proposal,expected",
    [
        ("отправить файл Report.PDF", True),
        ("отправить файл report.pdf", False),
        ("отправить файл Report.PDF другому адресату", False),
    ],
)
def test_reminder_preserves_case_sensitive_task(proposal, expected):
    from app.reminder_intent import matches_reminder_request

    assert (
        matches_reminder_request(
            "НАПОМНИ ЗАВТРА в 17 отправить файл Report.PDF",
            proposal,
            "2026-10-13T17:00:00+00:00",
            datetime(2026, 10, 12, 6, tzinfo=UTC),
            "UTC",
        )
        is expected
    )


def test_reminder_preserves_significant_whitespace_in_task():
    from app.reminder_intent import matches_reminder_request

    args = ("Напомни завтра в 17 открыть файл A  B",)
    timestamp = "2026-10-13T17:00:00+00:00"
    now = datetime(2026, 10, 12, 6, tzinfo=UTC)
    assert matches_reminder_request(*args, "открыть файл A  B", timestamp, now, "UTC")
    assert not matches_reminder_request(*args, "открыть файл A B", timestamp, now, "UTC")
