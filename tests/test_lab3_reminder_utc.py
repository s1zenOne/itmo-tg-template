import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from app.agent import AgentService
from app.agent_router import AgentRouter
from app.config import Settings
from app.llm import LLMResult, NativeToolCall
from app.mcp_tools.contracts import REMINDER, tool_definitions
from app.reminders import PreparedReminder
from app.supervisor import SpecialistRouter

NOW = datetime(2026, 11, 24, 14, 24, 25, tzinfo=UTC)
ACTION = uuid4()
QUERY = "Напомни в пятницу в 17:00 отправить лабораторную."


def tool_result(name, arguments):
    tool_call = NativeToolCall("call-1", name, json.dumps(arguments))
    return LLMResult("", "test/model:free", None, None, "test", (tool_call,))


def build_agent(model_time, *, task="отправить лабораторную", zone="Europe/Moscow", now=NOW):
    store = Mock(
        reminder_for_update=AsyncMock(return_value=None),
        get_timezone=AsyncMock(return_value=zone),
        write_audit=AsyncMock(),
        prepare_reminder=AsyncMock(),
        confirm_reminder=AsyncMock(),
    )
    mcp = Mock(
        available=True,
        tools=tool_definitions(),
        resources=[],
        connect=AsyncMock(),
        call=AsyncMock(),
    )
    llm = Mock(
        generate=AsyncMock(
            side_effect=[
                tool_result(
                    "select_route", {"target": "schedule", "reason": "reminder", "confidence": 0.9}
                ),
                tool_result(REMINDER, {"text": task, "remind_at": model_time}),
            ]
        )
    )
    agent = AgentService(
        store,
        AgentRouter(llm),
        mcp,
        Settings(bot_token="", postgres_password=""),
        clock=lambda: now,
        specialist_router=SpecialistRouter(llm),
    )
    return agent


async def answer(agent, query=QUERY):
    return await agent.answer(
        101,
        71,
        [
            {"role": "system", "content": "Учебный помощник."},
            {"role": "user", "content": query},
        ],
        0.3,
    )


@pytest.mark.parametrize(
    "model_time",
    [
        "2026-11-27T14:00:00Z",
        "2026-11-27T15:00:00+01:00",
        "2026-11-27T17:00:00+03:00",
        "2026-11-27T13:00:00Z",
        "2026-11-27T15:00:00Z",
        "2026-11-28T14:00:00Z",
    ],
)
async def test_model_offset_or_wrong_date_uses_exact_user_reminder(model_time):
    agent = build_agent(model_time)
    instant = datetime(2026, 11, 27, 14, tzinfo=UTC)
    agent.store.prepare_reminder.return_value = PreparedReminder(
        ACTION,
        "отправить лабораторную.",
        instant,
        "Europe/Moscow",
        NOW + timedelta(minutes=5),
        "pending",
    )
    reply = await answer(agent)
    assert reply.confirmation == ACTION
    agent.store.prepare_reminder.assert_awaited_once_with(
        101, 71, "отправить лабораторную.", instant, "Europe/Moscow"
    )
    agent.store.confirm_reminder.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()


async def test_wrong_task_never_prepares_action():
    agent = build_agent("2026-11-27T14:00:00Z", task="удалить лабораторную")
    reply = await answer(agent)
    assert reply.confirmation is None
    agent.store.prepare_reminder.assert_not_awaited()
    agent.store.confirm_reminder.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()


async def test_equivalent_utc_without_user_zone_requires_zone():
    agent = build_agent("2026-11-27T14:00:00Z", zone=None)
    reply = await answer(agent)
    assert "/timezone" in reply.text
    agent.store.prepare_reminder.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()


@pytest.mark.parametrize(
    ("now", "model_time", "query"),
    [
        (
            datetime(2026, 10, 27, 12, tzinfo=UTC),
            "2026-11-01T05:30:00Z",
            "Напомни в воскресенье в 01:30 отправить отчёт",
        ),
        (
            datetime(2026, 10, 27, 12, tzinfo=UTC),
            "2026-11-01T06:30:00Z",
            "Напомни в воскресенье в 01:30 отправить отчёт",
        ),
        (
            datetime(2026, 3, 3, 12, tzinfo=UTC),
            "2026-03-08T07:30:00Z",
            "Напомни в воскресенье в 02:30 отправить отчёт",
        ),
    ],
)
async def test_utc_proposal_does_not_bypass_ambiguous_or_missing_dst_time(now, model_time, query):
    agent = build_agent(model_time, task="отправить отчёт", zone="America/New_York", now=now)
    reply = await answer(agent, query)
    assert reply.confirmation is None
    agent.store.prepare_reminder.assert_not_awaited()
    agent.store.confirm_reminder.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()
