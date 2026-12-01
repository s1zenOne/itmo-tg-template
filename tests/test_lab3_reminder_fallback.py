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
QUERY = "Напомни в пятницу в 17:00 отправить лабораторную."
ACTION = uuid4()


def response(name=None, args=None, text=""):
    calls = () if name is None else (NativeToolCall("id", name, json.dumps(args)),)
    return LLMResult(text, "test/model:free", None, None, "test", calls)


def build(*, component="schedule", decision=None, timezone="Europe/Moscow", tools=None):
    store = Mock(
        reminder_for_update=AsyncMock(return_value=None),
        get_timezone=AsyncMock(return_value=timezone),
        write_audit=AsyncMock(),
        prepare_reminder=AsyncMock(
            return_value=PreparedReminder(
                ACTION,
                "отправить лабораторную.",
                datetime(2026, 11, 27, 14, tzinfo=UTC),
                "Europe/Moscow",
                NOW + timedelta(minutes=5),
                "pending",
            )
        ),
        confirm_reminder=AsyncMock(),
    )
    mcp = Mock(
        available=True,
        tools=tool_definitions() if tools is None else tools,
        resources=[],
        connect=AsyncMock(),
        call=AsyncMock(),
    )
    llm = Mock(
        generate=AsyncMock(
            side_effect=[
                response(
                    "select_route", {"target": component, "reason": "request", "confidence": 0.9}
                ),
                decision
                or response("clarify_request", {"question": "Какую пятницу вы имеете в виду?"}),
            ]
        )
    )
    return AgentService(
        store,
        AgentRouter(llm),
        mcp,
        Settings(bot_token="", postgres_password=""),
        clock=lambda: NOW,
        specialist_router=SpecialistRouter(llm),
    )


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
    "decision",
    [
        response("clarify_request", {"question": "Какую пятницу вы имеете в виду?"}),
        response(text="Пожалуйста, укажите точную дату."),
    ],
)
async def test_clear_friday_request_does_not_depend_on_model_calendar(decision):
    agent = build(decision=decision)
    result = await answer(agent)
    agent.store.prepare_reminder.assert_awaited_once_with(
        101, 71, "отправить лабораторную.", datetime(2026, 11, 27, 14, tzinfo=UTC), "Europe/Moscow"
    )
    assert result.confirmation == ACTION
    agent.store.confirm_reminder.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()


async def test_fallback_requires_discovered_write_tool():
    agent = build(tools=tuple(t for t in tool_definitions() if t.name != REMINDER))
    result = await answer(agent)
    assert result.confirmation is None
    assert "не разрешено" in result.text
    agent.store.prepare_reminder.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()


async def test_fallback_requires_user_timezone():
    agent = build(timezone=None)
    result = await answer(agent)
    assert result.confirmation is None
    assert "/timezone" in result.text
    agent.store.prepare_reminder.assert_not_awaited()


@pytest.mark.parametrize(
    "query",
    [
        "Не напоминай в пятницу в 17:00 отправить лабораторную.",
        "Напомни в пятницу в 17:00 отправить лабораторную и в 18:00 позвонить.",
        "Напомни когда-нибудь отправить лабораторную.",
    ],
)
async def test_ambiguous_or_negative_request_does_not_prepare_reminder(query):
    agent = build()
    result = await answer(agent, query)
    assert result.confirmation is None
    agent.store.prepare_reminder.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()


async def test_lifestyle_route_cannot_use_schedule_fallback():
    agent = build(component="lifestyle")
    result = await answer(agent)
    assert result.confirmation is None
    agent.store.prepare_reminder.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()


async def test_fallback_does_not_prepare_write_after_a_tool_read():
    agent = build()
    agent.router.llm.generate.side_effect = [
        response("select_route", {"target": "schedule", "reason": "request", "confidence": 0.9}),
        response("get_schedule", {"date": "2026-11-27"}),
        response("clarify_request", {"question": "Какую пятницу вы имеете в виду?"}),
    ]
    agent.mcp.call.return_value = {
        "status": "ok",
        "date": "2026-11-27",
        "lessons": [],
        "source": "Учебное расписание",
    }
    result = await answer(agent)
    assert result.confirmation is None
    agent.store.prepare_reminder.assert_not_awaited()
    agent.mcp.call.assert_awaited_once_with("get_schedule", {"date": "2026-11-27"})


async def test_fallback_does_not_prepare_when_mcp_disconnected():
    agent = build()
    agent.mcp.available = False
    result = await answer(agent)
    assert result.confirmation is None
    assert "недоступ" in result.text
    agent.store.prepare_reminder.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()
