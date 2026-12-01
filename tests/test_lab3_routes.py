import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest

from app.agent import AgentService
from app.agent_router import AgentRouter
from app.config import Settings
from app.llm import LLMResult, NativeToolCall
from app.mcp_tools.contracts import REMINDER, SCHEDULE, WEATHER, WEEK_URI, tool_definitions
from app.reminders import PreparedReminder

NOW = datetime(2026, 10, 12, 6, tzinfo=UTC)


def build(target, responses=()):
    store = Mock(
        reminder_for_update=AsyncMock(return_value=None),
        get_timezone=AsyncMock(return_value="Europe/Moscow"),
        write_audit=AsyncMock(),
    )
    mcp = Mock(
        available=True,
        tools=tool_definitions(),
        resources=[SimpleNamespace(uri=WEEK_URI)],
        connect=AsyncMock(return_value=True),
        read_resource=AsyncMock(),
        call=AsyncMock(),
    )
    llm = Mock(generate=AsyncMock(side_effect=responses))
    specialist = Mock(decide=AsyncMock(return_value=SimpleNamespace(target=target)))
    return AgentService(
        store,
        AgentRouter(llm),
        mcp,
        Settings(bot_token="", postgres_password=""),
        clock=lambda: NOW,
        specialist_router=specialist,
    )


def messages(query):
    return [{"role": "system", "content": "Учебный помощник."}, {"role": "user", "content": query}]


def week():
    return {
        "timezone": "Europe/Moscow",
        "source": "Учебное расписание",
        "days": [
            {
                "status": "ok",
                "date": (NOW.date() + timedelta(days=i)).isoformat(),
                "lessons": [],
                "source": "Учебное расписание",
            }
            for i in range(7)
        ],
    }


async def test_schedule_reminder_accepts_short_task_and_preserves_confirmation():
    call = NativeToolCall(
        "call-1", REMINDER, json.dumps({"text": "КТ", "remind_at": "2026-10-13T17:00"})
    )
    agent = build("schedule", [LLMResult("", "test", "test", None, "test", tool_calls=(call,))])
    action_id = UUID("12345678-1234-4321-a123-123456789012")
    instant = datetime(2026, 10, 13, 14, tzinfo=UTC)
    agent.store.prepare_reminder = AsyncMock(
        return_value=PreparedReminder(
            action_id, "КТ", instant, "Europe/Moscow", NOW + timedelta(minutes=5), "pending"
        )
    )
    result = await agent.answer(5, 9, messages("Напомни завтра в 17 КТ"), 0.3)
    agent.store.prepare_reminder.assert_awaited_once_with(5, 9, "КТ", instant, "Europe/Moscow")
    assert result.confirmation == action_id
    agent.mcp.call.assert_not_awaited()


async def test_schedule_reminder_followup_requests_complete_message():
    call = NativeToolCall(
        "call-1",
        REMINDER,
        json.dumps({"text": "отправить отчёт", "remind_at": "2026-10-13T17:00"}),
    )
    agent = build("schedule", [LLMResult("", "test", "test", None, "test", tool_calls=(call,))])
    agent.store.prepare_reminder = AsyncMock()
    conversation = [
        *messages("Напомни отправить отчёт"),
        {"role": "assistant", "content": "Когда напомнить?"},
        {"role": "user", "content": "завтра в 17:00"},
    ]
    result = await agent.answer(5, 9, conversation, 0.3)
    assert "задачу и точные дату и время в одном сообщении" in result.text
    assert "Напомни завтра в 18:30 отправить отчёт" in result.text
    agent.store.prepare_reminder.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()


async def test_schedule_current_week_reads_discovered_resource_and_all_seven_days():
    agent = build("schedule")
    agent.mcp.read_resource.return_value = week()
    result = await agent.answer(5, 9, messages("Покажи расписание занятий на эту неделю."), 0.3)
    agent.mcp.read_resource.assert_awaited_once_with(WEEK_URI)
    agent.router.llm.generate.assert_not_awaited()
    agent.mcp.call.assert_not_awaited()
    assert all(day["date"] in result.text for day in week()["days"])
    assert result.text.count("Занятий в учебном расписании нет") == 7


async def test_week_resource_must_be_discovered_and_match_current_week():
    agent = build("schedule")
    agent.mcp.resources = []
    result = await agent.answer(5, 9, messages("Расписание на эту неделю"), 0.3)
    assert "недоступно" in result.text
    agent.mcp.read_resource.assert_not_awaited()
    agent.mcp.resources = [SimpleNamespace(uri=WEEK_URI)]
    corrupt = week()
    corrupt["days"][6]["date"] = "2026-10-30"
    agent.mcp.read_resource.return_value = corrupt
    result = await agent.answer(5, 10, messages("Расписание на эту неделю"), 0.3)
    assert "недоступно" in result.text


@pytest.mark.parametrize(
    "query, conditions, temperature, wind, expected",
    [
        ("Стоит ли брать зонт в Казани?", "слабый дождь", 12.0, 8.0, "стоит взять зонт"),
        ("Как одеться в Казани?", "ясно", 2.0, 40.0, "тёплую одежду"),
        ("Нужен ли зонт в Казани?", "слабая ледяная морось", 0.0, 8.0, "стоит взять зонт"),
        ("Нужен ли зонт в Казани?", "сильная ледяная морось", 0.0, 8.0, "стоит взять зонт"),
        ("Нужен ли зонт в Казани?", "ясно", 12.0, 8.0, "дождь не указан"),
    ],
)
async def test_lifestyle_advice_uses_validated_weather_without_tool_text_in_model(
    query, conditions, temperature, wind, expected
):
    call = NativeToolCall("call-1", WEATHER, json.dumps({"city": "Казань"}))
    model_call = LLMResult("", "test", "test", None, "test", tool_calls=(call,))
    model_answer = LLMResult("ответ", "test", "test", None, "test", tool_calls=())
    agent = build("lifestyle", [model_call, model_answer])
    agent.mcp.call.return_value = {
        "status": "ok",
        "city": "Казань",
        "country": "Россия",
        "region": "Татарстан",
        "temperature_c": temperature,
        "conditions": conditions,
        "wind_speed": wind,
        "wind_unit": "km/h",
        "observed_at": "2026-10-12T08:55:00+03:00",
        "timezone": "Europe/Moscow",
        "source": "Open-Meteo",
    }
    result = await agent.answer(5, 9, messages(query), 0.3)
    assert expected in result.text
    if wind >= 35:
        assert "ветер" in result.text
    sent_to_model = agent.router.llm.generate.await_args.args[0][-1]["content"]
    assert conditions not in sent_to_model
    assert "Татарстан" not in sent_to_model
    agent.mcp.call.assert_awaited_once_with(WEATHER, {"city": "Казань"})


async def test_model_cannot_supply_coordinates_even_if_server_accepts_them():
    call = NativeToolCall(
        "call-1",
        WEATHER,
        json.dumps(
            {
                "city": "Казань",
                "country": "Россия",
                "latitude": 55.8,
                "longitude": 49.1,
            }
        ),
    )
    agent = build("lifestyle", [LLMResult("", "test", "test", None, "test", tool_calls=(call,))])
    result = await agent.answer(5, 9, messages("Какая погода в Казани?"), 0.3)
    assert "параметры" in result.text
    agent.mcp.call.assert_not_awaited()
    schemas = agent.router.llm.generate.await_args.kwargs["tools"]
    weather = next(item for item in schemas if item["function"]["name"] == WEATHER)
    assert set(weather["function"]["parameters"]["properties"]) == {"city"}


@pytest.mark.parametrize(
    ("target", "query", "tool", "arguments", "tool_result", "role", "other_role"),
    [
        (
            "schedule",
            "Какие пары завтра?",
            SCHEDULE,
            {"date": "2026-10-13"},
            {"status": "ok", "date": "2026-10-13", "lessons": [], "source": "Учебное расписание"},
            "Ты Schedule Agent:",
            "Ты Lifestyle Agent:",
        ),
        (
            "lifestyle",
            "Какая погода в Казани?",
            WEATHER,
            {"city": "Казань"},
            {
                "status": "ok",
                "city": "Казань",
                "country": "Россия",
                "region": "Татарстан",
                "temperature_c": 10.0,
                "conditions": "ясно",
                "wind_speed": 8.0,
                "wind_unit": "km/h",
                "observed_at": "2026-10-12T08:55:00+03:00",
                "timezone": "Europe/Moscow",
                "source": "Open-Meteo",
            },
            "Ты Lifestyle Agent:",
            "Ты Schedule Agent:",
        ),
    ],
)
async def test_specialist_sends_distinct_instruction_and_scoped_tools(
    target, query, tool, arguments, tool_result, role, other_role
):
    call = NativeToolCall("call-1", tool, json.dumps(arguments))
    agent = build(
        target,
        [
            LLMResult("", "test", "test", None, "test", tool_calls=(call,)),
            LLMResult("Готово.", "test", "test", None, "test"),
        ],
    )
    agent.mcp.call.return_value = tool_result
    original_messages = messages(query)

    await agent.answer(5, 9, original_messages, 0.3)

    assert agent.router.llm.generate.await_count == 2
    for model_call in agent.router.llm.generate.await_args_list:
        system = model_call.args[0][0]["content"]
        assert "Учебный помощник." in system
        assert role in system and other_role not in system
        exposed = {item["function"]["name"] for item in model_call.kwargs["tools"]}
        assert tool in exposed
        assert ({SCHEDULE, REMINDER, WEATHER} & exposed) <= (
            {SCHEDULE, REMINDER} if target == "schedule" else {WEATHER}
        )
    assert original_messages == messages(query)
    agent.mcp.call.assert_awaited_once_with(tool, arguments)
