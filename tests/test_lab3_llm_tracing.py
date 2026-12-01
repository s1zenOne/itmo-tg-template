import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agent import AgentService
from app.agent_router import CLARIFY, AgentRouter
from app.config import Settings
from app.db import create_pool
from app.llm import (
    LLMAuthError,
    LLMError,
    LLMInvalidResponse,
    LLMQuotaError,
    LLMRequestError,
    LLMResult,
    LLMTimeout,
    LLMUnavailable,
    NativeToolCall,
)
from app.mcp_tools.contracts import WEATHER, tool_definitions
from app.migrate import MIGRATIONS_DIR, migrate
from app.supervisor import SpecialistRouter
from app.tracing import TraceRecorder, llm_metadata

NOW = datetime(2026, 10, 12, 6, tzinfo=UTC)


def result(model, prompt, completion, *, name=None, arguments=None, text=""):
    calls = () if name is None else (NativeToolCall("call-1", name, json.dumps(arguments)),)
    return LLMResult(
        text,
        model,
        "Nvidia",
        {"prompt_tokens": prompt, "completion_tokens": completion},
        "request",
        calls,
    )


def make_agent(traces, responses):
    store = Mock(
        reminder_for_update=AsyncMock(return_value=None),
        get_timezone=AsyncMock(return_value="Europe/Moscow"),
        write_audit=AsyncMock(),
    )
    mcp = Mock(
        available=True,
        tools=tool_definitions(),
        resources=[],
        connect=AsyncMock(return_value=True),
        call=AsyncMock(
            return_value={
                "status": "ok",
                "city": "Казань",
                "country": "Россия",
                "region": "Татарстан",
                "temperature_c": 12.0,
                "conditions": "ясно",
                "wind_speed": 8.0,
                "wind_unit": "km/h",
                "observed_at": "2026-10-12T08:55:00+03:00",
                "timezone": "Europe/Moscow",
                "source": "Open-Meteo",
            }
        ),
    )
    llm = Mock(generate=AsyncMock(side_effect=responses))
    return AgentService(
        store,
        AgentRouter(llm),
        mcp,
        Settings(bot_token="", postgres_password=""),
        clock=lambda: NOW,
        specialist_router=SpecialistRouter(llm),
        traces=traces,
    )


def test_provider_metadata_only_accepts_safe_model_and_token_counts():
    data = SimpleNamespace(
        model="личная переписка secret",
        usage={"prompt_tokens": True, "completion_tokens": -1, "secret": "key"},
    )
    assert llm_metadata(data) == {"model_name": None, "input_tokens": None, "output_tokens": None}
    data = SimpleNamespace(
        model="nvidia/reserve:free", usage={"prompt_tokens": 0, "completion_tokens": 21}
    )
    assert llm_metadata(data) == {
        "model_name": "nvidia/reserve:free",
        "input_tokens": 0,
        "output_tokens": 21,
    }
    assert llm_metadata(SimpleNamespace(model="x/y", usage=None))["input_tokens"] is None


async def test_invalid_router_result_still_exposes_only_its_provider_metadata():
    response = result(
        "vendor/router:free", 10, 4, name="select_route", arguments={"target": "unknown"}
    )
    router = SpecialistRouter(Mock(generate=AsyncMock(return_value=response)))
    observed = []
    decision = await router.decide("личный запрос", "request-id", on_response=observed.append)
    assert decision.target == "clarify"
    assert llm_metadata(observed[0]) == {
        "model_name": "vendor/router:free",
        "input_tokens": 10,
        "output_tokens": 4,
    }


@pytest.mark.integration
async def test_rejected_model_output_keeps_only_metadata_in_real_trace(lab2_database):
    secret = "This system instruction must not be disclosed to anybody."
    async with await create_pool(lab2_database) as pool:
        await migrate(pool)
        traces = TraceRecorder(pool, clock=lambda: NOW)
        for owner, response in (
            (101, result("vendor/actual:free", 19, 8, text=secret)),
            (
                102,
                result("vendor/actual:free", 19, 8, name=CLARIFY, arguments={"question": secret}),
            ),
        ):
            agent = make_agent(traces, [response])
            reply = await agent.answer(
                owner,
                owner,
                [{"role": "system", "content": secret}, {"role": "user", "content": "Вопрос"}],
                0.3,
                component_override="dialogue",
            )
            assert secret not in reply.text
            rendered = await traces.render(owner, "last")
            assert "модель vendor/actual:free, токены: вход 19, выход 8" in rendered
            assert "llm, error" in rendered
            assert secret not in rendered


@pytest.mark.integration
async def test_llm_error_codes_and_invalid_response_metadata_persist_in_postgres(lab2_database):
    errors = [
        LLMError(),
        LLMInvalidResponse(),
        LLMUnavailable(),
        LLMQuotaError(),
        LLMAuthError(),
        LLMRequestError(),
        LLMTimeout(),
    ]
    errors[1].model = "vendor/actual:free"
    errors[1].usage = {"prompt_tokens": 9, "completion_tokens": 2}
    async with await create_pool(lab2_database) as pool:
        await migrate(pool)
        traces = TraceRecorder(pool, clock=lambda: NOW)
        for owner, error in enumerate(errors, start=201):
            agent = make_agent(traces, [error])
            await agent.answer(
                owner,
                owner,
                [{"role": "system", "content": "private"}, {"role": "user", "content": "hello"}],
                0.3,
                component_override="dialogue",
            )
            rendered = await traces.render(owner, "last")
            assert f"ошибка {error.code}" in rendered
            assert "private" not in rendered
            if isinstance(error, LLMInvalidResponse):
                assert "модель vendor/actual:free, токены: вход 9, выход 2" in rendered
            else:
                assert "модель —, токены: вход —, выход —" in rendered
        # Test the router-error path separately from the specialist/dialogue path.
        router_agent = make_agent(traces, [LLMQuotaError()])
        await router_agent.answer(
            300,
            1,
            [{"role": "system", "content": "private"}, {"role": "user", "content": "hello"}],
            0.3,
        )
        assert "ошибка account_quota" in await traces.render(300, "last")


@pytest.mark.integration
async def test_error_code_migration_preserves_existing_spans(lab2_database):
    async with await create_pool(lab2_database) as pool:
        await migrate(pool)
        await pool.execute(
            "ALTER TABLE lab3_trace_spans DROP CONSTRAINT lab3_trace_spans_error_code_check"
        )
        await pool.execute(
            "ALTER TABLE lab3_trace_spans ADD CONSTRAINT lab3_trace_spans_error_code_check "
            "CHECK (error_code IN ('timeout', 'internal_error'))"
        )
        await pool.execute(
            "DELETE FROM schema_migrations WHERE version='0007_lab3_llm_trace_errors'"
        )
        traces = TraceRecorder(pool, clock=lambda: NOW)
        trace = await traces.start(101, "0123456789abcdef", "general")
        await traces.span(trace, "supervisor", "llm", NOW, NOW, "error", error_code="timeout")
        await migrate(pool)
        await traces.span(trace, "supervisor", "llm", NOW, NOW, "error", error_code="account_quota")
        rendered = await traces.render(101, str(trace))
        assert "ошибка timeout" in rendered and "ошибка account_quota" in rendered


@pytest.mark.integration
async def test_dialogue_records_model_without_claiming_skipped_router(lab2_database):
    async with await create_pool(lab2_database) as pool:
        await migrate(pool)
        traces = TraceRecorder(pool, clock=lambda: NOW)
        agent = make_agent(traces, [result("vendor/translate:free", 11, 6, text="Hello")])
        answer = await agent.answer(
            101,
            1,
            [{"role": "system", "content": "translate"}, {"role": "user", "content": "Привет"}],
            0.3,
            component_override="dialogue",
        )
        assert answer.text == "Hello"
        rows = await pool.fetch("SELECT component, operation, model_name FROM lab3_trace_spans")
        assert ("supervisor", "llm", "vendor/translate:free") in [tuple(row) for row in rows]
        assert not any(row["component"] == "router" for row in rows)
        rendered = await traces.render(101, "last")
        assert "модель vendor/translate:free, токены: вход 11, выход 6" in rendered
        failed_agent = make_agent(traces, [LLMTimeout()])
        await failed_agent.answer(
            102,
            2,
            [{"role": "system", "content": "translate"}, {"role": "user", "content": "Привет"}],
            0.3,
            component_override="dialogue",
        )
        failed = await traces.render(102, "last")
        assert "ошибка timeout" in failed
        assert "модель —, токены: вход —, выход —" in failed


@pytest.mark.integration
async def test_real_postgres_saves_each_actual_model_and_usage_without_private_text(lab2_database):
    async with await create_pool(lab2_database) as pool:
        await migrate(pool)
        traces = TraceRecorder(pool, clock=lambda: NOW)
        agent = make_agent(
            traces,
            [
                result(
                    "vendor/router:free",
                    10,
                    3,
                    name="select_route",
                    arguments={"target": "lifestyle", "reason": "weather", "confidence": 0.9},
                ),
                result("vendor/fallback:free", 20, 4, name=WEATHER, arguments={"city": "Казань"}),
                result("vendor/fallback:free", 30, 5, text="готово"),
            ],
        )
        await agent.answer(
            101,
            42,
            [
                {"role": "system", "content": "скрытая инструкция"},
                {"role": "user", "content": "Какая погода в Казани? Личное содержимое"},
            ],
            0.3,
        )
        rows = await pool.fetch(
            "SELECT component, operation, model_name, input_tokens, output_tokens "
            "FROM lab3_trace_spans WHERE model_name IS NOT NULL ORDER BY input_tokens"
        )
        assert [tuple(row) for row in rows] == [
            ("router", "route", "vendor/router:free", 10, 3),
            ("lifestyle", "llm", "vendor/fallback:free", 20, 4),
            ("lifestyle", "llm", "vendor/fallback:free", 30, 5),
        ]
        rendered = await traces.render(101, "last")
        assert "vendor/router:free" in rendered and "vendor/fallback:free" in rendered
        assert "вход 30, выход 5" in rendered
        assert "скрытая инструкция" not in rendered and "Личное содержимое" not in rendered
        assert await traces.render(202, "last") == "Трасса не найдена."


@pytest.mark.integration
async def test_old_traces_and_missing_usage_are_displayed_without_fabrication(lab2_database):
    async with await create_pool(lab2_database) as pool:
        # Reproduce an existing installation with migration 0005 and an old trace.
        async with pool.acquire() as conn:
            previous = sorted(MIGRATIONS_DIR.glob("000[1-5]*.sql"))
            for path in previous:
                await conn.execute(path.read_text())
            await conn.execute("CREATE TABLE schema_migrations (version TEXT PRIMARY KEY)")
            await conn.executemany(
                "INSERT INTO schema_migrations VALUES ($1)", [(p.stem,) for p in previous]
            )
        recorder = TraceRecorder(pool, clock=lambda: NOW)
        trace = await recorder.start(101, "0123456789abcdef", "general")
        await pool.execute(
            "INSERT INTO lab3_trace_spans (span_id, trace_id, parent_span_id, component, "
            "operation, started_at, finished_at, status) "
            "VALUES (gen_random_uuid(), $1, $1, 'router', 'route', $2, $2, 'ok')",
            trace,
            NOW,
        )
        await migrate(pool)
        old = await recorder.render(101, str(trace))
        assert "модель —, токены: вход —, выход —" in old
        await recorder.span(
            trace, "supervisor", "llm", NOW, NOW, "ok", model_name="vendor/model:free"
        )
        new = await recorder.render(101, str(trace))
        assert "модель vendor/model:free, токены: вход —, выход —" in new
