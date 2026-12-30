"""LLM client: request shape, and which errors are worth retrying."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.llm import LLMClient, LLMUnavailableError


class _ApiError(Exception):
    def __init__(self, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        headers = {"Retry-After": retry_after} if retry_after else {}
        self.response = SimpleNamespace(headers=headers)


def _client(monkeypatch, outcomes: list, model: str = "openai/gpt-oss-20b", keys: int = 1):
    requests: list[dict] = []

    def create(**kwargs):
        requests.append(kwargs)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2),
        )

    groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client = LLMClient(api_keys=[f"k{i}" for i in range(keys)], model=model, reasoning_effort="low")
    client._client_type = lambda **_kw: groq
    monkeypatch.setattr("app.services.llm.time.sleep", lambda _s: None)
    return client, requests


def test_schema_and_reasoning_effort_are_sent(monkeypatch) -> None:
    client, requests = _client(monkeypatch, ["{}"])
    client.complete("s", "u", json_schema={"type": "object"})
    assert requests[0]["reasoning_effort"] == "low"
    assert requests[0]["response_format"]["json_schema"]["strict"] is True


def test_reasoning_effort_is_left_out_for_other_models(monkeypatch) -> None:
    client, requests = _client(monkeypatch, ["ok"], model="other/model")
    client.complete("s", "u")
    assert "reasoning_effort" not in requests[0]


def test_short_rate_limit_is_retried(monkeypatch) -> None:
    client, requests = _client(monkeypatch, [_ApiError(429, "7"), "ok"])
    assert client.complete("s", "u").text == "ok"
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (_ApiError(404), "retired"),
        (_ApiError(401), "key was rejected"),
        (_ApiError(429, "900"), "daily Groq quota"),
    ],
)
def test_permanent_errors_stop_at_once(monkeypatch, error, message) -> None:
    client, requests = _client(monkeypatch, [error, "never"])
    with pytest.raises(LLMUnavailableError, match=message):
        client.complete("s", "u")
    assert len(requests) == 1


def test_daily_quota_moves_on_to_the_next_key(monkeypatch) -> None:
    client, requests = _client(monkeypatch, [_ApiError(429, "900"), "ok"], keys=2)
    assert client.complete("s", "u").text == "ok"
    assert len(requests) == 2
