import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from openagent.core.events import DoneEvent, ErrorEvent, StartEvent, UsageEvent
from openagent.core.provider import ProviderError
from openagent.core.types import ChatRequest, ImagePart, Message, ThinkingBudget
from openagent.providers.anthropic import AnthropicProvider
from openagent.providers.custom import CustomJsonPathProvider
from openagent.providers.gemini import GeminiProvider
from openagent.providers.ollama import OllamaProvider
from openagent.providers.openai_compat import OpenAICompatProvider
from openagent.runner import AgentRunner
from openagent.session.store import SessionStore
from openagent.utils import http as transport_http


def request(**kwargs):
    return ChatRequest(model="test", messages=[Message.user("hi")], **kwargs)


async def events(cls, chunks, **kwargs):
    body = "".join("data: " + (c if isinstance(c, str) else json.dumps(c)) + "\n\n" for c in chunks)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        )
    ) as client:
        provider = cls(model="test", client=client, **kwargs)
        return [event async for event in provider.stream(request())]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_type", [httpx.ReadTimeout, httpx.ConnectError])
@pytest.mark.parametrize("max_retries", [0, 2])
async def test_post_json_only_backs_off_before_another_attempt(monkeypatch, failure_type, max_retries):
    sleep = AsyncMock()
    monkeypatch.setattr(transport_http, "asyncio", SimpleNamespace(sleep=sleep))
    attempts = 0

    def handler(http_request):
        nonlocal attempts
        attempts += 1
        raise failure_type(f"attempt {attempts}", request=http_request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = transport_http.HttpTransport(
            "https://example.test", provider="fixture", max_retries=max_retries, client=client,
        )
        with pytest.raises(ProviderError, match=f"attempt {max_retries + 1}$") as error:
            await transport.post_json("/generate", {})

    assert attempts == max_retries + 1
    assert sleep.await_count == max_retries
    assert error.value.retryable


@pytest.mark.asyncio
@pytest.mark.parametrize("data,url", [(None, None), ("", "")])
async def test_openai_rejects_empty_image_before_http_request(data, url):
    def handler(_request):
        pytest.fail("An empty image must not reach HTTP transport")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatProvider("https://example.test/v1", "test", client=client)
        chat_request = ChatRequest(model="test", messages=[
            Message.user("Look at this", images=[ImagePart(data=data, url=url)]),
        ])
        result = [event async for event in provider.stream(chat_request)]

    assert len(result) == 1
    assert isinstance(result[0], ErrorEvent)
    assert isinstance(result[0].error, ProviderError)
    assert "Image input requires a URL or inline base64 data" in str(result[0].error)


@pytest.mark.asyncio
@pytest.mark.parametrize("data,url,expected", [
    (None, "https://example.test/image.png", "https://example.test/image.png"),
    ("YWJj", None, "data:image/png;base64,YWJj"),
])
async def test_openai_preserves_url_and_inline_image_payloads(data, url, expected):
    async with httpx.AsyncClient() as client:
        provider = OpenAICompatProvider("https://example.test/v1", "test", client=client)
        chat_request = ChatRequest(model="test", messages=[
            Message.user("Look at this", images=[ImagePart(data=data, url=url)]),
        ])
        payload = provider.build_payload(chat_request, stream=True)

    assert payload["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": expected}},
        {"type": "text", "text": "Look at this"},
    ]


@pytest.mark.asyncio
async def test_anthropic_invalid_thinking_budget_yields_terminal_error():
    def handler(_request):
        pytest.fail("An invalid payload must not reach HTTP transport")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AnthropicProvider("test", client=client)
        chat_request = request(max_tokens=512, thinking=ThinkingBudget(enabled=True))
        result = [event async for event in provider.stream(chat_request)]

    assert len(result) == 1
    assert isinstance(result[0], ErrorEvent)
    assert isinstance(result[0].error, ValueError)
    assert "max_tokens greater than 1024" in str(result[0].error)
    assert not result[0].retryable


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", [False, True])
async def test_openai_inband_error_never_succeeds(partial):
    chunks = [{"choices": [{"delta": {"content": "partial"}}]}] if partial else []
    result = await events(
        OpenAICompatProvider,
        [*chunks, {"error": {"message": "quota exhausted"}}, "[DONE]"],
        base_url="https://example.test",
    )
    assert len([e for e in result if isinstance(e, ErrorEvent)]) == 1
    assert "quota exhausted" in str(next(e.error for e in result if isinstance(e, ErrorEvent)))
    assert not any(isinstance(e, DoneEvent) for e in result)


@pytest.mark.asyncio
async def test_openai_alternative_text_and_finish_are_isolated():
    result = await events(
        OpenAICompatProvider,
        [
            {
                "choices": [
                    {"index": 1, "delta": {"content": "B"}, "finish_reason": "length"},
                    {"index": 0, "delta": {"content": "A"}, "finish_reason": "stop"},
                ]
            },
            "[DONE]",
        ],
        base_url="https://example.test",
        extra_body={"n": 2},
    )
    done = next(e for e in result if isinstance(e, DoneEvent))
    assert done.message.text == "A"
    assert done.finish_reason.value == "stop"


@pytest.mark.asyncio
async def test_openai_alternative_tool_indexes_are_isolated():
    choices = [
        {
            "index": i,
            "delta": {
                "content": text,
                "reasoning_content": text,
                "tool_calls": [
                    {"index": 0, "id": text, "function": {"name": text, "arguments": "{}"}}
                ],
            },
            "finish_reason": "tool_calls",
        }
        for i, text in enumerate(["A", "B"])
    ]
    result = await events(
        OpenAICompatProvider,
        [{"choices": choices}, "[DONE]"],
        base_url="https://example.test",
        extra_body={"n": 2},
    )
    done = next(e for e in result if isinstance(e, DoneEvent))
    assert done.message.text == done.message.reasoning == "A"
    assert [(c.name, c.id) for c in done.message.tool_calls] == [("A", "A")]


@pytest.mark.asyncio
@pytest.mark.parametrize("request_model,expected_model,expected_resource", [
    ("override", "override", "models/override"),
    ("models/override", "models/override", "models/override"),
    ("", "default", "models/default"),
])
async def test_gemini_uses_requested_model_for_stream(request_model, expected_model, expected_resource):
    def handler(http_request):
        assert http_request.url.path == f"/v1beta/{expected_resource}:streamGenerateContent"
        assert http_request.url.params["alt"] == "sse"
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text='data: {"candidates":[{"finishReason":"STOP"}]}\n\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = GeminiProvider("default", client=client)
        chat_request = ChatRequest(model=request_model, messages=[Message.user("hi")])
        result = [event async for event in provider.stream(chat_request)]

    assert isinstance(result[0], StartEvent)
    assert result[0].model == expected_model
    assert isinstance(result[-1], DoneEvent)
    assert provider.model == "default"


@pytest.mark.asyncio
async def test_gemini_usage_preserves_partial_snapshots():
    result = await events(
        GeminiProvider,
        [
            {
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 3,
                    "thoughtsTokenCount": 20,
                    "cachedContentTokenCount": 7,
                }
            },
            {
                "usageMetadata": {"candidatesTokenCount": 4},
                "candidates": [{"finishReason": "STOP"}],
            },
        ],
    )
    usage = next(e.usage for e in result if isinstance(e, DoneEvent))
    initial = next(e.usage for e in result if isinstance(e, UsageEvent))
    assert (initial.total_tokens, initial.reasoning_tokens, initial.cached_tokens) == (33, 20, 7)
    assert (
        usage.total_tokens,
        usage.completion_tokens,
        usage.reasoning_tokens,
        usage.cached_tokens,
    ) == (34, 24, 20, 7)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", [
    "MALFORMED_FUNCTION_CALL", "MALFORMED_RESPONSE", "UNEXPECTED_TOOL_CALL",
    "TOO_MANY_TOOL_CALLS", "MISSING_THOUGHT_SIGNATURE", "OTHER", "IMAGE_OTHER",
    "NO_IMAGE", "CONTINUATION", "FINISH_REASON_UNSPECIFIED", "FUTURE_FINISH_REASON", "STOP",
])
async def test_gemini_finish_reason_controls_turn_persistence(reason, tmp_path):
    candidate = {"finishReason": reason}
    if reason == "STOP":
        candidate["content"] = {"role": "model", "parts": [{"text": "ok"}]}
    body = f"data: {json.dumps({'candidates': [candidate]})}\n\n"

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GeminiProvider("test", client=client)
        runner = AgentRunner(provider, session_store=SessionStore(tmp_path))

        if reason == "STOP":
            assert await runner.run_turn_to_completion("hi") == "ok"
            assert len(list(tmp_path.glob("*.jsonl"))) == 1
        else:
            with pytest.raises(ProviderError, match=reason) as error:
                await runner.run_turn_to_completion("hi")
            assert error.value.provider == "gemini"
            assert runner.session_id is None
            assert not list(tmp_path.glob("*.jsonl"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cls,cursor", [(GeminiProvider, "pageToken"), (AnthropicProvider, "after_id")]
)
async def test_discovery_follows_pages_and_metadata(cls, cursor):
    def handler(r):
        second = cursor in r.url.params
        assert not second or r.url.params[cursor] == "first"
        if cls is GeminiProvider:
            return httpx.Response(
                200,
                json={
                    "models": [{"name": "models/second" if second else "models/first"}],
                    **({} if second else {"nextPageToken": "first"}),
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "second" if second else "first",
                        "max_input_tokens": 200000,
                        "max_tokens": 64000,
                        "context_window": 1,
                        "max_output_tokens": 2,
                    }
                ],
                "has_more": not second,
                "last_id": "first",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await cls("test", client=client).list_models()
    assert [m.id for m in models] == ["first", "second"]
    if cls is AnthropicProvider:
        assert (models[0].context_window, models[0].max_output) == (200000, 64000)


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [GeminiProvider, AnthropicProvider])
async def test_discovery_repeated_cursor_fails(cls):
    body = (
        {"models": [], "nextPageToken": "again"}
        if cls is GeminiProvider
        else {"data": [], "has_more": True, "last_id": "again"}
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body))
    ) as client:
        with pytest.raises(ProviderError, match="cursor"):
            await cls("test", client=client).list_models()


@pytest.mark.asyncio
async def test_payload_defaults_and_overrides():
    custom = CustomJsonPathProvider("https://example.test", "test")
    custom.default_max_tokens = 256
    assert custom.build_payload(request())["max_tokens"] == 256
    assert custom.build_payload(request(max_tokens=128))["max_tokens"] == 128
    await custom.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("context_window", [None, 65536])
async def test_ollama_context_and_options_are_consistent(context_window):
    provider = OllamaProvider(
        "test", context_window=context_window, extra_body={"options": {"num_ctx": 8192, "seed": 7}}
    )
    payload = provider.build_payload(request(temperature=0.5))
    assert payload["options"] == {"num_ctx": context_window or 32768, "seed": 7, "temperature": 0.5}
    await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("default_options", [{}, {"seed": 7, "top_k": 20}])
async def test_ollama_stream_sends_request_seed(default_options):
    expected = {**default_options, "num_ctx": 32768, "temperature": 0.5}
    sent_options = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        assert http_request.url.path == "/api/chat"
        sent_options.append(json.loads(http_request.content)["options"])
        return httpx.Response(200, text='{"message":{"content":"ok"},"done":true}\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OllamaProvider("test", extra_body={"options": default_options}, client=client)
        for seed in (0, 42, None):
            result = [event async for event in provider.stream(request(seed=seed, temperature=0.5))]
            assert isinstance(result[-1], DoneEvent)

    assert sent_options == [{**expected, "seed": 0}, {**expected, "seed": 42}, expected]


@pytest.mark.asyncio
async def test_gemini_json_mode():
    provider = GeminiProvider("test")
    assert (
        provider.build_payload(request(response_format="json_object"))["generationConfig"][
            "responseMimeType"
        ]
        == "application/json"
    )
    assert "responseMimeType" not in provider.build_payload(request()).get("generationConfig", {})
    await provider.close()
