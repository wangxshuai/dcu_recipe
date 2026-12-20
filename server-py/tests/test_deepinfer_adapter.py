"""CPU integration tests: real Rust preprocessing with an explicitly fake HTTP engine."""
import asyncio
from contextlib import aclosing
import json
import httpx
import pytest
import deepinfer_app as bridge
from main import prepare_request, RequestError


def request_body(protocol, stream=False):
    if protocol == "responses":
        return {"model":"deepseek-flash", "input":"中国的首都是哪里？", "max_output_tokens":16, "temperature":0, "stream":stream}
    return {"model":"deepseek-flash", "messages":[{"role":"user","content":"中国的首都是哪里？"}], "max_tokens":16, "temperature":0, "stream":stream}


@pytest.mark.parametrize("protocol", ["chat/completions", "responses", "messages"])
@pytest.mark.parametrize(("stream", "backend_streaming"), [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize("cached", [None, 4])
def test_real_rust_to_token_http_and_response(monkeypatch, protocol, stream, backend_streaming, cached):
    original = httpx.AsyncClient
    extra = {} if cached is None else {"cached_tokens": cached}
    captured = []
    def engine(request):
        if request.url.path == "/health":
            return httpx.Response(200,json={"max_model_len":512,"max_tokens":128,"token_streaming":backend_streaming})
        assert request.url.path == ("/infer_stream" if stream and backend_streaming else "/infer")
        body=json.loads(request.content);captured.append(body)
        assert body["prompt_token_ids"][0] == 0 and body["prompt_token_ids"].count(0) == 1
        assert body["max_tokens"] == 16 and body["images"] == []
        ids = bridge.TOKENIZER.encode("北京。") + [1]
        if stream and backend_streaming:
            events = [dict(type="ready", prompt_tokens=len(body["prompt_token_ids"]))]
            events.extend(dict(type="token", id=token) for token in ids)
            events.append(dict(type="finish", finish_reason="stop", generated_tokens=len(ids), **extra))
            frames = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            return httpx.Response(200, headers={"Content-Type":"text/event-stream"}, text=frames)
        return httpx.Response(200,json={"token_ids":ids, **extra,
            "generated_tokens":len(ids),"prompt_tokens":len(body["prompt_token_ids"]),"finite_logprobs":True,"finish_reason":"stop"})
    def client(**kwargs):
        return original(transport=httpx.MockTransport(engine),**kwargs)
    monkeypatch.setattr(bridge.httpx,"AsyncClient",client)
    async def run():
        async with original(transport=httpx.ASGITransport(app=bridge.app),base_url="http://frontend") as session:
            response=await session.post("/v1/"+protocol,json=request_body(protocol,stream))
            assert response.status_code==200,response.text
            if stream:
                events = [json.loads(line[6:]) for line in response.text.splitlines()
                          if line.startswith("data: ") and line != "data: [DONE]"]
                if protocol == "chat/completions":
                    fragments = [c.get("delta", {}).get("content") or "" for event in events for c in event["choices"]]
                elif protocol == "responses":
                    fragments = [e["delta"] for e in events if e["type"] == "response.output_text.delta"]
                else:
                    fragments = [e["delta"].get("text", "") for e in events if e["type"] == "content_block_delta"]
                assert "".join(fragments) == "北京。"
                usage = [e.get("response", e)["usage"] for e in events if e.get("response", e).get("usage")][-1]
            else:
                payload = response.json()
                assert "北京" in json.dumps(payload, ensure_ascii=False)
                usage_key = "completion_tokens" if protocol == "chat/completions" else "output_tokens"
                assert payload["usage"][usage_key] == len(bridge.TOKENIZER.encode("北京。")) + 1
                usage = payload["usage"]
            hits = cached or 0
            if protocol == "chat/completions":
                assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_cache_hit_tokens"] == hits
                assert usage["prompt_cache_miss_tokens"] == usage["prompt_tokens"] - hits
            elif protocol == "responses":
                assert usage["input_tokens_details"]["cached_tokens"] == hits
            else:
                assert usage["cache_read_input_tokens"] == hits
                assert usage["input_tokens"] == len(captured[0]["prompt_token_ids"]) - hits
    asyncio.run(run())
    assert len(captured)==1


@pytest.mark.parametrize("count", [-1, 100, True, "4", 1.5])
def test_invalid_backend_cache_counts_are_not_forwarded(count):
    with pytest.raises(RequestError) as err:
        bridge.validate_cache_count(count, 10)
    assert err.value.status_code == 502


def test_model_alias_rejects_v4():
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=bridge.app),base_url="http://frontend") as session:
            body=request_body("chat/completions");body["model"]="DeepSeek-V4-Pro"
            response=await session.post("/v1/chat/completions",json=body)
            assert response.status_code==400
    asyncio.run(run())


@pytest.mark.parametrize("choice", ["auto", "required", {"type": "function", "function": {"name": "weather"}}])
def test_non_strict_tools_reach_backend(choice):
    body = request_body("chat/completions")
    body.update(tools=[{"type": "function", "function": {"name": "weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}], tool_choice=choice)
    prepared = prepare_request("chat_completions", json.dumps(body).encode(), options=bridge.OPTIONS)
    command = bridge.encode_request(prepared, {"max_model_len": 4096, "max_tokens": 4095})
    assert command["prompt_token_ids"][0] == 0
    assert command["prompt_token_ids"].count(0) == 1
    assert command["max_tokens"] == 16


def test_strict_tool_schema_is_not_silently_ignored():
    body = request_body("chat/completions")
    body["tools"] = [{"type": "function", "function": {"name": "weather", "strict": True,
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"], "additionalProperties": False}}}]
    prepared = prepare_request("chat_completions", json.dumps(body).encode(), options=bridge.OPTIONS)
    with pytest.raises(RequestError, match="Strict tool"):
        bridge.encode_request(prepared, {"max_model_len": 4096, "max_tokens": 4095})


def test_json_constraint_is_not_silently_ignored():
    body = request_body("chat/completions")
    body["messages"][0]["content"] = "请用 JSON 回答中国的首都。"
    body["response_format"] = {"type": "json_object"}
    prepared = prepare_request("chat_completions", json.dumps(body).encode(), options=bridge.OPTIONS)
    with pytest.raises(RequestError, match="Constrained decoding"):
        bridge.encode_request(prepared, {"max_model_len": 4096, "max_tokens": 4095})


def test_first_text_reaches_client_before_backend_finishes(monkeypatch):
    original = httpx.AsyncClient
    release = asyncio.Event()
    ids = bridge.TOKENIZER.encode("Hello there. This is an incremental output test.")

    class Events(httpx.AsyncByteStream):
        async def __aiter__(self):
            def frame(**event):
                return f"data: {json.dumps(event)}\n\n".encode()

            yield frame(type="ready", prompt_tokens=16)
            for token in ids:
                yield frame(type="token", id=token)
            await asyncio.wait_for(release.wait(), timeout=5)
            yield frame(type="finish", finish_reason="length", generated_tokens=len(ids))

    def engine(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"max_model_len":512,"max_tokens":128,"token_streaming":True})
        assert request.url.path == "/infer_stream"
        return httpx.Response(200, headers={"Content-Type":"text/event-stream"}, stream=Events())

    def client(**kwargs):
        return original(transport=httpx.MockTransport(engine), **kwargs)

    monkeypatch.setattr(bridge.httpx, "AsyncClient", client)

    async def run():
        request = prepare_request("chat_completions", json.dumps(request_body("chat/completions", True)).encode(),
                                  options=bridge.OPTIONS)
        from main import response_body
        stream = response_body(request, bridge.deepinfer_inference, bridge.TOKENIZER)
        async with aclosing(stream):
            while True:
                frame = await asyncio.wait_for(anext(stream), timeout=5)
                obj = json.loads(frame.removeprefix("data: "))
                if any(choice["delta"].get("content") for choice in obj.get("choices", [])):
                    assert not release.is_set()
                    release.set()
                    break
            tail = "".join([part async for part in stream])
        assert "length" in tail and "[DONE]" in tail

    asyncio.run(run())


def test_incomplete_backend_sse_returns_error_without_done(monkeypatch):
    original = httpx.AsyncClient

    def engine(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"max_model_len":512,"max_tokens":128,"token_streaming":True})
        return httpx.Response(200, text='data: {"type":"ready","prompt_tokens":16}\n\n')

    monkeypatch.setattr(bridge.httpx, "AsyncClient",
                        lambda **kw: original(transport=httpx.MockTransport(engine), **kw))

    async def run():
        async with original(transport=httpx.ASGITransport(app=bridge.app),base_url="http://frontend") as session:
            response = await session.post("/v1/chat/completions", json=request_body("chat/completions", True))
            assert "DeepInfer stream closed before completion" in response.text
            assert "[DONE]" not in response.text

    asyncio.run(run())
