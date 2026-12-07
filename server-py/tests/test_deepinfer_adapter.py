"""CPU integration tests: real Rust preprocessing with an explicitly fake HTTP engine."""
import asyncio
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
@pytest.mark.parametrize("stream", [False, True])
def test_real_rust_to_token_http_and_response(monkeypatch, protocol, stream):
    original = httpx.AsyncClient
    captured = []
    def engine(request):
        if request.url.path == "/health":
            return httpx.Response(200,json={"max_model_len":512,"max_tokens":128})
        assert request.url.path == "/infer"
        body=json.loads(request.content);captured.append(body)
        assert body["prompt_token_ids"][0] == 0 and body["prompt_token_ids"].count(0) == 1
        assert body["max_tokens"] == 16 and body["images"] == []
        ids = bridge.TOKENIZER.encode("北京。") + [1]
        return httpx.Response(200,json={"token_ids":ids,
            "generated_tokens":len(ids),"prompt_tokens":len(body["prompt_token_ids"]),"finite_logprobs":True,"finish_reason":"stop"})
    def client(**kwargs):
        return original(transport=httpx.MockTransport(engine),**kwargs)
    monkeypatch.setattr(bridge.httpx,"AsyncClient",client)
    async def run():
        async with original(transport=httpx.ASGITransport(app=bridge.app),base_url="http://frontend") as session:
            response=await session.post("/v1/"+protocol,json=request_body(protocol,stream))
            assert response.status_code==200,response.text
            text=response.text if stream else json.dumps(response.json(),ensure_ascii=False)
            assert "北京" in text and "Hello world" not in text
            assert "<｜end▁of▁sentence｜>" not in text
            if not stream:
                payload = response.json()
                usage_key = "output_tokens" if protocol == "responses" else "completion_tokens"
                if protocol == "messages":
                    usage_key = "output_tokens"
                assert payload["usage"][usage_key] == len(bridge.TOKENIZER.encode("北京。")) + 1
            if stream: assert "data:" in text
    asyncio.run(run())
    assert len(captured)==1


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
