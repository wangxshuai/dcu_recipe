"""HTTP tests for V4.1 agent conversations, with only the token engine mocked."""
import asyncio
import json

import httpx
import pytest

import deepinfer_app as bridge


NAMED = {"type": "function", "function": {"name": "weather"}}
CALLS = "\n\n<｜DSML｜ calls>\n"
INVOKE = (
    '<｜DSML｜ invoke name="weather">\n'
    '<｜DSML｜ parameter name="city" string="true">北京</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n'
)
END = "</｜DSML｜ calls>"


def chat_body(stream, choice="auto", *, strict=False):
    return {
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "请查询北京的天气。"}],
        "tools": [{"type": "function", "function": {
            "name": "weather",
            "strict": strict,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        }}],
        "tool_choice": choice,
        "max_tokens": 256,
        "stream": stream,
    }


@pytest.fixture
def chat(monkeypatch):
    original = httpx.AsyncClient
    transport = httpx.ASGITransport(app=bridge.app)

    def send(body, generated=None):
        commands = []

        def engine(request):
            if request.url.path == "/health":
                return httpx.Response(200, json={
                    "max_model_len": 8192, "max_tokens": 4096, "token_streaming": True,
                    "sampling_parameters": ["temperature", "top_p", "top_k", "max_tokens", "seed"],
                })
            assert generated is not None, "Invalid request reached the engine"
            assert request.url.path == ("/infer_stream" if body["stream"] else "/infer")
            command = json.loads(request.content)
            commands.append(command)
            count = len(command["prompt_token_ids"])
            ids = bridge.TOKENIZER.encode(generated) + [1]
            if body["stream"]:
                events = [dict(type="ready", prompt_tokens=count)]
                events.extend(dict(type="token", id=token) for token in ids)
                events.append(dict(type="finish", finish_reason="stop", generated_tokens=len(ids)))
                return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                      text="".join(f"data: {json.dumps(e)}\n\n" for e in events))
            return httpx.Response(200, json={
                "token_ids": ids, "generated_tokens": len(ids), "prompt_tokens": count,
                "finite_logprobs": True, "finish_reason": "stop",
            })

        def backend(**kwargs):
            return original(transport=httpx.MockTransport(engine), **kwargs)

        monkeypatch.setattr(bridge.httpx, "AsyncClient", backend)

        async def run():
            async with original(transport=transport, base_url="http://frontend") as client:
                return await client.post("/v1/chat/completions", json=body)

        response = asyncio.run(run())
        assert len(commands) == int(generated is not None), response.text
        return response, commands[0] if commands else None

    return send


def completion(response, stream, finish):
    """Reassemble the incremental tool arguments as a Chat Completions client would."""
    assert response.status_code == 200, response.text
    if not stream:
        choice = response.json()["choices"][0]
        assert choice["finish_reason"] == finish
        return choice["message"]
    frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert frames.pop() == "[DONE]", response.text
    choices = [c for frame in frames for c in json.loads(frame)["choices"]]
    assert [c["finish_reason"] for c in choices if c.get("finish_reason")] == [finish]
    message = {"role": choices[0]["delta"]["role"]}
    for choice in choices:
        delta = choice["delta"]
        for field in ("content", "reasoning_content"):
            if delta.get(field):
                message[field] = message.get(field, "") + delta[field]
        for part in delta.get("tool_calls") or []:
            calls = message.setdefault("tool_calls", [])
            if "id" in part:
                assert part["index"] == len(calls)
                calls.append({"id": part["id"], "type": part["type"],
                              "function": {"name": part["function"]["name"], "arguments": ""}})
            calls[part["index"]]["function"]["arguments"] += part["function"]["arguments"]
    return message


def weather_call(message):
    assert message["role"] == "assistant"
    assert not message.get("content")
    call, = message["tool_calls"]
    assert call["id"] and call["type"] == "function"
    assert call["function"]["name"] == "weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "北京"}
    return call


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("choice", ["auto", "required", NAMED, "none"])
def test_chat_tool_choice(chat, stream, choice):
    body = chat_body(stream, choice)
    if choice == NAMED:
        body["tools"].insert(0, {"type": "function", "function": {"name": "other"}})
    # V4.1 places the opening DSML block in the prompt for required/named calls.
    forced = choice in ("required", NAMED)
    generated = "晴天" if choice == "none" else ("" if forced else CALLS) + INVOKE + END
    response, command = chat(body, generated)
    ids = command["prompt_token_ids"]
    suffix = bridge.TOKENIZER.encode(CALLS)
    assert (ids[-len(suffix):] == suffix) == forced
    if choice == "none":
        message = completion(response, stream, "stop")
        assert message["content"] == "晴天" and not message.get("tool_calls")
    else:
        weather_call(completion(response, stream, "tool_calls"))


@pytest.mark.parametrize("stream", [False, True])
def test_thinking_tool_result_round_trip(chat, stream):
    body = chat_body(stream)
    body.update(chat_template_kwargs={"enable_thinking": True}, reasoning_effort="low",
                temperature=0.25, top_p=0.8, top_k=12, seed=42)
    response, command = chat(body, "需要天气数据</think>" + CALLS + INVOKE + END)
    assert command["prompt_token_ids"][-1] == bridge.TOKENIZER.encode("<think>")[0]
    for key in ("temperature", "top_p", "top_k", "seed"):
        assert command[key] == body[key]
    assistant = completion(response, stream, "tool_calls")
    assert assistant["reasoning_content"] == "需要天气数据"
    call = weather_call(assistant)
    body["messages"].extend([assistant, {"role": "tool", "tool_call_id": call["id"], "content": "晴，18°C"}])
    response, followup = chat(body, "查询完成</think>北京气温是18°C。")
    assert len(followup["prompt_token_ids"]) > len(command["prompt_token_ids"])
    message = completion(response, stream, "stop")
    assert message["reasoning_content"] == "查询完成"
    assert message["content"] == "北京气温是18°C。"
    assert not message.get("tool_calls")
    body["messages"][-1]["tool_call_id"] = "wrong-call-id"
    assert chat(body)[0].status_code == 400


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["parallel", "schema"])
def test_invalid_tool_output_is_not_exposed(chat, stream, failure):
    body = chat_body(stream, strict=failure == "schema")
    if failure == "parallel":
        body["parallel_tool_calls"] = False
        calls = INVOKE + INVOKE
    else:
        calls = INVOKE.replace('string="true">北京', 'string="false">123')
    response, _ = chat(body, CALLS + calls + END)
    if stream and response.status_code == 200:
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert events[-1]["error"]["message"]
        assert not any(c["delta"].get("tool_calls") for e in events for c in e.get("choices", []))
        assert "[DONE]" not in response.text
    else:
        assert response.status_code == 502, response.text
        assert response.json()["error"]["message"]


@pytest.mark.parametrize("stream", [False, True])
def test_valid_strict_tool_arguments(chat, stream):
    response, _ = chat(chat_body(stream, strict=True), CALLS + INVOKE + END)
    weather_call(completion(response, stream, "tool_calls"))


@pytest.mark.parametrize("choice", ["required", NAMED])
def test_thinking_rejects_forced_tool_choice(chat, choice):
    body = chat_body(False, choice)
    body["thinking"] = {"type": "enabled"}
    assert chat(body)[0].status_code == 400


def plain_chat(**kwargs):
    return dict(model="deepseek-flash", messages=[{"role": "user", "content": "Return JSON"}],
                stream=False, **kwargs)


@pytest.mark.parametrize("fields,thinking", [
    ({}, False),
    ({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}, False),
    ({"thinking": True}, True),
    ({"thinking_mode": "off"}, False),
    ({"enable_thinking": True}, True),
    ({"chat_template_kwargs": {"enable_thinking": False}}, False),
    ({"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}, True),
    ({"reasoning": {"effort": "low"}}, True),
    ({"reasoning_effort": "none"}, False),
])
def test_thinking_and_sampling(chat, fields, thinking):
    body = plain_chat(temperature=0.37, top_p=0.83, max_completion_tokens=64, seed=0, top_k=1, **fields)
    response, command = chat(body, "分析</think>OK" if thinking else "OK")
    assert command["prompt_token_ids"][-1] == bridge.TOKENIZER.encode("<think>" if thinking else "</think>")[0]
    assert command["max_tokens"] == 64
    for key in ("temperature", "top_p", "seed", "top_k"):
        assert command[key] == body[key]
    reply = completion(response, False, "stop")
    assert bool(reply.get("reasoning_content")) == thinking
    assert reply["content"] == "OK"


@pytest.mark.parametrize("fields", [
    {"max_completion_tokens": 5, "max_tokens": 6},
    {"thinking": False, "chat_template_kwargs": {"enable_thinking": True}},
    {"thinking": {"type": "enabled", "budget_tokens": 8}},
    {"top_k": True}, {"top_k": 0}, {"top_k": 4097}, {"top_p": 1.1},
    {"temperature": -1}, {"presence_penalty": 0.5}, {"parallel_tool_calls": "no"},
    {"tool_choice": "required"}, {"chat_template_kwargs": {"typo": True}},
])
def test_invalid_chat_arguments_do_not_reach_engine(chat, fields):
    assert chat(plain_chat(**fields))[0].status_code == 400


def test_top_k_needs_backend_support():
    health = {"max_model_len": 2048, "max_tokens": 512}
    for k in (-1, 16):
        request = bridge.prepare_deepinfer("chat_completions", json.dumps(plain_chat(top_k=k)).encode(),
                                           options=bridge.OPTIONS)
        if k == -1:
            assert "top_k" not in bridge.encode_request(request, health)
        else:
            with pytest.raises(bridge.RequestError, match="top_k"):
                bridge.encode_request(request, health)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["json_object", "json_schema"])
def test_validate_json_before_delivery(chat, stream, kind):
    fmt = {"type": kind}
    if kind == "json_schema":
        fmt["json_schema"] = {"name": "result", "schema": {
            "type": "object", "properties": {"x": {"type": "integer"}},
            "required": ["x"], "additionalProperties": False,
        }}
    body = plain_chat(response_format=fmt)
    body["stream"] = stream
    response, _ = chat(body, '{"x":5}')
    assert json.loads(completion(response, stream, "stop")["content"]) == {"x": 5}
    invalid, _ = chat(body, '["bad"]' if kind == "json_object" else '{"x":"bad"}')
    assert "bad" not in invalid.text
    if stream:
        assert '"error"' in invalid.text and "[DONE]" not in invalid.text
    else:
        assert invalid.status_code == 502


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("with_tools", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_json_schema_uses_recipe_object_defaults(chat, stream, with_tools, strict):
    body = plain_chat(response_format={"type": "json_schema", "json_schema": {
        "name": "result", "strict": strict,
        "schema": {"type": "object", "properties": {"x": {"type": "integer"}}},
    }})
    body["stream"] = stream
    if with_tools:
        body["tools"] = chat_body(stream)["tools"]
    valid, _ = chat(body, '{"x":1}')
    assert json.loads(completion(valid, stream, "stop")["content"]) == {"x": 1}
    for text in ('{}', '{"x":1,"extra":2}'):
        response, _ = chat(body, text)
        if not strict:
            assert json.loads(completion(response, stream, "stop")["content"]) == json.loads(text)
        elif stream:
            frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            assert frames[-1]["error"]["message"]
            assert not any(c["delta"].get("content") for f in frames for c in f.get("choices", []))
        else:
            assert response.status_code == 502
