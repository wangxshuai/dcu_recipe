"""Token ID input validation and streaming, without starting an inference server."""
import asyncio
from contextlib import aclosing
import json

import httpx
import pytest
from fastapi import FastAPI
from starlette.requests import Request

from deepinfer_app import read_backend_events
from deepinfer_generate import encode_generation, register_generate
from main import RequestError


HEALTH = dict(input_formats=["chat", "token_ids"], sampling_parameters=["ignore_eos"],
              token_streaming=True, max_tokens=12, max_model_len=14,
              recipe_capabilities=dict(input_vocab_size=100, image_token_id=97))
PAYLOAD = dict(input_ids=[11, 12], stream=True,
               sampling_params=dict(max_new_tokens=2, temperature=0, ignore_eos=True))


def test_preserves_raw_ids_without_bos_or_padding():
    req = encode_generation(PAYLOAD, HEALTH)
    assert req == dict(input_format="token_ids", prompt_token_ids=[11, 12], max_tokens=2,
                       temperature=0, ignore_eos=True)
    assert encode_generation(dict(PAYLOAD, input_ids=[12] * 12), HEALTH)["max_tokens"] == 2


@pytest.mark.parametrize("changes", [
    {"input_ids": []}, {"input_ids": [True]}, {"input_ids": [-1]}, {"input_ids": [100]},
    {"input_ids": [97]}, {"input_ids": [10] * 13}, {"stream": 1},
    {"sampling_params": {"max_new_tokens": True}},
    {"sampling_params": {"max_new_tokens": 13}},
    {"sampling_params": {"max_new_tokens": 1, "ignore_eos": 1}},
    {"sampling_params": {"max_new_tokens": 1, "temperature": float("nan")}},
])
def test_bad_input(changes):
    with pytest.raises(RequestError):
        encode_generation(dict(PAYLOAD, **changes), HEALTH)


@pytest.mark.parametrize("key", ["input_formats", "sampling_parameters", "token_streaming"])
def test_unsupported_backend(key):
    with pytest.raises(RequestError) as err:
        encode_generation(PAYLOAD, {k: v for k, v in HEALTH.items() if k != key})
    assert err.value.status_code == 503


def test_loopback_gating_immediate_eos_and_finish(monkeypatch, capsys):
    client = httpx.AsyncClient
    resumed = False

    class Events(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal resumed
            yield b'data: {"type":"ready","prompt_tokens":2,"request_id":"r1"}\n\n'
            yield b'data: {"type":"token","id":1}\n\n'
            resumed = True
            yield b'data: {"type":"token","id":3}\n\n'
            yield b'data: {"type":"finish","generated_tokens":2,"finish_reason":"length"}\n\n'

    def engine(request):
        assert request.url.path == "/infer_stream"
        assert json.loads(request.content) == encode_generation(PAYLOAD, HEALTH)
        return httpx.Response(200, stream=Events())

    async def health():
        return dict(backend=HEALTH)

    async def receive():
        return dict(type="http.request", body=json.dumps(PAYLOAD).encode(), more_body=False)

    async def run():
        app = FastAPI()
        lock = asyncio.Lock()
        register_generate(app, lock, health, read_backend_events, "http://engine", 5)
        endpoint = next(route.endpoint for route in app.routes if route.path == "/generate")
        with pytest.raises(RequestError) as exc:
            await endpoint(Request(dict(type="http", client=("192.0.2.1", 1000)), receive))
        assert exc.value.status_code == 404
        response = await endpoint(Request(dict(type="http", client=("127.0.0.1", 1000)), receive))
        async with aclosing(response.body_iterator) as it:
            ready = json.loads((await anext(it)).removeprefix("data: "))
            assert ready["meta_info"]["prompt_tokens"] == 2
            assert ready["meta_info"]["cached_tokens"] is None
            first = json.loads((await anext(it)).removeprefix("data: "))
            assert first["token_id"] == 1 and first["meta_info"]["completion_tokens"] == 1
            assert not resumed and lock.locked()
            assert json.loads((await anext(it)).removeprefix("data: "))["token_id"] == 3
            finish = json.loads((await anext(it)).removeprefix("data: "))
            assert finish["output_ids"] == [1, 3]
            assert finish["meta_info"]["finish_reason"] == "length"
            assert finish["meta_info"]["completion_tokens"] == 2
            assert await anext(it) == "data: [DONE]\n\n"
        assert not lock.locked()

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(engine), **kw))
    asyncio.run(run())
    record = json.loads(capsys.readouterr().out.split("RECIPE_GENERATE ")[-1])
    assert record["id"] == "r1" and record["prompt"] == record["generated"] == 2
    assert record["first_s"] >= 0 and record["wait_s"] >= 0
