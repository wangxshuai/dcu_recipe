"""Token ID input validation and streaming, without starting an inference server."""
import asyncio
from contextlib import aclosing, nullcontext
import json

import httpx
import pytest
from fastapi import FastAPI
from starlette.requests import Request

from deepinfer_app import read_backend_events
from deepinfer_backends import BackendPool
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


@pytest.mark.parametrize("cached", [None, 0, 1])
def test_loopback_gating_immediate_eos_and_finish(monkeypatch, capsys, cached):
    client = httpx.AsyncClient
    resumed = False

    class Events(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal resumed
            yield b'data: {"type":"ready","prompt_tokens":2,"request_id":"r1"}\n\n'
            yield b'data: {"type":"token","id":1}\n\n'
            resumed = True
            yield b'data: {"type":"token","id":3}\n\n'
            finish = dict(type="finish", generated_tokens=2, finish_reason="length")
            if cached is not None:
                finish["cached_tokens"] = cached
            yield f"data: {json.dumps(finish)}\n\n".encode()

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
        pool = BackendPool({"DEEPINFER_RECIPE_BACKEND": "http://engine"})
        register_generate(app, pool, health, read_backend_events, 5)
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
            assert not resumed and pool.slots.locked()
            assert json.loads((await anext(it)).removeprefix("data: "))["token_id"] == 3
            finish = json.loads((await anext(it)).removeprefix("data: "))
            assert finish["output_ids"] == [1, 3]
            assert finish["meta_info"]["finish_reason"] == "length"
            assert finish["meta_info"]["completion_tokens"] == 2
            assert finish["meta_info"]["cached_tokens"] == cached
            assert await anext(it) == "data: [DONE]\n\n"
        assert not pool.slots.locked()

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(engine), **kw))
    asyncio.run(run())
    record = json.loads(capsys.readouterr().out.split("RECIPE_GENERATE ")[-1])
    assert record["id"] == "r1" and record["prompt"] == record["generated"] == 2
    assert record["first_s"] >= 0 and record["wait_s"] >= 0
    assert record["backend_index"] == 0
    assert record["cached_tokens"] == cached


@pytest.mark.parametrize("with_lifespan", [False, True])
def test_chat_and_raw_share_slots_and_release_on_close(monkeypatch, with_lifespan):
    import deepinfer_app as bridge
    from types import SimpleNamespace

    client = httpx.AsyncClient
    pool = BackendPool({"DEEPINFER_RECIPE_BACKENDS": "http://a,http://b"})
    monkeypatch.setattr(bridge, "POOL", pool)
    monkeypatch.setattr(bridge, "encode_request", lambda *_: {"prompt_token_ids": [0, 10]})
    hosts, closed = [], []

    class Events(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"type":"ready","prompt_tokens":2,"request_id":"r1"}\n\n'
            pytest.fail("Unexpected read after disconnect")

        async def aclose(self):
            closed.append(True)

    def engine(request):
        if request.url.path == "/health":
            return httpx.Response(200, json=HEALTH)
        assert request.url.path == "/infer_stream"
        hosts.append(request.url.host)
        return httpx.Response(200, stream=Events())

    async def receive():
        return dict(type="http.request", body=json.dumps(PAYLOAD).encode(), more_body=False)

    async def requests(app):
        register_generate(app, pool, bridge._health, read_backend_events, 5)
        endpoint = next(route.endpoint for route in app.routes if route.path == "/generate")
        async with aclosing(bridge.deepinfer_inference(SimpleNamespace(stream=True))) as chat:
            await anext(chat)
            response = await endpoint(Request(dict(type="http", client=("127.0.0.1", 1)), receive))
            async with aclosing(response.body_iterator) as raw:
                await anext(raw)
                status = await bridge.health()
                assert status["backend"] == HEALTH and status["backends"] == [HEALTH, HEALTH]
                assert status["backend_inflight"] == [1, 1] and pool.slots.locked()
                assert hosts == ["a", "b"]
            assert pool.active == [1, 0]
        assert pool.active == [0, 0] and len(closed) == 2

    async def run():
        app = FastAPI(lifespan=pool.lifespan)
        async with app.router.lifespan_context(app) if with_lifespan else nullcontext():
            await requests(app)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(engine), **kw))
    asyncio.run(run())


def test_lifespan_client_is_stateless_and_closed_once(monkeypatch):
    import deepinfer_app as bridge

    original = httpx.AsyncClient
    clients, probes = [], []

    def engine(request):
        assert request.url.path == "/health"
        assert "cookie" not in request.headers and "authorization" not in request.headers
        assert request.extensions["timeout"]["read"] == 5
        probes.append(request.url.host)
        return httpx.Response(200, json=HEALTH, headers={"Set-Cookie": "session=backend; Path=/"})

    def make_client(**kwargs):
        client = original(transport=httpx.MockTransport(engine), **kwargs)
        clients.append(client)
        return client

    async def run():
        async with bridge.app.router.lifespan_context(bridge.app):
            async with original(transport=httpx.ASGITransport(app=bridge.app), base_url="http://frontend") as frontend:
                for user in ("a", "b"):
                    response = await frontend.get("/health", headers={"Cookie": "session=" + user,
                                                                      "Authorization": "Bearer " + user})
                    assert response.status_code == 200
            assert len(probes) == 2 * len(bridge.POOL.urls)
            assert len(clients) == 1 and not clients[0].is_closed and not clients[0].cookies
        assert clients[0].is_closed

    monkeypatch.setattr(httpx, "AsyncClient", make_client)
    asyncio.run(run())
