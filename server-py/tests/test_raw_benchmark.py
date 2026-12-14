"""CPU tests for the isolated raw replay app and its DeepInfer wire contract."""

import asyncio
import hashlib
import json
import struct
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

import deepinfer_app as bridge
from parallel_recipe_tokenize import ParallelRecipeTokenizer
from profile_recipe_app import register_profile_routes
import recipe_raw_benchmark_app as replay


def request_data(prompt="hello"):
    nonce = str(uuid4())
    return dict(
        json={"model": "deepseek-flash", "prompt": prompt, "max_tokens": 16, "temperature": 0,
              "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}, "cache_salt": nonce},
        headers={"X-Request-ID": nonce},
    )


def test_archive_only_and_little_endian():
    data = request_data()
    with pytest.raises(replay.HTTPException, match="archived prompt"):
        replay.validate_request(data["json"], data["headers"]["X-Request-ID"])
    encoded = struct.pack("<II", 123, 456)
    expected = (2, hashlib.sha256(encoded).hexdigest())
    assert replay.binary_tokens([123, 456], expected) == encoded
    with pytest.raises(replay.HTTPException, match="token IDs"):
        replay.binary_tokens([456, 123], expected)
    assert replay.RAW_PATH not in {route.path for route in bridge.app.routes}


def test_newline_partitions_preserve_order_and_fallback():
    encoder = ParallelRecipeTokenizer(bridge.TOKENIZER_PATH, workers=3)
    try:
        text = "hello\n" * 24000
        encoder.enabled = False
        assert encoder.chunks(text) == [text]
        encoder.enabled = True
        assert encoder.chunks("a" * 130000) == ["a" * 130000]
        assert len(encoder.chunks(text)) == 3
        assert asyncio.run(encoder.encode(text)) == bridge.TOKENIZER.encode(text)
    finally:
        encoder.close()


@pytest.mark.parametrize("generated", [16, 15])
def test_replay_sse_usage_and_admission(tmp_path, monkeypatch, generated):
    prompt_ids = bridge.TOKENIZER.encode("hello")
    wire = struct.pack(f"<{len(prompt_ids)}I", *prompt_ids)
    monkeypatch.setitem(replay.PROMPTS, hashlib.sha256(b"hello").hexdigest(),
                        (len(prompt_ids), hashlib.sha256(wire).hexdigest()))
    monkeypatch.setenv("RAW_BENCHMARK_DIR", str(tmp_path))
    monkeypatch.setenv("DEEPINFER_RAW_TOKENIZER", str(bridge.TOKENIZER_PATH))
    called = []

    def engine(request):
        assert replay.SERIAL.locked()
        assert request.url.path == "/infer_raw_stream_benchmark"
        assert request.headers["content-type"] == "application/octet-stream"
        assert request.content == wire
        called.append(True)
        events = [dict(type="ready", prompt_tokens=len(prompt_ids), request_id="demo")]
        events += [dict(type="token", id=prompt_ids[0])] * generated
        events.append(dict(type="finish", generated_tokens=generated, finish_reason="length",
                           timing={"backend_ttft_seconds": 0.12}))
        return httpx.Response(200, text="".join(f"data: {json.dumps(event)}\n\n" for event in events))

    async def run():
        data = request_data()
        transport = httpx.ASGITransport(app=replay.app)
        remote = httpx.ASGITransport(app=replay.app, client=("192.0.2.1", 9000))
        async with replay.lifespan(replay.app), httpx.AsyncClient(transport=httpx.MockTransport(engine)) as backend:
            replay.app.state.client = backend
            async with httpx.AsyncClient(transport=remote, base_url="http://test") as external:
                assert (await external.post(replay.RAW_PATH, **data)).status_code == 403
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                async def send(**kwargs):
                    return await client.post(replay.RAW_PATH, **kwargs)
                assert (await send(json=data["json"])).status_code == 422
                assert (await send(json={**data["json"], "max_tokens": 17}, headers=data["headers"])).status_code == 422
                async with replay.SERIAL:
                    assert (await send(**data)).status_code == 409
                response = await send(**data)
                assert not replay.SERIAL.locked()
                assert (await send(**data)).status_code == 409
                assert called == [True]
                assert response.headers["x-benchmark-request-id"] == data["json"]["cache_salt"]
                log = tmp_path / "recipe_responses.jsonl"
                if generated != 16:
                    assert "expected 16" in response.text and "[DONE]" not in response.text
                    assert not log.exists()
                    return
                assert response.text.rstrip().endswith("[DONE]")
                events = [json.loads(line[6:]) for line in response.text.splitlines()
                          if line.startswith("data: ") and "[DONE]" not in line]
                assert events[-1]["usage"]["prompt_tokens"] == len(prompt_ids)
                assert events[-1]["usage"]["completion_tokens"] == 16
                row = json.loads(log.read_text())
                assert row["request_nonce"] == data["json"]["cache_salt"]
                assert row["result"]["token_ids"] == [prompt_ids[0]] * 16
                assert row["result"]["timing"]["backend_ttft_seconds"] == 0.12

    asyncio.run(run())


@pytest.mark.parametrize("suffix,complete", [("json", True), ("json.gz", True), ("json.gz", False)])
def test_profile_requires_trace_and_clock_for_each_rank(tmp_path, suffix, complete):
    async def health():
        return {"backend": dict(status="ready", context_parallel_size=16, prefill_chunk_size=81920,
                                max_model_len=263168)}

    async def run():
        app = FastAPI()
        register_profile_routes(app, tmp_path, asyncio.Lock(), health)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            plan = (await client.post("/start_profile", json={"tokens": 260000})).json()
            assert plan["chunks"] == 4 and plan["ranks"] == list(range(16))
            output = tmp_path / "captures" / plan["id"]
            for rank in plan["ranks"]:
                (output / f"rank-{rank}.{suffix}").touch()
                if complete or rank != 15:
                    (output / f"rank-{rank}.clock.json").touch()
            stop = await client.post("/stop_profile")
            assert stop.status_code == (200 if complete else 500)

    asyncio.run(run())
