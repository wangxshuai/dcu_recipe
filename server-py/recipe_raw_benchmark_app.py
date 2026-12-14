"""Private, single-worker replay of the two archived DeepInfer TTFT requests."""

import asyncio
from array import array
from contextlib import asynccontextmanager, closing
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from uuid import UUID

import httpx
import orjson
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from deepinfer_app import BACKEND_URL, OPTIONS, PROFILE_DIR, TOKENIZER, health, read_backend_stream
from main import InferenceStreamingResponse, RequestError, prepare_request, request_error_payload, response_body
from parallel_recipe_tokenize import ParallelRecipeTokenizer

# UTF-8 prompt digest -> (token count, digest of DeepInfer's little-endian uint32 payload).
PROMPTS = {
    "e103408d7106d6bbb6eb6e5c39af055640b7c5627db3336b814c71f71b7404c2": (
        130000, "3f2ad0fc4caf827929d8fd66170b59b35387be08c992999cac0997fca1637daa",
    ),
    "315db192abf9c9453a64ec1aba186c8763398d937ee582b1a9de48e060961eef": (
        260000, "77c46a3f5a227f0e271553617787446a95baa8033f2ac2574025fc5e823b6d6b",
    ),
}
RAW_PATH = "/v1/raw/completions"
SERIAL = asyncio.Lock()
# Recipe formats the response only. The input goes directly to the model tokenizer.
RESPONSE_REQUEST = prepare_request(
    "chat_completions",
    orjson.dumps({
        "model": "deepseek-flash", "messages": [{"role": "user", "content": ""}],
        "max_tokens": 16, "stream": True, "stream_options": {"include_usage": True},
    }),
    options=OPTIONS,
)


@asynccontextmanager
async def lifespan(app):
    root = Path(os.environ["RAW_BENCHMARK_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = os.environ.get("DEEPINFER_RAW_TOKENIZER")
    if not tokenizer:
        # Existing measurement directories point at the model checkpoint.
        audit = json.loads((root / "interface_and_tokenizer.json").read_bytes())
        tokenizer = Path(audit["model"]) / "tokenizer.json"
    app.state.log = root / "recipe_responses.jsonl"
    app.state.seen = set()
    with closing(ParallelRecipeTokenizer(Path(tokenizer))) as encoder:
        async with httpx.AsyncClient(timeout=900, trust_env=False) as client:
            app.state.encoder = encoder
            app.state.client = client
            yield


class ReplayGuard:
    """Keep admission, tokenization and the entire streamed response under one lock."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if not scope.get("client") or scope["client"][0] not in ("127.0.0.1", "::1"):
            return await JSONResponse({"detail": "loopback only"}, 403)(scope, receive, send)
        if scope["path"] != RAW_PATH:
            return await self.app(scope, receive, send)
        if SERIAL.locked():
            return await JSONResponse({"detail": "benchmark already running"}, 409)(scope, receive, send)
        async with SERIAL:
            await self.app(scope, receive, send)


app = FastAPI(lifespan=lifespan)
app.add_middleware(ReplayGuard)
if PROFILE_DIR:
    from profile_recipe_app import register_profile_routes

    register_profile_routes(app, Path(PROFILE_DIR).resolve(), SERIAL, health)


@app.exception_handler(RequestError)
async def backend_error(request: Request, exc: RequestError):
    return JSONResponse(request_error_payload(exc), exc.status_code)


@app.get("/raw_benchmark_health")
async def raw_benchmark_health():
    status = await health()
    status["benchmark_interface"] = {
        "isolated": True, "profiler": bool(PROFILE_DIR), "raw_input": True,
        "received": len(app.state.seen), "busy": SERIAL.locked(), "pid": os.getpid(),
        "cached_prompt_reuse": "verify full prefill in wave log",
    }
    return status


def validate_request(body, request_id):
    fields = {"model", "prompt", "temperature", "max_tokens", "stream", "stream_options", "ignore_eos", "cache_salt"}
    if not isinstance(body, dict) or set(body) != fields:
        raise HTTPException(422, "invalid benchmark request fields")
    if (body["model"] != "deepseek-flash" or not isinstance(body["prompt"], str)
            or type(body["temperature"]) not in (int, float) or body["temperature"] != 0
            or type(body["max_tokens"]) is not int or body["max_tokens"] != 16
            or body["stream"] is not True or body["ignore_eos"] is not True
            or body["stream_options"] != {"include_usage": True}
            or body["stream_options"]["include_usage"] is not True):
        raise HTTPException(422, "unexpected benchmark generation options")
    try:
        nonce = str(UUID(body["cache_salt"]))
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(422, "invalid request nonce") from exc
    if nonce != request_id:
        raise HTTPException(422, "cache_salt and X-Request-ID differ")
    digest = hashlib.sha256(body["prompt"].encode()).hexdigest()
    if digest not in PROMPTS:
        raise HTTPException(422, "expected an unmodified archived prompt")
    return nonce, digest


def binary_tokens(ids, expected):
    payload = array("I", ids)
    if payload.itemsize != 4:
        raise RuntimeError("binary token IDs require 32-bit unsigned integers")
    if sys.byteorder != "little":
        payload.byteswap()
    if (len(ids), hashlib.sha256(payload).hexdigest()) != expected:
        raise HTTPException(422, "token IDs differ from the archived input")
    return payload.tobytes()


@app.post(RAW_PATH)
async def raw_completions(request: Request):
    try:
        body = orjson.loads(await request.body())
    except orjson.JSONDecodeError as exc:
        raise HTTPException(422, "invalid benchmark JSON") from exc
    nonce, digest = validate_request(body, request.headers.get("X-Request-ID"))
    if nonce in app.state.seen:
        raise HTTPException(409, "request nonce already used")
    expected = PROMPTS[digest]
    ids = await app.state.encoder.encode(body["prompt"])
    payload = binary_tokens(ids, expected)
    app.state.seen.add(nonce)

    async def inference(_):
        result = {"token_ids": []}
        began = time.perf_counter()

        def observe(event):
            if event["type"] == "ready":
                if event["prompt_tokens"] != expected[0] or not event.get("request_id"):
                    raise RequestError("unexpected benchmark prompt usage or request ID", 502)
                result["request_id"] = event["request_id"]
            elif event["type"] == "token":
                result["token_ids"].append(event["id"])
            elif event["type"] == "finish":
                if event["generated_tokens"] != 16 or not isinstance(event.get("timing"), dict):
                    raise RequestError("expected 16 generated tokens and backend timing", 502)
                result.update(timing=event["timing"], generated_tokens=16, finish_reason=event["finish_reason"])
                row = dict(request_nonce=nonce, prompt_sha256=digest,
                           backend_http_seconds=time.perf_counter() - began, result=result)
                with app.state.log.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(row) + "\n")

        stream = app.state.client.stream(
            "POST", BACKEND_URL + "/infer_raw_stream_benchmark",
            content=payload, headers={"Content-Type": "application/octet-stream"},
        )
        chunks = read_backend_stream(stream, observe=observe)
        try:
            async for chunk in chunks:
                yield chunk
        except httpx.HTTPError as exc:
            raise RequestError("DeepInfer backend is unavailable", 503) from exc
        finally:
            await chunks.aclose()

    return InferenceStreamingResponse(
        response_body(RESPONSE_REQUEST, inference, output_tokenizer=TOKENIZER),
        media_type="text/event-stream",
        headers={"X-Benchmark-Request-ID": nonce, "Cache-Control": "no-store"},
    )
