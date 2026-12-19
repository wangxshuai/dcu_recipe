"""Recipe protocol/prompt/image frontend with a real, serial DeepInfer backend."""
import asyncio
import base64
import os
import math
import json
from contextlib import aclosing
from pathlib import Path

import httpx
from deepseek_recipe import (
    ConversionOptions, DeepseekV41Encoding, InferenceChunk, InferenceFinishReason,
    ModelVersion, PromptUsage, Tokenizer,
)
from main import PreparedRequest, RequestError, create_app
from deepinfer_chat import prepare_deepinfer

ROOT = Path(__file__).resolve().parents[1]
BACKEND_URL = os.environ.get("DEEPINFER_RECIPE_BACKEND", "http://127.0.0.1:18180").rstrip("/")
BACKEND_TIMEOUT = float(os.environ.get("DEEPINFER_RECIPE_TIMEOUT", "21600"))
if not math.isfinite(BACKEND_TIMEOUT) or BACKEND_TIMEOUT <= 0:
    raise ValueError("DEEPINFER_RECIPE_TIMEOUT must be a positive finite number")
TOKENIZER_PATH = Path(os.environ.get("DEEPINFER_RECIPE_TOKENIZER", str(ROOT / "static/tokenizers/v41/tokenizer.json")))
TOKENIZER = Tokenizer.from_file(str(TOKENIZER_PATH))
ENCODING = DeepseekV41Encoding().with_tokenizer(TOKENIZER)
LOCK = asyncio.Lock()


def encode_request(request: PreparedRequest, health: dict):
    options = request.inference_options
    if request.conversation_request.model_version != ModelVersion.DeepseekV41Flash:
        raise RequestError("This engine hosts DeepSeek V4.1 only")
    if options.logprobs or options.top_logprobs is not None:
        raise RequestError("This adapter does not expose protocol logprobs")
    constraint = options.output_constraint
    if constraint is not None and request.output_guard is None:
        # Protocols without a completed-output validator only support ordinary tools.
        if constraint.kind not in ("tool_call", "tool_call_required"):
            raise RequestError("Constrained decoding is not enabled in this adapter")
        tools = json.loads(constraint.schema)
        if any(tool["function"].get("strict") is True for tool in tools):
            raise RequestError("Strict tool schemas are not enabled in this adapter")
    ids = ENCODING.encode(request.conversation_request.conversation)
    if not ids or ids[0] != 0 or ids.count(0) != 1:
        raise RequestError("Recipe encoding must have exactly one leading BOS", 500)
    prompt_tokens = len(ids) + request.image_token_adjustment
    limit = request.conversation_request.resolve_max_tokens(prompt_tokens, health["max_model_len"])
    if options.max_tokens is None:
        limit = min(limit, health["max_tokens"])
    elif limit > health["max_tokens"]:
        raise RequestError(f"This engine supports at most {health['max_tokens']} output tokens")
    images = [dict(data=base64.b64encode(x.data).decode("ascii"), width=x.width, height=x.height) for x in request.images]
    sampling = dict(temperature=options.temperature if options.temperature is not None else 1.0,
                    top_p=options.top_p if options.top_p is not None else 1.0,
                    seed=options.seed if options.seed is not None else 0)
    sampling.update(request.sampling_overrides or {})
    if "top_k" in sampling and "top_k" not in health.get("sampling_parameters", []):
        if sampling.pop("top_k") != -1:
            raise RequestError("The connected DeepInfer engine does not support top_k")
    return dict(prompt_token_ids=ids, images=images, max_tokens=limit, **sampling)


async def check_backend_response(response):
    if response.status_code == 200:
        return
    await response.aread()
    try:
        message = response.json().get("error", "DeepInfer request failed")
    except ValueError:
        message = "DeepInfer request failed"
    status = 400 if response.status_code == 400 else 502
    raise RequestError(message, status)


def stream_backend(client, body):
    return read_backend_stream(client.stream("POST", BACKEND_URL + "/infer_stream", json=body))


async def read_backend_events(stream):
    """Validate the private DeepInfer SSE protocol for either request encoding."""
    async with stream as response:
        await check_backend_response(response)
        ready = False
        token_count = 0
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            try:
                event = json.loads(line[5:])
            except ValueError as error:
                raise RequestError("Invalid DeepInfer stream event", 502) from error
            if not isinstance(event, dict):
                raise RequestError("Invalid DeepInfer stream event", 502)
            kind = event.get("type")
            if kind == "error":
                raise RequestError(event.get("message", "DeepInfer generation failed"), 502)
            if not ready and kind == "ready" and type(event.get("prompt_tokens")) is int and event["prompt_tokens"] > 0:
                ready = True
            elif ready and kind == "token" and type(event.get("id")) is int and event["id"] >= 0:
                token_count += 1
            elif (ready and kind == "finish" and token_count > 0
                  and type(event.get("generated_tokens")) is int and event["generated_tokens"] == token_count
                  and event.get("finish_reason") in ("stop", "length")):
                yield event
                return
            else:
                raise RequestError("Invalid DeepInfer stream event", 502)
            yield event
        raise RequestError("DeepInfer stream closed before completion", 502)


async def read_backend_stream(stream, *, observe=None):
    """Only chat decoding needs to distinguish terminal EOS from an interior ID."""
    pending_eos = False
    async with aclosing(read_backend_events(stream)) as events:
        async for event in events:
            if observe is not None:
                observe(event)
            if event["type"] == "ready":
                yield InferenceChunk.ready(prompt_usage=PromptUsage(prompt_tokens=event["prompt_tokens"]),
                                           system_fingerprint="deepinfer-hcu-recipe")
            elif event["type"] == "token":
                if pending_eos:
                    yield InferenceChunk.tokens([1])
                pending_eos = event["id"] == 1
                if not pending_eos:
                    yield InferenceChunk.tokens([event["id"]])
            else:
                stopped = event["finish_reason"] == "stop"
                if pending_eos:
                    yield InferenceChunk.text("", token_count=1) if stopped else InferenceChunk.tokens([1])
                yield InferenceChunk.finish(InferenceFinishReason.Stop if stopped else InferenceFinishReason.Length)


async def deepinfer_inference(request: PreparedRequest):
    async with LOCK:
        async with httpx.AsyncClient(timeout=BACKEND_TIMEOUT, trust_env=False) as client:
            try:
                health_response = await client.get(BACKEND_URL + "/health")
                health_response.raise_for_status()
                health = health_response.json()
                body = encode_request(request, health)
                if request.stream and health.get("token_streaming") is True:
                    chunks = stream_backend(client, body)
                    try:
                        async for chunk in chunks:
                            yield chunk
                    finally:
                        await chunks.aclose()
                    return
                response = await client.post(BACKEND_URL + "/infer", json=body)
                await check_backend_response(response)
            except httpx.HTTPError as error:
                raise RequestError("DeepInfer backend is unavailable", 503) from error
            result = response.json()
    if not result.get("token_ids") or not result.get("finite_logprobs"):
        raise RequestError("DeepInfer returned empty or non-finite generation", 502)
    yield InferenceChunk.ready(prompt_usage=PromptUsage(prompt_tokens=result["prompt_tokens"]),
                               system_fingerprint="deepinfer-hcu-recipe")
    # Decoding belongs to Recipe's Rust stream processor, not the GPU backend.
    # Account for a final real EOS without exposing its spelling as response text.
    ids = result["token_ids"]
    terminal_eos = result["finish_reason"] == "stop" and ids[-1] == 1
    content_ids = ids[:-1] if terminal_eos else ids
    if content_ids:
        yield InferenceChunk.tokens(content_ids)
    if terminal_eos:
        yield InferenceChunk.text("", token_count=1)
    reason = InferenceFinishReason.Stop if result["finish_reason"] == "stop" else InferenceFinishReason.Length
    yield InferenceChunk.finish(reason)


OPTIONS = (ConversionOptions().with_default_thinking_mode(False)
    .with_model_versions_by_name({"DeepSeek-V4.1-Flash": ModelVersion.DeepseekV41Flash,
                                 "deepseek-flash": ModelVersion.DeepseekV41Flash,
                                 "deepseek-v41": ModelVersion.DeepseekV41Flash}))
app = create_app(infer=deepinfer_inference, options=OPTIONS, output_tokenizer=TOKENIZER, prepare=prepare_deepinfer)


@app.get("/health")
async def health():
    async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
        try:
            response = await client.get(BACKEND_URL + "/health")
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise RequestError("DeepInfer backend is unavailable", 503) from error
    backend = response.json()
    mode = "incremental token SSE" if backend.get("token_streaming") is True else "buffered SSE after real generation"
    return {"frontend": "dcu_recipe", "mock": False, "backend": backend, "engine_mode": "serial", "streaming": mode}

if os.environ.get("DEEPINFER_RECIPE_ENABLE_GENERATE") == "1":
    from deepinfer_generate import register_generate

    register_generate(app, LOCK, health, read_backend_events, BACKEND_URL, BACKEND_TIMEOUT)

PROFILE_DIR = os.environ.get("DEEPINFER_PREFILL_CAPTURE_DIR")
if PROFILE_DIR:
    from profile_recipe_app import register_profile_routes

    register_profile_routes(app, Path(PROFILE_DIR).resolve(), LOCK, health)
