"""Recipe protocol/prompt/image frontend with a real, serial DeepInfer backend."""
import asyncio
import base64
import os
import math
import json
from pathlib import Path

import httpx
from deepseek_recipe import (
    ConversionOptions, DeepseekV41Encoding, InferenceChunk, InferenceFinishReason,
    ModelVersion, PromptUsage, Tokenizer,
)
from main import PreparedRequest, RequestError, create_app

ROOT = Path(__file__).resolve().parents[1]
BACKEND_URL = os.environ.get("DEEPINFER_RECIPE_BACKEND", "http://127.0.0.1:18180").rstrip("/")
BACKEND_UDS = os.environ.get("DEEPINFER_RECIPE_UDS")
if BACKEND_UDS and not Path(BACKEND_UDS).is_absolute():
    raise ValueError("DEEPINFER_RECIPE_UDS must be an absolute local socket path")
BACKEND_TIMEOUT = float(os.environ.get("DEEPINFER_RECIPE_TIMEOUT", "21600"))
if not math.isfinite(BACKEND_TIMEOUT) or BACKEND_TIMEOUT <= 0:
    raise ValueError("DEEPINFER_RECIPE_TIMEOUT must be a positive finite number")
TOKENIZER_PATH = Path(os.environ.get("DEEPINFER_RECIPE_TOKENIZER", str(ROOT / "static/tokenizers/v41/tokenizer.json")))


def load_tokenizer(path):
    # This checkpoint spells image token129264 <｜deepseek_image｜>, whereas
    # Recipe's rendered special range is <｜image｜>. Normalize the added-token
    # alias in memory only; all IDs, BPE weights and the checkpoint stay intact.
    data = json.loads(Path(path).read_text())
    images = [x for x in data["added_tokens"] if x["id"] == 129264]
    if len(images) != 1 or images[0]["content"] not in ("<｜image｜>", "<｜deepseek_image｜>"):
        raise ValueError("V4.1 tokenizer must define the expected image token129264")
    if any(x["content"] == "<｜image｜>" and x["id"] != 129264 for x in data["added_tokens"]):
        raise ValueError("Conflicting V4.1 image token alias")
    images[0].update(content="<｜image｜>", special=True)
    tokenizer = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
    for spelling, expected in (("<｜begin▁of▁sentence｜>", 0), ("<｜end▁of▁sentence｜>", 1), ("<｜image｜>", 129264)):
        if tokenizer.encode(spelling) != [expected]:
            raise ValueError("V4.1 tokenizer special-token IDs differ from the adapter contract")
    return tokenizer


TOKENIZER = load_tokenizer(TOKENIZER_PATH)
ENCODING = DeepseekV41Encoding().with_tokenizer(TOKENIZER)
LOCK = asyncio.Lock()
MAX_REQUEST_BYTES = int(os.environ.get("DEEPINFER_RECIPE_MAX_REQUEST_BYTES", str(32 << 20)))


def backend_client(timeout):
    transport = {"transport": httpx.AsyncHTTPTransport(uds=BACKEND_UDS)} if BACKEND_UDS else {}
    return httpx.AsyncClient(timeout=timeout, trust_env=False, **transport)


def encode_request(request: PreparedRequest, health: dict):
    options = request.inference_options
    if request.conversation_request.model_version != ModelVersion.DeepseekV41Flash:
        raise RequestError("This engine hosts DeepSeek V4.1 only")
    if options.logprobs or options.top_logprobs is not None:
        raise RequestError("This adapter does not expose protocol logprobs")
    constraint = options.output_constraint
    if constraint is not None:
        # Non-strict tool requests use Recipe's prompt and output parser. Never
        # silently promise a grammar/schema guarantee that the engine did not run.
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
    return dict(prompt_token_ids=ids, images=images, max_tokens=limit,
                temperature=options.temperature if options.temperature is not None else 1.0,
                top_p=options.top_p if options.top_p is not None else 1.0,
                seed=options.seed if options.seed is not None else 0)


def validate_result(result, body, health):
    if not isinstance(result, dict):
        raise RequestError("Invalid DeepInfer response", 502)
    ids = result.get("token_ids")
    vocab = health.get("input_vocab_size", 131072)
    if (not isinstance(ids, list) or not ids or len(ids) > body["max_tokens"]
            or any(type(x) is not int or not 0 <= x < vocab for x in ids)
            or result.get("finite_logprobs") is not True
            or type(result.get("prompt_tokens")) is not int
            or not len(body["prompt_token_ids"]) <= result["prompt_tokens"] <= health["max_model_len"] - len(ids)
            or result.get("generated_tokens") != len(ids)
            or result.get("finish_reason") not in ("stop", "length")):
        raise RequestError("DeepInfer returned invalid or non-finite generation", 502)


async def deepinfer_inference(request: PreparedRequest):
    # Full generation is serial. SSE transports the returned real text; it does
    # not claim incremental model-token streaming or concurrent engine scheduling.
    async with LOCK:
        async with backend_client(BACKEND_TIMEOUT) as client:
            try:
                health_response = await client.get(BACKEND_URL + "/health")
                health_response.raise_for_status()
                health = health_response.json()
                body = encode_request(request, health)
                response = await client.post(BACKEND_URL + "/infer", json=body)
            except httpx.HTTPError as error:
                raise RequestError("DeepInfer backend is unavailable", 503) from error
            if response.status_code != 200:
                try:
                    message = response.json().get("error", "DeepInfer request failed")
                except ValueError:
                    message = "DeepInfer request failed"
                status = response.status_code if response.status_code in (400, 413, 429, 503) else 502
                raise RequestError(str(message), status)
            try:
                result = response.json()
            except ValueError as error:
                raise RequestError("Invalid DeepInfer response", 502) from error
            validate_result(result, body, health)
    yield InferenceChunk.ready(prompt_usage=PromptUsage(prompt_tokens=result["prompt_tokens"]),
                               system_fingerprint="deepinfer-hcu-recipe")
    # Decoding belongs to Recipe's Rust stream processor, not the GPU backend.
    # Account for a final real EOS without exposing its spelling as response text.
    ids = result["token_ids"]
    terminal_eos = result["finish_reason"] == "stop" and ids[-1] == health.get("eos_token_id", 1)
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
app = create_app(infer=deepinfer_inference, options=OPTIONS, output_tokenizer=TOKENIZER,
                 max_request_bytes=MAX_REQUEST_BYTES)


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": name, "object": "model"} for name in
            ("deepseek-v41", "deepseek-flash", "DeepSeek-V4.1-Flash")]}


@app.get("/health")
async def health():
    async with backend_client(5) as client:
        try:
            response = await client.get(BACKEND_URL + "/health")
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise RequestError("DeepInfer backend is unavailable", 503) from error
    return {"frontend": "dcu_recipe", "mock": False, "backend": response.json(),
            "engine_mode": "serial", "streaming": "buffered SSE after real generation"}
