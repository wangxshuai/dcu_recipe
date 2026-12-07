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
BACKEND_TIMEOUT = float(os.environ.get("DEEPINFER_RECIPE_TIMEOUT", "21600"))
if not math.isfinite(BACKEND_TIMEOUT) or BACKEND_TIMEOUT <= 0:
    raise ValueError("DEEPINFER_RECIPE_TIMEOUT must be a positive finite number")
TOKENIZER_PATH = Path(os.environ.get("DEEPINFER_RECIPE_TOKENIZER", str(ROOT / "static/tokenizers/v41/tokenizer.json")))

def load_tokenizer(path):
    # The checkpoint uses a different spelling for Recipe's image token129264.
    data = json.loads(path.read_text())
    for token in data["added_tokens"]:
        if token["id"] == 129264 and token["content"] == "<｜deepseek_image｜>":
            token.update(content="<｜image｜>", special=True)
    return Tokenizer.from_str(json.dumps(data, ensure_ascii=False))


TOKENIZER = load_tokenizer(TOKENIZER_PATH)
ENCODING = DeepseekV41Encoding().with_tokenizer(TOKENIZER)
LOCK = asyncio.Lock()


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


async def deepinfer_inference(request: PreparedRequest):
    # Full generation is serial. SSE transports the returned real text; it does
    # not claim incremental model-token streaming or concurrent engine scheduling.
    async with LOCK:
        async with backend_client(BACKEND_TIMEOUT) as client:
            try:
                health_response = await client.get(BACKEND_URL + "/health")
                health_response.raise_for_status()
                body = encode_request(request, health_response.json())
                response = await client.post(BACKEND_URL + "/infer", json=body)
            except httpx.HTTPError as error:
                raise RequestError("DeepInfer backend is unavailable", 503) from error
            if response.status_code != 200:
                try:
                    message = response.json().get("error", "DeepInfer request failed")
                except ValueError:
                    message = "DeepInfer request failed"
                raise RequestError(str(message), 400 if response.status_code == 400 else 502)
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
app = create_app(infer=deepinfer_inference, options=OPTIONS, output_tokenizer=TOKENIZER)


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
