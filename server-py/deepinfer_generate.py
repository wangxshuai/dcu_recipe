"""Opt-in Recipe token-ID streaming on the normal DeepInfer inference path."""
import json
import math
from contextlib import aclosing
from time import perf_counter

import httpx
from fastapi import Request
from fastapi.responses import StreamingResponse
from main import RequestError, sse_frame


def encode_generation(body, backend):
    if (not isinstance(body, dict) or set(body) != {"input_ids", "sampling_params", "stream"}
            or body["stream"] is not True):
        raise RequestError("Expected input_ids, sampling_params and stream=true")
    if (backend.get("token_streaming") is not True or "token_ids" not in backend.get("input_formats", [])
            or "ignore_eos" not in backend.get("sampling_parameters", [])):
        raise RequestError("DeepInfer does not support token-ID streaming with ignore_eos", 503)
    ids = body["input_ids"]
    params = body["sampling_params"]
    if not isinstance(ids, list) or not ids:
        raise RequestError("input_ids must be a nonempty list of token IDs")
    if not isinstance(params, dict) or set(params) - {"max_new_tokens", "temperature", "ignore_eos"}:
        raise RequestError("Invalid sampling_params")
    limit = params.get("max_new_tokens")
    temperature = params.get("temperature", 0)
    ignore_eos = params.get("ignore_eos", False)
    if type(limit) is not int or not 1 <= limit <= backend["max_tokens"]:
        raise RequestError(f"max_new_tokens must be 1..{backend['max_tokens']}")
    if len(ids) + limit > backend["max_model_len"]:
        raise RequestError(f"prompt {len(ids)} + output {limit} exceeds context {backend['max_model_len']}")
    if type(temperature) not in (int, float) or not 0 <= temperature < math.inf:
        raise RequestError("temperature must be finite and nonnegative")
    if type(ignore_eos) is not bool:
        raise RequestError("ignore_eos must be a boolean")
    caps = backend.get("recipe_capabilities", {})
    vocab = caps.get("input_vocab_size")
    if type(vocab) is not int or vocab < 1:
        raise RequestError("Missing DeepInfer input vocabulary size", 502)
    image = caps.get("image_token_id")
    if any(type(i) is not int or not 0 <= i < vocab or i == image for i in ids):
        raise RequestError("Expected valid text token IDs without image placeholders")
    return dict(input_format="token_ids", prompt_token_ids=ids, max_tokens=limit,
                temperature=temperature, ignore_eos=ignore_eos)


def register_generate(app, lock, health, read_events, backend_url, timeout):
    @app.post("/generate", include_in_schema=False)
    async def generate(request: Request):
        if not request.client or request.client.host not in ("127.0.0.1", "::1"):
            raise RequestError("Not found", 404)
        try:
            payload = await request.json()
        except (ValueError, UnicodeError) as exc:
            raise RequestError("Invalid JSON body") from exc
        body = encode_generation(payload, (await health())["backend"])

        async def stream():
            output = []
            first = None
            locked = None
            meta = dict(completion_tokens=0, cached_tokens=None, num_retractions=None)
            try:
                waiting = perf_counter()
                async with lock:
                    locked = perf_counter()
                    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                        req = client.stream("POST", backend_url + "/infer_stream", json=body)
                        async with aclosing(read_events(req)) as events:
                            async for ev in events:
                                packet = {"meta_info": meta}
                                if ev["type"] == "ready":
                                    if ev["prompt_tokens"] != len(body["prompt_token_ids"]):
                                        raise RequestError("DeepInfer prompt length mismatch", 502)
                                    meta.update(prompt_tokens=ev["prompt_tokens"], id=ev.get("request_id"))
                                elif ev["type"] == "token":
                                    if first is None:
                                        first = perf_counter() - locked
                                    output.append(ev["id"])
                                    packet["token_id"] = ev["id"]
                                    meta["completion_tokens"] = len(output)
                                else:
                                    meta["finish_reason"] = ev["finish_reason"]
                                    packet["output_ids"] = output
                                for key in ("cached_tokens", "num_retractions"):
                                    if key in ev:
                                        meta[key] = ev[key]
                                yield sse_frame(None, json.dumps(packet, separators=(",", ":")))
                yield sse_frame(None, "[DONE]")
            except (httpx.HTTPError, RequestError) as exc:
                message = str(exc) if isinstance(exc, RequestError) else "DeepInfer backend unavailable"
                yield sse_frame(None, json.dumps({"error": message}))
            finally:
                print("RECIPE_GENERATE", json.dumps(dict(
                    id=meta.get("id"), prompt=meta.get("prompt_tokens"), generated=len(output),
                    wait_s=None if locked is None else locked - waiting, first_s=first,
                    finish_reason=meta.get("finish_reason"))), flush=True)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
