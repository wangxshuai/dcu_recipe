"""FastAPI example with an application-supplied inference backend."""

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
import json
from time import time
from typing import Protocol
from uuid import uuid4

from anyio import CancelScope
from deepseek_recipe import (
    CalcResizeError,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ConversationRequest,
    ConversionError,
    ConversionOptions,
    DeepseekV4Encoding,
    DeepseekV41Encoding,
    ImageError,
    ImageInfo,
    ImageQuota,
    ImageResolver,
    InferenceChunk,
    InferenceFinishReason,
    InferenceOptions,
    MessagesRequest,
    MessagesResponse,
    ModelVersion,
    OpenCvImagePreprocessor,
    PromptUsage,
    ReqwestImageFetcher,
    ResponsesRequest,
    ResponsesResponse,
    SpecialToken,
    StreamProcessor,
    Tokenizer,
)
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

PROTOCOL_TYPES = {
    "chat_completions": (ChatCompletionRequest, ChatCompletionResponse),
    "responses": (ResponsesRequest, ResponsesResponse),
    "messages": (MessagesRequest, MessagesResponse),
}

def conversion_options() -> ConversionOptions:
    """Return the example server's conversion options.

    They are the library defaults, which accept the model names
    `DeepSeek-V4-Pro` and `DeepSeek-V4.1-Flash`, plus the DeepSeek API model
    names `deepseek-v4-pro` and `deepseek-flash`.
    """
    return (
        ConversionOptions()
        .with_model_alias("deepseek-v4-pro", ModelVersion.DeepseekV4Pro)
        .with_model_alias("deepseek-flash", ModelVersion.DeepseekV41Flash)
    )


# The prompt encoding for each `ConversationRequest.model_version` value.
PROMPT_ENCODINGS = {
    ModelVersion.DeepseekV4Pro: DeepseekV4Encoding,
    ModelVersion.DeepseekV41Flash: DeepseekV41Encoding,
}


class OutputGuard(Protocol):
    """Optional checks on a protocol reply before sending constrained data."""

    def hold(self, delta: dict) -> bool: ...
    def validate(self, reply: dict) -> None: ...


@dataclass(frozen=True)
class PreparedRequest:
    """The example server's rendered input and protocol response settings."""

    protocol: str
    conversation_request: ConversationRequest
    prompt: str
    images: list[ImageInfo]
    image_token_adjustment: int
    model: str
    sampling_overrides: dict[str, float | int] | None = None
    output_guard: OutputGuard | None = None

    @property
    def stream(self) -> bool:
        return self.conversation_request.stream

    @property
    def inference_options(self) -> InferenceOptions:
        return self.conversation_request.inference_options


Inference = Callable[[PreparedRequest], AsyncIterator[InferenceChunk | PromptUsage]]


class RequestError(Exception):
    """A request preparation failure with an HTTP status chosen by the server."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def prepare_request(
    protocol: str,
    body: bytes,
    *,
    options: ConversionOptions | None = None,
) -> PreparedRequest:
    """Convert a protocol request, render its prompt, and resolve its images.

    `options` configures Rust conversion, including the web-search behavior of
    the Responses and Messages protocols and the accepted model names. It
    defaults to `conversion_options()`, which drops Responses `web_search`
    declarations, rejects Messages `web_search` declarations, and accepts the
    DeepSeek API model names. Conversion resolves the target model version from
    the request's model name, and that version selects the prompt encoding.
    """
    request_type, _ = PROTOCOL_TYPES[protocol]
    try:
        request = request_type(body)
    except ValueError as error:
        raise RequestError(str(error)) from error
    model = request.model
    if options is None:
        options = conversion_options()
    converted = request.convert(options)
    encoding_type = PROMPT_ENCODINGS[converted.model_version]
    rendered = encoding_type().render_conversation(converted.conversation)
    images = []
    image_token_adjustment = 0
    if rendered.image_sources:
        try:
            resolver = ImageResolver(ReqwestImageFetcher(), OpenCvImagePreprocessor())
            multimodal = resolver.resolve(rendered.image_sources, ImageQuota())
        except ImageError as error:
            status_code = 500 if error.kind in {"Client", "TokenBudget"} else 400
            raise RequestError(str(error), status_code) from error
        images = multimodal.images
        try:
            image_token_adjustment = multimodal.image_token_adjustment()
        except CalcResizeError as error:
            raise RequestError(str(error), 500) from error
    return PreparedRequest(
        protocol,
        converted,
        rendered.prompt,
        images,
        image_token_adjustment,
        model,
    )


class InferenceStreamingResponse(StreamingResponse):
    """Close the response iterator after a disconnect or a failed send."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                await self.body_iterator.aclose()


async def mock_inference(request: PreparedRequest) -> AsyncIterator[InferenceChunk]:
    """Produce a fixed answer for the example server."""
    yield InferenceChunk.ready()
    if request.prompt.endswith(SpecialToken.ThinkingStart.default_str()):
        yield InferenceChunk.text(SpecialToken.ThinkingEnd.default_str(), token_count=1)
    yield InferenceChunk.text("Hello ", token_count=1)
    yield InferenceChunk.text("world!", token_count=1)
    yield InferenceChunk.finish(finish_reason=InferenceFinishReason.Stop)


def with_final_prompt_usage(protocol: str, text: str, prompt: PromptUsage) -> str:
    """Update terminal SSE usage when the backend learns cache hits after ready."""
    data = json.loads(text)
    usage = data.get("response", data).get("usage")
    if usage is None:
        return text
    hits = prompt.prompt_cache_hit_tokens
    misses = prompt.prompt_tokens - hits
    if protocol == "chat_completions":
        usage.update(prompt_cache_hit_tokens=hits, prompt_cache_miss_tokens=misses)
        usage["prompt_tokens_details"]["cached_tokens"] = hits
    elif protocol == "responses":
        usage["input_tokens_details"]["cached_tokens"] = hits
    elif protocol == "messages":
        usage.update(cache_read_input_tokens=hits, input_tokens=misses)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


async def response_body(
    request: PreparedRequest, infer: Inference, output_tokenizer: Tokenizer | None = None
) -> AsyncIterator[str]:
    request_type, response_type = PROTOCOL_TYPES[request.protocol]
    response_id = str(uuid4())
    model = request.model or "deepseek-flash"
    generator = request_type.chunk_generator(request.conversation_request, response_id, model)
    processor = StreamProcessor(generator, request.conversation_request.parsing_options, tokenizer=output_tokenizer)
    guard = request.output_guard
    response = None if request.stream and guard is None else response_type(response_id, model, int(time()), 0, 0)
    pending = []
    inference = None
    final_usage = None
    try:
        inference = aiter(infer(request))
        while True:
            try:
                chunk = await anext(inference)
            except StopAsyncIteration:
                chunks = processor.finish()
            else:
                # The Rust processor snapshots prompt usage at ready. Accept a
                # late snapshot without delaying role or content events.
                if isinstance(chunk, PromptUsage):
                    final_usage = chunk
                    continue
                chunks = processor.push(chunk)
            for output in chunks:
                if request.stream:
                    text = output.to_json()
                    if final_usage is not None:
                        text = with_final_prompt_usage(request.protocol, text, final_usage)
                    frame = sse_frame(response_type.sse_event_name(output), text)
                    if guard is not None and (pending or guard.hold(json.loads(text))):
                        pending.append(frame)
                    else:
                        yield frame
                if response is not None:
                    response.accumulate(output)
            if processor.finished:
                break
        payload = response.to_json() if response is not None else None
        if guard is not None:
            guard.validate(json.loads(payload))
        if request.stream:
            for frame in pending:
                yield frame
            done = response_type.sse_done_data()
            if done is not None:
                yield sse_frame(None, done)
        else:
            yield payload
    except RequestError as error:
        if not request.stream:
            raise
        payload = request_error_payload(error)
        if request.protocol == "chat_completions":
            yield sse_frame(None, json.dumps(payload))
        else:
            yield sse_frame("error", json.dumps({"type": "error", **payload}))
    finally:
        try:
            close = getattr(inference, "aclose", None)
            if close is not None:
                with CancelScope(shield=True):
                    await close()
        finally:
            processor.close()


def sse_frame(event: str | None, data: str) -> str:
    """Format one protocol chunk or completion marker for HTTP streaming."""
    prefix = f"event: {event}\n" if event is not None else ""
    return f"{prefix}data: {data}\n\n"


def request_error_payload(error: RequestError) -> dict:
    error_type = "internal_error" if error.status_code >= 500 else "invalid_request_error"
    return {"error": {"message": str(error), "type": error_type, "param": None, "code": error_type}}


def create_app(
    infer: Inference = mock_inference, *, options: ConversionOptions | None = None,
    output_tokenizer: Tokenizer | None = None,
    prepare: Callable[..., PreparedRequest] = prepare_request,
    lifespan=None,
) -> FastAPI:
    """Create a server using an asynchronous inference iterator.

    `options` is passed to every request conversion. Conversion resolves the
    model version from the request's model name through its
    `model_versions_by_name`, and that version selects the prompt encoding. It
    defaults to `conversion_options()`.

    `output_tokenizer` lets the Rust stream processor decode backend token IDs.
    Without it, callbacks must supply text chunks.

    The backend owns cancellation protection for asynchronous cleanup inside
    its own iterator. The server protects the explicit aclose() call.
    """
    app = FastAPI(title="deepseek-recipe", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(ConversionError)
    async def conversion_error_handler(_request: Request, exc: ConversionError) -> Response:
        return Response(
            content=exc.body, status_code=exc.status_code, media_type="application/json"
        )

    @app.exception_handler(RequestError)
    async def request_error_handler(_request: Request, exc: RequestError) -> Response:
        return JSONResponse(status_code=exc.status_code, content=request_error_payload(exc))

    def api_handler(protocol: str) -> Callable[[Request], Awaitable[Response]]:
        async def handler(request: Request) -> Response:
            body = await request.body()
            prepared = await run_in_threadpool(prepare, protocol, body, options=options)
            output = response_body(prepared, infer, output_tokenizer)
            if prepared.stream:
                return InferenceStreamingResponse(output, media_type="text/event-stream")
            content = "".join([part async for part in output])
            return Response(content, media_type="application/json")

        return handler

    for path, protocol in (
        ("/v1/chat/completions", "chat_completions"),
        ("/v1/responses", "responses"),
        ("/v1/messages", "messages"),
    ):
        app.add_api_route(path, api_handler(protocol), methods=["POST"], name=protocol)
    return app


app = create_app()
