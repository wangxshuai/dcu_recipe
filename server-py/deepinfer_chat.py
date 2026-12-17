"""Chat Completions compatibility for the DeepInfer frontend.

Recipe owns V4.1 conversation encoding, reasoning spans and tool-call parsing.
Only actual sampling parameters cross the private token protocol.
"""
from dataclasses import dataclass, replace
import json

import orjson
from deepseek_recipe import ChatCompletionRequest

from main import RequestError, conversion_options, prepare_request


def _object(value, name):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise RequestError(f"{name} must be an object")
    return value


def _put(body, key, value):
    if value is None:
        return
    old = body.get(key)
    if old is not None and (old != value or isinstance(old, bool) != isinstance(value, bool)):
        raise RequestError(f"Conflicting values for {key}")
    body[key] = value


def _thinking(value):
    if isinstance(value, dict):
        if set(value) != {"type"}:
            raise RequestError("thinking accepts only type; use reasoning_effort to set the effort")
        value = value["type"]
    if type(value) is bool:
        return "enabled" if value else "disabled"
    if value in ("enabled", "adaptive", "on"):
        return "enabled"
    if value in ("disabled", "off"):
        return "disabled"
    raise RequestError("thinking must be a boolean or have type enabled or disabled")


def normalize_chat(body):
    """Translate common client spellings before the Rust request decoder."""
    extra = _object(body.pop("extra_body", None), "extra_body")
    for name, value in extra.items():
        if name in {"model", "messages", "stream"}:
            raise RequestError(f"Set {name} at the top level")
        _put(body, name, value)
    template = _object(body.pop("chat_template_kwargs", None), "chat_template_kwargs")
    for source in (body, template):
        for key in ("thinking", "enable_thinking", "thinking_mode"):
            value = source.pop(key, None)
            if value is not None:
                _put(body, "thinking", {"type": _thinking(value)})
    _put(body, "reasoning_effort", template.pop("reasoning_effort", None))
    if template:
        raise RequestError("Unsupported chat_template_kwargs: " + ", ".join(sorted(template)))
    reasoning = _object(body.pop("reasoning", None), "reasoning")
    _put(body, "reasoning_effort", reasoning.pop("effort", None))
    if reasoning:
        raise RequestError("Only reasoning.effort is supported")
    _put(body, "max_tokens", body.pop("max_completion_tokens", None))
    top_k = body.get("top_k")
    if top_k is not None and (type(top_k) is not int or not (top_k == -1 or 1 <= top_k <= 4096)):
        raise RequestError("top_k must be -1 or an integer in [1, 4096]")
    for key, default in (("presence_penalty", 0), ("frequency_penalty", 0), ("repetition_penalty", 1)):
        if body.get(key) not in (None, default):
            raise RequestError(f"This engine does not support non-default {key}")
    if not body.get("tools") and body.get("tool_choice") not in (None, "auto", "none"):
        raise RequestError("tool_choice requires a declared tool")
    return body


def _validator(schema):
    # No network resolution of references in client-provided schemas.
    from jsonschema import Draft202012Validator, SchemaError
    from referencing import Registry

    try:
        Draft202012Validator.check_schema(schema)
    except (SchemaError, RecursionError) as exc:
        raise RequestError("Invalid JSON schema") from exc
    return Draft202012Validator(schema, registry=Registry())


def _json(text, validator=None):
    try:
        value = orjson.loads(text)
    except (TypeError, ValueError) as exc:
        raise RequestError("The generated value is not valid JSON", 502) from exc
    if validator is not None:
        from referencing.exceptions import Unresolvable

        try:
            if not validator.is_valid(value):
                raise RequestError("The generated value does not match the requested schema", 502)
        except (Unresolvable, RecursionError) as exc:
            raise RequestError("Cannot resolve the supplied JSON schema") from exc
    return value


@dataclass
class ChatOutput:
    """Check completed output, never execute a generated call on the server."""
    tools: dict
    required: bool
    parallel: bool
    json_type: str | None
    schema: object | None

    def hold(self, chunk):
        for choice in chunk.get("choices", []):
            delta = choice.get("delta", {})
            if self.json_type and delta.get("content"):
                return True
            for call in delta.get("tool_calls") or []:
                name = call.get("function", {}).get("name")
                if name and name not in self.tools:
                    raise RequestError("The model selected an undeclared tool", 502)
                if not self.parallel or any(self.tools.values()):
                    return True
            if choice.get("finish_reason") is not None:
                return True
        return False

    def validate(self, reply):
        choice = reply["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls") or []
        if not self.parallel and len(calls) > 1:
            raise RequestError("The model returned multiple calls with parallel_tool_calls=false", 502)
        if choice["finish_reason"] == "length" and not calls and not self.json_type:
            return
        if self.required and not calls:
            raise RequestError("The model did not return a required tool call", 502)
        for call in calls:
            function = call["function"]
            if function["name"] not in self.tools:
                raise RequestError("The model selected an undeclared tool", 502)
            if not isinstance(_json(function["arguments"], self.tools[function["name"]]), dict):
                raise RequestError("Tool arguments must be an object", 502)
        if self.json_type and not calls:
            value = _json(message.get("content"), self.schema)
            if self.json_type == "json_object" and not isinstance(value, dict):
                raise RequestError("Expected a JSON object", 502)


def prepare_deepinfer(protocol, body, *, options=None):
    if protocol != "chat_completions":
        return prepare_request(protocol, body, options=options)
    try:
        data = _object(orjson.loads(body), "request")
    except ValueError as exc:
        raise RequestError("Invalid JSON request") from exc
    normalize_chat(data)
    if data.get("parallel_tool_calls") is not None and type(data["parallel_tool_calls"]) is not bool:
        raise RequestError("parallel_tool_calls must be a boolean")
    fmt = _object(data.get("response_format"), "response_format")
    if fmt.get("type") == "regex":
        raise RequestError("Regex constrained decoding is not enabled in this adapter")
    prepared = prepare_request(protocol, orjson.dumps(data), options=options)
    # Rust validates the OpenAI fields, then applies model-specific sampling
    # defaults. Honor explicit overrides on this deployment, even with thinking.
    sampling = {key: data[key] for key in ("temperature", "top_p", "top_k") if data.get(key) is not None}
    constraint = prepared.inference_options.output_constraint
    tools = {}
    required = False
    if constraint is not None and constraint.kind in ("tool_call", "tool_call_required"):
        required = constraint.kind == "tool_call_required"
        for item in json.loads(constraint.schema):
            f = item["function"]
            tools[f["name"]] = _validator(f.get("parameters", {})) if f.get("strict") else None
    kind = fmt.get("type") if fmt.get("type") in ("json_object", "json_schema") else None
    guard = None
    if tools or kind:
        schema = None
        if kind == "json_schema":
            # Rust normalizes strict object schemas recursively. Active tools take
            # the constraint slot, so resolve the text alternative without tools
            # only when normalization is needed. Never render or fetch images twice.
            if tools and fmt["json_schema"].get("strict"):
                text_request = ChatCompletionRequest(orjson.dumps(dict(data, tool_choice="none")))
                converted = text_request.convert(options if options is not None else conversion_options())
                constraint = converted.inference_options.output_constraint
            if constraint is not None and constraint.kind == "json" and constraint.schema is not None:
                schema = _validator(json.loads(constraint.schema))
            else:
                schema = _validator(fmt["json_schema"]["schema"])
        guard = ChatOutput(tools, required, data.get("parallel_tool_calls") is not False, kind, schema)
    return replace(prepared, sampling_overrides=sampling, output_guard=guard)
