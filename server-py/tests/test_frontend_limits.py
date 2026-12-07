import asyncio
import httpx
import pytest
import deepinfer_app as bridge
from main import create_app, RequestError


def test_body_limit_handles_incremental_body_and_boundary():
    app = create_app(max_request_bytes=16)
    async def chunks():
        yield b"a" * 8
        yield b"b" * 9
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://frontend") as client:
            response = await client.post("/v1/chat/completions", content=chunks())
            assert response.status_code == 413
            # At the byte boundary, invalid JSON is a parsing error, not a size error.
            response = await client.post("/v1/chat/completions", content=b"x" * 16)
            assert response.status_code == 400
    asyncio.run(run())


def test_models_expose_only_hosted_v41_aliases():
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=bridge.app), base_url="http://frontend") as client:
            response = await client.get("/v1/models")
            assert response.status_code == 200
            assert {x["id"] for x in response.json()["data"]} == {"deepseek-v41", "deepseek-flash", "DeepSeek-V4.1-Flash"}
            assert (await client.post("/generate", json={})).status_code == 404
    asyncio.run(run())


def test_checkpoint_image_alias_is_normalized_without_modifying_file(tmp_path):
    import json
    from deepseek_recipe import DeepseekV41Encoding
    data = json.loads((bridge.ROOT / "static/tokenizers/v41/tokenizer.json").read_text())
    for token in data["added_tokens"]:
        if token["id"] == 129264:
            token.update(content="<｜deepseek_image｜>", special=False)
    path = tmp_path / "tokenizer.json"
    raw = json.dumps(data, ensure_ascii=False)
    path.write_text(raw)
    tokenizer = bridge.load_tokenizer(path)
    assert path.read_text() == raw
    assert tokenizer.encode("<｜image｜>") == [129264]
    assert tokenizer.encode("普通文本北京") == bridge.TOKENIZER.encode("普通文本北京")
    # Encoding a rendered image range now succeeds with exactly one BOS.
    body = json.dumps({"model": "deepseek-v41", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}]}]})
    from deepseek_recipe import ChatCompletionRequest
    converted = ChatCompletionRequest(body.encode()).convert(bridge.OPTIONS)
    ids = DeepseekV41Encoding().with_tokenizer(tokenizer).encode(converted.conversation)
    assert ids.count(0) == 1 and ids[0] == 0 and ids.count(129264) == 1


@pytest.mark.parametrize("change", [{"token_ids": []}, {"token_ids": [True]}, {"token_ids": [-1]},
    {"finite_logprobs": False}, {"prompt_tokens": 0}, {"generated_tokens": 2}, {"finish_reason": "unknown"}])
def test_invalid_engine_output_is_a_backend_error(change):
    result = dict(token_ids=[9], finite_logprobs=True, prompt_tokens=3, generated_tokens=1, finish_reason="stop")
    with pytest.raises(RequestError) as error:
        bridge.validate_result(dict(result, **change), dict(prompt_token_ids=[0, 7, 8], max_tokens=4),
                               dict(max_model_len=128, input_vocab_size=100))
    assert error.value.status_code == 502
