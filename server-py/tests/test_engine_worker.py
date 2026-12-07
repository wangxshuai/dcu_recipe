"""Real Unix HTTP transport with no GPU or mock model advertised as deployment."""
import base64
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
from queue import Queue
import threading
import time

import httpx
from PIL import Image
import pytest
import engine_worker as worker

CAPS = dict(status="ready", max_model_len=128, max_tokens=32, input_vocab_size=140000,
            supports_images=True, image_token_id=55)
BODY = dict(prompt_token_ids=[0, 7, 8], max_tokens=8)


@pytest.fixture
def endpoint(tmp_path):
    # pytest's long temp path can exceed the portable Unix socket name limit.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="recipe-test-") as directory:
        path = Path(directory) / "engine.sock"
        worker.prepare_socket(path)
        commands = Queue()
        server = worker.EngineServer(path, CAPS.copy(), commands)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(path)), base_url="http://engine", timeout=5) as client:
            yield server, commands, client, path
        server.shutdown(); server.server_close(); thread.join(5)


def test_private_route_permissions_and_bounds(endpoint):
    server, commands, client, path = endpoint
    assert path.stat().st_mode & 0o777 == 0o600
    assert client.get("/health").status_code == 200
    for route in ("/generate", "/v1/completions", "/v1/chat/completions"):
        assert client.post(route, json=BODY).status_code == 404
    for body in ({}, {**BODY, "prompt_token_ids": [0, 0]}, {**BODY, "prompt_token_ids": [0, True]},
                 {**BODY, "prompt_token_ids": [0, 140000]}, {**BODY, "max_tokens": 33},
                 {**BODY, "top_p": 0}, {**BODY, "seed": -1},
                 {**BODY, "prompt_token_ids": [0] + [2] * 125}, {**BODY, "prompt": "duplicate"}):
        assert client.post("/infer", json=body).status_code == 400
    assert commands.empty()
    # Deliberately malformed framing must bypass httpx/h11's client checks.
    import socket
    with socket.socket(socket.AF_UNIX) as raw:
        raw.settimeout(3); raw.connect(str(path))
        raw.sendall(b"POST /infer HTTP/1.1\r\nHost: engine\r\nContent-Length: " +
                    str(worker.MAX_BODY_BYTES + 1).encode() + b"\r\n\r\n")
        assert raw.recv(1024).startswith(b"HTTP/1.1 400")


def test_loading_engine_never_accepts_inference(endpoint):
    server, commands, client, _ = endpoint
    server.capabilities = dict(status="loading")
    assert client.get("/health").status_code == 503
    assert client.post("/infer", json=BODY).status_code == 503
    assert commands.empty()


def test_health_busy_and_recovery(endpoint):
    server, commands, client, _ = endpoint
    with ThreadPoolExecutor() as executor:
        response = executor.submit(client.post, "/infer", json=BODY)
        command, future = commands.get(timeout=3)
        assert command["token_ids"] == [0, 7, 8]
        assert client.get("/health").json()["busy"] is True
        assert client.post("/infer", json=BODY).status_code == 429
        future.set_exception(ValueError("model-expanded image exceeds context"))
        assert response.result(3).status_code == 400
        second = executor.submit(client.post, "/infer", json=BODY)
        _, future = commands.get(timeout=3)
        future.set_result(dict(token_ids=[9], prompt_tokens=3, generated_tokens=1, finite_logprobs=True, finish_reason="length"))
        assert second.result(3).json()["token_ids"] == [9]


def test_shutdown_cannot_leave_command_behind_sentinel(endpoint, monkeypatch):
    _, commands, client, _ = endpoint
    entered, resume = threading.Event(), threading.Event()
    original = worker.normalize_input
    def paused(*args):
        result = original(*args)
        entered.set(); assert resume.wait(3)
        return result
    monkeypatch.setattr(worker, "normalize_input", paused)
    with ThreadPoolExecutor() as executor:
        pending = executor.submit(client.post, "/infer", json=BODY)
        assert entered.wait(3)
        assert client.post("/shutdown").status_code == 202
        resume.set()
        assert pending.result(3).status_code == 503
    assert commands.get_nowait()[0] is None
    assert commands.empty()
    assert client.get("/health").status_code == 503


def test_disconnect_does_not_cancel_model_or_poison_next_request(endpoint):
    _, commands, client, path = endpoint
    import socket
    import json
    raw = json.dumps(BODY).encode()
    sock = socket.socket(socket.AF_UNIX)
    sock.connect(str(path))
    sock.sendall(b"POST /infer HTTP/1.1\r\nHost: engine\r\nContent-Length: " + str(len(raw)).encode() + b"\r\n\r\n" + raw)
    _, future = commands.get(timeout=3)
    sock.close()
    future.set_result(dict(token_ids=[9]))
    for _ in range(100):
        if not client.get("/health").json()["busy"]: break
        time.sleep(0.01)
    else: pytest.fail("Disconnected request retained admission")
    assert client.post("/infer", json={}).status_code == 400


def test_prepared_images_are_verified_and_placeholder_is_mapped():
    data = io.BytesIO()
    Image.new("RGB", (16, 12), "red").save(data, format="WEBP")
    image = dict(data=base64.b64encode(data.getvalue()).decode(), width=16, height=12)
    body = dict(BODY, prompt_token_ids=[0, worker.RECIPE_IMAGE_TOKEN], images=[image])
    command = worker.normalize_input(body, CAPS)
    assert command["token_ids"] == [0, 55]
    assert command["multi_modal_data"]["image_sizes"] == [(16, 12)]
    for bad in ({**image, "width": 17}, {**image, "data": "broken"}):
        with pytest.raises(ValueError): worker.normalize_input(dict(body, images=[bad]), CAPS)
    with pytest.raises(ValueError): worker.normalize_input(dict(body, images=[]), CAPS)


def test_real_rust_frontend_uses_unix_transport(endpoint, monkeypatch):
    import asyncio
    import deepinfer_app as bridge
    _, commands, _, path = endpoint
    monkeypatch.setattr(bridge, "BACKEND_UDS", str(path))
    def model():
        command, future = commands.get(timeout=5)
        ids = bridge.TOKENIZER.encode("北京。") + [1]
        future.set_result(dict(token_ids=ids, prompt_tokens=len(command["token_ids"]),
            generated_tokens=len(ids), finite_logprobs=True, finish_reason="stop"))
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=bridge.app), base_url="http://frontend") as client:
            response = await client.post("/v1/chat/completions", json={"model": "deepseek-v41",
                "messages": [{"role": "user", "content": "中国首都？"}], "max_tokens": 16})
            assert response.status_code == 200, response.text
            assert response.json()["choices"][0]["message"]["content"] == "北京。"
            assert (await client.post("/shutdown")).status_code == 404
    with ThreadPoolExecutor() as executor:
        processing = executor.submit(model)
        asyncio.run(run())
        processing.result(5)


def test_socket_never_replaces_files_or_live_listener(endpoint, tmp_path):
    *_, live = endpoint
    with pytest.raises(RuntimeError): worker.prepare_socket(live)
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    target = private / "engine.sock"
    target.write_text("keep")
    with pytest.raises(ValueError): worker.prepare_socket(target)
    assert target.read_text() == "keep"


def test_cli_initializes_model_before_listener_and_keeps_owner_thread(monkeypatch):
    import sys
    import tempfile
    from types import SimpleNamespace
    events = []
    class Engine:
        def __init__(self, _config):
            assert not path.exists(), "A model fork must not inherit the listener"
            self.owner = threading.get_ident()
            events.append("init")
        def capabilities(self): return CAPS.copy()
        def generate(self, **command):
            assert threading.get_ident() == self.owner
            events.append("generate")
            return dict(token_ids=[9], prompt_tokens=len(command["token_ids"]), generated_tokens=1,
                        finite_logprobs=True, finish_reason="length")
        def close(self):
            assert threading.get_ident() == self.owner
            events.append("close")
    monkeypatch.setitem(sys.modules, "deepinfer.engine.recipe_runtime", SimpleNamespace(
        DeepInferEngine=Engine, EngineConfig=lambda **kw: SimpleNamespace(**kw), launch_remote_node=None))
    monkeypatch.setattr(worker, "check_memory", lambda _: None)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with tempfile.TemporaryDirectory(prefix="recipe-cli-") as directory:
        path = Path(directory) / "engine.sock"
        monkeypatch.setattr(sys, "argv", ["engine_worker", "--engine-repo", directory, "--model", directory,
            "--session-dir", directory + "/session", "--node-rank", "0", "--socket", str(path)])
        with ThreadPoolExecutor() as executor:
            process = executor.submit(worker.main)
            for _ in range(300):
                if path.exists() or process.done(): break
                time.sleep(0.01)
            with httpx.Client(transport=httpx.HTTPTransport(uds=str(path)), base_url="http://engine", timeout=5) as client:
                assert client.get("/health").status_code == 200
                assert client.post("/infer", json=BODY).status_code == 200
                assert client.post("/shutdown").status_code == 202
            process.result(5)
        assert events == ["init", "generate", "close"]
        assert not path.exists()
