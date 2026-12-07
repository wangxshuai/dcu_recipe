"""Recipe-owned private Unix HTTP transport for the token-only DeepInfer runtime."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler
import io
import json
import math
import os
from pathlib import Path
from queue import Queue
import re
import socket
import socketserver
import stat
import subprocess
import sys
import threading

from PIL import Image

MAX_BODY_BYTES = 32 << 20
RECIPE_IMAGE_TOKEN = 129264


def normalize_input(body, capabilities):
    if not isinstance(body, dict):
        raise ValueError("Inference input must be an object")
    allowed = {"prompt_token_ids", "images", "max_tokens", "temperature", "top_p", "seed"}
    if set(body) - allowed:
        raise ValueError("Unsupported inference input fields")
    ids = body.get("prompt_token_ids")
    if not isinstance(ids, list) or not ids or len(ids) >= capabilities["max_model_len"]:
        raise ValueError("Input token list is empty or exceeds the context limit")
    if any(type(x) is not int or not 0 <= x < capabilities["input_vocab_size"] for x in ids):
        raise ValueError("Input token ID is outside the model vocabulary")
    if ids[0] != 0 or ids.count(0) != 1:
        raise ValueError("Recipe input must contain exactly one leading BOS")
    limit = body.get("max_tokens", min(64, capabilities["max_tokens"]))
    if type(limit) is not int or not 1 <= limit <= capabilities["max_tokens"]:
        raise ValueError("Output token limit exceeds the configured engine limit")
    temperature, top_p, seed = body.get("temperature", 0), body.get("top_p", 1), body.get("seed", 0)
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (temperature, top_p)):
        raise ValueError("Sampling values must be finite numbers")
    if temperature < 0 or not 0 < top_p <= 1 or type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Invalid sampling parameters")
    images = body.get("images", [])
    if not isinstance(images, list) or len(images) > 4:
        raise ValueError("Supply at most four prepared images")
    if ids.count(RECIPE_IMAGE_TOKEN) != len(images):
        raise ValueError("Recipe image placeholders and image count differ")
    payload, sizes = [], []
    if images and not capabilities.get("supports_images"):
        raise ValueError("The configured model does not support images")
    for image in images:
        if not isinstance(image, dict) or set(image) != {"data", "width", "height"}:
            raise ValueError("Invalid prepared image")
        if any(type(image[x]) is not int or image[x] < 1 for x in ("width", "height")):
            raise ValueError("Invalid image dimensions")
        try:
            data = base64.b64decode(image["data"], validate=True)
            if len(data) > 4 << 20:
                raise ValueError("Image exceeds the internal byte limit")
            with Image.open(io.BytesIO(data)) as decoded:
                if decoded.size != (image["width"], image["height"]):
                    raise ValueError("Image dimensions differ from its encoded payload")
                decoded.verify()
        except Exception as error:
            raise ValueError("Invalid prepared image payload") from error
        payload.append(data)
        sizes.append((image["width"], image["height"]))
    if not images and len(ids) + limit > capabilities["max_model_len"]:
        raise ValueError("Input plus output exceeds the context limit")
    if images:
        ids = [capabilities["image_token_id"] if x == RECIPE_IMAGE_TOKEN else x for x in ids]
    return dict(token_ids=ids, max_tokens=limit, temperature=temperature, top_p=top_p, seed=seed,
                multi_modal_data=dict(image_bytes=payload, image_sizes=sizes) if images else None)


class EngineServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, capabilities, commands):
        self.capabilities = capabilities
        self.commands = commands
        self.admission = threading.Lock()
        self.state_lock = threading.Lock()
        self.stopping = False
        self.failures = 0
        self.completed = 0
        super().__init__(str(path), Handler)
        os.chmod(path, 0o600)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def address_string(self):
        return "local-unix-client"

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, *_args):
        pass

    def reply(self, code, body):
        encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def do_GET(self):
        if self.path != "/health":
            self.reply(404, dict(error="not found"))
            return
        ready = self.server.capabilities.get("status") == "ready" and not self.server.stopping
        self.reply(200 if ready else 503, dict(self.server.capabilities, busy=self.server.admission.locked(),
                                             completed_requests=self.server.completed))

    def do_POST(self):
        if self.path == "/shutdown":
            with self.server.state_lock:
                if not self.server.stopping:
                    self.server.stopping = True
                    self.server.commands.put((None, Future()))
            self.reply(202, dict(status="stopping"))
            self.close_connection = True
            return
        if self.path != "/infer":
            self.reply(404, dict(error="not found"))
            self.close_connection = True
            return
        if self.server.capabilities.get("status") != "ready" or self.server.stopping:
            self.reply(503, dict(error="Engine is not ready")); self.close_connection = True
            return
        if self.headers.get("Transfer-Encoding"):
            self.reply(400, dict(error="Use a fixed Content-Length")); self.close_connection = True
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY_BYTES:
                raise ValueError("Inference body exceeds the internal byte limit")
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("Incomplete inference body")
            command = normalize_input(json.loads(raw), self.server.capabilities)
        except (ValueError, TypeError, TimeoutError) as error:
            self.reply(400, dict(error=str(error))); self.close_connection = True
            return
        if not self.server.admission.acquire(blocking=False):
            self.reply(429, dict(error="Engine is busy")); self.close_connection = True
            return
        try:
            future = Future()
            # Submission and shutdown share one lock: an accepted command can
            # never land behind the shutdown sentinel and wait forever.
            with self.server.state_lock:
                if self.server.stopping:
                    self.reply(503, dict(error="Engine is stopping")); self.close_connection = True
                    return
                self.server.commands.put((command, future))
            try:
                result = future.result()
            except ValueError as error:
                self.reply(400, dict(error=str(error)))
            except Exception:
                self.reply(502, dict(error="Model generation failed"))
            else:
                self.reply(200, result)
        finally:
            self.server.admission.release()


def prepare_socket(path):
    if not path.is_absolute() or len(os.fsencode(path)) >= 104:
        raise ValueError("Engine socket must be a short absolute local path")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("Engine socket directory must be owned by this user with mode0700")
    if path.exists() or path.is_symlink():
        info = path.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
            raise ValueError("Refusing to replace a non-socket or another user's socket")
        with socket.socket(socket.AF_UNIX) as probe:
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                path.unlink()
            else:
                raise RuntimeError("An engine already owns this socket")


def check_memory(devices):
    report = subprocess.run(["hy-smi", "--showmemavailable"], capture_output=True, text=True, check=True)
    free = {int(i): int(n) for i, n in re.findall(r"HCU\[(\d+)\].*?Available memory size \(MiB\):\s*(\d+)", report.stdout)}
    if any(free.get(i, 0) < 112640 for i in devices):
        raise RuntimeError("Each selected device needs110GiB free before loading the model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-repo", default=os.environ.get("DEEPINFER_REPO"), required=not os.environ.get("DEEPINFER_REPO"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--session-dir", required=True)
    parser.add_argument("--node-rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--socket", default=os.environ.get("DEEPINFER_RECIPE_UDS", "/tmp/wangxian-recipe-supernode2/engine.sock"))
    parser.add_argument("--max-model-len", type=int, default=262176)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--chunk-tokens", type=int, default=64000)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.engine_repo).resolve()))
    from deepinfer.engine.recipe_runtime import DeepInferEngine, EngineConfig, launch_remote_node
    config = EngineConfig(model=args.model, session_dir=args.session_dir, node_rank=args.node_rank,
                          devices=tuple(map(int, args.devices.split(","))), max_model_len=args.max_model_len,
                          max_tokens=args.max_tokens, chunk_tokens=args.chunk_tokens)
    check_memory(config.devices)
    if args.node_rank == 1:
        launch_remote_node(config)
        return
    sock = Path(args.socket)
    prepare_socket(sock)
    commands = Queue()
    server = None
    engine = None
    try:
        # All GPU initialization and calls stay on this same main thread.
        # Create transport only after the model's image subprocess has forked,
        # so children inherit neither listener descriptors nor HTTP threads.
        engine = DeepInferEngine(config)
        server = EngineServer(sock, engine.capabilities(), commands)
        listener = threading.Thread(target=server.serve_forever, daemon=True)
        listener.start()
        while True:
            command, future = commands.get()
            if command is None:
                break
            try:
                result = engine.generate(**command)
            except Exception as error:
                server.failures += 1
                future.set_exception(error)
                if not isinstance(error, ValueError):
                    with server.state_lock:
                        server.stopping = True
                        server.capabilities = dict(server.capabilities, status="failed")
                    raise
            else:
                server.completed += 1
                future.set_result(result)
    finally:
        if server is not None:
            server.stopping = True
            server.shutdown()
            server.server_close()
        if engine is not None:
            engine.close()
        if server is not None:
            sock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
