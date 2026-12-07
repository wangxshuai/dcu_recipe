"""Recipe's private token transport for the two-node DeepInfer CP8 engine."""
import argparse
import base64
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
from queue import Queue
import socket
import socketserver
import sys
import threading


class EngineServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, engine, commands):
        self.capabilities = engine.capabilities()
        self.commands = commands
        self.lock = threading.Lock()
        self.stopping = False
        super().__init__(str(path), Handler)
        os.chmod(path, 0o600)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path == "/health":
            self.reply(503 if self.server.stopping else 200, self.server.capabilities)
        else:
            self.reply(404, dict(error="not found"))

    def do_POST(self):
        if self.path not in ("/infer", "/shutdown"):
            self.reply(404, dict(error="not found"))
            return
        try:
            command = None
            if self.path == "/infer":
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0:
                    raise ValueError("Missing inference body")
                body = json.loads(self.rfile.read(size))
                images = body.get("images", [])
                command = dict(token_ids=body["prompt_token_ids"], max_tokens=body["max_tokens"],
                    temperature=body.get("temperature", 0), top_p=body.get("top_p", 1), seed=body.get("seed", 0),
                    multi_modal_data=dict(image_bytes=[base64.b64decode(x["data"], validate=True) for x in images],
                                          image_sizes=[(x["width"], x["height"]) for x in images]) if images else None)
            future = Future()
            with self.server.lock:
                if self.server.stopping:
                    self.reply(503, dict(error="Engine is stopping"))
                    return
                if command is None:
                    self.server.stopping = True
                self.server.commands.put((command, future))
            if command is None:
                self.reply(202, dict(status="stopping"))
            else:
                self.reply(200, future.result())
        except (ValueError, KeyError, TypeError) as error:
            self.reply(400, dict(error=str(error)))
        except Exception:
            self.reply(502, dict(error="Model generation failed"))


def prepare_socket(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.exists():
        if not path.is_socket():
            raise RuntimeError("Engine socket path is occupied by a file")
        with socket.socket(socket.AF_UNIX) as probe:
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                path.unlink()
            else:
                raise RuntimeError("An engine already owns this socket")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-repo", required=True)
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
    if args.node_rank == 1:
        launch_remote_node(config)
        return
    path = Path(args.socket)
    prepare_socket(path)
    commands = Queue()
    engine = server = None
    try:
        # GPU calls keep their initialization thread; create listeners after model forks.
        engine = DeepInferEngine(config)
        server = EngineServer(path, engine, commands)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        while True:
            command, future = commands.get()
            if command is None:
                break
            try:
                future.set_result(engine.generate(**command))
            except Exception as error:
                future.set_exception(error)
                if not isinstance(error, ValueError):
                    raise
    finally:
        if server is not None:
            server.stopping = True
            server.shutdown()
            server.server_close()
        if engine is not None:
            engine.close()
        if server is not None:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
