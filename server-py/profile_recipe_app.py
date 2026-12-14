"""Opt-in Prefill profiling control for a compatible DeepInfer worker hook."""

import json
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field


class StartProfileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tokens: int = Field(gt=0, strict=True)


def register_profile_routes(app: FastAPI, root: Path, lock, health) -> None:
    active = root / "armed.json"

    def require_local(request: Request) -> None:
        if not request.client or request.client.host not in ("127.0.0.1", "::1"):
            raise HTTPException(403, "profiling control is loopback-only")

    async def idle_backend() -> dict:
        backend = (await health())["backend"]
        if backend.get("status") != "ready" or any(
            backend.get(key) for key in ("busy", "inflight", "pending", "backend_pending")
        ):
            raise HTTPException(409, "the inference backend must be ready and idle")
        return backend

    @app.post("/start_profile")
    async def start_profile(body: StartProfileRequest, request: Request):
        require_local(request)
        if lock.locked():
            raise HTTPException(409, "generation or profiling control is in progress")
        async with lock:
            if active.exists():
                raise HTTPException(409, "a profile is already armed")
            backend = await idle_backend()
            cp = backend.get("context_parallel_size")
            chunk = backend.get("prefill_chunk_size")
            limit = backend.get("max_model_len")
            if any(type(value) is not int or value <= 0 for value in (cp, chunk, limit)):
                raise HTTPException(503, "backend health does not provide Prefill configuration")
            if body.tokens > limit:
                raise HTTPException(422, "input tokens exceed the model context limit")

            plan = {
                "id": f"prefill-{body.tokens}-{uuid4().hex}",
                "input_tokens": body.tokens,
                "ranks": list(range(cp)),
                "chunks": (body.tokens + chunk - 1) // chunk,
                "activities": ["CPU", "CUDA"],
                "cp": cp,
                "prefill_chunk_size": chunk,
            }
            output = root / "captures" / plan["id"]
            output.mkdir(parents=True)
            (output / "profile_plan.json").write_text(json.dumps(plan) + "\n", encoding="utf-8")
            # Workers must see a complete plan and a prepared output directory.
            pending = root / f".{plan['id']}.tmp"
            pending.write_text(json.dumps(plan) + "\n", encoding="utf-8")
            pending.replace(active)
            return plan

    @app.post("/stop_profile")
    async def stop_profile(request: Request):
        require_local(request)
        if lock.locked():
            raise HTTPException(409, "generation or profiling control is in progress")
        async with lock:
            if not active.is_file():
                raise HTTPException(409, "no active capture")
            await idle_backend()
            plan = json.loads(active.read_text(encoding="utf-8"))
            output = root / "captures" / plan["id"]
            ready = [
                rank for rank in plan["ranks"]
                if (output / f"rank-{rank}.clock.json").is_file()
                and any((output / f"rank-{rank}.{ext}").is_file() for ext in ("json", "json.gz"))
            ]
            result = {"id": plan["id"], "ready_ranks": ready, "complete": ready == plan["ranks"]}
            (output / "profile_stop.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
            active.unlink()
            if not result["complete"]:
                raise HTTPException(500, result)
            return result
