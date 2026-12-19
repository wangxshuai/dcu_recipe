"""Process-local admission shared by chat and token-ID generation."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from http.cookiejar import CookieJar, DefaultCookiePolicy
from urllib.parse import urlsplit


class _RejectCookies(DefaultCookiePolicy):
    def set_ok(self, cookie, request):
        return False


@dataclass
class _Probe:
    task: asyncio.Task
    waiters: int = 0


class BackendPool:
    def __init__(self, env):
        default = env.get("DEEPINFER_RECIPE_BACKEND", "http://127.0.0.1:18180")
        urls = env.get("DEEPINFER_RECIPE_BACKENDS", default).split(",")
        self.urls = tuple(url.strip().rstrip("/") for url in urls)
        seen = set()
        for url in self.urls:
            parts = urlsplit(url)
            if (parts.scheme not in ("http", "https") or not parts.hostname or parts.query
                    or parts.fragment or any(c.isspace() for c in url)):
                raise ValueError("Expected an HTTP(S) DeepInfer backend URL")
            key = (parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80), parts.path)
            if key in seen:
                raise ValueError("Duplicate DeepInfer backend URL")
            seen.add(key)
        self.concurrency = int(env.get("DEEPINFER_RECIPE_CONCURRENCY", "1"))
        if self.concurrency < 1:
            raise ValueError("DEEPINFER_RECIPE_CONCURRENCY must be positive")
        self.capacity = len(self.urls) * self.concurrency
        if env.get("DEEPINFER_PREFILL_CAPTURE_DIR") and self.capacity != 1:
            raise ValueError("Prefill profiling requires a single backend and DEEPINFER_RECIPE_CONCURRENCY=1")
        self.slots = asyncio.BoundedSemaphore(self.capacity)
        self.active = [0] * len(self.urls)
        self.next_index = 0
        self._client = None
        self._probes = {}

    def _new_client(self):
        import httpx

        # Reuse connections only. Never carry a backend session across
        # callers, forward inbound credentials, or inherit environment auth.
        return httpx.AsyncClient(
            trust_env=False, cookies=CookieJar(policy=_RejectCookies()),
            limits=httpx.Limits(max_connections=max(100, self.capacity + 2 * len(self.urls))),
        )

    @asynccontextmanager
    async def lifespan(self, _app):
        async with self._new_client() as client:
            self._client = client
            try:
                yield
            finally:
                self._client = None
                pending = tuple(probe.task for probe in self._probes.values())
                self._probes.clear()
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

    @asynccontextmanager
    async def client(self):
        if self._client is not None:
            yield self._client
        else:
            # Standalone diagnostics and ASGI tests can omit lifespan.
            async with self._new_client() as client:
                yield client

    async def backend_health(self, client, url, *, timeout=5, live=False):
        async def probe():
            response = await client.get(url + "/health", timeout=timeout)
            response.raise_for_status()
            return response.json()

        if live or client is not self._client:
            return await probe()
        # Join only a concurrent capability check. Do not reuse a completed
        # result, including an error, and never coalesce the live health route.
        key = (url, timeout)
        pending = self._probes.get(key)
        if pending is None or pending.task.done():
            pending = self._probes[key] = _Probe(asyncio.create_task(probe()))
        pending.waiters += 1
        try:
            return await asyncio.shield(pending.task)
        finally:
            pending.waiters -= 1
            if not pending.waiters:
                if self._probes.get(key) is pending:
                    del self._probes[key]
                if not pending.task.done():
                    pending.task.cancel()
                elif not pending.task.cancelled():
                    pending.task.exception()  # A probe may fail as its last caller disconnects.

    @asynccontextmanager
    async def acquire(self):
        async with self.slots:
            # The event loop cannot switch tasks between choosing and claiming a
            # replica. One free slot guarantees the least busy replica has room.
            n = len(self.urls)
            index = min(range(n), key=lambda i: (self.active[i], (i - self.next_index) % n))
            self.next_index = (index + 1) % n
            self.active[index] += 1
            try:
                yield self.urls[index]
            finally:
                self.active[index] -= 1
