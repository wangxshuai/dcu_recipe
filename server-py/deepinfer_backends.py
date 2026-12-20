"""Process-local admission shared by chat and token-ID generation."""
import asyncio
from array import array
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import blake2b
from http.cookiejar import CookieJar, DefaultCookiePolicy
from urllib.parse import urlsplit


class _RejectCookies(DefaultCookiePolicy):
    def set_ok(self, cookie, request):
        return False


@dataclass
class _Probe:
    task: asyncio.Task
    waiters: int = 0


def prefix_keys(ids, backend):
    """Compute advisory keys only. Cache validation and accounting belong to the engine."""
    stride = backend.get("prefix_cache_stride")
    if type(stride) is not int or stride <= 0 or len(ids) <= stride:
        return ()
    limit = backend.get("prefill_chunk_size")
    if type(limit) is int and limit > 0 and len(ids) > limit:
        return ()
    # The engine leaves at least one token for prefill. A shorter stored
    # checkpoint can match a longer follow-up, so include earlier boundaries.
    end = (len(ids) - 1) // stride * stride
    tokens = memoryview(array("I", ids))
    digest = blake2b(digest_size=16)
    keys = []
    for pos in range(0, end, stride):
        digest.update(tokens[pos:pos + stride])
        keys.append(digest.digest())
    return tuple(reversed(keys))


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
        self._prefixes = [OrderedDict() for _ in self.urls]
        self._frequent = [OrderedDict() for _ in self.urls]
        self._limits = [32] * len(self.urls)
        self._generation = [None] * len(self.urls)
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
            backend = response.json()
            if isinstance(backend, dict):
                i = self.urls.index(url)
                limit = backend.get("prefix_cache_entries", 32)
                self._limits[i] = max(0, limit) if type(limit) is int else 0
                generation = (backend.get("engine_pid"), backend.get("prefix_cache_stride"), self._limits[i])
                if self._generation[i] != generation:
                    self._prefixes[i].clear()
                    self._frequent[i].clear()
                    self._generation[i] = generation
            return backend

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

    def remember(self, url, keys, cached_tokens):
        # A successful cold prefill may have populated this checkpoint too.
        # Eviction on the backend can make a hint stale, never a reported hit.
        if keys and cached_tokens is not None:
            i = self.urls.index(url)
            recent, frequent = self._prefixes[i], self._frequent[i]
            limit = self._limits[i]
            stride = self._generation[i][1] if self._generation[i] else None
            # Keys are ordered longest first. A shorter checkpoint can hit
            # and create a longer one during the same forward.
            matched = None
            if stride and cached_tokens and cached_tokens % stride == 0 and 0 < cached_tokens // stride <= len(keys):
                matched = keys[-(cached_tokens // stride)]
                recent.pop(matched, None)
                frequent[matched] = None
                frequent.move_to_end(matched)
                if len(frequent) > limit // 2:
                    key, _ = frequent.popitem(last=False)
                    recent[key] = None
            if matched != keys[0]:
                frequent.pop(keys[0], None)
                recent[keys[0]] = None
                recent.move_to_end(keys[0])
            while len(recent) + len(frequent) > limit:
                recent.popitem(last=False)

    @asynccontextmanager
    async def acquire(self, keys=()):
        async with self.slots:
            # The event loop cannot switch tasks between choosing and claiming a
            # replica. One free slot guarantees the least busy replica has room.
            n = len(self.urls)

            def priority(i):
                match = next((k for k, key in enumerate(keys) if key in self._prefixes[i] or key in self._frequent[i]), len(keys))
                return self.active[i], match, (i - self.next_index) % n

            index = min(range(n), key=priority)
            self.next_index = (index + 1) % n
            self.active[index] += 1
            try:
                yield self.urls[index]
            finally:
                self.active[index] -= 1
