"""Admission tests without a running backend or native recipe library."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from deepinfer_backends import BackendPool


class BackendPoolTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_probes_share_only_inflight_work_and_live_checks_bypass_it(self):
        pool = BackendPool({})
        url = pool.urls[0]
        started, release = asyncio.Event(), asyncio.Event()
        last_started, abandoned = asyncio.Event(), asyncio.Event()
        calls, closed = [], []

        async def get(path, timeout):
            calls.append((path, timeout))
            number = len(calls)
            if number == 1:
                started.set()
                await release.wait()
            if number == 4:
                try:
                    last_started.set()
                    await asyncio.Event().wait()
                finally:
                    abandoned.set()
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: number)

        @asynccontextmanager
        async def client():
            try:
                yield SimpleNamespace(get=get)
            finally:
                closed.append(True)

        with patch.object(pool, "_new_client", client):
            async with pool.lifespan(None):
                async with pool.client() as first, pool.client() as second:
                    self.assertIs(first, second)
                    waiting = [asyncio.create_task(pool.backend_health(first, url)) for _ in range(8)]
                    await asyncio.wait_for(started.wait(), 1)
                    self.assertEqual(calls, [(url + "/health", 5)])
                    waiting[0].cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await waiting[0]
                    self.assertEqual(await pool.backend_health(first, url, live=True), 2)
                    release.set()
                    self.assertEqual(await asyncio.gather(*waiting[1:]), [1] * 7)
                    self.assertEqual(await pool.backend_health(first, url, timeout=60), 3)
                    self.assertEqual(calls[-1][1], 60)
                    last = asyncio.create_task(pool.backend_health(first, url))
                    await asyncio.wait_for(last_started.wait(), 1)
                    last.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await last
                    await asyncio.wait_for(abandoned.wait(), 1)
                self.assertFalse(closed)
            self.assertEqual(len(closed), 1)
            async with pool.client() as fallback:
                self.assertIsNot(first, fallback)
                self.assertEqual(await pool.backend_health(fallback, url), 5)
            self.assertEqual(len(closed), 2)

    def test_defaults_and_profile_exclusion(self):
        pool = BackendPool({})
        self.assertEqual(pool.urls, ("http://127.0.0.1:18180",))
        self.assertEqual(pool.capacity, 1)
        for settings in (
            {"DEEPINFER_RECIPE_CONCURRENCY": "0"},
            {"DEEPINFER_RECIPE_BACKENDS": "http://one,"},
            {"DEEPINFER_RECIPE_BACKENDS": "http://one,http://ONE:80/"},
            {"DEEPINFER_RECIPE_BACKENDS": "http://one,http://two", "DEEPINFER_PREFILL_CAPTURE_DIR": "p"},
            {"DEEPINFER_RECIPE_CONCURRENCY": "2", "DEEPINFER_PREFILL_CAPTURE_DIR": "p"},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                BackendPool(settings)

    async def test_idle_replica_first_then_rotate_ties(self):
        pool = BackendPool({"DEEPINFER_RECIPE_BACKENDS": "http://one/, http://two",
                            "DEEPINFER_RECIPE_CONCURRENCY": "2"})
        async with pool.acquire() as first:
            self.assertEqual(first, "http://one")
            for _ in range(2):
                async with pool.acquire() as free:
                    self.assertEqual(free, "http://two")
            async with pool.acquire() as second, pool.acquire() as third, pool.acquire() as fourth:
                self.assertEqual((second, third, fourth), ("http://two", "http://one", "http://two"))
                self.assertEqual(pool.active, [2, 2])
                self.assertTrue(pool.slots.locked())
        self.assertEqual(pool.active, [0, 0])

    async def test_queued_and_active_cancellation_release_exactly_one_slot(self):
        pool = BackendPool({"DEEPINFER_RECIPE_CONCURRENCY": "2"})
        started = asyncio.Event()

        async def hold():
            async with pool.acquire():
                started.set()
                await asyncio.Event().wait()

        async with pool.acquire():
            active = asyncio.create_task(hold())
            await asyncio.wait_for(started.wait(), 1)
            waiting = asyncio.create_task(hold())
            await asyncio.sleep(0)
            self.assertTrue(pool.slots.locked())
            for task, count in ((waiting, 2), (active, 1)):
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertEqual(pool.active, [count])
        async with pool.acquire(), pool.acquire():
            self.assertTrue(pool.slots.locked())
