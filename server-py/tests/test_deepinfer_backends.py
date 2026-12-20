"""Admission tests without a running backend or native recipe library."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from deepinfer_backends import BackendPool, prefix_keys


class BackendPoolTests(unittest.IsolatedAsyncioTestCase):
    def test_prefix_checkpoints_have_one_unmatched_token_and_no_raw_ids(self):
        backend = dict(prefix_cache_stride=4096, prefill_chunk_size=65536)
        ids = list(range(4096))
        self.assertEqual(prefix_keys(ids, backend), ())
        self.assertEqual(prefix_keys(ids * 2, {}), ())
        self.assertEqual(prefix_keys(ids * 2, dict(prefix_cache_stride=0)), ())
        self.assertEqual(prefix_keys(ids * 17, backend), ())
        keys = prefix_keys(ids + [18] * 128, backend)
        self.assertEqual([len(k) for k in keys], [16])
        self.assertEqual(keys, prefix_keys(ids + [20] * 128, backend))
        self.assertNotEqual(keys, prefix_keys(ids[::-1] + [18] * 128, backend))
        self.assertEqual(keys, prefix_keys(ids * 2 + [1], backend)[1:])

    async def test_prefer_longest_checkpoint_but_do_not_queue_behind_busy_replica(self):
        pool = BackendPool({"DEEPINFER_RECIPE_BACKENDS": "http://one,http://two"})
        keys = prefix_keys(list(range(9)), dict(prefix_cache_stride=4))
        pool.remember(pool.urls[0], keys[1:], 0)
        pool.remember(pool.urls[1], keys, None)
        async with pool.acquire(keys) as selected:
            self.assertEqual(selected, pool.urls[0])
        pool.remember(pool.urls[1], keys, 0)
        for _ in range(2):
            async with pool.acquire(keys) as selected:
                self.assertEqual(selected, pool.urls[1])
                async with pool.acquire(keys) as spill:
                    self.assertEqual(spill, pool.urls[0])

    async def test_hints_are_bounded_and_invalidated_on_restart(self):
        pool = BackendPool({"DEEPINFER_RECIPE_BACKENDS": "http://one,http://two"})
        url = pool.urls[0]
        state = dict(engine_pid=10, prefix_cache_stride=1, prefix_cache_entries=64)

        async def get(*args, **kwargs):
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: state)

        client = SimpleNamespace(get=get)
        await pool.backend_health(client, url)
        for i in range(65):
            pool.remember(url, [i], 0)
        self.assertEqual(list(pool._prefixes[0]), list(range(1, 65)))
        pool.remember(url, [1], 1)
        for i in range(65, 150):
            pool.remember(url, [i], 0)
        self.assertEqual(list(pool._frequent[0]), [1])
        self.assertEqual(len(pool._prefixes[0]), 63)
        pool.next_index = 1
        async with pool.acquire([1]) as selected:
            self.assertEqual(selected, url)
        state["engine_pid"] += 1
        await pool.backend_health(client, url)
        self.assertFalse(pool._prefixes[0])
        self.assertFalse(pool._frequent[0])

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
