"""Split the archived long prompts at newline boundaries for parallel encoding."""

import asyncio
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import hashlib
import re

from deepseek_recipe import Tokenizer
from starlette.concurrency import run_in_threadpool

# Only this model tokenizer has been verified at the archived split points.
MODEL_TOKENIZER_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"


class ParallelRecipeTokenizer:
    def __init__(self, path, workers=24):
        self.tokenizer = Tokenizer.from_file(str(path))
        self.workers = workers
        self.enabled = hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_TOKENIZER_SHA256
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="recipe-tokenize")

    def close(self):
        self.executor.shutdown()

    def chunks(self, text):
        if not self.enabled or len(text) < 128_000:
            return [text]
        offsets = [match.end() for match in re.finditer(r"\n(?=\S)", text)]
        if len(offsets) < self.workers - 1:
            return [text]
        cuts = [0]
        for index in range(1, self.workers):
            ideal = len(text) * index // self.workers
            slot = bisect_left(offsets, ideal)
            nearest = offsets[max(0, slot - 1):slot + 1]
            cut = min(nearest, key=lambda value: abs(value - ideal))
            if cut <= cuts[-1]:
                return [text]
            cuts.append(cut)
        cuts.append(len(text))
        return [text[a:b] for a, b in zip(cuts, cuts[1:])]

    async def encode(self, text):
        chunks = self.chunks(text)
        if len(chunks) == 1:
            return await run_in_threadpool(self.tokenizer.encode, text)
        loop = asyncio.get_running_loop()
        parts = await asyncio.gather(
            *(loop.run_in_executor(self.executor, self.tokenizer.encode, chunk) for chunk in chunks)
        )
        return [token for part in parts for token in part]
