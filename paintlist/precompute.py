"""Optional, resumable whole-image recipe computation."""
import asyncio
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing
import os

import numpy as np

from .catalog import PAINTS
from .mapping import TRANSPARENT
from .recipe import RecipeFitter


WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))


def create_pool():
    # Set up multiprocessing before Textual redirects stderr to a stream
    # with no valid file descriptor. Processes start lazily on first submit.
    return ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn"))


@lru_cache(maxsize=1)
def _fitter(palette):
    usage = np.zeros(len(PAINTS))
    usage[list(palette)] = 1
    return RecipeFitter(usage)


def _fit_batch(palette, keys):
    fitter = _fitter(palette)
    rows = []
    for key in keys:
        result = fitter.fit(tuple(key.to_bytes(3, "big")))
        rows.append((key, result.tenths.astype("<u2").tobytes(), bytes(map(int, result.rgb)),
                     result.difference))
    return rows


async def precompute(index, cache, database, palette, pool):
    """Leave CPU capacity for the foreground. Never queue the whole PNG."""
    keys = index.keys
    if keys[-1] == TRANSPARENT:
        keys = keys[:-1]
    count = WORKERS
    loop = asyncio.get_running_loop()
    palette = tuple(map(int, palette))
    for start in range(0, len(keys), 32 * count):
        chunk = keys[start:start + 32 * count]
        todo = await database(cache.missing, chunk)
        futures = [loop.run_in_executor(pool, _fit_batch, palette, todo[i::count])
                   for i in range(min(count, len(todo)))]
        if futures:
            results = await asyncio.gather(*futures)
            await database(cache.store_batch, [row for batch in results for row in batch])
        yield start + len(chunk), len(keys)
