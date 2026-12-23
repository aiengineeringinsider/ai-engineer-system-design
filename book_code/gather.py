import asyncio
import random

class Retryable(Exception): ...

async def run_all(items, call, limit=50, tries=4, base=0.5):
    gate = asyncio.Semaphore(limit)

    async def one(item):
        async with gate:
            for attempt in range(tries):
                try:
                    return await asyncio.wait_for(call(item), timeout=30)
                except (Retryable, TimeoutError) as error:
                    if attempt == tries - 1:
                        return error              # one failure does not stop the job
                    await asyncio.sleep(base * 2 ** attempt * random.random())

    return await asyncio.gather(*(one(i) for i in items))
