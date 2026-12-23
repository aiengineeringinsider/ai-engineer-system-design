"""Concept 23: a queue with a limit, so the system refuses work and does not fail."""
import asyncio


class Ingestion:
    def __init__(self, limit):
        self.queue, self.done = asyncio.Queue(maxsize=limit), []

    def submit(self, document):
        try:
            self.queue.put_nowait(document)
            return 202                                # accepted, the work comes later
        except asyncio.QueueFull:
            return 429                                # back pressure: send it again later

    async def worker(self):
        while True:
            document = await self.queue.get()
            await asyncio.sleep(0.001)                # parse, divide, embed
            self.done.append(document)
            self.queue.task_done()


async def run():
    service = Ingestion(limit=100)
    workers = [asyncio.create_task(service.worker()) for _ in range(4)]
    codes = [service.submit(i) for i in range(250)]   # a sudden peak
    await service.queue.join()
    [w.cancel() for w in workers]
    return codes.count(202), codes.count(429), len(service.done)


def main():
    accepted, refused, done = asyncio.run(run())
    print(f"accepted {accepted}, refused {refused}, completed {done}")
    assert (accepted, refused, done) == (100, 150, 100)


if __name__ == "__main__":
    main()
