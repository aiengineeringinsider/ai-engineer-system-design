import asyncio
import uuid
from fastapi import FastAPI, Header, HTTPException

app = FastAPI()
jobs: dict[str, dict] = {}            # use a database in production
seen: dict[str, str] = {}             # idempotency key -> job id
queue: asyncio.Queue = asyncio.Queue(maxsize=1000)

@app.post("/reports", status_code=202)
async def create(topic: str, idempotency_key: str = Header()):
    if idempotency_key in seen:       # a retry returns the same job
        return {"job_id": seen[idempotency_key]}
    if queue.full():
        raise HTTPException(429, "queue is full", headers={"Retry-After": "30"})
    job_id = str(uuid.uuid4())
    jobs[job_id], seen[idempotency_key] = {"status": "queued"}, job_id
    queue.put_nowait((job_id, topic))
    return {"job_id": job_id}

@app.get("/reports/{job_id}")
async def status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404)
    return jobs[job_id]

async def worker(write_report, tries: int = 3):
    while True:
        job_id, topic = await queue.get()
        for attempt in range(1, tries + 1):
            jobs[job_id] = {"status": "running", "attempt": attempt}
            try:
                jobs[job_id] = {"status": "done", "result": await write_report(topic)}
                break
            except Exception as error:
                jobs[job_id] = {"status": "failed", "error": type(error).__name__}
        queue.task_done()
