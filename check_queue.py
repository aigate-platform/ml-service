"""Run only on disposable databases. Refuse existing Q3 streams."""

import os, json, time, threading, uuid
from unittest.mock import Mock
from redis import Redis
from store import Store
from worker import consume


def verify_queue(dsn):
    client = Redis.from_url(os.environ["REDIS_URL"])
    stream = "jobs:indexing"
    assert not client.exists(stream)
    client.xgroup_create(stream, "ml-workers", id="0", mkstream=True)

    def uid():
        return str(uuid.uuid4())

    job = dict(
        job_id=uid(),
        source_kind="file",
        source_id=uid(),
        version="v1",
        deadline_at="2035-01-01T00:00:00Z",
    )
    owner, model = Mock(), Mock()
    scope = dict(kind="project", project_id=uid())
    owner.read.return_value = dict(
        source=dict(kind="file", source_id=job["source_id"], version="v1"), scope=scope
    )
    vector = [1.0] + [0.0] * 383
    model.chunks.return_value = [(uid(), 0, None, "Example", 1, vector)]
    store = Store(dsn)
    stop = threading.Event()
    client.xadd(stream, {"payload": json.dumps(job)})
    client.xadd(
        stream, {"payload": json.dumps(dict(job, deadline_at="2020-01-01T00:00:00Z"))}
    )
    thread = threading.Thread(
        target=consume, args=(model, owner, store, stop), daemon=True
    )
    thread.start()
    try:
        for _ in range(100):
            if (
                client.xlen(stream) == 1
                and client.xpending(stream, "ml-workers")["pending"] == 1
            ):
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("Unexpected stream state")
        assert [c.args[1] for c in owner.status.call_args_list] == [
            "processing",
            "indexed",
        ]
        assert len(store.candidates(scope, vector, [])) == 1
        print("Q3 Redis -> pgvector OK, expired delivery pending")
    finally:
        stop.set()
        thread.join(5)


if __name__ == "__main__":
    verify_queue(os.environ["TEST_DB_DSN"])
