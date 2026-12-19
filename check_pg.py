import uuid
import os
from store import Store


def uid():
    return str(uuid.uuid4())


def check(dsn):
    store = Store(dsn)
    scope = dict(kind="project", project_id=uid())
    src = dict(
        kind="file",
        source_id=uid(),
        version="v1",
        **{"project_id": scope["project_id"]},
    )
    doc = dict(source=src, scope=scope)
    job = dict(job_id=uid(), deadline_at="2035-01-01T00:00:00Z")
    vector = [1.0] + [0.0] * 383
    chunks = [(uid(), 0, None, "hello", 1, vector)]

    def write():
        return store.publish(job, doc, chunks, lambda: True)

    assert write() and write()
    assert len(store.candidates(scope, vector, [])) == 1
    assert not store.candidates(dict(kind="project", project_id=uid()), vector, [])
    assert not store.candidates(scope, vector, [src["source_id"]])
    for action in ["hide", "purge"]:
        payload = dict(
            operation=dict(
                action=action,
                target_kind="file",
                target_id=src["source_id"],
                operation_id=uid(),
            ),
            sources=[src],
        )
        receipt = store.lifecycle(payload, "File")
        assert receipt == store.lifecycle(payload, "File")
        assert not store.candidates(scope, vector, [])
        assert not write()
    print("pgvector lifecycle OK")


if __name__ == "__main__":
    check(os.environ["TEST_DB_DSN"])
