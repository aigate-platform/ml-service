"""ML-04/09/10A/10/17. Integration checks use an isolated PostgreSQL database."""

import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from redis import Redis

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ml_rag.api import create_app
from ml_rag.chunking import Page, build_chunks, split_text
from ml_rag.embeddings import checked_vector, embed_query
from ml_rag.lifecycle import LifecycleRequest, apply_lifecycle
from ml_rag.vector_search import get_connection, search_chunks, upsert_source_chunks
from ml_rag.worker import Job, consume_once, process_job

DOCS = ROOT / "fixtures/m01_rag/synthetic_docs"
SOURCES = json.loads((DOCS / "manifest.json").read_text())["sources"]
ALPHA, ALPHA2, BETA, DELETED, KNOWLEDGE, PERSONAL = SOURCES
M04 = ROOT / "fixtures/m04_lifecycle"
HEADERS = {"Authorization": "Bearer test", "X-Trace-Id": "test-run"}


def test_chunking_unicode_pages_overlap():
    first = "Альфа 🛰 " * 120
    second = "Заголовок. Second page."
    text = first + "\n\n" + second
    pages = [Page(1, 0, len(first)), Page(2, len(first) + 2, len(text))]
    chunks = split_text(text, pages, size=48, overlap=8)
    assert len(chunks) > 3
    assert chunks[-1]["text"] == second
    assert chunks[-1]["locator"]["page"] == 2
    end = 0
    for i, chunk in enumerate(chunks):
        loc = chunk["locator"]
        assert chunk["ordinal"] == i
        assert text[loc["start_char"] : loc["end_char"]] == chunk["text"]
        if i and loc["page"] == 1:
            assert loc["start_char"] < end < loc["end_char"]
        end = loc["end_char"]
    assert split_text(" \n\t", []) == []
    with pytest.raises(ValueError):
        split_text(text, [Page(1, 0, len(first))])
    with pytest.raises(ValueError):
        split_text(text, [], size=16, overlap=16)


@pytest.mark.parametrize("vector", [[1.0] * 383, [0.0] * 384, [float("nan")] * 384])
def test_bad_vector(vector):
    with pytest.raises(ValueError):
        checked_vector(vector)


@pytest.fixture()
def db():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to an isolated database initialized with sql/*.sql")
    with get_connection(url) as conn:
        conn.execute("TRUNCATE ml.index_sources, ml.index_blocks, ml.lifecycle_receipts CASCADE")
        yield conn


def make_job(src=ALPHA):
    return Job(
        file_id=src["source_id"],
        job_id=src["job_id"],
        file_version=int(src["version"][1:]),
        s3_text_key="unused.txt",
        s3_meta_key="unused.meta",
    )


class Files:
    """Wire formats of File Service's library_routes and extraction_api."""

    def __init__(self, src=ALPHA):
        self.src = src
        self.events = []
        self.before_patch = None
        self.after_read = None
        self.patch_status = 200
        self.client = httpx.Client(base_url="http://files", transport=httpx.MockTransport(self))

    def __call__(self, req):
        src = self.src
        assert req.headers["x-trace-id"]
        assert req.url.path.startswith("/internal/v1/files/" + src["source_id"])
        if req.method == "PATCH":
            assert req.url.path.endswith("/index-status")
            body = json.loads(req.content)
            assert body["expected_version"] == int(src["version"][1:])
            self.events.append(body)
            if self.before_patch:
                self.before_patch()
            return httpx.Response(self.patch_status, json=body)
        if req.url.path.endswith("/text"):
            text = (DOCS / src["file"]).read_text()
            if self.after_read:
                self.after_read()
            return httpx.Response(
                200,
                json={
                    "file_id": src["source_id"],
                    "job_id": src["job_id"],
                    "text": text,
                    "char_count": len(text),
                    "pages": [{"page": 1, "start": 0, "end": len(text)}],
                },
            )
        return httpx.Response(
            200,
            json={
                "file_id": src["source_id"],
                "version": src["version"][1:],
                "text_status": "ready",
                "scope": {
                    "kind": src["scope_kind"],
                    "project_id": src["project_id"],
                    "chat_id": src["chat_id"],
                },
            },
        )


def lifecycle(db, src=ALPHA, action="hide", kind="file", uid=None, refs=None):
    request = LifecycleRequest.model_validate(
        {
            "operation": {
                "operation_id": str(uuid4()),
                "action": action,
                "target_kind": kind,
                "target_id": uid or src["source_id"],
            },
            "sources": refs or [],
        }
    )
    return apply_lifecycle(db, request)


def search(db, src=ALPHA, version=None):
    return search_chunks(
        db,
        embed_query("Размер суточных"),
        src["scope_kind"],
        project_id=src["project_id"],
        chat_id=src["chat_id"],
        version=version,
    )


def count(db, src=ALPHA):
    return db.execute(
        "SELECT count(*) n FROM ml.chunks WHERE source_id=%s", (src["source_id"],)
    ).fetchone()["n"]


def test_dimension_stable_identity_update_and_late_delivery(db):
    files = Files()
    job = make_job()
    assert process_job(db, files.client, job) == "indexed"
    first = search(db, version="v1")
    assert len(first) == 1
    assert (
        db.execute("SELECT extensions.vector_dims(embedding) d FROM ml.chunks").fetchone()["d"]
        == 384
    )
    assert process_job(db, files.client, job) == "indexed"
    assert count(db) == 1 and search(db)[0]["id"] == first[0]["id"]
    files.src = ALPHA2
    assert process_job(db, files.client, make_job(ALPHA2)) == "indexed"
    assert files.events[-1] == {"index_status": "indexed", "expected_version": 2}
    assert process_job(db, files.client, job) == "stale"
    assert process_job(db, Files().client, job) == "stale"  # stale File Service snapshot too
    assert search(db, version="v1") == []
    assert count(db) == 1
    result = search(db, version="v2")[0]
    assert "1500" in result["text"] and result["id"] != first[0]["id"]
    assert result["source_id"] == job.file_id and result["locator"]["page"] == 1


def test_m04_contract_idempotency_auth_and_purge(db, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    monkeypatch.setenv("ML_LIFECYCLE_TOKEN", "test")
    api = TestClient(create_app())
    url = "/internal/v1/index/lifecycle"
    req = json.loads((M04 / "valid_requests.json").read_text())[0]["body"]
    expected = json.loads((M04 / "valid_responses.json").read_text())[0]["body"]
    files = Files(DELETED)
    job = make_job(DELETED)
    assert process_job(db, files.client, job) == "indexed"
    assert api.post(url, json=req).status_code == 401
    assert api.post(url, headers=HEADERS, json={**req, "bad": True}).status_code == 422
    for _ in range(2):
        assert api.post(url, headers=HEADERS, json=req).json() == expected
    assert count(db, DELETED) == 1 and not search(db, DELETED)
    req["operation"]["action"] = "purge"
    assert api.post(url, headers=HEADERS, json=req).status_code == 409
    req["operation"]["operation_id"] = str(uuid4())
    for _ in range(2):
        assert api.post(url, headers=HEADERS, json=req).json()["completed"]
    assert process_job(db, files.client, job) == "stale"
    assert count(db, DELETED) == 0
    assert db.execute("SELECT state FROM ml.index_sources").fetchone()["state"] == "purged"


def test_delete_before_delivery(db):
    lifecycle(db, action="purge")
    assert process_job(db, Files().client, make_job()) == "stale"
    assert count(db) == 0


def test_project_revocation_during_embedding(db):
    assert process_job(db, Files(BETA).client, make_job(BETA)) == "indexed"
    files = Files()
    files.after_read = lambda: lifecycle(db, kind="project", uid=ALPHA["project_id"])
    assert process_job(db, files.client, make_job()) == "stale"
    assert not files.events and not search(db)
    assert len(search(db, BETA)) == 1


def test_purge_during_callback(db):
    files = Files()

    def concurrent_purge():
        with get_connection(os.environ["TEST_DATABASE_URL"]) as other:
            assert not search(other)
            lifecycle(other, action="purge")

    files.before_patch = concurrent_purge
    assert process_job(db, files.client, make_job()) == "stale"
    assert not search(db) and count(db) == 0


def test_file_version_changed_during_read(db):
    files = Files()
    files.after_read = lambda: setattr(files, "src", ALPHA2)
    assert process_job(db, files.client, make_job()) == "stale"
    assert not files.events and count(db) == 0


def test_callback_rejected(db):
    files = Files()
    files.patch_status = 409
    assert process_job(db, files.client, make_job()) == "stale"
    assert not search(db)


def test_failed_replacement_rolls_back(db):
    assert process_job(db, Files().client, make_job()) == "indexed"
    chunks = build_chunks("тест", [])
    with pytest.raises(psycopg.errors.UniqueViolation):
        upsert_source_chunks(db, ALPHA2, chunks * 2)
    assert len(search(db, version="v1")) == 1


def test_personal_message_purge_is_scoped(db):
    chunks = build_chunks("Личная заметка", [])
    upsert_source_chunks(db, PERSONAL, chunks)
    upsert_source_chunks(db, KNOWLEDGE, chunks)
    lifecycle(
        db,
        action="purge",
        kind="personal_user",
        uid=uuid4(),
        refs=[{"kind": "message", "source_id": PERSONAL["source_id"], "version": "v1"}],
    )
    assert not search(db, PERSONAL) and count(db, PERSONAL) == 0
    assert len(search(db, KNOWLEDGE)) == 1


def test_redis_fifo_recovery_and_malformed_message(db):
    if not os.getenv("TEST_REDIS_URL"):
        pytest.skip("Set TEST_REDIS_URL to an empty test Redis database")
    queue = Redis.from_url(os.environ["TEST_REDIS_URL"])
    assert not queue.exists("Q3", "Q3:processing", "Q3:dead")
    try:
        queue.lpush("Q3", make_job().model_dump_json(), b"{bad}")
        queue.lmove("Q3", "Q3:processing", "RIGHT", "LEFT")  # simulate crash
        files = Files()
        assert consume_once(queue, db, files.client) == "indexed"
        assert consume_once(queue, db, files.client) == "invalid"
        assert not queue.exists("Q3", "Q3:processing")
        assert queue.rpop("Q3:dead") == b"{bad}"
        assert count(db) == 1
    finally:
        queue.delete("Q3", "Q3:processing", "Q3:dead")


@pytest.mark.parametrize("redelivery", [ALPHA, ALPHA2])
def test_file_access_denied_on_redelivery(db, redelivery):
    job = make_job()
    assert process_job(db, Files().client, job) == "indexed"
    denied = httpx.MockTransport(lambda req: httpx.Response(403))
    with httpx.Client(base_url="http://files", transport=denied) as client:
        assert process_job(db, client, make_job(redelivery)) == "stale"
    assert not search(db)


def test_wrong_text_job_cannot_be_published(db):
    files = Files({**ALPHA, "job_id": str(uuid4())})
    assert process_job(db, files.client, make_job()) == "stale"
    assert not files.events and not count(db)


def test_failed_text_validation_notifies_caller(db):
    files = Files()

    def malformed(req):
        if req.url.path.endswith("/text"):
            return httpx.Response(200, json={"text": "incomplete"})
        return files(req)

    with httpx.Client(base_url="http://files", transport=httpx.MockTransport(malformed)) as client:
        assert process_job(db, client, make_job()) == "failed"
    assert files.events == [{"index_status": "failed", "expected_version": 1}]
    assert not count(db)


def test_chat_hide_and_repeated_purge(db):
    files = Files()
    assert process_job(db, files.client, make_job()) == "indexed"
    lifecycle(db, kind="chat", uid=ALPHA["chat_id"])
    assert not search(db) and count(db) == 1
    for _ in range(2):
        lifecycle(db, action="purge", kind="chat", uid=ALPHA["chat_id"])
        assert count(db) == 0
    lifecycle(db, kind="chat", uid=ALPHA["chat_id"])
    assert db.execute("SELECT state FROM ml.index_sources").fetchone()["state"] == "purged"
    assert process_job(db, Files(ALPHA2).client, make_job(ALPHA2)) == "stale"


def test_exhausted_retries_report_failure_and_quarantine(db, monkeypatch):
    if not os.getenv("TEST_REDIS_URL"):
        pytest.skip("Set TEST_REDIS_URL to an empty test Redis database")
    queue = Redis.from_url(os.environ["TEST_REDIS_URL"])
    assert not queue.exists("Q3", "Q3:processing", "Q3:dead")
    monkeypatch.setattr("ml_rag.worker.time.sleep", lambda _: None)
    files = Files()
    files.patch_status = 503
    raw = make_job().model_dump_json()
    try:
        queue.lpush("Q3", raw)
        assert consume_once(queue, db, files.client) == "dead"
        assert [e["index_status"] for e in files.events] == ["indexed"] * 3 + ["failed"]
        assert queue.rpop("Q3:dead") == raw.encode()
        assert not search(db)
    finally:
        queue.delete("Q3", "Q3:processing", "Q3:dead")
