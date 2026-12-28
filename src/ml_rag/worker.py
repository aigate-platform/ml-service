"""One FIFO Redis Q3 consumer per queue. File Service is authoritative for scope and revision."""

import logging
import os
import time
from uuid import UUID

import httpx
import psycopg
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis import Redis

from .chunking import Page, build_chunks
from .embeddings import EMBEDDING_MODEL
from .vector_search import blocked, get_connection, upsert_source_chunks

log = logging.getLogger(__name__)


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_id: UUID
    job_id: UUID
    file_version: int = Field(strict=True, ge=0)
    s3_text_key: str = Field(min_length=1)
    s3_meta_key: str = Field(min_length=1)

    @property
    def path(self):
        return f"/internal/v1/files/{self.file_id}"


class Document(BaseModel):
    file_id: UUID
    job_id: UUID
    text: str
    char_count: int
    pages: list[Page]


class StaleJob(Exception):
    pass


def read_source(client: httpx.Client, job: Job) -> dict:
    response = client.get(job.path, headers={"X-Trace-Id": str(job.job_id)})
    response.raise_for_status()
    info = response.json()
    if UUID(str(info["file_id"])) != job.file_id:
        raise ValueError("File ID mismatch")
    version = str(info["version"])
    if version not in (str(job.file_version), f"v{job.file_version}"):
        raise StaleJob
    scope = info["scope"]
    kind = scope["kind"]
    project = UUID(str(scope["project_id"])) if scope.get("project_id") else None
    chat = UUID(str(scope["chat_id"])) if scope.get("chat_id") else None
    if (
        kind not in ("personal", "project", "knowledge")
        or (kind == "project") != bool(project)
        or (kind == "personal" and not chat)
        or (kind == "knowledge" and chat)
        or info["text_status"] != "ready"
    ):
        raise ValueError("Invalid scope or text status")
    return {
        "source_kind": "file",
        "source_id": job.file_id,
        "version": f"v{job.file_version}",
        "scope_kind": kind,
        "project_id": project,
        "chat_id": chat,
        "embedding_model": EMBEDDING_MODEL,
        "job_id": job.job_id,
        "state": "indexing",
    }


def notify(client: httpx.Client, job: Job, status: str):
    response = client.patch(
        f"{job.path}/index-status",
        headers={"X-Trace-Id": str(job.job_id)},
        json={"expected_version": job.file_version, "index_status": status},
    )
    response.raise_for_status()


def _index(conn: psycopg.Connection, client: httpx.Client, job: Job) -> str:
    source = read_source(client, job)
    if blocked(conn, source):
        raise StaleJob
    # Never fetch arbitrary S3 keys supplied by a queue producer.
    response = client.get(f"{job.path}/text", headers={"X-Trace-Id": str(job.job_id)})
    response.raise_for_status()
    doc = Document.model_validate_json(response.content)
    if (doc.file_id, doc.job_id) != (job.file_id, job.job_id):
        raise StaleJob
    if doc.char_count != len(doc.text):
        raise ValueError("Text length mismatch")
    chunks = build_chunks(doc.text, doc.pages)
    if read_source(client, job) != source:
        raise StaleJob
    if not upsert_source_chunks(conn, source, chunks):
        raise StaleJob

    # Staged chunks remain invisible until File Service accepts this revision.
    notify(client, job, "indexed")
    updated = conn.execute(
        """UPDATE ml.index_sources SET state='ready', updated_at=now()
           WHERE source_kind='file' AND source_id=%s AND job_id=%s AND version=%s
             AND state='indexing'""",
        (job.file_id, job.job_id, source["version"]),
    )
    return "indexed" if updated.rowcount else "stale"


def invalidate(conn: psycopg.Connection, job: Job):
    # A rejected callback must not hide a different job or restore a purged source.
    conn.execute(
        """UPDATE ml.index_sources SET state='failed', updated_at=now()
           WHERE source_kind='file' AND source_id=%s AND job_id=%s AND version=%s
             AND state IN ('indexing','ready')""",
        (job.file_id, job.job_id, f"v{job.file_version}"),
    )


def process_job(conn: psycopg.Connection, client: httpx.Client, job: Job) -> str:
    try:
        try:
            return _index(conn, client, job)
        except (ValueError, KeyError, TypeError):
            invalidate(conn, job)
            log.warning("Invalid File Service data for job %s", job.job_id)
            notify(client, job, "failed")
            return "failed"
    except StaleJob:
        invalidate(conn, job)
        return "stale"
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in (403, 404, 409):
            raise
        if exc.request.method == "GET" and exc.response.status_code in (403, 404):
            # A missing or inaccessible file also invalidates a previous job's
            # published revision. Never let a delayed response invalidate a newer one.
            conn.execute(
                """UPDATE ml.index_sources SET state='failed', updated_at=now()
                   WHERE source_kind='file' AND source_id=%s AND state IN ('indexing','ready')
                     AND CASE WHEN version ~ '^v?[0-9]{1,19}$'
                              THEN ltrim(version, 'v')::numeric <= %s ELSE true END""",
                (job.file_id, job.file_version),
            )
        else:
            invalidate(conn, job)
        return "stale"


def consume_once(queue: Redis, conn: psycopg.Connection, client: httpx.Client):
    # Reuse an unacknowledged message after a crash. Single consumer, one in flight.
    raw = queue.lindex("Q3:processing", -1)
    if raw is None:
        raw = queue.blmove("Q3", "Q3:processing", 5, "RIGHT", "LEFT")
    if raw is None:
        return
    try:
        job = Job.model_validate_json(raw)
    except ValidationError:
        queue.lmove("Q3:processing", "Q3:dead", "RIGHT", "LEFT")
        return "invalid"

    for attempt in range(3):
        try:
            status = process_job(conn, client, job)
            queue.rpop("Q3:processing")
            return status
        except (httpx.HTTPError, psycopg.Error, RuntimeError) as exc:
            log.warning("Q3 job %s attempt %d: %s", job.job_id, attempt + 1, type(exc).__name__)
            if conn.closed:
                raise
            if attempt < 2:
                time.sleep(2**attempt)
    invalidate(conn, job)
    try:
        notify(client, job, "failed")
    except httpx.HTTPError:
        log.warning("Could not deliver failure for Q3 job %s", job.job_id)
    queue.lmove("Q3:processing", "Q3:dead", "RIGHT", "LEFT")
    return "dead"


def main():
    headers = {
        "Authorization": "Bearer " + os.environ["FILE_SERVICE_TOKEN"],
        "X-Actor-Id": str(UUID(os.environ["INDEX_ACTOR_ID"])),
    }
    queue = Redis.from_url(os.environ["REDIS_URL"])
    with (
        get_connection(os.environ["DATABASE_URL"]) as conn,
        httpx.Client(
            base_url=os.environ["FILE_SERVICE_URL"], headers=headers, timeout=30
        ) as client,
    ):
        while True:
            consume_once(queue, conn, client)


if __name__ == "__main__":
    main()
