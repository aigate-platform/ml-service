import os
import ssl
import time
import httpx
from pathlib import Path
from urllib.parse import quote
from datetime import datetime, timezone
from schemas import schema


class Owners:
    def __init__(self):
        tls = ssl.create_default_context(cafile=os.environ["TLS_CA_FILE"])
        tls.load_cert_chain(os.environ["TLS_CERT_FILE"], os.environ["TLS_KEY_FILE"])
        self.client = httpx.Client(verify=tls, trust_env=False, timeout=5)

    def call(self, kind, path, headers, data=None, method="POST", timeout=None):
        name = "FILE" if kind == "file" else "BACKEND"
        base = os.environ[name + "_BASE_URL"].rstrip("/")
        if not base.startswith("https://"):
            raise ValueError("HTTPS required")
        token = Path(os.environ[name + "_SERVICE_TOKEN_FILE"]).read_text().strip()
        extra_kw = {"timeout": timeout} if timeout is not None else {}
        r = self.client.request(
            method,
            base + "/internal/v1/" + path,
            headers={**headers, "Authorization": "Bearer " + token},
            json=data,
            **extra_kw,
        )
        r.raise_for_status()
        return r.json() if r.content else None

    def read(self, kind, sid, version, headers, timeout=None, **extra):
        doc = self.call(
            kind,
            "sources/" + kind + "s/read",
            headers,
            dict(source_id=sid, version=version, **extra),
            timeout=timeout,
        )
        schema("SourceText").validate(doc)
        src = doc["source"]
        if (src["kind"], src["source_id"], src["version"]) != (kind, sid, version):
            raise ValueError("Owner mismatch")
        return doc

    def status(self, job, state, headers):
        k = job["source_kind"]
        route = (
            ("files/" if k == "file" else "sources/messages/")
            + quote(job["source_id"], safe="")
            + "/index-status"
        )
        self.call(
            k,
            route,
            headers,
            dict(job_id=job["job_id"], version=job["version"], status=state),
            method="PATCH",
        )


def index(job, owners, store, model):
    schema("IndexJob").validate(job)
    headers = {"X-Trace-Id": job["job_id"]}

    def fresh():
        return datetime.fromisoformat(job["deadline_at"]) > datetime.now(timezone.utc)

    if not fresh():
        return None
    try:
        owners.status(job, "processing", headers)
    except httpx.HTTPStatusError as e:
        if e.response.status_code in (404, 409, 410):
            return None
        raise

    def read():
        return owners.read(
            job["source_kind"],
            job["source_id"],
            job["version"],
            headers,
            purpose="index",
            job_id=job["job_id"],
        )

    try:
        doc = read()
        chunks = list(model.chunks(doc))
        ok = store.publish(job, doc, chunks, lambda: fresh() and read() == doc)
    except Exception:
        owners.status(job, "failed", headers)
        return False
    owners.status(job, "indexed" if ok else "failed", headers)
    return ok


def _remaining(deadline):
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


def _embed_query(model, query, infer_lock, deadline):
    if infer_lock is None:
        return model.embed(query, True)
    left = _remaining(deadline)
    timeout = -1 if left is None else left
    if not infer_lock.acquire(timeout=timeout):
        raise TimeoutError
    try:
        return model.embed(query, True)
    finally:
        infer_lock.release()


def search(req, headers, owners, store, model, *, infer_lock=None, deadline=None):
    rid = headers["X-Request-Id"]
    left = _remaining(deadline)
    call_kw = (
        {"timeout": min(5.0, left)}
        if (left is not None and isinstance(owners, Owners))
        else {}
    )
    try:
        ctx = owners.call(
            "message",
            "requests/" + quote(rid, safe="") + "/context",
            headers,
            method="GET",
            **call_kw,
        )
    except httpx.HTTPStatusError as e:
        if e.response.status_code in (403, 404):
            raise PermissionError from e
        raise
    scope = req["scope"]
    if ctx["request_id"] != rid or ctx["scope"] != scope:
        raise PermissionError
    limit = min(req["max_fragments"], 6)
    budget = req["max_tokens"]
    if not budget or not limit:
        return []
    min_score = float(os.getenv("RAG_MIN_SCORE", "0.80"))
    # Захватываем общий lock только на CPU-инференс E5, не блокируя сетевой I/O и БД
    vector = _embed_query(model, req["query"], infer_lock, deadline)
    _remaining(deadline)
    found = []
    seen = set()
    for i, k, sid, v, loc, text, count, score in store.candidates(
        scope, vector, req.get("exclude_source_ids", [])
    ):
        if score < min_score or count > budget or text in seen:
            continue
        left = _remaining(deadline)
        read_kw = (
            {"timeout": min(5.0, left)}
            if (left is not None and isinstance(owners, Owners))
            else {}
        )
        try:
            doc = owners.read(
                k,
                sid,
                v,
                headers,
                request_id=rid,
                execution_id=headers["X-Execution-Id"],
                **read_kw,
            )
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (403, 404, 409, 410):
                continue
            raise
        if doc["scope"] != scope:
            continue
        src = doc["source"].copy()
        if loc:
            src["locator"] = loc
        found.append(dict(id=i, text=text, source=src))
        budget -= count
        seen.add(text)
        if len(found) == limit:
            break
    return found
