import json
import hashlib
import psycopg
from psycopg.types.json import Jsonb
from contextlib import contextmanager


class Store:
    def __init__(self, dsn):
        self.dsn = dsn

    @contextmanager
    def transaction(self, write=False):
        with psycopg.connect(self.dsn, connect_timeout=5) as db:
            db.execute("SET LOCAL search_path=pg_catalog,ml,extensions")
            db.execute("SET LOCAL statement_timeout='10s'")
            if write:
                db.execute("SELECT pg_advisory_xact_lock(60403)")
            yield db

    def publish(self, job, doc, chunks, verify):
        src = doc["source"]
        scope = doc["scope"]
        key = (src["kind"], src["source_id"], src["version"])
        with self.transaction(True) as db:
            if db.execute(
                "SELECT 1 FROM revoked_sources WHERE (source_kind,source_id,version)=(%s,%s,%s)",
                key,
            ).fetchone():
                return False
            if not verify():
                return False
            db.execute(
                "DELETE FROM index_sources WHERE source_kind=%s AND source_id=%s",
                key[:2],
            )
            db.execute(
                """INSERT INTO index_sources(source_kind,source_id,version,scope_kind,chat_id,project_id,state,job_id,deadline_at,embedding_model)
   VALUES(%s,%s,%s,%s,%s,%s,'ready',%s,%s,'intfloat/multilingual-e5-small')""",
                (
                    *key,
                    scope["kind"],
                    scope.get("chat_id"),
                    scope.get("project_id"),
                    job["job_id"],
                    job["deadline_at"],
                ),
            )
            with db.cursor() as cur:
                cur.executemany(
                    """INSERT INTO chunks(id,source_kind,source_id,version,ordinal,locator,text,token_count,embedding)
    VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)""",
                    [
                        (
                            i,
                            *key,
                            n,
                            Jsonb(loc) if loc else None,
                            text,
                            count,
                            json.dumps(v),
                        )
                        for i, n, loc, text, count, v in chunks
                    ],
                )
            if not db.execute(
                "SELECT deadline_at>clock_timestamp() FROM index_sources WHERE job_id=%s",
                (job["job_id"],),
            ).fetchone()[0]:
                raise TimeoutError
            return True

    def candidates(self, scope, vector, excluded):
        kind = scope["kind"]
        if kind == "personal" and not scope.get("chat_id"):
            return []
        clause = {
            "personal": "s.chat_id=%s",
            "project": "s.project_id=%s",
            "knowledge": "TRUE",
        }[kind]
        args = (
            []
            if kind == "knowledge"
            else [scope["project_id" if kind == "project" else "chat_id"]]
        )
        with self.transaction() as db:
            return db.execute(
                """WITH filtered AS MATERIALIZED (
            SELECT c.* FROM chunks c JOIN index_sources s USING(source_kind,source_id,version)
            WHERE s.state='ready' AND s.scope_kind=%s AND NOT (s.source_id::text=ANY(%s::text[])) AND """
                + clause
                + """)
            SELECT id::text,source_kind,source_id::text,version,locator,text,token_count,
            1-(embedding <=> %s::vector) AS score FROM filtered ORDER BY score DESC,id LIMIT 20""",
                (kind, excluded, *args, json.dumps(vector)),
            ).fetchall()

    def lifecycle(self, body, caller):
        op = body["operation"]
        oid = op["operation_id"]
        kind = "file" if caller == "File" else "message"
        refs = body.get("sources", [])
        if not refs:
            raise ValueError("Explicit source versions required")
        digest = hashlib.sha256(
            json.dumps([caller, body], sort_keys=True).encode()
        ).digest()
        with self.transaction(True) as db:
            prior = db.execute(
                "SELECT payload_fingerprint,result FROM lifecycle_receipts WHERE operation_id=%s",
                (oid,),
            ).fetchone()
            if prior:
                if prior[0] != digest:
                    raise FileExistsError
                return prior[1]
            affected = []
            for ref in refs:
                sid = ref["source_id"]
                if ref["kind"] != kind:
                    raise PermissionError
                target = op["target_kind"]
                if target in ("file", "message") and (
                    target != kind or sid != op["target_id"]
                ):
                    raise PermissionError
                if (
                    target in ("chat", "project")
                    and ref.get(target + "_id") != op["target_id"]
                ):
                    raise PermissionError
                key = (kind, sid, ref["version"])
                db.execute(
                    "INSERT INTO revoked_sources VALUES(%s,%s,%s) ON CONFLICT DO NOTHING",
                    key,
                )
                action = (
                    "DELETE FROM index_sources"
                    if op["action"] == "purge"
                    else "UPDATE index_sources SET state='hidden'"
                )
                if db.execute(
                    action + " WHERE (source_kind,source_id,version)=(%s,%s,%s)", key
                ).rowcount:
                    affected.append(sid)
            result = dict(
                operation_id=oid, completed=True, affected_source_ids=affected
            )
            db.execute(
                "INSERT INTO lifecycle_receipts(operation_id,payload_fingerprint,state,result,finished_at) VALUES(%s,%s,'completed',%s,now())",
                (oid, digest, Jsonb(result)),
            )
            return result
