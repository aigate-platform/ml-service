import json, hashlib, psycopg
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
