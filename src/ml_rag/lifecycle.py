"""M04. Record deletion intent independently of the presence of embeddings."""

import hashlib
import json
from typing import Literal
from uuid import UUID

from psycopg import Connection
from psycopg.types.json import Jsonb
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class DTO(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Operation(DTO):
    operation_id: UUID
    action: Literal["hide", "purge"]
    target_kind: Literal["file", "message", "project", "chat", "personal_user"]
    target_id: UUID
    chat_id: UUID | None = None
    project_id: UUID | None = None
    deleted_at: AwareDatetime | None = None
    purge_after: AwareDatetime | None = None


class Locator(DTO):
    page: int | None = Field(None, ge=1)
    sheet: str | None = Field(None, min_length=1)
    section: str | None = Field(None, min_length=1)
    start_char: int | None = Field(None, ge=0)
    end_char: int | None = Field(None, ge=0)


class SourceRef(DTO):
    kind: Literal["file", "message"]
    source_id: UUID
    version: str = Field(min_length=1)
    project_id: UUID | None = None
    chat_id: UUID | None = None
    locator: Locator | None = None


class LifecycleRequest(DTO):
    operation: Operation
    sources: list[SourceRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_targets(self):
        op = self.operation
        if op.target_kind == "personal_user" and not self.sources:
            raise ValueError("Personal deletion requires the owner's source list")
        for ref in self.sources:
            if op.target_kind in ("file", "message") and (
                ref.kind != op.target_kind or ref.source_id != op.target_id
            ):
                raise ValueError("Source does not match target")
            if op.target_kind == "personal_user" and ref.project_id is not None:
                raise ValueError("Project source in personal deletion")
        return self


class ConflictingOperation(Exception):
    pass


def apply_lifecycle(conn: Connection, request: LifecycleRequest) -> dict:
    op = request.operation
    payload = json.dumps(request.model_dump(mode="json"), sort_keys=True).encode()
    fingerprint = hashlib.sha256(payload).digest()
    with conn.transaction():
        conn.execute("LOCK TABLE ml.index_sources IN SHARE ROW EXCLUSIVE MODE")
        receipt = conn.execute(
            "SELECT payload_fingerprint, result FROM ml.lifecycle_receipts WHERE operation_id = %s",
            (op.operation_id,),
        ).fetchone()
        if receipt:
            if receipt["payload_fingerprint"] != fingerprint:
                raise ConflictingOperation
            return receipt["result"]

        # There is no owner_id in 03_ml.sql. Only the trusted caller can enumerate
        # a user's personal files and messages. Never match all personal chats.
        if op.target_kind == "personal_user":
            targets = {(r.kind, r.source_id) for r in request.sources}
        else:
            targets = {(op.target_kind, op.target_id)}

        affected = set()
        for kind, uid in targets:
            if (
                op.target_kind == "personal_user"
                and conn.execute(
                    """SELECT 1 FROM ml.index_sources WHERE source_kind=%s AND source_id=%s
                   AND scope_kind <> 'personal'""",
                    (kind, uid),
                ).fetchone()
            ):
                raise ConflictingOperation
            conn.execute(
                "INSERT INTO ml.index_blocks VALUES (%s, %s) ON CONFLICT DO NOTHING", (kind, uid)
            )
            state = "purged" if op.action == "purge" else "hidden"
            rows = conn.execute(
                """
                UPDATE ml.index_sources SET state=%s, updated_at=now(), deadline_at=NULL
                 WHERE state <> 'purged' AND (
                     (source_kind=%s AND source_id=%s)
                     OR (%s::text='chat' AND chat_id=%s)
                     OR (%s::text='project' AND project_id=%s)
                 )
                 RETURNING source_kind, source_id
                """,
                (state, kind, uid, kind, uid, kind, uid),
            ).fetchall()
            affected.update(str(row["source_id"]) for row in rows)
            if op.action == "purge":
                with conn.cursor() as cur:
                    cur.executemany(
                        "DELETE FROM ml.chunks WHERE source_kind=%s AND source_id=%s",
                        [(r["source_kind"], r["source_id"]) for r in rows],
                    )
        result = {
            "operation_id": str(op.operation_id),
            "completed": True,
            "retained_file_ids": [],
            "affected_source_ids": sorted(affected),
        }
        conn.execute(
            """INSERT INTO ml.lifecycle_receipts
               (operation_id, payload_fingerprint, state, result, finished_at)
               VALUES (%s, %s, 'completed', %s, now())""",
            (op.operation_id, fingerprint, Jsonb(result)),
        )
        return result
