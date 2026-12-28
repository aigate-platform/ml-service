BEGIN;
SET LOCAL ROLE gateway_ml_owner;
SET LOCAL search_path = ml, extensions, pg_catalog;
-- Embedding dimension 384 is a proposed baseline (multilingual-e5-small candidate).
-- Choose and pin embedding model/dimension before deployment; changing it requires reindexing.
CREATE TABLE index_sources (
    source_kind text NOT NULL CHECK (source_kind IN ('message','file')),
    source_id uuid NOT NULL,
    version text NOT NULL,
    scope_kind text NOT NULL CHECK (scope_kind IN ('personal','project','knowledge')),
    chat_id uuid,
    project_id uuid,
    state text NOT NULL CHECK (state IN ('indexing','ready','failed','hidden','purged')),
    job_id uuid UNIQUE,
    deadline_at timestamptz,
    embedding_model text,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY(source_kind,source_id),
    UNIQUE(source_kind,source_id,version),
    CHECK ((scope_kind = 'project') = (project_id IS NOT NULL)),
    CHECK (scope_kind <> 'personal' OR chat_id IS NOT NULL),
    CHECK (scope_kind <> 'knowledge' OR (source_kind = 'file' AND chat_id IS NULL)),
    CHECK (source_kind <> 'message' OR chat_id IS NOT NULL)
);
CREATE INDEX index_sources_chat_idx ON index_sources(chat_id) WHERE state = 'ready';
CREATE INDEX index_sources_project_idx ON index_sources(project_id) WHERE state = 'ready';
CREATE INDEX index_sources_scope_idx ON index_sources(scope_kind,state);
CREATE INDEX index_sources_deadline_idx ON index_sources(deadline_at) WHERE state = 'indexing';
CREATE TABLE chunks (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    source_kind text NOT NULL,
    source_id uuid NOT NULL,
    version text NOT NULL,
    ordinal integer NOT NULL CHECK (ordinal >= 0),
    locator jsonb,
    text text NOT NULL,
    token_count integer NOT NULL CHECK (token_count >= 0),
    embedding extensions.vector(384) NOT NULL,
    FOREIGN KEY(source_kind,source_id,version) REFERENCES index_sources(source_kind,source_id,version) ON DELETE CASCADE,
    UNIQUE(source_kind,source_id,version,ordinal)
);
-- MVP: exact cosine search with scope filtering. HNSW optional after benchmarks.
-- CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding extensions.vector_cosine_ops);
CREATE TABLE lifecycle_receipts (
    operation_id uuid PRIMARY KEY,
    payload_fingerprint bytea NOT NULL,
    state text NOT NULL CHECK (state IN ('processing','completed','failed')),
    result jsonb,
    error_code text,
    created_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz
);
COMMIT;
