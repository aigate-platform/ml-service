CREATE TABLE ml.revoked_sources (
 source_kind text NOT NULL, source_id uuid NOT NULL, version text NOT NULL,
 PRIMARY KEY(source_kind,source_id,version)
);
