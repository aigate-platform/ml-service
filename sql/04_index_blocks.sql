BEGIN;
SET LOCAL ROLE gateway_ml_owner;
-- Independent of index_sources so a deletion can precede the very first Q3 delivery.
CREATE TABLE ml.index_blocks (
    target_kind text NOT NULL CHECK (target_kind IN ('file','message','chat','project')),
    target_id uuid NOT NULL,
    PRIMARY KEY (target_kind, target_id)
);
COMMIT;
