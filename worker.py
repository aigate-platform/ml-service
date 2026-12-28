import os
import json
import logging
from redis import Redis
from pipeline import index
from schemas import schema


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate key")
    return dict(pairs)


def consume(model, owners, store, stop):
    stream = "jobs:indexing"
    group = "ml-workers"
    client = Redis.from_url(
        os.environ["REDIS_URL"], decode_responses=False, socket_timeout=6
    )
    while not stop.is_set():
        try:
            for _, entries in client.xreadgroup(
                group, "ml-01", {stream: ">"}, count=1, block=1000
            ):
                for mid, fields in entries:
                    raw = fields.get(b"payload", b"")
                    try:
                        if set(fields) != {b"payload"} or len(raw) > 4096:
                            raise ValueError
                        job = json.loads(raw.decode("utf8"), object_pairs_hook=unique)
                        if not schema("IndexJob").is_valid(job):
                            raise ValueError
                    except ValueError:
                        logging.warning("Invalid Q3 payload")
                    else:
                        if index(job, owners, store, model) is None:
                            continue
                    with client.pipeline(transaction=False) as pipe:
                        pipe.xack(stream, group, mid).xdel(stream, mid).execute()
        except Exception as e:
            logging.error("Q3 delivery unresolved: %s", type(e).__name__)
            stop.wait(2)
