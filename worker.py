import os, json, logging
from redis import Redis
from pipeline import index
from schemas import schema


def consume(model, owners, store, stop):
    stream = "jobs:indexing"
    group = "ml-workers"
    client = Redis.from_url(
        os.environ["REDIS_URL"], decode_responses=True, socket_timeout=6
    )
    while not stop.is_set():
        try:
            for _, entries in client.xreadgroup(
                group, "ml-01", {stream: ">"}, count=1, block=1000
            ):
                for mid, fields in entries:
                    raw = fields.get("payload", "")
                    try:
                        if len(raw.encode()) > 4096:
                            raise ValueError
                        job = json.loads(raw)
                        if not schema("IndexJob").is_valid(job):
                            raise ValueError
                    except ValueError:
                        logging.warning("Invalid Q3 payload")
                    else:
                        index(job, owners, store, model)
                    with client.pipeline(transaction=False) as pipe:
                        pipe.xack(stream, group, mid).xdel(stream, mid).execute()
        except Exception as e:
            logging.error("Q3 delivery unresolved: %s", type(e).__name__)
            stop.wait(2)
