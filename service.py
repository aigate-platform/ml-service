import os
import json
import hmac
import time
import asyncio
import threading
import uuid
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import Counter, generate_latest, CONTENT_TYPE_LATEST
from m02_compression import compress, Compressor
from schemas import routes, inputs, outputs
from pipeline import Owners, search
from embedding import E5
from store import Store
from worker import consume

calls = Counter("ml_requests", "ML requests", ["operation", "status"])

REQUEST_TIMEOUTS = {
    "M01": 15,
    "M02": 30,
    "M04": 30,
}


def create_app(runtime=None):
    @asynccontextmanager
    async def lifespan(app):
        if runtime:
            app.state.services = runtime
            yield
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        keys = json.loads(
            Path(os.environ["INBOUND_SERVICE_CREDENTIALS_FILE"]).read_text()
        )
        if (
            any(not keys.get(k) for k in ["Backend", "File", "Routing"])
            or len(set(keys.values())) != 3
        ):
            raise RuntimeError("Distinct credentials required")
        model, owners, store = E5(), Owners(), Store(os.environ["DB_DSN"])
        app.state.services = (keys, model, owners, store, Compressor())
        stop = threading.Event()
        task = threading.Thread(
            target=consume, args=(model, owners, store, stop), daemon=True
        )
        task.start()
        try:
            yield
        finally:
            stop.set()
            task.join(timeout=8)
            owners.client.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/ready")
    def ready():
        return {"ready": True}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    gate = threading.Lock()

    def handler(path):
        op = routes[path]["post"]
        code = op["x-operation-group"]

        async def endpoint(request: Request):
            keys, model, owners, store, engine = app.state.services
            headers = {
                v["name"]: request.headers.get(v["name"]) for v in op["parameters"]
            }
            trace = headers.get("X-Trace-Id") or uuid.uuid4().hex

            def fail(status, reason):
                calls.labels(code, str(status)).inc()
                return JSONResponse(
                    {
                        "trace_id": trace,
                        "code": reason,
                        "message": reason.replace("_", " "),
                    },
                    status_code=status,
                )

            token = request.headers.get("authorization", "")
            caller = next(
                (
                    k
                    for k, v in keys.items()
                    if hmac.compare_digest(token.encode(), ("Bearer " + v).encode())
                ),
                None,
            )
            if not caller:
                return fail(401, "unauthorized")
            if caller not in op["x-callers"]:
                return fail(403, "forbidden")
            if not all(headers.values()):
                return fail(400, "invalid_request")
            raw = bytearray()
            async for data in request.stream():
                if len(raw) + len(data) > 4194304:
                    return fail(413, "too_large")
                raw.extend(data)
            try:
                body = json.loads(raw)
            except ValueError:
                return fail(400, "invalid_request")
            if not inputs[path].is_valid(body):
                return fail(400, "invalid_request")

            timeout = REQUEST_TIMEOUTS[code]
            deadline = time.monotonic() + timeout

            def process():
                if code == "M04":
                    return store.lifecycle(body, caller)
                if code == "M02":
                    with gate:
                        return dict(fragments=compress(body, engine))
                return dict(
                    fragments=search(
                        body,
                        headers,
                        owners,
                        store,
                        model,
                        infer_lock=gate,
                        deadline=deadline,
                    )
                )

            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(process), timeout
                )
                outputs[path].validate(result)
            except PermissionError:
                return fail(403, "forbidden")
            except FileExistsError:
                return fail(409, "conflict")
            except TimeoutError:
                return fail(504, "timeout")
            except ValueError:
                return fail(400, "invalid_request")
            except Exception:
                return fail(503, "unavailable")
            calls.labels(code, "200").inc()
            return result

        return endpoint

    for path in routes:
        app.post(path)(handler(path))
    return app


app = create_app()
