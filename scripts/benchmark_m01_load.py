import argparse
import asyncio
import copy
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import psutil
import psycopg
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from embedding import E5
from resources import sample as sample_resources
from schemas import routes
from service import create_app
from store import Store

DATASET_PATH = ROOT / "benchmarks" / "rag_eval_dataset.json"
OUT_JSON = ROOT / "benchmarks" / "m01_load_results.json"
RAG, COMP, _ = routes

KEYS = {
    "Routing": "routing-bench-token",
    "File": "file-bench-token",
    "Backend": "backend-bench-token",
}
PROJECT_ID = "11111111-1111-4111-8111-111111111111"
SCOPE = {"kind": "project", "project_id": PROJECT_ID}


class SimulatedOwners:
    """Имитирует сетевые вызовы к Backend/File с реалистичной задержкой I/O."""

    def __init__(self, docs: dict[tuple[str, str, str], dict], delay_s: float):
        self.docs = docs
        self.delay_s = delay_s

    def call(self, kind, path, headers, data=None, method="POST", timeout=None):
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        return {"request_id": headers["X-Request-Id"], "scope": SCOPE}

    def read(self, kind, sid, version, headers, timeout=None, **extra):
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        return self.docs[(kind, sid, version)]


def _load_template(folder: str) -> dict:
    return copy.deepcopy(
        json.loads((ROOT / "fixtures" / folder / "valid_requests.json").read_text(encoding="utf-8"))[0]
    )


def _seed_live_db(dsn: str, model: E5) -> tuple[dict, list[dict]]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("TRUNCATE ml.index_sources, ml.revoked_sources, ml.lifecycle_receipts CASCADE")

    store = Store(dsn)
    docs_map: dict[tuple[str, str, str], dict] = {}
    for ch in dataset["chunks"]:
        sid = str(uuid.uuid5(uuid.NAMESPACE_URL, ch["id"]))
        doc = {
            "source": {"kind": "file", "source_id": sid, "version": "v1"},
            "scope": SCOPE,
            "segments": [{"text": ch["text"], "locator": {"page": 1}}],
        }
        job = {
            "job_id": str(uuid.uuid4()),
            "source_kind": "file",
            "source_id": sid,
            "version": "v1",
            "deadline_at": (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(),
        }
        chunks = list(model.chunks(doc))
        assert store.publish(job, doc, chunks, lambda: True) is True
        docs_map[("file", sid, "v1")] = doc
    return docs_map, dataset["queries"]


def run_server(port: int, owner_delay_ms: float) -> None:
    dsn = os.environ["LIVE_TEST_DB_DSN"]
    model = E5()
    docs_map, _ = _seed_live_db(dsn, model)
    owners = SimulatedOwners(docs_map, delay_s=owner_delay_ms / 1000.0)
    store = Store(dsn)

    def simulated_m02(text: str, rate: float) -> str:
        time.sleep(0.02)
        return text

    app = create_app((KEYS, model, owners, store, simulated_m02))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def _make_rag_req(tpl: dict, query: str) -> tuple[dict, dict]:
    headers = {
        **tpl["headers"],
        "Authorization": "Bearer " + KEYS["Routing"],
        "X-Trace-Id": str(uuid.uuid4()),
        "X-Request-Id": str(uuid.uuid4()),
        "X-Execution-Id": str(uuid.uuid4()),
    }
    body = {
        **tpl["body"],
        "scope": SCOPE,
        "query": query,
        "max_fragments": 3,
        "max_tokens": 500,
    }
    body.pop("exclude_source_ids", None)
    return headers, body


def _make_comp_req(tpl: dict) -> tuple[dict, dict]:
    headers = {
        **tpl["headers"],
        "Authorization": "Bearer " + KEYS["Routing"],
        "X-Trace-Id": str(uuid.uuid4()),
    }
    return headers, copy.deepcopy(tpl["body"])


def _process_tree_pids(root_pid: int) -> list[int]:
    # На Windows .venv\Scripts\python.exe запускает дочерний python.exe; профилируем реальный воркер
    parent = psutil.Process(root_pid)
    children = parent.children(recursive=True)
    return [c.pid for c in children] or [root_pid]


def _kill_process_tree(root_pid: int) -> None:
    try:
        parent = psutil.Process(root_pid)
        procs = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for p in procs:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(procs, timeout=5)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


async def _run_wave(
    client: httpx.AsyncClient,
    concurrency: int,
    n_requests: int,
    queries: list[str],
    rag_tpl: dict,
    comp_tpl: dict | None = None,
) -> dict:
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    statuses: dict[int, int] = {}
    non_empty_m01 = 0
    total_m01 = 0

    async def one(idx: int) -> None:
        nonlocal non_empty_m01, total_m01
        is_comp = comp_tpl is not None and (idx % 2 == 1)
        if is_comp:
            headers, body = _make_comp_req(comp_tpl)
            url = COMP
        else:
            headers, body = _make_rag_req(rag_tpl, queries[idx % len(queries)])
            url = RAG
            total_m01 += 1

        async with sem:
            t0 = time.perf_counter()
            r = await client.post(url, headers=headers, json=body)
            dt_ms = (time.perf_counter() - t0) * 1000.0

        latencies_ms.append(dt_ms)
        statuses[r.status_code] = statuses.get(r.status_code, 0) + 1
        if not is_comp and r.status_code == 200 and r.json().get("fragments"):
            non_empty_m01 += 1

    t_wall0 = time.perf_counter()
    await asyncio.gather(*(one(i) for i in range(n_requests)))
    wall_s = time.perf_counter() - t_wall0

    arr = np.array(latencies_ms)
    ok = statuses.get(200, 0)
    return {
        "mode": "M01+M02" if comp_tpl else "M01",
        "concurrency": concurrency,
        "requests": n_requests,
        "ok": ok,
        "errors": n_requests - ok,
        "m01_hit_rate": round(non_empty_m01 / total_m01, 4) if total_m01 else 1.0,
        "p50_ms": round(float(np.percentile(arr, 50)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
        "p99_ms": round(float(np.percentile(arr, 99)), 1),
        "rps": round(n_requests / wall_s, 2),
        "wall_s": round(wall_s, 2),
    }


async def run_benchmark(port: int, owner_delay_ms: float) -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    queries = [q["query"] for q in dataset["queries"]]
    rag_tpl = _load_template("m01_rag")
    comp_tpl = _load_template("m02_compress")
    base_url = f"http://127.0.0.1:{port}"

    t_start = time.perf_counter()
    proc = subprocess.Popen(
        [
            sys.executable,
            __file__,
            "--server",
            "--port",
            str(port),
            "--owner-delay-ms",
            str(owner_delay_ms),
        ]
    )
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=20.0) as client:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited early with code {proc.returncode}")
                try:
                    r = await client.get("/ready")
                    if r.status_code == 200 and r.json().get("ready") is True:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
            else:
                raise TimeoutError("Server did not become ready")

            startup_s = round(time.perf_counter() - t_start, 2)
            worker_pids = _process_tree_pids(proc.pid)
            print(
                f"Сервер uvicorn (launcher={proc.pid}, worker_pids={worker_pids}) готов за {startup_s} с",
                flush=True,
            )

            # Прогрев модели и соединений
            for q in queries[:3]:
                h, b = _make_rag_req(rag_tpl, q)
                r = await client.post(RAG, headers=h, json=b)
                assert r.status_code == 200, r.text

            # Запускаем командный resources.py на реальные worker PIDs параллельно волнам
            res_task = asyncio.create_task(asyncio.to_thread(sample_resources, worker_pids, 10))

            waves = []
            for conc, n_req in [(1, 20), (2, 40), (4, 60), (8, 80)]:
                print(f"Волна M01: concurrency={conc}, requests={n_req}...", flush=True)
                waves.append(await _run_wave(client, conc, n_req, queries, rag_tpl))

            print("Смешанная волна M01+M02: concurrency=4, requests=60...", flush=True)
            waves.append(await _run_wave(client, 4, 60, queries, rag_tpl, comp_tpl=comp_tpl))

            res = await res_task
            metrics_text = (await client.get("/metrics")).text
            ml_metric_lines = [
                line for line in metrics_text.splitlines() if line.startswith("ml_requests_total{")
            ]
    finally:
        _kill_process_tree(proc.pid)

    summary = {
        "startup_s": startup_s,
        "owner_delay_ms": owner_delay_ms,
        "worker_pids": worker_pids,
        "waves": waves,
        "resources": {
            "seconds": res["seconds"],
            "peak_rss_mb": round(res["peak_rss_bytes"] / (1024 ** 2), 1),
            "peak_cpu_percent": round(res["peak_cpu_percent"], 1),
        },
        "prometheus_counters": ml_metric_lines,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n| Режим | Concurrency | Запросов | Ошибок | Hit Rate | p50 (мс) | p95 (мс) | p99 (мс) | RPS |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for w in waves:
        print(
            f"| {w['mode']} | {w['concurrency']} | {w['requests']} | {w['errors']} | "
            f"{w['m01_hit_rate']:.3f} | {w['p50_ms']:.1f} | {w['p95_ms']:.1f} | "
            f"{w['p99_ms']:.1f} | {w['rps']:.2f} |"
        )
    print(
        f"\nresources.py ({summary['resources']['seconds']} с): "
        f"пиковый RSS = {summary['resources']['peak_rss_mb']} МБ, "
        f"пиковый CPU = {summary['resources']['peak_cpu_percent']}%"
    )
    print("\nPrometheus /metrics:")
    for line in ml_metric_lines:
        print(" ", line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--port", type=int, default=18443)
    parser.add_argument("--owner-delay-ms", type=float, default=15.0)
    args = parser.parse_args()

    if args.server:
        run_server(args.port, args.owner_delay_ms)
    else:
        asyncio.run(run_benchmark(args.port, args.owner_delay_ms))


if __name__ == "__main__":
    main()
