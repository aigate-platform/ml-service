import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import psycopg
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ml_rag.vector_search import search_chunks, to_pgvector

SCALES = [100, 1000, 5000, 20000]
DIM = 384
TOP_K = 20
N_QUERIES = 30
OUT_JSON = ROOT / "benchmarks" / "pgvector_scale.json"


def generate_vectors(rng: np.random.Generator, centroids: np.ndarray, n: int) -> np.ndarray:
    labels = rng.integers(0, len(centroids), size=n)
    # Масштаб шума ~ 1/sqrt(384) сохраняет реалистичное внутрикластерное косинусное сходство ~0.78
    vecs = centroids[labels] + 0.03 * rng.standard_normal((n, DIM)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs


def seed_scale(
    conn: psycopg.Connection,
    n_total: int,
    rng: np.random.Generator,
    centroids: np.ndarray,
) -> tuple[str, int]:
    # 10 проектов: 1 целевой (5%, минимум 20 чанков), 8 остальных ready, 1 hidden (10%)
    n_target = max(20, int(n_total * 0.05))
    n_hidden = max(10, int(n_total * 0.10))
    n_rest = n_total - n_target - n_hidden
    per_other = n_rest // 8
    counts = [n_target] + [per_other] * 7 + [n_rest - per_other * 7, n_hidden]

    projects = [str(uuid.uuid4()) for _ in range(10)]
    sources = [str(uuid.uuid4()) for _ in range(10)]

    with conn.transaction():
        conn.execute("DROP INDEX IF EXISTS ml.chunks_embedding_hnsw")
        conn.execute("TRUNCATE ml.index_sources CASCADE")
        for idx, (proj_id, src_id) in enumerate(zip(projects, sources)):
            state = "hidden" if idx == 9 else "ready"
            conn.execute(
                """
                INSERT INTO ml.index_sources
                    (source_kind, source_id, version, scope_kind, project_id, state, embedding_model)
                VALUES ('file', %s, 'v1', 'project', %s, %s, 'intfloat/multilingual-e5-small')
                """,
                (src_id, proj_id, state),
            )

        vecs = generate_vectors(rng, centroids, n_total)
        with conn.cursor().copy(
            "COPY ml.chunks (source_kind, source_id, version, ordinal, text, token_count, embedding) FROM STDIN"
        ) as copy:
            offset = 0
            for src_id, cnt in zip(sources, counts):
                for ordinal in range(cnt):
                    v_str = "[" + ",".join(f"{x:.5f}" for x in vecs[offset].tolist()) + "]"
                    copy.write_row(("file", src_id, "v1", ordinal, f"chunk {ordinal}", 32, v_str))
                    offset += 1

    conn.execute("ANALYZE ml.index_sources")
    conn.execute("ANALYZE ml.chunks")
    return projects[0], n_target


def run_queries(
    conn: psycopg.Connection,
    project_id: str,
    queries: list[list[float]],
) -> tuple[list[float], list[list[str]]]:
    for q in queries[:3]:
        search_chunks(conn, q, "project", project_id=project_id, top_k=TOP_K)

    latencies_ms = []
    results_ids = []
    for q in queries:
        t0 = time.perf_counter()
        rows = search_chunks(conn, q, "project", project_id=project_id, top_k=TOP_K)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        results_ids.append([str(r["id"]) for r in rows])
    return latencies_ms, results_ids


def plan_uses_hnsw(conn: psycopg.Connection, project_id: str, query_vec: list[float]) -> bool:
    q_str = to_pgvector(query_vec)
    rows = conn.execute(
        """
        EXPLAIN
        SELECT c.id
        FROM ml.chunks c
        JOIN ml.index_sources s
          ON s.source_kind = c.source_kind
         AND s.source_id = c.source_id
         AND s.version = c.version
        WHERE s.state = 'ready' AND s.scope_kind = 'project' AND s.project_id = %s
        ORDER BY c.embedding OPERATOR(extensions.<=>) %s::extensions.vector ASC
        LIMIT %s
        """,
        (project_id, q_str, TOP_K),
    ).fetchall()
    plan_text = "\n".join(r["QUERY PLAN"] for r in rows)
    return "chunks_embedding_hnsw" in plan_text


def main() -> None:
    dsn = os.environ["LIVE_TEST_DB_DSN"]
    rng = np.random.default_rng(42)
    centroids = rng.standard_normal((20, DIM)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    queries = [v.tolist() for v in generate_vectors(rng, centroids, N_QUERIES)]

    results = []
    with psycopg.connect(dsn, row_factory=dict_row, autocommit=True) as conn:
        for n_total in SCALES:
            print(f"Тестируем N={n_total} чанков...", flush=True)
            target_project, n_scope = seed_scale(conn, n_total, rng, centroids)

            exact_lat, exact_ids = run_queries(conn, target_project, queries)
            table_mb = conn.execute("SELECT pg_table_size('ml.chunks') AS sz").fetchone()["sz"] / (1024 ** 2)

            t_build = time.perf_counter()
            conn.execute(
                "CREATE INDEX chunks_embedding_hnsw ON ml.chunks USING hnsw (embedding extensions.vector_cosine_ops)"
            )
            hnsw_build_s = time.perf_counter() - t_build
            conn.execute("ANALYZE ml.chunks")
            hnsw_mb = conn.execute("SELECT pg_relation_size('ml.chunks_embedding_hnsw') AS sz").fetchone()["sz"] / (1024 ** 2)

            uses_hnsw = plan_uses_hnsw(conn, target_project, queries[0])
            hnsw_lat, hnsw_ids = run_queries(conn, target_project, queries)

            recalls = [
                len(set(h) & set(e)) / len(e)
                for h, e in zip(hnsw_ids, exact_ids)
                if e
            ]
            avg_returned = float(np.mean([len(h) for h in hnsw_ids]))

            results.append(
                {
                    "n_total": n_total,
                    "n_scope": n_scope,
                    "table_mb": round(table_mb, 2),
                    "exact_p50_ms": round(float(np.percentile(exact_lat, 50)), 2),
                    "exact_p95_ms": round(float(np.percentile(exact_lat, 95)), 2),
                    "hnsw_build_s": round(hnsw_build_s, 2),
                    "hnsw_mb": round(hnsw_mb, 2),
                    "plan_uses_hnsw": uses_hnsw,
                    "hnsw_p50_ms": round(float(np.percentile(hnsw_lat, 50)), 2),
                    "hnsw_p95_ms": round(float(np.percentile(hnsw_lat, 95)), 2),
                    "hnsw_avg_rows": round(avg_returned, 2),
                    "hnsw_recall_at_20": round(float(np.mean(recalls)), 4),
                }
            )

        # Возвращаем тестовую БД в исходное состояние по 03_ml.sql (без HNSW)
        conn.execute("DROP INDEX IF EXISTS ml.chunks_embedding_hnsw")
        conn.execute("TRUNCATE ml.index_sources CASCADE")

    x = np.array([r["n_scope"] for r in results], dtype=float)
    y = np.array([r["exact_p50_ms"] for r in results], dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = intercept + slope * x
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    OUT_JSON.write_text(
        json.dumps(
            {
                "rows": results,
                "linear_fit": {
                    "intercept_ms": round(float(intercept), 4),
                    "slope_ms_per_chunk": round(float(slope), 6),
                    "r2": round(float(r2), 4),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n| N всего | N в проекте (5%) | Таблица (МБ) | Exact p50 (мс) | Exact p95 (мс) | HNSW сборка (с) | HNSW (МБ) | План HNSW? | HNSW p50 (мс) | HNSW строк/20 | Recall@20 |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['n_total']} | {r['n_scope']} | {r['table_mb']:.1f} | "
            f"{r['exact_p50_ms']:.2f} | {r['exact_p95_ms']:.2f} | "
            f"{r['hnsw_build_s']:.2f} | {r['hnsw_mb']:.1f} | "
            f"{'да' if r['plan_uses_hnsw'] else 'нет'} | {r['hnsw_p50_ms']:.2f} | "
            f"{r['hnsw_avg_rows']:.1f} | {r['hnsw_recall_at_20']:.3f} |"
        )

    print(
        f"\nЛинейная аппроксимация Exact p50: T(N_scope) = {intercept:.3f} + {slope:.5f} * N_scope мс (R^2 = {r2:.4f})"
    )


if __name__ == "__main__":
    main()
