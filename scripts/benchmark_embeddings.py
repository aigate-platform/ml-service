import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "benchmarks" / "rag_eval_dataset.json"
RESULTS_JSON = ROOT / "benchmarks" / "results.json"
REPORT_MD = ROOT / "benchmarks" / "report.md"

MODELS = [
    {"label": "rubert-tiny2", "name": "cointegrated/rubert-tiny2", "q_prefix": "", "p_prefix": ""},
    {"label": "MiniLM-L12-v2", "name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "q_prefix": "", "p_prefix": ""},
    {"label": "e5-small (with prefix)", "name": "intfloat/multilingual-e5-small", "q_prefix": "query: ", "p_prefix": "passage: "},
    {"label": "e5-small (no prefix)", "name": "intfloat/multilingual-e5-small", "q_prefix": "", "p_prefix": ""},
    {"label": "e5-base (with prefix)", "name": "intfloat/multilingual-e5-base", "q_prefix": "query: ", "p_prefix": "passage: "},
]


def compute_metrics(sims: np.ndarray, chunk_ids: list[str], queries: list[dict], k: int = 5) -> dict:
    id_to_idx = {cid: i for i, cid in enumerate(chunk_ids)}
    hit1 = hit3 = recall5 = mrr5 = ndcg5 = 0.0
    margins = []
    cat_mrr: dict[str, list[float]] = {}

    for qi, q in enumerate(queries):
        rel = set(q["relevant_ids"])
        rel_idx = [id_to_idx[r] for r in rel]
        order = np.argsort(-sims[qi])
        top_ids = [chunk_ids[i] for i in order[:k]]

        first_rank = next((rank for rank, cid in enumerate(top_ids, 1) if cid in rel), None)
        hit1 += int(first_rank == 1)
        hit3 += int(first_rank is not None and first_rank <= 3)

        found = sum(1 for cid in top_ids if cid in rel)
        recall5 += found / len(rel)
        rr = 1.0 / first_rank if first_rank is not None else 0.0
        mrr5 += rr
        cat_mrr.setdefault(q["category"], []).append(rr)

        dcg = sum(1.0 / math.log2(rank + 1) for rank, cid in enumerate(top_ids, 1) if cid in rel)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(rel), k) + 1))
        ndcg5 += dcg / idcg

        pos_sim = float(np.max(sims[qi, rel_idx]))
        neg_mask = np.ones(len(chunk_ids), dtype=bool)
        neg_mask[rel_idx] = False
        neg_sim = float(np.max(sims[qi, neg_mask]))
        margins.append(pos_sim - neg_sim)

    n = len(queries)
    return {
        "hit@1": round(hit1 / n, 4),
        "hit@3": round(hit3 / n, 4),
        "recall@5": round(recall5 / n, 4),
        "mrr@5": round(mrr5 / n, 4),
        "ndcg@5": round(ndcg5 / n, 4),
        "margin": round(float(np.mean(margins)), 4),
        "mrr_by_category": {cat: round(float(np.mean(vals)), 4) for cat, vals in cat_mrr.items()},
    }


def evaluate_model(cfg: dict, dataset: dict) -> dict:
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    model = SentenceTransformer(cfg["name"], device="cpu")
    load_sec = time.perf_counter() - t0

    chunks = dataset["chunks"]
    queries = dataset["queries"]
    chunk_ids = [c["id"] for c in chunks]
    passages = [cfg["p_prefix"] + c["text"] for c in chunks]
    q_texts = [cfg["q_prefix"] + q["query"] for q in queries]

    # Прогрев CPU перед замерами задержек
    model.encode(q_texts[:3], normalize_embeddings=True, show_progress_bar=False)

    t_idx = time.perf_counter()
    doc_vecs = model.encode(passages, normalize_embeddings=True, show_progress_bar=False)
    idx_sec = time.perf_counter() - t_idx

    q_vecs = []
    latencies_ms = []
    for qt in q_texts:
        t_q = time.perf_counter()
        vec = model.encode(qt, normalize_embeddings=True, show_progress_bar=False)
        latencies_ms.append((time.perf_counter() - t_q) * 1000.0)
        q_vecs.append(vec)

    q_mat = np.vstack(q_vecs)
    # Для L2-нормированных векторов скалярное произведение равно косинусному сходству
    sims = q_mat @ doc_vecs.T

    dim = int(doc_vecs.shape[1])
    rss_mb = psutil.Process().memory_info().rss / (1024 ** 2)
    pgvector_100k_mb = 100_000 * (4 * dim + 8) / (1024 ** 2)

    metrics = compute_metrics(sims, chunk_ids, queries, k=5)
    return {
        "label": cfg["label"],
        "model_name": cfg["name"],
        "dim": dim,
        **metrics,
        "query_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "query_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "index_chunks_per_sec": round(len(chunks) / idx_sec, 1),
        "load_sec": round(load_sec, 2),
        "rss_mb": round(rss_mb, 1),
        "pgvector_100k_mb": round(pgvector_100k_mb, 1),
    }


def add_integral_score(rows: list[dict]) -> None:
    def minmax(vals: list[float], invert: bool = False) -> list[float]:
        lo, hi = min(vals), max(vals)
        if hi == lo:
            return [1.0] * len(vals)
        return [(hi - v) / (hi - lo) if invert else (v - lo) / (hi - lo) for v in vals]

    m_norm = minmax([r["margin"] for r in rows])
    lat_norm = minmax([r["query_p50_ms"] for r in rows], invert=True)
    mem_norm = minmax([r["rss_mb"] for r in rows], invert=True)

    for r, mn, ln, memn in zip(rows, m_norm, lat_norm, mem_norm):
        score = 0.40 * r["mrr@5"] + 0.20 * r["ndcg@5"] + 0.15 * mn + 0.15 * ln + 0.10 * memn
        r["integral_score"] = round(score, 4)


def render_markdown(rows: list[dict]) -> str:
    lines = [
        "# Бенчмарк моделей эмбеддингов (ML-11)",
        "",
        "## Сводная таблица",
        "",
        "| Модель | Dim | Hit@1 | Hit@3 | Recall@5 | MRR@5 | nDCG@5 | Margin | p50 (мс) | p95 (мс) | RSS (МБ) | БД 100k (МБ) | Score J |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['dim']} | {r['hit@1']:.3f} | {r['hit@3']:.3f} | "
            f"{r['recall@5']:.3f} | {r['mrr@5']:.3f} | {r['ndcg@5']:.3f} | {r['margin']:+.4f} | "
            f"{r['query_p50_ms']:.1f} | {r['query_p95_ms']:.1f} | {r['rss_mb']:.0f} | "
            f"{r['pgvector_100k_mb']:.1f} | **{r['integral_score']:.4f}** |"
        )

    lines += [
        "",
        "## MRR@5 по категориям запросов",
        "",
        "| Модель | direct | paraphrase | ru_en_mixed | hard_negative |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        c = r["mrr_by_category"]
        lines.append(
            f"| {r['label']} | {c.get('direct', 0):.3f} | {c.get('paraphrase', 0):.3f} | "
            f"{c.get('ru_en_mixed', 0):.3f} | {c.get('hard_negative', 0):.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if args.only is not None:
        result = evaluate_model(MODELS[args.only], dataset)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    rows = []
    # Каждая модель гоняется в отдельном процессе, чтобы замер RSS не искажался памятью предыдущих моделей
    with tempfile.TemporaryDirectory() as tmp:
        for i, cfg in enumerate(MODELS):
            print(f"[{i + 1}/{len(MODELS)}] Тестируем {cfg['label']} ({cfg['name']})...", flush=True)
            out_file = Path(tmp) / f"res_{i}.json"
            subprocess.run(
                [sys.executable, __file__, "--only", str(i), "--out", str(out_file)],
                check=True,
            )
            rows.append(json.loads(out_file.read_text(encoding="utf-8")))

    add_integral_score(rows)
    rows.sort(key=lambda r: r["integral_score"], reverse=True)

    RESULTS_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    report = render_markdown(rows)
    REPORT_MD.write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
