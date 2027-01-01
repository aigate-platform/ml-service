import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from embedding import E5

DATASET_PATH = ROOT / "benchmarks" / "rag_eval_dataset.json"

# Заведомо посторонние вопросы (out-of-domain), на которые корпоративный RAG должен вернуть []
OOD_QUERIES = [
    "Как приготовить классический украинский борщ со сметаной?",
    "Кто выиграл чемпионат мира по футболу в 2022 году?",
    "Какая формула площади круга и длины окружности?",
    "Как пересадить орхидею в домашних условиях?",
    "Посоветуй хороший научно-фантастический фильм на вечер",
    "Почему небо голубое с точки зрения физики света?",
    "Сколько спутников у планеты Юпитер?",
    "Как настроить гитару на слух по пятому ладу?",
    "В каком году Пётр Первый основал Санкт-Петербург?",
    "Какая погода обычно бывает в Сочи в июле?",
    "Как вывести пятно от кофе с белой хлопковой рубашки?",
    "Какие правила рокировки в шахматах?",
    "Как собрать кубик Рубика за одну минуту?",
    "Что такое фотосинтез у растений?",
    "Сколько калорий в одном банане среднего размера?",
    "How to train a puppy to sit and stay?",
    "What is the capital of Australia?",
    "Рецепт простых блинов на молоке без комочков",
    "Как заменить тормозные колодки на велосипеде?",
    "Назови три лучших альбома рок-музыки 1990-х годов",
]

THRESHOLDS = [0.70, 0.72, 0.75, 0.77, 0.78, 0.79, 0.80, 0.81, 0.82, 0.83, 0.85]


def stats(arr: np.ndarray) -> str:
    return (
        f"min={arr.min():.4f} | p10={np.percentile(arr, 10):.4f} | "
        f"p50={np.percentile(arr, 50):.4f} | p90={np.percentile(arr, 90):.4f} | max={arr.max():.4f}"
    )


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    chunks = dataset["chunks"]
    queries = dataset["queries"]
    chunk_ids = [c["id"] for c in chunks]
    id_to_idx = {cid: i for i, cid in enumerate(chunk_ids)}

    model = E5()
    doc_vecs = np.array([model.embed(c["text"], query=False) for c in chunks])
    in_vecs = np.array([model.embed(q["query"], query=True) for q in queries])
    ood_vecs = np.array([model.embed(q, query=True) for q in OOD_QUERIES])

    in_sims = in_vecs @ doc_vecs.T
    ood_sims = ood_vecs @ doc_vecs.T

    pos_scores = []
    hard_neg_scores = []
    all_in_neg_scores = []

    for qi, q in enumerate(queries):
        rel_idx = [id_to_idx[r] for r in q["relevant_ids"]]
        pos_scores.append(float(np.max(in_sims[qi, rel_idx])))
        neg_mask = np.ones(len(chunks), dtype=bool)
        neg_mask[rel_idx] = False
        neg_vals = in_sims[qi, neg_mask]
        hard_neg_scores.append(float(np.max(neg_vals)))
        all_in_neg_scores.append(neg_vals)

    pos_arr = np.array(pos_scores)
    hard_neg_arr = np.array(hard_neg_scores)
    ood_max_arr = np.max(ood_sims, axis=1)

    print("=== Распределение косинусного сходства (intfloat/multilingual-e5-small) ===")
    print(f"Позитивные пары (30 запросов)       : {stats(pos_arr)}")
    print(f"Ближайший двойник / hard neg (30)   : {stats(hard_neg_arr)}")
    print(f"Посторонние OOD-вопросы, max (20)   : {stats(ood_max_arr)}")
    print()

    print("| Порог tau | Recall (in-domain) | OOD FPR (мусор) | F1 (top-1) | Ср. лишних чанков/запрос |")
    print("| :---: | :---: | :---: | :---: | :---: |")
    best = None
    for tau in THRESHOLDS:
        tp = int(np.sum(pos_arr >= tau))
        fp = int(np.sum(ood_max_arr >= tau))
        recall = tp / len(pos_arr)
        ood_fpr = fp / len(ood_max_arr)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        avg_junk = float(np.mean([np.sum(v >= tau) for v in all_in_neg_scores]))
        print(f"| {tau:.2f} | {recall:.3f} ({tp}/{len(pos_arr)}) | {ood_fpr:.3f} ({fp}/{len(ood_max_arr)}) | {f1:.4f} | {avg_junk:.2f} |")
        cand = (f1, recall, -avg_junk, tau)
        if best is None or cand > best:
            best = cand

    print(f"\nОптимальный порог по F1: tau = {best[3]:.2f} (F1={best[0]:.4f}, Recall={best[1]:.3f}, лишних чанков/запрос={-best[2]:.2f})")

    print("\n--- 3 самых низких скора среди правильных ответов ---")
    for idx in np.argsort(pos_arr)[:3]:
        print(f"  {pos_arr[idx]:.4f} | {queries[idx]['id']} ({queries[idx]['category']}): {queries[idx]['query']}")

    print("\n--- 3 самых высоких скора среди посторонних OOD-вопросов ---")
    for idx in np.argsort(-ood_max_arr)[:3]:
        top_chunk = chunk_ids[int(np.argmax(ood_sims[idx]))]
        print(f"  {ood_max_arr[idx]:.4f} -> {top_chunk} | {OOD_QUERIES[idx]}")


if __name__ == "__main__":
    main()
