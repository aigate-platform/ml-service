import os
import time

os.environ.setdefault(
    "COMPRESSION_MODEL_DIR",
    "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
)

from m02_compression import Compressor, compress

engine = Compressor()
tokenizer = engine.engine.tokenizer

fixtures = [
    {
        "id": "short",
        "text": (
            "[user] Привет! Нужно подготовить краткий отчёт "
            "о результатах работы команды. [assistant] "
            "Отчёт будет готов завтра."
        )
    },
    {
        "id": "long",
        "text": (
            "За последние несколько недель команда провела "
            "подробный анализ обращений пользователей. "
            "Основная проблема связана с высоким временем "
            "обработки запросов, большим объёмом контекста "
            "и повторением одинаковой информации в разных "
            "документах. Необходимо сократить повторяющиеся "
            "данные, сохранив основные выводы, причины "
            "возникновения проблем и предложенные решения. "
            "По результатам анализа подготовить отчёт "
            "с описанием текущего состояния системы, "
            "выявленных недостатков и рекомендаций. "
            "Отчёт должен быть понятен технической команде "
            "и руководителю проекта. Важно сохранить "
            "последовательность событий и исходные факты."
        )
    },
    {
        "id": "structured",
        "text": (
            "[user] Необходимо оформить заявку на отпуск. "
            "Сотрудник должен подать заявление не позднее "
            "чем за 5 рабочих дней до начала отпуска. "
            "Дата начала: 15.01.2027. "
            "Стоимость услуги составляет 1200 рублей. "
            "Обязательно сохранить все ограничения, "
            "сроки и финансовые условия. "
            "[source:policy-001] "
            "[assistant] Заявление передаётся руководителю "
            "для согласования. После одобрения информация "
            "направляется в кадровую службу. "
            "[source:workflow-002]"
        )
    }
]

def count_tokens(text):
    return len(tokenizer.encode(text, add_special_tokens=False))

# Прогрев модели — не включаем его время в результаты
warmup = {
    "config": {"enabled": True, "mode": "medium"},
    "fragments": [{"id": "warmup", "text": "Проверка работы модели."}]
}
compress(warmup, engine)

print("\n=== M02 QUALITY BENCHMARK ===")
print("Tokenizer:", type(tokenizer).__name__)

for mode in ("gentle", "medium", "strong"):
    body = {
        "config": {"enabled": True, "mode": mode},
        "fragments": [dict(f) for f in fixtures]
    }

    start = time.perf_counter()
    result = compress(body, engine)
    elapsed = time.perf_counter() - start

    original_total = 0
    compressed_total = 0

    print(f"\n========== {mode.upper()} ==========")
    print(f"Processing time: {elapsed:.2f} sec")

    for original, compressed in zip(fixtures, result):
        before = count_tokens(original["text"])
        after = count_tokens(compressed["text"])

        original_total += before
        compressed_total += after

        reduction = (before - after) / before * 100 if before else 0

        print(f"\nFragment: {original['id']}")
        print(f"Tokens: {before} -> {after}")
        print(f"Reduction: {reduction:.1f}%")
        print("ID preserved:", original["id"] == compressed["id"])

        references = [
            marker for marker in (
                "[source:policy-001]",
                "[source:workflow-002]"
            ) if marker in original["text"]
        ]

        print(
            "Sources preserved:",
            all(marker in compressed["text"] for marker in references)
        )

        for role in ("[user]", "[assistant]"):
            if role in original["text"]:
                print(
                    role, "preserved:",
                    role in compressed["text"]
                )

        print("Output:", compressed["text"])

    total_reduction = (
        (original_total - compressed_total) / original_total * 100
    )

    print("\nTOTAL:")
    print(f"Tokens: {original_total} -> {compressed_total}")
    print(f"Total reduction: {total_reduction:.1f}%")

print("\n=== BENCHMARK FINISHED ===")
