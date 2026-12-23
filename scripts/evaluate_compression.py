import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from llm_compression import (
    CompressionService,
    PROTECTED_SPAN_PATTERN,
)

FIXTURES_PATH = PROJECT_ROOT / "fixtures" / "m02_compress" / "valid_requests.json"


def main():
    service = CompressionService(device_map="cpu")
    compressor = service._get_compressor()

    if compressor is None:
        raise RuntimeError("Не удалось загрузить модель")

    cases = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))

    for case in cases:
        name = case["case"]
        body = case["body"]

        originals = body["fragments"]

        result = service.compress_fragments(
            originals,
            body["config"],
        )

        compressed_fragments = result["fragments"]

        # Проверяем количество и порядок фрагментов
        assert len(originals) == len(compressed_fragments)

        original_ids = [item["id"] for item in originals]
        compressed_ids = [item["id"] for item in compressed_fragments]

        assert (
            original_ids == compressed_ids
        ), f"{name}: изменились ID или порядок фрагментов"

        print(f"\n{'=' * 60}")
        print(f"Кейс: {name}")
        print(f"Режим: {body['config']['mode']}")

        for original, compressed in zip(originals, compressed_fragments):
            before = original["text"]
            after = compressed["text"]

            protected_spans = [
                match.group(0) for match in PROTECTED_SPAN_PATTERN.finditer(before)
            ]

            missing = [span for span in protected_spans if span not in after]

            assert not missing, (
                f"{name}/{original['id']}: " f"потеряны важные фрагменты: {missing}"
            )

            # Проверяем отключённую компрессию
            if not body["config"]["enabled"]:
                assert before == after

            # кол-во символов
            char_reduction = (1 - len(after) / len(before)) * 100 if before else 0

            # кол-во токенов
            before_tokens = compressor.get_token_length(before, use_oai_tokenizer=True)

            after_tokens = compressor.get_token_length(after, use_oai_tokenizer=True)

            token_reduction = (
                (1 - after_tokens / before_tokens) * 100 if before_tokens else 0
            )

            print(f"\nФрагмент: {original['id']}")
            print(f"Символов: {len(before)} -> {len(after)}")
            print(f"Сокращение символов: {char_reduction:.1f}%")
            print(f"Токенов: {before_tokens} -> {after_tokens}")
            print(f"Сокращение токенов: {token_reduction:.1f}%")
            print(f"Защищённых фрагментов: {len(protected_spans)}")
            print("Проверка: OK")

    print("\nВсе проверки качества пройдены")


if __name__ == "__main__":
    main()
