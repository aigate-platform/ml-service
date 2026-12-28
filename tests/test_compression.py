import unittest

from llm_compression import CompressionService


class FakeCompressor:
    """Имитация модели для обычных тестов."""

    def __init__(self, drop_tokens=False):
        self.drop_tokens = drop_tokens
        self.calls = []

    def compress_prompt(self, context, **kwargs):
        self.calls.append(kwargs)

        if self.drop_tokens:
            compressed = "Сжатый текст без маркеров"
        else:
            compressed = context[0]

        return {
            "compressed_prompt": compressed,
            "compressed_prompt_list": [compressed],
        }


class TestCompressionService(unittest.TestCase):

    def test_disabled_compression(self):
        service = CompressionService()

        fragments = [{"id": "rag-001", "text": "Исходный текст"}]

        result = service.compress_fragments(
            fragments,
            {"enabled": False, "mode": "gentle"},
        )

        self.assertEqual(result["fragments"], fragments)
        self.assertIsNone(service.compressor)

    def test_source_reference_preserved(self):
        fake = FakeCompressor()
        service = CompressionService(compressor=fake)

        reference = "[source: 33333333-3333-4333-8333-333333333301#v2 p.1]"

        fragments = [
            {
                "id": "rag-001",
                "text": f"{reference} Важная информация о проекте",
            }
        ]

        result = service.compress_fragments(
            fragments,
            {"enabled": True, "mode": "medium"},
        )

        compressed = result["fragments"][0]["text"]

        self.assertIn(reference, compressed)
        self.assertEqual(
            result["fragments"][0]["id"],
            "rag-001",
        )

        self.assertEqual(fake.calls[0]["rate"], 0.8)
        self.assertTrue(fake.calls[0]["force_reserve_digit"])
        self.assertEqual(len(fake.calls[0]["force_tokens"]), 1)

    def test_original_text_restored_if_reference_lost(self):
        fake = FakeCompressor(drop_tokens=True)
        service = CompressionService(compressor=fake)

        original_text = "[source: example-id] Важная информация"

        result = service.compress_fragments(
            [{"id": "rag-001", "text": original_text}],
            {"enabled": True, "mode": "strong"},
        )

        self.assertEqual(
            result["fragments"][0]["text"],
            original_text,
        )

    def test_fragment_order_preserved(self):
        service = CompressionService(compressor=FakeCompressor())

        fragments = [
            {"id": "first", "text": "Первый текст"},
            {"id": "second", "text": "Второй текст"},
        ]

        result = service.compress_fragments(
            fragments,
            {"enabled": True, "mode": "gentle"},
        )

        ids = [item["id"] for item in result["fragments"]]

        self.assertEqual(ids, ["first", "second"])

    def test_critical_spans_are_preserved(self):
        fake = FakeCompressor()
        service = CompressionService(compressor=fake)

        original_text = (
            "[user] Сотрудник обязан сдать отчёт "
            "не более 3 рабочих дней. "
            "Заявление подаётся не позднее чем за "
            "14 календарных дней. "
            "Суточные составляют 1500 рублей в сутки."
        )

        result = service.compress_fragments(
            [{"id": "rag-001", "text": original_text}],
            {"enabled": True, "mode": "strong"},
        )

        compressed = result["fragments"][0]["text"]

        self.assertIn("[user]", compressed)
        self.assertIn("не более 3 рабочих дней", compressed)
        self.assertIn(
            "не позднее чем за 14 календарных дней",
            compressed,
        )
        self.assertIn("1500 рублей в сутки", compressed)

        self.assertGreaterEqual(len(fake.calls[0]["force_tokens"]), 4)


if __name__ == "__main__":
    unittest.main()
