import re

from llmlingua import PromptCompressor

MODEL_NAME = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"

COMPRESSION_RATES = {
    "gentle": 0.9,
    "medium": 0.8,
    "strong": 0.7,
}

PROTECTED_SPAN_PATTERN = re.compile(
    r"\[source:[^\]]+\]"
    r"|\[(?:user|assistant|system)\]"
    r"|\bне\s+(?:более|менее|позднее|ранее|раньше|позже)"
    r"(?:\s+чем)?(?:\s+за)?\s+\d+(?:[.,]\d+)?"
    r"\s+(?:(?:рабочих|календарных)\s+)?"
    r"(?:дней|дня|день|часов|часа|час|месяцев|месяца|месяц|лет|года|год)\b"
    r"|\bв\s+течение\s+\d+(?:[.,]\d+)?"
    r"\s+(?:(?:рабочих|календарных)\s+)?"
    r"(?:дней|дня|день|часов|часа|час|месяцев|месяца|месяц)\b"
    r"|\b\d+(?:[.,]\d+)?\s*(?:руб(?:ль|ля|лей)?|₽)(?:\s+в\s+сутки)?(?!\w)"
    r"|\b\d{1,2}\.\d{1,2}\.\d{4}\b"
    r"|\bпосле\s+возвращения\b"
    r"|\bвключая\s+время\s+в\s+пути\b",
    re.IGNORECASE,
)

MAX_FORCE_TOKENS = 100


class CompressionService:
    def __init__(
        self,
        compressor=None,
        model_name=MODEL_NAME,
        device_map="cpu",
    ):
        self.compressor = compressor
        self.model_name = model_name
        self.device_map = device_map

    def _get_compressor(self):
        """Загружает модель только при первом обращении."""

        if self.compressor is None:
            self.compressor = PromptCompressor(
                model_name=self.model_name,
                use_llmlingua2=True,
                device_map=self.device_map,
            )

        return self.compressor

    @staticmethod
    def _protect_critical_spans(text):
        """Защищает ссылки, маркеры и важные условия."""

        protected = {}
        parts = []
        last_position = 0

        matches = PROTECTED_SPAN_PATTERN.finditer(text)

        for index, match in enumerate(matches):
            placeholder = f"LLMLINGUA_PROTECTED_SPAN_{index}_TOKEN"

            parts.append(text[last_position : match.start()])
            parts.append(placeholder)

            protected[placeholder] = match.group(0)
            last_position = match.end()

        parts.append(text[last_position:])

        return "".join(parts), protected

    def _compress_text(self, text, rate, force_tokens):
        """Сжимает один текстовый фрагмент."""

        result = self._get_compressor().compress_prompt(
            context=[text],
            rate=rate,
            use_context_level_filter=False,
            force_tokens=force_tokens,
            force_reserve_digit=True,
        )

        compressed_list = result.get("compressed_prompt_list")

        if isinstance(compressed_list, list) and len(compressed_list) == 1:
            return compressed_list[0]

        return result.get("compressed_prompt", text)

    def compress_fragments(self, fragments, config):
        """Обрабатывает фрагменты в соответствии с контрактом M02."""

        if not isinstance(fragments, list) or not fragments:
            raise ValueError("Список fragments не должен быть пустым")

        if not isinstance(config, dict):
            raise ValueError("config должен быть словарём")

        enabled = config.get("enabled")
        mode = config.get("mode")

        if not isinstance(enabled, bool):
            raise ValueError("enabled должен быть boolean")

        if mode not in COMPRESSION_RATES:
            raise ValueError(f"Неизвестный режим сжатия: {mode}")

        rate = COMPRESSION_RATES[mode]

        processed = []

        for fragment in fragments:
            if not isinstance(fragment, dict):
                raise ValueError("Каждый fragment должен быть словарём")

            if not isinstance(fragment.get("id"), str):
                raise ValueError("У fragment должен быть строковый id")

            original_text = fragment.get("text")

            if not isinstance(original_text, str):
                raise ValueError("У fragment должен быть строковый text")

            new_fragment = dict(fragment)

            # ессли компрессия отключена или текст пустой
            if not enabled or not original_text.strip():
                processed.append(new_fragment)
                continue

            protected_text, references = self._protect_critical_spans(original_text)

            # не рискуем потерять ссылки, если их слишком много
            if len(references) > MAX_FORCE_TOKENS:
                processed.append(new_fragment)
                continue

            compressed_text = self._compress_text(
                text=protected_text,
                rate=rate,
                force_tokens=list(references.keys()),
            )

            if not isinstance(compressed_text, str):
                compressed_text = original_text

            elif not all(placeholder in compressed_text for placeholder in references):
                compressed_text = original_text

            else:
                # возвращаем исходные ссылки
                for placeholder, reference in references.items():
                    compressed_text = compressed_text.replace(placeholder, reference)

            if not compressed_text.strip():
                compressed_text = original_text

            new_fragment["text"] = compressed_text
            processed.append(new_fragment)

        return {"fragments": processed}
