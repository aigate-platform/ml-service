import os
import re
from collections.abc import Callable
from typing import Any
from llm_compression import PROTECTED_SPAN_PATTERN

RATES = {"gentle": 0.9, "medium": 0.8, "strong": 0.7}
CITE = re.compile(r"\[source:[^\]]+\]")


class Compressor:
    def __init__(self):
        from llmlingua import PromptCompressor

        self.engine = PromptCompressor(
            model_name=os.environ["COMPRESSION_MODEL_DIR"],
            use_llmlingua2=True,
            device_map="cpu",
        )

    def __call__(self, text, rate):
        return self.engine.compress_prompt(
            text, rate=rate, force_tokens=["\n", ".", "?", "!"]
        )["compressed_prompt"]


def compress(
    body: dict[str, Any],
    engine: Callable[[str, float], str],
) -> list[dict[str, Any]]:
    cfg = body["config"]

    if not cfg["enabled"]:
        return body["fragments"]

    out = []

    for frag in body["fragments"]:
        raw = frag["text"]
        parts = re.split(
            "(" + PROTECTED_SPAN_PATTERN.pattern + ")", raw, flags=re.IGNORECASE
        )

        for n in range(0, len(parts), 2):
            segment = parts[n]

            if not segment.strip():
                continue

            leading = segment[: len(segment) - len(segment.lstrip())]
            trailing = segment[len(segment.rstrip()) :]

            text = engine(segment.strip(), RATES[cfg["mode"]])

            if not isinstance(text, str) or not text.strip() or CITE.search(text):
                raise RuntimeError("Invalid compression")

            parts[n] = leading + text.strip() + trailing

        out.append(dict(id=frag["id"], text="".join(parts)))

    return out
