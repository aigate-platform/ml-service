"""Run a registered GGUF model locally or probe its OpenAI-compatible endpoint."""

import os
import subprocess
import sys
import time
import httpx
import json
from pathlib import Path


def command(fallback=False):
    model = "Qwen3.5-0.8B" if fallback else "Qwen3.5-2B"
    path = Path(os.environ["FALLBACK_GGUF" if fallback else "MODEL_GGUF"])
    if not path.is_file():
        raise FileNotFoundError(path)
    return [
        "llama-server",
        "-m",
        str(path),
        "--alias",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        "8081",
        "-t",
        "3",
        "-c",
        "8192",
        "-np",
        "1",
        "-ngl",
        "0",
        "-n",
        "512",
        "--jinja",
        "--chat-template-kwargs",
        '{"enable_thinking":false}',
        "--cache-ram",
        "0",
    ]


def probe(client, model):
    started = time.perf_counter()
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": [
                {"role": "user", "content": "Ответь одним словом: столица России?"}
            ],
            "stream": False,
            "max_tokens": 32,
        },
    )
    r.raise_for_status()
    data = r.json()
    if (
        not data["choices"][0]["message"]["content"].strip()
        or not data["usage"]["total_tokens"]
    ):
        raise ValueError("Missing text or usage")
    return {"seconds": time.perf_counter() - started, "usage": data["usage"]}


if __name__ == "__main__":
    fallback = "--fallback" in sys.argv
    if "--smoke" in sys.argv:
        with httpx.Client(
            base_url="http://127.0.0.1:8081", timeout=120, trust_env=False
        ) as client:
            print(
                json.dumps(probe(client, "Qwen3.5-0.8B" if fallback else "Qwen3.5-2B"))
            )
    else:
        subprocess.run(command(fallback), check=True)
