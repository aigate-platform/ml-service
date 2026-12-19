"""Генератор синтетических сканов для O01 (OCR API) — задача ML-07.

Запуск:
    python scripts/generate_scans.py
"""
from __future__ import annotations

import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "o01_ocr" / "scans"

FONT_CANDIDATES_REGULAR = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
FONT_CANDIDATES_BOLD = [
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise FileNotFoundError(
        "Не найден шрифт с поддержкой кириллицы. Укажите путь к .ttf вручную."
    )


def render_scan(title: str, body: str, font_title, font_body, size=(1240, 820)) -> Image.Image:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    draw.text((60, 50), title, fill="black", font=font_title)
    draw.line((60, 95, size[0] - 60, 95), fill="black", width=2)
    draw.multiline_text((60, 120), body, fill="black", font=font_body, spacing=12)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    font_title = load_font(FONT_CANDIDATES_BOLD, 28)
    font_reg = load_font(FONT_CANDIDATES_REGULAR, 24)
    font_small = load_font(FONT_CANDIDATES_REGULAR, 16)

    ru_title = "РЕГЛАМЕНТ № 14-К от 15.12.2026"
    ru_body = (
        "Проект: Альфа (идентификатор ALPHA-01).\n"
        "Срок согласования отчёта — 3 рабочих дня.\n"
        "Размер суточных по России: 1 500,00 руб.\n"
        "Максимальный размер файла в системе: 20 МБ.\n"
        "Ответственный: Фёдоров Пётр Семёнович.\n"
        "Контрольные буквы: ёлка, подъезд, щётка, йод."
    )
    en_title = "TECHNICAL SPECIFICATION v2.1 (2026-12-15)"
    en_body = (
        "Service: O01 OCR API on host VM-05.\n"
        "Engine: PP-OCRv5 Mobile + eslav Cyrillic dictionary.\n"
        "Profile: 2 CPU threads, max concurrency = 1 job.\n"
        "Endpoint: POST /internal/v1/ocr/recognize.\n"
        "Return empty text on blank pages without error."
    )
    mixed_title = "ИНТЕГРАЦИЯ AI GATEWAY (ML + OCR)"
    mixed_body = (
        "Сервис File Worker вызывает O01 синхронно по HTTP.\n"
        "Векторное хранилище: PostgreSQL + pgvector (vector(384)).\n"
        "Компрессия контекста: LLMLingua-2 (gentle / medium / strong).\n"
        "Таймаут обработки страницы: 30 секунд (HTTP 504)."
    )

    ru_img = render_scan(ru_title, ru_body, font_title, font_reg)
    en_img = render_scan(en_title, en_body, font_title, font_reg)
    mixed_img = render_scan(mixed_title, mixed_body, font_title, font_reg)

    ru_img.save(OUT_DIR / "ru_clean.png")
    (OUT_DIR / "ru_clean.expected.txt").write_text(f"{ru_title}\n\n{ru_body}\n", encoding="utf-8")

    en_img.save(OUT_DIR / "en_clean.png")
    (OUT_DIR / "en_clean.expected.txt").write_text(f"{en_title}\n\n{en_body}\n", encoding="utf-8")

    mixed_img.save(OUT_DIR / "ru_en_mixed.png")
    (OUT_DIR / "ru_en_mixed.expected.txt").write_text(f"{mixed_title}\n\n{mixed_body}\n", encoding="utf-8")

    rng = random.Random(42)
    noisy = render_scan(ru_title, ru_body, font_title, font_small).rotate(3.5, expand=True, fillcolor="white")
    noisy = noisy.filter(ImageFilter.GaussianBlur(radius=1.0))
    px = noisy.load()
    for _ in range(18000):
        x = rng.randint(0, noisy.width - 1)
        y = rng.randint(0, noisy.height - 1)
        v = rng.randint(130, 225)
        px[x, y] = (v, v, v)
    noisy.save(OUT_DIR / "ru_noisy_skewed.png")
    (OUT_DIR / "ru_noisy_skewed.expected.txt").write_text(f"{ru_title}\n\n{ru_body}\n", encoding="utf-8")

    ru_img.save(OUT_DIR / "multipage_scan.pdf", save_all=True, append_images=[en_img])
    (OUT_DIR / "multipage_scan.expected.txt").write_text(
        f"--- PAGE 1 ---\n{ru_title}\n\n{ru_body}\n\n--- PAGE 2 ---\n{en_title}\n\n{en_body}\n",
        encoding="utf-8",
    )

    Image.new("RGB", (800, 600), "white").save(OUT_DIR / "empty_white.png")
    (OUT_DIR / "empty_white.expected.txt").write_text("", encoding="utf-8")

    (OUT_DIR / "corrupted.png").write_bytes(b"\x89PNG\r\n\x1a\nCORRUPTED-NOT-AN-IMAGE-0000")
    (OUT_DIR / "unsupported.txt").write_text("Plain text file is not an image for OCR.\n", encoding="utf-8")
    print(f"Готово: синтетические сканы сохранены в {OUT_DIR}")


if __name__ == "__main__":
    main()
