# Контрактные фикстуры ML/OCR (задача `ML-07`)

Набор эталонных фикстур, синтетических сканов, текстовых документов и автоматических контрактных тестов DTO и ошибок для сервисов ML-команды, сверенный с OpenAPI 3.1.0 (`ml.yaml`, `ocr.yaml`, v0.2.0) и схемой БД (`03_ml.sql`).

## Состав набора

| Папка / файл | Сервис / контракт | Для кого в команде | Что содержит |
| :--- | :--- | :--- | :--- |
| `fixtures/o01_ocr/` | `O01` (`POST /internal/v1/ocr/recognize`) | Горбунова Эвелина | Синтетические сканы (`ru_clean.png`, `en_clean.png`, `ru_en_mixed.png`, `ru_noisy_skewed.png`, `multipage_scan.pdf`, `empty_white.png`, `corrupted.png`, `unsupported.txt`), эталонные `.expected.txt`, валидные/невалидные запросы, ответы и ошибки `400/401/403/413/422/429/503/504`. |
| `fixtures/m01_rag/` | `M01` (`POST /internal/v1/rag/search`) | Канашин Иван, Поляков Илья | 6 синтетических документов (`project_alpha` v1/v2/deleted, `project_beta` v1, `knowledge`, `personal`) + `manifest.json` с UUID под CHECK-ограничения `03_ml.sql`, валидные/невалидные запросы, ответы (включая `fragments: []`) и ошибки. |
| `fixtures/m02_compress/` | `M02` (`POST /internal/v1/compress`) | Шевченко Дмитрий | Короткий и длинный наборы фрагментов с сохранёнными ссылками `[source: ...]` для сравнения режимов `gentle` / `medium` / `strong` и `enabled: false`, негативные кейсы DTO (`additionalProperties: false`) и ошибки. |
| `fixtures/m04_lifecycle/` | `M04` (`POST /internal/v1/index/lifecycle`) | Поляков Илья | Базовые фикстуры скрытия/очистки векторных записей. |
| `scripts/generate_scans.py` | `O01` | Все | Воспроизводимая перегенерация синтетических сканов (Windows / Linux). |
| `tests/test_ml_ocr_contracts.py` | `O01`, `M01`, `M02`, `M04` | Все | Автоматическая валидация всех JSON-фикстур, негативных кейсов, ошибок `Error`, инвариантов `M02`, целостности сканов и CHECK-ограничений `03_ml.sql`. |

## Ключевые особенности контрактов (чтобы избежать расхождений)

1. **`additionalProperties: false` везде:** в ответах `M01` нет поля `score`, в ответах `M02` нет поля `stats`, в сегментах `O01` нет `confidence`/`bbox` — любое лишнее поле нарушает OpenAPI-схему.
2. **Обязательные заголовки:**
   * `O01`: `Authorization: Bearer <token>`, `X-Trace-Id`.
   * `M01`, `M02`: `Authorization: Bearer <token>`, `X-Trace-Id`, `X-Request-Id`, `X-Execution-Id`.
3. **Успешные пустые ответы (HTTP 200 OK):**
   * `O01`: пустая страница возвращает `{"text": "", "segments": []}`.
   * `M01`: отсутствие доступных совпадений возвращает `{"fragments": []}`.
4. **Изоляция в `M01` (`Scope`):** для `scope.kind == "project"` поле `project_id` обязательно на уровне схемы.

## Как запустить проверку

```bash
pip install -r requirements-test.txt
pytest -v tests/test_ml_ocr_contracts.py
```

Или без установки `pytest` (достаточно `jsonschema` и `pillow`):

```bash
python -m unittest -v tests/test_ml_ocr_contracts.py
```

## Интеграция PR №5

Общий набор теперь находится в fixtures/. См. [поиск](m01_rag/), [сжатие](m02_compress/), [индексацию](indexing/), [очистку](m04_lifecycle/) и [OCR](o01_ocr/). Из корня выполните `python -m pytest -q tests/test_ml_ocr_contracts.py`.
