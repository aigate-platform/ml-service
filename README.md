# ML Service

В PR №5 объединены компрессия №2, векторный поиск №3 и индексация №4. Сервис C-06 объединяет M01, M02 и M04 с обработчиком Redis Q3. Для C-09 используется llama.cpp. [OCR C-05](https://github.com/aigate-platform/ocr-service) развёртывается отдельно.

## С чего начать

1. Создайте окружение Python 3.11+ и выполните `python -m pip install -r requirements-ml.txt -r requirements-test.txt`.
2. Прочитайте [архитектуру](ARCHITECTURE.md) и [описание модулей](src/ml_rag/). Настройте переменные из .env.example через окружение процесса.
3. Выполните `python -m pytest -q test_service.py tests`. Для полного прогона нужны [изолированные базы](tests/) и модель E5. Тесты с TRUNCATE нельзя подключать к рабочим данным.
4. См. [контракты](fixtures/), [проверки моделей](scripts/), [бенчмарки](benchmarks/) и [материалы отдельных PR](docs/).

## Integration setup
1. Provision an empty test database with schemas ml and extensions, role gateway_ml_owner owning ml, pgvector installed in extensions, and USAGE on extensions. Apply 03_ml.sql as a role allowed to assume gateway_ml_owner, then 04_revocations.sql with the same owner. Grant the runtime account access to all four tables. Run python check_pg.py with TEST_DB_DSN **only on a disposable database**. It inserts synthetic rows.
2. Install models.txt and provision offline paths for intfloat/multilingual-e5-small and microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank. Export settings from .env.example. Use rediss with verified certificates and a pre-created jobs:indexing stream and ml-workers group. Keep secrets outside Git. INBOUND_SERVICE_CREDENTIALS_FILE points to a JSON object with three distinct service bearer values keyed by Routing, Backend and File. Confirm credential format with infrastructure before rollout. Configure verified HTTPS owner origins and client certificates.
3. Run python -m uvicorn service:app --host 127.0.0.1 --port 8443 --workers 1 behind the internal TLS terminator. Restrict /metrics to monitoring. /ready indicates process startup only. The worker shares the encoder. Check Redis separately. Unknown callback outcomes and expired jobs remain pending for owner reconciliation. M04 requires explicit versions in sources. Shared-file retention decisions belong to File. Do not send partial unlink events as full revocations.
4. Use a llama.cpp build with Qwen3.5 support and local MODEL_GGUF (Qwen3.5-2B Q4_K_M). Run python llm.py, then python llm.py --smoke in another shell. For insufficient resources only, use FALLBACK_GGUF (Qwen3.5-0.8B Q8_0) and --fallback on both commands. Expose loopback /v1/chat/completions through the approved routing layer. Validate output cap, thinking mode, cache policy and usage on that build.
5. During concurrent OCR, retrieval, generation and compression, run python resources.py PID1 PID2 PID3 --seconds 60. Compare peak RSS and CPU with isolated runs. Include actual worker PIDs. CPU may exceed 100% across cores.

## Release gates
Local test doubles exercise the service contract. They do not measure model quality. Verify real owner APIs, credential policy, shared file unlink, queue cleanup, request deadlines, backpressure, live Redis and resource limits before deployment. No deployment, external notifications or OpenProject changes are included.

[PR 2 original notes](docs/pr-2.md)

[PR 4 original notes](docs/pr-4.md)

Use requirements-ml.txt for the integrated environment. PR notes describe the individual branches. Run pytest only against disposable test databases.
