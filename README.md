# ml-service
Сервис машинного обучения для семантического поиска, RAG, подготовки и сжатия контекста LLM-запросов

## Индексация документов

[Запуск Q3 и M04](docs/indexing.md) · [Пример записи для M01](fixtures/indexing/alpha_v2.json) · [Регрессия ML-17](docs/ml-17.md)

Для полного локального прогона нужны Python 3.12, Docker Compose и доступ к модели
`intfloat/multilingual-e5-small` либо её локальная копия в `EMBEDDING_MODEL`.
Используйте отдельные тестовые базы. Тесты очищают таблицы индекса и очереди Q3.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt -r requirements-ml.txt
docker compose -f compose.pgvector.yaml up -d
export TEST_DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5433/ml_rag
export TEST_REDIS_URL=redis://127.0.0.1:6380/1
docker compose -f compose.pgvector.yaml exec -T pgvector pg_isready -U postgres -d ml_rag
python -m pytest -q
```

Дождитесь готовности PostgreSQL и завершения инициализации схемы перед запуском тестов.
Без переменных `TEST_DATABASE_URL` и `TEST_REDIS_URL` соответствующие интеграционные проверки пропускаются.
