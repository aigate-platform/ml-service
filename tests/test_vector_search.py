import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ml_rag.embeddings import EMBEDDING_MODEL, embed_passages, embed_query
from ml_rag.vector_search import get_connection, search_chunks, set_source_state, upsert_source_chunks

PROJECT_ALPHA = "11111111-1111-4111-8111-111111111111"
PROJECT_BETA = "22222222-2222-4222-8222-222222222222"
CHAT_ALPHA = "33333333-3333-4333-8333-333333333333"
CHAT_BETA = "44444444-4444-4444-8444-444444444444"
CHAT_PERSONAL_1 = "55555555-5555-4555-8555-555555555555"
CHAT_PERSONAL_2 = "66666666-6666-4666-8666-666666666666"

SRC_ALPHA_POLICY = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa1"
SRC_ALPHA_DELETED = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa2"
SRC_BETA_POLICY = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbb1"
SRC_KNOWLEDGE = "cccccccc-cccc-4ccc-8ccc-ccccccccccc1"
SRC_PERSONAL_1 = "dddddddd-dddd-4ddd-8ddd-ddddddddddd1"
SRC_PERSONAL_2 = "dddddddd-dddd-4ddd-8ddd-ddddddddddd2"


def make_chunk(text: str, embedding: list[float], ordinal: int = 0, locator: dict | None = None) -> dict:
    return {
        "ordinal": ordinal,
        "locator": locator or {"page": 1, "start_char": 0, "end_char": len(text)},
        "text": text,
        "token_count": max(1, len(text.split())),
        "embedding": embedding,
    }


@pytest.fixture(scope="module")
def db_conn():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to an isolated database initialized with sql/*.sql")
    with get_connection(url) as conn:
        yield conn


@pytest.fixture(autouse=True)
def seed_database(db_conn):
    with db_conn.transaction():
        db_conn.execute("TRUNCATE ml.index_sources CASCADE")

    docs = [
        (
            {
                "source_kind": "file",
                "source_id": SRC_ALPHA_POLICY,
                "version": "v2",
                "scope_kind": "project",
                "project_id": PROJECT_ALPHA,
                "chat_id": CHAT_ALPHA,
                "state": "ready",
                "embedding_model": EMBEDDING_MODEL,
            },
            "Регламент командировок Проекта Альфа (версия 2): суточные по России увеличены до 1500 рублей в сутки, лимит гостиницы 7000 рублей.",
        ),
        (
            {
                "source_kind": "file",
                "source_id": SRC_ALPHA_DELETED,
                "version": "v1",
                "scope_kind": "project",
                "project_id": PROJECT_ALPHA,
                "chat_id": CHAT_ALPHA,
                "state": "hidden",
                "embedding_model": EMBEDDING_MODEL,
            },
            "Архивный промокод OLD50 для партнёров Проекта Альфа. Файл удалён и скрыт из поиска.",
        ),
        (
            {
                "source_kind": "file",
                "source_id": SRC_BETA_POLICY,
                "version": "v1",
                "scope_kind": "project",
                "project_id": PROJECT_BETA,
                "chat_id": CHAT_BETA,
                "state": "ready",
                "embedding_model": EMBEDDING_MODEL,
            },
            "Секретный регламент Проекта Бета: внутренний код доступа BETA-SECRET-99, суточные 3200 рублей.",
        ),
        (
            {
                "source_kind": "file",
                "source_id": SRC_KNOWLEDGE,
                "version": "v1",
                "scope_kind": "knowledge",
                "project_id": None,
                "chat_id": None,
                "state": "ready",
                "embedding_model": EMBEDDING_MODEL,
            },
            "Корпоративная база знаний: заявление на ежегодный оплачиваемый отпуск подаётся не позднее чем за 14 календарных дней.",
        ),
        (
            {
                "source_kind": "message",
                "source_id": SRC_PERSONAL_1,
                "version": "v1",
                "scope_kind": "personal",
                "project_id": None,
                "chat_id": CHAT_PERSONAL_1,
                "state": "ready",
                "embedding_model": EMBEDDING_MODEL,
            },
            "Личная заметка: перенести созвон с архитектором на четверг в 16:00 по тюменскому времени.",
        ),
        (
            {
                "source_kind": "message",
                "source_id": SRC_PERSONAL_2,
                "version": "v1",
                "scope_kind": "personal",
                "project_id": None,
                "chat_id": CHAT_PERSONAL_2,
                "state": "ready",
                "embedding_model": EMBEDDING_MODEL,
            },
            "Заметка из чужого личного чата: код от шкафчика 9988, не показывать другим чатам.",
        ),
    ]

    embeddings = embed_passages([text for _, text in docs])
    for (src, text), emb in zip(docs, embeddings):
        upsert_source_chunks(db_conn, src, [make_chunk(text, emb)])


def test_project_alpha_semantic_search(db_conn):
    q_vec = embed_query("Сколько денег платят в день во время деловой поездки по стране?")
    results = search_chunks(db_conn, q_vec, scope_kind="project", project_id=PROJECT_ALPHA, top_k=5)

    assert len(results) == 1
    assert str(results[0]["source_id"]) == SRC_ALPHA_POLICY
    assert results[0]["version"] == "v2"
    assert "1500 рублей" in results[0]["text"]
    assert results[0]["similarity"] > 0.75


def test_project_isolation_blocks_other_project(db_conn):
    q_vec = embed_query("Какой внутренний код доступа BETA-SECRET-99 в Проекте Бета?")
    results = search_chunks(db_conn, q_vec, scope_kind="project", project_id=PROJECT_ALPHA, top_k=5)

    returned_ids = {str(r["source_id"]) for r in results}
    assert SRC_BETA_POLICY not in returned_ids
    assert all(str(r["project_id"]) == PROJECT_ALPHA for r in results)


def test_hidden_source_excluded(db_conn):
    q_vec = embed_query("Какой архивный промокод OLD50 используется в Проекте Альфа?")
    results = search_chunks(db_conn, q_vec, scope_kind="project", project_id=PROJECT_ALPHA, top_k=5)

    returned_ids = {str(r["source_id"]) for r in results}
    assert SRC_ALPHA_DELETED not in returned_ids

    # Проверяем мгновенное исключение после скрытия активного источника (сценарий M04)
    set_source_state(db_conn, "file", SRC_ALPHA_POLICY, "hidden")
    after_hide = search_chunks(db_conn, q_vec, scope_kind="project", project_id=PROJECT_ALPHA, top_k=5)
    assert after_hide == []


def test_version_filter_and_atomic_update_v1_to_v2(db_conn):
    text_v1 = "Старая версия регламента Проекта Альфа: суточные по России 700 рублей."
    emb_v1 = embed_passages([text_v1])[0]
    upsert_source_chunks(
        db_conn,
        {
            "source_kind": "file",
            "source_id": SRC_ALPHA_POLICY,
            "version": "v1",
            "scope_kind": "project",
            "project_id": PROJECT_ALPHA,
            "chat_id": CHAT_ALPHA,
            "state": "ready",
            "embedding_model": EMBEDDING_MODEL,
        },
        [make_chunk(text_v1, emb_v1)],
    )

    q_vec = embed_query("Размер суточных по России")
    res_v1 = search_chunks(db_conn, q_vec, scope_kind="project", project_id=PROJECT_ALPHA, version="v1")
    res_v2_missing = search_chunks(db_conn, q_vec, scope_kind="project", project_id=PROJECT_ALPHA, version="v2")
    assert len(res_v1) == 1 and "700 рублей" in res_v1[0]["text"]
    assert res_v2_missing == []

    # Обновляем тот же source_id до v2 и проверяем отсутствие старых чанков v1 в ml.chunks
    text_v2 = "Актуальная версия регламента Проекта Альфа: суточные по России 1500 рублей."
    emb_v2 = embed_passages([text_v2])[0]
    upsert_source_chunks(
        db_conn,
        {
            "source_kind": "file",
            "source_id": SRC_ALPHA_POLICY,
            "version": "v2",
            "scope_kind": "project",
            "project_id": PROJECT_ALPHA,
            "chat_id": CHAT_ALPHA,
            "state": "ready",
            "embedding_model": EMBEDDING_MODEL,
        },
        [make_chunk(text_v2, emb_v2)],
    )

    res_after = search_chunks(db_conn, q_vec, scope_kind="project", project_id=PROJECT_ALPHA)
    assert len(res_after) == 1
    assert res_after[0]["version"] == "v2"
    assert "1500 рублей" in res_after[0]["text"]

    old_chunks = db_conn.execute(
        "SELECT count(*) AS cnt FROM ml.chunks WHERE source_id = %s AND version = 'v1'",
        (SRC_ALPHA_POLICY,),
    ).fetchone()
    assert old_chunks["cnt"] == 0


def test_knowledge_and_personal_scope_isolation(db_conn):
    q_vac = embed_query("За сколько дней подавать заявление на отпуск?")
    res_kb = search_chunks(db_conn, q_vac, scope_kind="knowledge", top_k=5)
    assert len(res_kb) == 1
    assert str(res_kb[0]["source_id"]) == SRC_KNOWLEDGE

    q_chat = embed_query("Во сколько созвон с архитектором и какой код от шкафчика 9988?")
    res_p1 = search_chunks(db_conn, q_chat, scope_kind="personal", chat_id=CHAT_PERSONAL_1, top_k=5)
    assert len(res_p1) == 1
    assert str(res_p1[0]["source_id"]) == SRC_PERSONAL_1


def test_exclude_source_ids_and_sql_latency(db_conn):
    q_vec = embed_query("Суточные в командировке")
    excluded = search_chunks(
        db_conn,
        q_vec,
        scope_kind="project",
        project_id=PROJECT_ALPHA,
        exclude_source_ids=[SRC_ALPHA_POLICY],
    )
    assert excluded == []

    t0 = time.perf_counter()
    for _ in range(20):
        search_chunks(db_conn, q_vec, scope_kind="project", project_id=PROJECT_ALPHA, top_k=5)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20
    print(f"\n[pgvector] Среднее время точного SQL-поиска: {avg_ms:.2f} мс")
    assert avg_ms < 200.0
