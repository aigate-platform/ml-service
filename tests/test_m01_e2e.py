import copy
import json
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from embedding import E5
from schemas import routes
from service import create_app
from store import Store

LIVE_DSN = os.getenv("LIVE_TEST_DB_DSN")
pytestmark = pytest.mark.skipif(
    not LIVE_DSN,
    reason="Set LIVE_TEST_DB_DSN to a disposable DB initialized with 03_ml.sql and 04_revocations.sql",
)

RAG, _, LIFE = routes

KEYS = {
    "Routing": "routing-e2e-token",
    "File": "file-e2e-token",
    "Backend": "backend-e2e-token",
}

PROJECT_ALPHA = "11111111-1111-4111-8111-111111111111"
PROJECT_BETA = "22222222-2222-4222-8222-222222222222"
SRC_ALPHA = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa1"
SRC_BETA = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbb1"
SRC_KB = "cccccccc-cccc-4ccc-8ccc-ccccccccccc1"


class FakeOwners:
    """Имитирует только внешние сервисы Backend/File; весь контур ML Service работает по-настоящему."""

    def __init__(self, docs: dict[tuple[str, str, str], dict], request_scopes: dict[str, dict]):
        self.docs = docs
        self.request_scopes = request_scopes

    def call(self, kind, path, headers, data=None, method="POST", timeout=None):
        if method == "GET" and path.startswith("requests/") and path.endswith("/context"):
            rid = headers["X-Request-Id"]
            return {"request_id": rid, "scope": self.request_scopes[rid]}
        raise AssertionError(f"Unexpected owner call: {method} {path}")

    def read(self, kind, sid, version, headers, timeout=None, **extra):
        return self.docs[(kind, sid, version)]


def _load_template(folder: str) -> dict:
    return copy.deepcopy(
        json.loads((ROOT / "fixtures" / folder / "valid_requests.json").read_text(encoding="utf-8"))[0]
    )


@pytest.fixture(scope="module")
def e5_model():
    return E5()


@pytest.fixture
def live_store():
    with psycopg.connect(LIVE_DSN, autocommit=True) as conn:
        conn.execute("TRUNCATE ml.index_sources, ml.revoked_sources, ml.lifecycle_receipts CASCADE")
    return Store(LIVE_DSN)


def _publish_doc(store: Store, model: E5, doc: dict) -> bool:
    src = doc["source"]
    job = {
        "job_id": str(uuid.uuid4()),
        "source_kind": src["kind"],
        "source_id": src["source_id"],
        "version": src["version"],
        "deadline_at": (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
    }
    chunks = list(model.chunks(doc))
    return store.publish(job, doc, chunks, lambda: True)


def _rag_headers(request_id: str) -> dict:
    tpl = _load_template("m01_rag")["headers"]
    return {
        **tpl,
        "Authorization": "Bearer " + KEYS["Routing"],
        "X-Trace-Id": str(uuid.uuid4()),
        "X-Request-Id": request_id,
        "X-Execution-Id": str(uuid.uuid4()),
    }


def _rag_body(scope: dict, query: str, **overrides) -> dict:
    tpl = _load_template("m01_rag")["body"]
    body = {
        **tpl,
        "scope": scope,
        "query": query,
        "max_fragments": 5,
        "max_tokens": 500,
    }
    body.pop("exclude_source_ids", None)
    body.update(overrides)
    return body


def test_e2e_m01_live_search_isolation_ood_and_exclude(live_store, e5_model):
    scope_alpha = {"kind": "project", "project_id": PROJECT_ALPHA}
    scope_beta = {"kind": "project", "project_id": PROJECT_BETA}
    scope_kb = {"kind": "knowledge"}

    doc_alpha = {
        "source": {"kind": "file", "source_id": SRC_ALPHA, "version": "v2"},
        "scope": scope_alpha,
        "segments": [
            {
                "text": "Суточные при служебных командировках по территории Российской Федерации составляют 1500 рублей за каждый календарный день. Лимит гостиницы 7000 рублей.",
                "locator": {"page": 1},
            }
        ],
    }
    doc_beta = {
        "source": {"kind": "file", "source_id": SRC_BETA, "version": "v1"},
        "scope": scope_beta,
        "segments": [
            {
                "text": "Секретный регламент Проекта Бета: внутренний код доступа BETA-SECRET-99, суточные 3200 рублей.",
                "locator": {"page": 1},
            }
        ],
    }
    doc_kb = {
        "source": {"kind": "file", "source_id": SRC_KB, "version": "v1"},
        "scope": scope_kb,
        "segments": [
            {
                "text": "Корпоративный регламент: ежегодный оплачиваемый отпуск составляет 28 календарных дней, заявление подаётся за 14 дней.",
                "locator": {"page": 1},
            }
        ],
    }

    for doc in (doc_alpha, doc_beta, doc_kb):
        assert _publish_doc(live_store, e5_model, doc) is True

    docs_map = {
        (d["source"]["kind"], d["source"]["source_id"], d["source"]["version"]): d
        for d in (doc_alpha, doc_beta, doc_kb)
    }
    req_scopes = {
        "req-alpha-1": scope_alpha,
        "req-alpha-2": scope_alpha,
        "req-alpha-ood": scope_alpha,
        "req-alpha-excl": scope_alpha,
    }
    owners = FakeOwners(docs_map, req_scopes)

    with TestClient(create_app((KEYS, e5_model, owners, live_store, None))) as c:
        # 1. Семантический поиск по смыслу в Проекте Альфа
        r1 = c.post(
            RAG,
            headers=_rag_headers("req-alpha-1"),
            json=_rag_body(scope_alpha, "Сколько составляют суточные в командировке по России?"),
        )
        assert r1.status_code == 200, r1.text
        frags = r1.json()["fragments"]
        assert len(frags) == 1
        assert frags[0]["source"]["source_id"] == SRC_ALPHA
        assert frags[0]["source"]["version"] == "v2"
        assert frags[0]["source"]["locator"] == {"page": 1}
        assert "1500 рублей" in frags[0]["text"]
        assert "score" not in frags[0] and "similarity" not in frags[0]

        # 2. Изоляция проектов: секрет Проекта Бета не попадает в выдачу Альфы
        r2 = c.post(
            RAG,
            headers=_rag_headers("req-alpha-2"),
            json=_rag_body(scope_alpha, "Какой внутренний код доступа BETA-SECRET-99 в Проекте Бета?"),
        )
        assert r2.status_code == 200, r2.text
        assert all(f["source"]["source_id"] != SRC_BETA for f in r2.json()["fragments"])

        # 3. Посторонний OOD-вопрос отсекается откалиброванным порогом RAG_MIN_SCORE=0.80
        r3 = c.post(
            RAG,
            headers=_rag_headers("req-alpha-ood"),
            json=_rag_body(scope_alpha, "Посоветуй хороший научно-фантастический фильм на вечер"),
        )
        assert r3.status_code == 200, r3.text
        assert r3.json() == {"fragments": []}

        # 4. Исключение файла через exclude_source_ids
        r4 = c.post(
            RAG,
            headers=_rag_headers("req-alpha-excl"),
            json=_rag_body(
                scope_alpha,
                "Сколько составляют суточные в командировке по России?",
                exclude_source_ids=[SRC_ALPHA],
            ),
        )
        assert r4.status_code == 200, r4.text
        assert r4.json() == {"fragments": []}


def test_e2e_m04_hide_revokes_and_hides_from_m01(live_store, e5_model):
    scope_alpha = {"kind": "project", "project_id": PROJECT_ALPHA}
    doc_alpha = {
        "source": {"kind": "file", "source_id": SRC_ALPHA, "version": "v2"},
        "scope": scope_alpha,
        "segments": [
            {
                "text": "Суточные при служебных командировках по России составляют 1500 рублей в день.",
                "locator": {"page": 1},
            }
        ],
    }
    assert _publish_doc(live_store, e5_model, doc_alpha) is True

    owners = FakeOwners(
        {("file", SRC_ALPHA, "v2"): doc_alpha},
        {"req-before": scope_alpha, "req-after": scope_alpha},
    )

    life_tpl = _load_template("m04_lifecycle")
    life_headers = {
        **life_tpl["headers"],
        "Authorization": "Bearer " + KEYS["File"],
        "X-Trace-Id": str(uuid.uuid4()),
    }
    life_body = copy.deepcopy(life_tpl["body"])
    life_body["operation"].update(
        {
            "operation_id": str(uuid.uuid4()),
            "action": "hide",
            "target_kind": "file",
            "target_id": SRC_ALPHA,
        }
    )
    life_body["sources"] = [
        {"kind": "file", "source_id": SRC_ALPHA, "version": "v2"}
    ]

    with TestClient(create_app((KEYS, e5_model, owners, live_store, None))) as c:
        before = c.post(
            RAG,
            headers=_rag_headers("req-before"),
            json=_rag_body(scope_alpha, "Сколько суточные в командировке по России?"),
        )
        assert before.status_code == 200
        assert len(before.json()["fragments"]) == 1

        hide_resp = c.post(LIFE, headers=life_headers, json=life_body)
        assert hide_resp.status_code == 200, hide_resp.text
        assert hide_resp.json()["completed"] is True
        assert SRC_ALPHA in hide_resp.json().get("affected_source_ids", [])

        after = c.post(
            RAG,
            headers=_rag_headers("req-after"),
            json=_rag_body(scope_alpha, "Сколько суточные в командировке по России?"),
        )
        assert after.status_code == 200
        assert after.json() == {"fragments": []}

    # Повторная публикация отозванной версии блокируется таблицей ml.revoked_sources (04_revocations.sql)
    assert _publish_doc(live_store, e5_model, doc_alpha) is False
