import json
import pytest
import httpx
import time
from service import REQUEST_TIMEOUTS
from pathlib import Path
from unittest.mock import Mock
from fastapi.testclient import TestClient
from service import create_app
from pipeline import index, search
from embedding import E5
from llm import probe
from m02_compression import compress
from schemas import routes

RAG, COMP, LIFE = routes


def examples(folder):
    return json.loads(
        (Path("fixtures") / folder / "valid_requests.json").read_text(
            encoding="utf8"
        )
    )


keys = {
    "Routing": "routing-service-token-example",
    "File": "file-service-token-example",
    "Backend": "backend-example",
}


@pytest.mark.parametrize("case", examples("m02_compress"))
def test_compress(case):
    with TestClient(create_app((keys, None, None, None, lambda t, r: t))) as c:
        r = c.post(COMP, headers=case["headers"], json=case["body"])
        assert r.status_code == 200, r.text
        assert r.json()["fragments"] == case["body"]["fragments"]


def test_m02_model_error_returns_503():
    case = examples("m02_compress")[0]

    def failing_engine(text, rate):
        raise RuntimeError("Model failure")

    with TestClient(create_app((keys, None, None, None, failing_engine))) as c:
        response = c.post(
            COMP,
            headers=case["headers"],
            json=case["body"],
        )

    assert response.status_code == 503
    assert response.json()["code"] == "unavailable"


def test_m02_timeout_returns_504(monkeypatch):
    case = examples("m02_compress")[0]

    def slow_engine(text, rate):
        time.sleep(0.2)
        return text

    monkeypatch.setitem(REQUEST_TIMEOUTS, "M02", 0.01)

    with TestClient(create_app((keys, None, None, None, slow_engine))) as c:
        response = c.post(
            COMP,
            headers=case["headers"],
            json=case["body"],
        )

    assert response.status_code == 504
    assert response.json()["code"] == "timeout"


@pytest.mark.parametrize("case", examples("m01_rag"))
def test_scope(case):
    own = Mock()
    store = Mock()
    store.candidates.return_value = []
    own.call.return_value = dict(
        request_id=case["headers"]["X-Request-Id"], scope=case["body"]["scope"]
    )
    with TestClient(create_app((keys, Mock(), own, store, None))) as c:

        def send():
            return c.post(RAG, headers=case["headers"], json=case["body"])

        assert send().json() == {"fragments": []}
        own.call.return_value["scope"] = {}
        assert send().status_code == 403


def test_auth():
    with TestClient(create_app((keys, None, None, None, None))) as c:
        assert c.post(RAG, json={}).status_code == 401
        assert (
            c.post(
                LIFE, headers={"Authorization": "Bearer " + keys["Routing"]}, json={}
            ).status_code
            == 403
        )
        assert (
            c.post(
                COMP, headers={"Authorization": "Bearer " + keys["Routing"]}, json={}
            ).status_code
            == 400
        )
        assert c.get("/ready").status_code == 200
        assert c.get("/metrics").status_code == 200


def test_life():
    case = examples("m04_lifecycle")[0]
    store = Mock()
    store.lifecycle.return_value = {
        "operation_id": case["body"]["operation"]["operation_id"],
        "completed": True,
    }
    with TestClient(create_app((keys, None, None, store, None))) as c:
        assert (
            c.post(LIFE, json=case["body"], headers=case["headers"]).status_code == 200
        )


def test_rag():
    case = examples("m01_rag")[0]
    body = case["body"]
    headers = case["headers"]
    own = Mock()
    store = Mock()
    own.call.return_value = dict(
        request_id=headers["X-Request-Id"], scope=body["scope"]
    )
    own.read.return_value = dict(
        source={"kind": "file", "source_id": "a", "version": "1"}, scope=body["scope"]
    )
    store.candidates.return_value = [("1", "file", "a", "1", None, "abc", 3, 0.8)] * 2
    assert len(search(body, headers, own, store, Mock())) == 1
    own.read.side_effect = httpx.HTTPStatusError(
        "removed", request=Mock(), response=httpx.Response(410)
    )
    assert search(body, headers, own, store, Mock()) == []


def test_chunks():
    e = Mock()
    e.model.tokenizer.side_effect = lambda t, **kw: {
        "offset_mapping": [(i, i + 1) for i in range(len(t))]
    }
    e.embed.return_value = [1.0]
    doc = dict(
        source=dict(kind="file", source_id="1", version="v"),
        segments=[{"text": "a" * 385}],
    )
    chunks = list(E5.chunks(e, doc))
    assert [x[4] for x in chunks] == [384, 65]
    assert chunks == list(E5.chunks(e, doc))


def test_llm():
    with httpx.Client(
        base_url="http://local",
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                json={
                    "usage": {"total_tokens": 5},
                    "choices": [{"message": {"content": "Москва"}}],
                },
            )
        ),
    ) as c:
        assert probe(c, "model")["usage"]["total_tokens"] == 5


def test_stale():
    job = dict(
        source_kind="message",
        source_id="abc",
        version="v1",
        job_id="job",
        deadline_at="2030-01-01T00:00:00Z",
    )
    owner = Mock()
    model = Mock()
    store = Mock()
    owner.status.side_effect = httpx.HTTPStatusError(
        "duplicate", request=Mock(), response=httpx.Response(409)
    )
    assert index(job, owner, store, model) is None
    model.chunks.assert_not_called()


def test_citations():
    body = dict(
        config=dict(enabled=True, mode="strong"),
        fragments=[dict(id="x", text="one [source: A] two")],
    )
    assert compress(body, lambda t, r: "a")[0]["text"] == "a [source: A] a"
    with pytest.raises(RuntimeError):
        compress(body, lambda t, r: "")


def test_m02_preserves_roles_sources_and_spacing():
    body = {
        "config": {"enabled": True, "mode": "medium"},
        "fragments": [
            {
                "id": "dialog",
                "text": (
                    "  [user] hello team [source: A] " "answer [assistant] done  "
                ),
            }
        ],
    }

    result = compress(body, lambda text, rate: text.upper())

    assert result == [
        {
            "id": "dialog",
            "text": ("  [user] HELLO TEAM [source: A] " "ANSWER [assistant] DONE  "),
        }
    ]


def test_m02_preserves_fragment_order_and_ids():
    body = {
        "config": {"enabled": True, "mode": "medium"},
        "fragments": [
            {"id": "first", "text": "first fragment"},
            {"id": "second", "text": "second fragment"},
        ],
    }

    result = compress(body, lambda text, rate: text.upper())

    assert [fragment["id"] for fragment in result] == [
        "first",
        "second",
    ]

    assert result[0]["text"] == "FIRST FRAGMENT"
    assert result[1]["text"] == "SECOND FRAGMENT"


def test_m02_disabled_returns_original_fragments():
    fragments = [
        {"id": "one", "text": "[source: A] original text"},
    ]

    body = {
        "config": {"enabled": False, "mode": "medium"},
        "fragments": fragments,
    }

    def should_not_be_called(text, rate):
        raise AssertionError("Compression should be disabled")

    result = compress(body, should_not_be_called)

    assert result == fragments


def test_pending():
    from worker import consume
    from unittest.mock import patch
    import threading

    stop = threading.Event()
    redis = Mock()
    job = dict(
        source_kind="message",
        source_id="abc",
        version="v1",
        job_id="job",
        deadline_at="2024-01-01T00:00:00Z",
    )

    def read(*args, **kwargs):
        stop.set()
        return [("stream", [("id", {b"payload": json.dumps(job).encode()})])]

    redis.xreadgroup.side_effect = read
    with (
        patch("worker.Redis.from_url", return_value=redis),
        patch.dict("os.environ", {"REDIS_URL": "redis://localhost"}),
    ):
        consume(Mock(), Mock(), Mock(), stop)
    redis.pipeline.assert_not_called()


def test_duplicate_keys():
    from worker import unique

    with pytest.raises(ValueError):
        unique([("x", 1), ("x", 2)])
