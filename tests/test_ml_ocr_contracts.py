"""Контрактные тесты DTO, ошибок и фикстур для ML/OCR (задача ML-07).

Запуск:
    pytest -v tests/test_ml_ocr_contracts.py
или без pytest:
    python -m unittest -v tests/test_ml_ocr_contracts.py
"""
from __future__ import annotations

import json
import unittest
import uuid
from pathlib import Path

from jsonschema import Draft202012Validator
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "fixtures"

# ---------------------------------------------------------------------------
# Точные JSON Schema (Draft 2020-12 / OpenAPI 3.1.0), перенесённые 1-в-1
# из appendices/openapi/ml.yaml и appendices/openapi/ocr.yaml (версия 0.2.0)
# ---------------------------------------------------------------------------
DEFS = {
    "Error": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "minLength": 1},
            "message": {"type": "string", "minLength": 1},
            "trace_id": {"type": "string", "minLength": 1},
            "request_id": {"type": "string", "minLength": 1},
            "details": {"type": "object", "additionalProperties": True},
        },
        "required": ["code", "message", "trace_id"],
        "additionalProperties": False,
    },
    "Scope": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["personal", "project", "knowledge"]},
            "chat_id": {"type": "string", "minLength": 1},
            "project_id": {"type": "string", "minLength": 1},
        },
        "required": ["kind"],
        "additionalProperties": False,
        "allOf": [
            {
                "if": {"properties": {"kind": {"const": "project"}}},
                "then": {"required": ["project_id"]},
            }
        ],
    },
    "Locator": {
        "type": "object",
        "properties": {
            "page": {"type": "integer", "minimum": 1},
            "sheet": {"type": "string", "minLength": 1},
            "section": {"type": "string", "minLength": 1},
            "start_char": {"type": "integer", "minimum": 0},
            "end_char": {"type": "integer", "minimum": 0},
        },
        "additionalProperties": False,
    },
    "SourceRef": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["message", "file"]},
            "source_id": {"type": "string", "minLength": 1},
            "version": {"type": "string", "minLength": 1},
            "chat_id": {"type": "string", "minLength": 1},
            "project_id": {"type": "string", "minLength": 1},
            "locator": {"$ref": "#/$defs/Locator"},
        },
        "required": ["kind", "source_id", "version"],
        "additionalProperties": False,
    },
    "Fragment": {
        "type": "object",
        "properties": {
            "id": {"type": "string", "minLength": 1},
            "text": {"type": "string"},
        },
        "required": ["id", "text"],
        "additionalProperties": False,
    },
    "CompressionConfig": {
        "type": "object",
        "properties": {
            "enabled": {"type": "boolean"},
            "mode": {"type": "string", "enum": ["gentle", "medium", "strong"]},
            "parameters": {"type": "object", "additionalProperties": False},
        },
        "required": ["enabled", "mode"],
        "additionalProperties": False,
    },
    "Lifecycle": {
        "type": "object",
        "properties": {
            "operation_id": {"type": "string", "minLength": 1},
            "action": {"type": "string", "enum": ["hide", "purge"]},
            "target_kind": {
                "type": "string",
                "enum": ["chat", "project", "file", "personal_user", "message"],
            },
            "target_id": {"type": "string", "minLength": 1},
            "chat_id": {"type": "string", "minLength": 1},
            "project_id": {"type": "string", "minLength": 1},
            "deleted_at": {"type": "string", "format": "date-time"},
            "purge_after": {"type": "string", "format": "date-time"},
        },
        "required": ["operation_id", "action", "target_kind", "target_id"],
        "additionalProperties": False,
    },
    "LifecycleResult": {
        "type": "object",
        "properties": {
            "operation_id": {"type": "string", "minLength": 1},
            "completed": {"type": "boolean"},
            "retained_file_ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
            },
            "affected_source_ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
            },
        },
        "required": ["operation_id", "completed"],
        "additionalProperties": False,
    },
}


def make_validator(schema: dict) -> Draft202012Validator:
    full = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$defs": DEFS, **schema}
    return Draft202012Validator(full)


SCHEMAS = {
    "error": make_validator({"$ref": "#/$defs/Error"}),
    # O01 multipart fields (image binary проверяется отдельно)
    "o01_req_fields": make_validator({
        "type": "object",
        "properties": {
            "file_id": {"type": "string", "minLength": 1},
            "job_id": {"type": "string", "minLength": 1},
            "page": {"type": "integer", "minimum": 1},
        },
        "required": ["file_id", "job_id"],
        "additionalProperties": False,
    }),
    "o01_resp": make_validator({
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "segments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "locator": {"$ref": "#/$defs/Locator"},
                    },
                    "required": ["text"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["text"],
        "additionalProperties": False,
    }),
    "m01_req": make_validator({
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "scope": {"$ref": "#/$defs/Scope"},
            "max_fragments": {"type": "integer", "minimum": 0},
            "max_tokens": {"type": "integer", "minimum": 0},
            "exclude_source_ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
            },
        },
        "required": ["query", "scope", "max_fragments", "max_tokens"],
        "additionalProperties": False,
    }),
    "m01_resp": make_validator({
        "type": "object",
        "properties": {
            "fragments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "minLength": 1},
                        "text": {"type": "string"},
                        "source": {"$ref": "#/$defs/SourceRef"},
                    },
                    "required": ["id", "text", "source"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["fragments"],
        "additionalProperties": False,
    }),
    "m02_req": make_validator({
        "type": "object",
        "properties": {
            "fragments": {
                "type": "array",
                "items": {"$ref": "#/$defs/Fragment"},
                "minItems": 1,
            },
            "config": {"$ref": "#/$defs/CompressionConfig"},
        },
        "required": ["fragments", "config"],
        "additionalProperties": False,
    }),
    "m02_resp": make_validator({
        "type": "object",
        "properties": {
            "fragments": {
                "type": "array",
                "items": {"$ref": "#/$defs/Fragment"},
                "minItems": 1,
            }
        },
        "required": ["fragments"],
        "additionalProperties": False,
    }),
    "m04_req": make_validator({
        "type": "object",
        "properties": {
            "operation": {"$ref": "#/$defs/Lifecycle"},
            "sources": {
                "type": "array",
                "items": {"$ref": "#/$defs/SourceRef"},
            },
        },
        "required": ["operation"],
        "additionalProperties": False,
    }),
    "m04_resp": make_validator({"$ref": "#/$defs/LifecycleResult"}),
}


def load_json(rel_path: str):
    return json.loads((FIXTURES / rel_path).read_text(encoding="utf-8"))


class TestO01Contracts(unittest.TestCase):
    def test_valid_requests_and_headers(self):
        cases = load_json("o01_ocr/valid_requests.json")
        self.assertGreaterEqual(len(cases), 3)
        for item in cases:
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["o01_req_fields"].iter_errors(item["fields"]))
                self.assertEqual(errors, [], f"Ошибка схемы в {item['case']}: {errors}")
                self.assertIn("X-Trace-Id", item["headers"])
                self.assertTrue(item["headers"]["Authorization"].startswith("Bearer "))
                scan_file = FIXTURES / "o01_ocr" / item["file_path"]
                self.assertTrue(scan_file.exists(), f"Не найден скан {scan_file}")
                self.assertGreater(scan_file.stat().st_size, 0)

    def test_invalid_requests_rejected(self):
        cases = load_json("o01_ocr/invalid_requests.json")
        for item in cases:
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["o01_req_fields"].iter_errors(item["fields"]))
                self.assertGreater(len(errors), 0, f"Невалидный кейс {item['case']} ошибочно прошёл схему")

    def test_valid_responses(self):
        for item in load_json("o01_ocr/valid_responses.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["o01_resp"].iter_errors(item["body"]))
                self.assertEqual(errors, [], f"Ошибка ответа {item['case']}: {errors}")

    def test_invalid_responses_rejected(self):
        for item in load_json("o01_ocr/invalid_responses.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["o01_resp"].iter_errors(item["body"]))
                self.assertGreater(len(errors), 0, f"Невалидный ответ {item['case']} прошёл схему")

    def test_error_responses(self):
        for item in load_json("o01_ocr/error_responses.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["error"].iter_errors(item["body"]))
                self.assertEqual(errors, [], f"Ошибка в Error DTO {item['case']}: {errors}")

    def test_synthetic_scans_integrity(self):
        scans = FIXTURES / "o01_ocr" / "scans"
        for png_name in ["ru_clean.png", "en_clean.png", "ru_en_mixed.png", "ru_noisy_skewed.png", "empty_white.png"]:
            with Image.open(scans / png_name) as img:
                img.verify()
        pdf_bytes = (scans / "multipage_scan.pdf").read_bytes()
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        with self.assertRaises(Exception):
            with Image.open(scans / "corrupted.png") as img:
                img.load()


class TestM01Contracts(unittest.TestCase):
    def test_valid_requests_and_headers(self):
        for item in load_json("m01_rag/valid_requests.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["m01_req"].iter_errors(item["body"]))
                self.assertEqual(errors, [], f"Ошибка схемы {item['case']}: {errors}")
                for h in ["Authorization", "X-Trace-Id", "X-Request-Id", "X-Execution-Id"]:
                    self.assertTrue(item["headers"].get(h), f"Нет заголовка {h}")

    def test_invalid_requests_rejected(self):
        for item in load_json("m01_rag/invalid_requests.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["m01_req"].iter_errors(item["body"]))
                self.assertGreater(len(errors), 0, f"Невалидный запрос {item['case']} прошёл схему")

    def test_valid_responses(self):
        for item in load_json("m01_rag/valid_responses.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["m01_resp"].iter_errors(item["body"]))
                self.assertEqual(errors, [], f"Ошибка ответа {item['case']}: {errors}")

    def test_invalid_responses_rejected(self):
        for item in load_json("m01_rag/invalid_responses.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["m01_resp"].iter_errors(item["body"]))
                self.assertGreater(len(errors), 0, f"Невалидный ответ {item['case']} прошёл схему")

    def test_error_responses(self):
        for item in load_json("m01_rag/error_responses.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["error"].iter_errors(item["body"]))
                self.assertEqual(errors, [], f"Ошибка в Error DTO {item['case']}: {errors}")

    def test_synthetic_docs_match_03_ml_sql_constraints(self):
        manifest = load_json("m01_rag/synthetic_docs/manifest.json")
        self.assertEqual(manifest["embedding_dimension"], 384)
        docs_dir = FIXTURES / "m01_rag" / "synthetic_docs"
        for src in manifest["sources"]:
            with self.subTest(file=src["file"]):
                self.assertTrue((docs_dir / src["file"]).exists())
                # Проверка UUID
                uuid.UUID(src["source_id"])
                if src["chat_id"] is not None:
                    uuid.UUID(src["chat_id"])
                if src["project_id"] is not None:
                    uuid.UUID(src["project_id"])
                if src["job_id"] is not None:
                    uuid.UUID(src["job_id"])
                # CHECK constraints из 03_ml.sql:
                sk = src["scope_kind"]
                kind = src["source_kind"]
                self.assertEqual(sk == "project", src["project_id"] is not None)
                if sk == "personal":
                    self.assertIsNotNone(src["chat_id"])
                if sk == "knowledge":
                    self.assertEqual(kind, "file")
                    self.assertIsNone(src["chat_id"])
                if kind == "message":
                    self.assertIsNotNone(src["chat_id"])


class TestM02Contracts(unittest.TestCase):
    def test_valid_requests_and_headers(self):
        cases = load_json("m02_compress/valid_requests.json")
        modes_seen = set()
        for item in cases:
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["m02_req"].iter_errors(item["body"]))
                self.assertEqual(errors, [], f"Ошибка схемы {item['case']}: {errors}")
                for h in ["Authorization", "X-Trace-Id", "X-Request-Id", "X-Execution-Id"]:
                    self.assertTrue(item["headers"].get(h))
                modes_seen.add(item["body"]["config"]["mode"])
        self.assertEqual(modes_seen, {"gentle", "medium", "strong"})

    def test_invalid_requests_rejected(self):
        for item in load_json("m02_compress/invalid_requests.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["m02_req"].iter_errors(item["body"]))
                self.assertGreater(len(errors), 0, f"Невалидный запрос {item['case']} прошёл схему")

    def test_valid_responses_and_invariants(self):
        reqs = {c["case"]: c["body"] for c in load_json("m02_compress/valid_requests.json")}
        for item in load_json("m02_compress/valid_responses.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["m02_resp"].iter_errors(item["body"]))
                self.assertEqual(errors, [], f"Ошибка ответа {item['case']}: {errors}")
                # Инвариант M02: сохранение id, порядка и числа фрагментов
                if item["case"] in reqs:
                    in_ids = [f["id"] for f in reqs[item["case"]]["fragments"]]
                    out_ids = [f["id"] for f in item["body"]["fragments"]]
                    self.assertEqual(in_ids, out_ids, "Нарушен порядок или состав ID фрагментов")

    def test_invalid_responses_rejected(self):
        for item in load_json("m02_compress/invalid_responses.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["m02_resp"].iter_errors(item["body"]))
                self.assertGreater(len(errors), 0, f"Невалидный ответ {item['case']} прошёл схему")

    def test_error_responses(self):
        for item in load_json("m02_compress/error_responses.json"):
            with self.subTest(case=item["case"]):
                errors = list(SCHEMAS["error"].iter_errors(item["body"]))
                self.assertEqual(errors, [], f"Ошибка в Error DTO {item['case']}: {errors}")


class TestM04Contracts(unittest.TestCase):
    def test_m04_lifecycle_fixtures(self):
        for item in load_json("m04_lifecycle/valid_requests.json"):
            errors = list(SCHEMAS["m04_req"].iter_errors(item["body"]))
            self.assertEqual(errors, [], f"Ошибка M04 req: {errors}")
        for item in load_json("m04_lifecycle/valid_responses.json"):
            errors = list(SCHEMAS["m04_resp"].iter_errors(item["body"]))
            self.assertEqual(errors, [], f"Ошибка M04 resp: {errors}")


if __name__ == "__main__":
    unittest.main()
