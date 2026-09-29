"""I1 same-generation boundaries and immutable raw lineage negative cases."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from raw_trace_v1_2 import RawLedger, read_jsonl
from v1_2_integration import (audit_trace_layers, check_fixture_p3,
                              inverse_provenance, validate_prepared)

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
FIXTURE = ROOT / "contracts" / "fixtures" / "trace_v1_2.json"
PYTHON = sys.executable if Path(sys.executable).is_file() else shutil.which("python")


class RawTraceTests(unittest.TestCase):
    def setUp(self):
        (PROJECT / "work").mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=PROJECT / "work")
        self.addCleanup(self.tmp.cleanup)
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.meta = {k: data[k] for k in ("run_id", "contract_version", "input_sha256",
                                         "code_commit", "kb_versions", "fixture_only",
                                         "fixture_namespace")}
        self.ledger = RawLedger(Path(self.tmp.name), self.meta)

    def test_call_raw_parse_idempotence_zero_or_many(self):
        call = self.ledger.call(article_id="art:test", window_sentence_ids=["sent:a"],
                                request=b"hello", attempt=1, model_id="synthetic-no-model")
        self.assertEqual(call, self.ledger.call(
            article_id="art:test", window_sentence_ids=["sent:a"],
            request=b"hello", attempt=1, model_id="synthetic-no-model"))
        response = self.ledger.response(call_id=call["call_id"], raw_bytes=b'{"triples":[]}',
                                        encoding="utf-8", received_at="2026-09-29T00:00:00Z")
        finished = self.ledger.outcome(call_id=call["call_id"],
                                       raw_response_id=response["raw_response_id"],
                                       status="succeeded", finished_at="2026-09-29T00:00:01Z",
                                       provider_usage={"input_tokens": 2})
        self.assertEqual(finished, self.ledger.outcome(
            call_id=call["call_id"], raw_response_id=response["raw_response_id"],
            status="succeeded", finished_at="2026-09-29T00:00:01Z",
            provider_usage={"input_tokens": 2}))
        self.assertEqual(0, self.ledger.validate()["pending_calls"])
        self.assertEqual("succeeded", self.ledger.assembled_calls()[0]["status"])
        self.assertEqual(2, self.ledger.assembled_calls()[0]["usage"]["input_tokens"])
        parse, triples = self.ledger.parse(raw_response_id=response["raw_response_id"],
                                           parser_id="json", parser_version="1",
                                           parser_config={}, attempt_ordinal=1,
                                           parsed={"triples": []})
        self.assertEqual([], triples)
        self.assertEqual(0, self.ledger.validate()["raw_extractions"])
        self.assertEqual(parse, self.ledger.parse(
            raw_response_id=response["raw_response_id"], parser_id="json",
            parser_version="1", parser_config={}, attempt_ordinal=1,
            parsed={"triples": []})[0])
        _, unselected = self.ledger.parse(
            raw_response_id=response["raw_response_id"], parser_id="json",
            parser_version="historical", parser_config={}, attempt_ordinal=1,
            parsed={"triples": [{"head": "旧", "tail": "稿", "predicate": "候选"}]},
            materialize=False)
        self.assertEqual([], unselected)
        _, two = self.ledger.parse(raw_response_id=response["raw_response_id"],
                                   parser_id="json", parser_version="2",
                                   parser_config={}, attempt_ordinal=1,
                                   parsed={"triples": [{"head": "甲", "tail": "乙",
                                                        "predicate": "合作"},
                                                       {"head": "甲", "tail": "乙",
                                                        "predicate": "合作"}]})
        self.assertEqual(2, len(two))
        self.assertNotEqual(two[0]["raw_triple_id"], two[1]["raw_triple_id"])
        self.assertIsNone(two[0]["raw_head_type"])
        self.assertEqual(2, self.ledger.validate()["raw_extractions"])
        self.assertEqual(2, RawLedger(Path(self.tmp.name), self.meta).validate()["raw_extractions"])

    def test_conflicting_retry_and_raw_tamper_fail(self):
        call = self.ledger.call(article_id="art:test", window_sentence_ids=[],
                                request=b"hello", attempt=1, model_id="synthetic-no-model")
        with self.assertRaises(ValueError):
            self.ledger.call(article_id="art:test", window_sentence_ids=[],
                             request=b"hello", attempt=1, model_id="different")
        response = self.ledger.response(call_id=call["call_id"], raw_bytes=b"invalid",
                                        encoding="utf-8", received_at="2026-09-29T00:00:00Z")
        self.ledger.outcome(call_id=call["call_id"],
                            raw_response_id=response["raw_response_id"],
                            status="failed", finished_at="2026-09-29T00:00:01Z",
                            error_code="invalid_json")
        with self.assertRaises(ValueError):
            self.ledger.outcome(call_id=call["call_id"],
                                raw_response_id=response["raw_response_id"],
                                status="succeeded", finished_at="2026-09-29T00:00:01Z")
        with self.assertRaises(ValueError):
            self.ledger.response(call_id=call["call_id"], raw_bytes=b"different",
                                 encoding="utf-8", received_at="2026-09-29T00:00:00Z")
        self.ledger.parse(raw_response_id=response["raw_response_id"], parser_id="json",
                          parser_version="1", parser_config={}, attempt_ordinal=1,
                          parsed=None, error_code="invalid_json")
        (Path(self.tmp.name) / response["raw_bytes_ref"]).write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "bytes changed"):
            self.ledger.validate()

    def test_transport_failure_without_raw_response_is_recorded(self):
        call = self.ledger.call(article_id="art:test", window_sentence_ids=[],
                                request=b"hello", attempt=1, model_id="synthetic-no-model")
        self.ledger.outcome(call_id=call["call_id"], raw_response_id=None,
                            status="failed", finished_at="2026-09-29T00:00:01Z",
                            error_code="transport_failure")
        self.assertEqual(1, self.ledger.validate()["finished_calls"])
        self.assertIsNone(self.ledger.assembled_calls()[0]["response_sha256"])
        with self.assertRaises(ValueError):
            self.ledger.outcome(call_id=call["call_id"], raw_response_id=None,
                                status="succeeded", finished_at="2026-09-29T00:00:01Z")

    def test_parse_conflict_and_missing_generation(self):
        call = self.ledger.call(article_id="art:test", window_sentence_ids=[],
                                request=b"hello", attempt=1, model_id="synthetic-no-model")
        response = self.ledger.response(call_id=call["call_id"], raw_bytes=b"{}",
                                        encoding="utf-8", received_at="2026-09-29T00:00:00Z")
        self.ledger.parse(raw_response_id=response["raw_response_id"], parser_id="json",
                          parser_version="1", parser_config={}, attempt_ordinal=1,
                          parsed={"triples": []})
        with self.assertRaises(ValueError):
            self.ledger.parse(raw_response_id=response["raw_response_id"], parser_id="json",
                              parser_version="1", parser_config={"changed": True},
                              attempt_ordinal=1, parsed={"triples": []})
        with self.assertRaises(ValueError):
            RawLedger(Path(self.tmp.name), {**self.meta, "run_id": "synthetic-other"})


class AssemblyTests(unittest.TestCase):
    def test_fixture_inverse_and_wrong_bridge(self):
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        result = inverse_provenance(data)
        self.assertEqual(len(data["r5_export"]), len(result["r5_row_to_sources"]))
        self.assertEqual(5, audit_trace_layers(data)["raw_extractions"])
        self.assertEqual(2, check_fixture_p3(data)["accepted"])
        wrong = copy.deepcopy(data)
        wrong["r5_row_ledger"][0]["provenance_paths"][0]["source_row_id"] = "src:wrong"
        with self.assertRaises((KeyError, ValueError)):
            inverse_provenance(wrong)
        wrong_raw = copy.deepcopy(data)
        wrong_raw["raw_extractions"][0]["raw_predicate"] = "tampered"
        with self.assertRaisesRegex(ValueError, "raw extraction differs"):
            audit_trace_layers(wrong_raw)

    def test_existing_p2_prepare_is_read_only_valid(self):
        prepared = PROJECT / "work" / "p2_input_20260929" / "prepare_v1_2"
        if not prepared.exists():
            self.skipTest("existing P2 audited generation not available")
        result = validate_prepared(prepared)
        self.assertEqual(4132, result["source_rows"])
        self.assertEqual(4132, result["corp_observations"])

    def test_cli_rejects_wrong_real_sha_before_prepare(self):
        (PROJECT / "work").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PROJECT / "work") as tmp:
            source = Path(tmp) / "wrong.csv"
            source.write_text("行业,公司名称,新闻日期,新闻标题,新闻正文\n测试,甲,2026-09-29,题,正文\n",
                              encoding="utf-8")
            output = Path(tmp) / "output"
            result = subprocess.run(
                [PYTHON, str(ROOT / "run_pipeline.py"), "--p1-v1-2",
                 "--prepare-only", "--input", str(source), "--prior-generation",
                 str(PROJECT / "work" / "p2_input_20260929" /
                     "prepare_observation_event_anchor_final"), "--output-root", str(output)],
                capture_output=True, text=True, encoding="utf-8", errors="replace")
            self.assertNotEqual(0, result.returncode)
            self.assertIn("frozen authority CSV SHA256", result.stderr)
            self.assertFalse(output.exists())

    def test_cli_rejects_stripped_fixture_marker(self):
        (PROJECT / "work").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PROJECT / "work") as tmp:
            mutated = json.loads(FIXTURE.read_text(encoding="utf-8"))
            mutated["fixture_only"] = False
            source = Path(tmp) / "fixture_stripped.json"
            source.write_text(json.dumps(mutated, ensure_ascii=False), encoding="utf-8")
            output = Path(tmp) / "synthetic_output"
            result = subprocess.run(
                [PYTHON, str(ROOT / "run_pipeline.py"), "--p1-v1-2",
                 "--prepare-only", "--fixture-trace", str(source),
                 "--output-root", str(output)], capture_output=True, text=True,
                encoding="utf-8", errors="replace")
            self.assertNotEqual(0, result.returncode)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
