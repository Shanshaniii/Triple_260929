"""Regression checks for fail-closed auditing, resume accounting, and graph export."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extract_batch import ExtractStats, _seed_stats_for_resume
from run_pipeline import run_company
from verify_graph_export import verify


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


class ReleaseGateTests(unittest.TestCase):
    def test_hard_audit_failure_stops_graph_and_kge(self):
        for audit_status, make_report, expected in [
            ("FAIL", True, "FAIL"),
            ("PASS", False, "AUDIT_MISSING"),
        ]:
            with self.subTest(audit_status=audit_status, make_report=make_report):
                with tempfile.TemporaryDirectory() as folder:
                    root = Path(folder)
                    called = []

                    def fake_step(name, script, arguments, work_dir):
                        called.append(name)
                        if name == "strict_audit" and make_report:
                            report_path = Path(arguments[arguments.index("--report-json") + 1])
                            report_path.parent.mkdir(parents=True, exist_ok=True)
                            report_path.write_text(json.dumps({"status": audit_status}),
                                                   encoding="utf-8")
                        return {"name": name, "returncode": 1 if name == "strict_audit" else 0,
                                "stdout_log": "", "stderr_log": ""}

                    with patch("run_pipeline.run_step", side_effect=fake_step):
                        result = run_company(root / "甲公司.csv", root / "out",
                                             root / "config.yaml", None, None, False)
                    self.assertEqual(result["status"], expected)
                    self.assertNotIn("graph", called)
                    self.assertNotIn("kge_export", called)

    def test_review_required_can_export_but_is_not_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            called = []

            def fake_step(name, script, arguments, work_dir):
                called.append(name)
                if name == "strict_audit":
                    report_path = Path(arguments[arguments.index("--report-json") + 1])
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    report_path.write_text('{"status":"REVIEW_REQUIRED"}', encoding="utf-8")
                if name == "graph_contract":
                    report_path = Path(arguments[arguments.index("--report") + 1])
                    report_path.write_text('{"status":"PASS","issues":[]}', encoding="utf-8")
                return {"name": name, "returncode": 2 if name == "strict_audit" else 0,
                        "stdout_log": "", "stderr_log": ""}

            with patch("run_pipeline.run_step", side_effect=fake_step):
                result = run_company(root / "甲公司.csv", root / "out",
                                     root / "config.yaml", None, None, False)
            self.assertEqual(result["status"], "REVIEW_REQUIRED")
            self.assertIn("graph_contract", called)

    def test_resume_recounts_calls_without_stats_json(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "checkpoint").mkdir()
            (out / "checkpoint" / "done_news_ids.txt").write_text("甲公司_0001\n", encoding="utf-8")
            write_jsonl(out / "llm_request_journal.jsonl", [
                {"event": "start", "call_id": "a", "news_id": "甲公司_0001"},
                {"event": "finish", "call_id": "a", "elapsed_sec": 3.5},
                {"event": "start", "call_id": "b", "news_id": "甲公司_0002"},
            ])
            stats = ExtractStats()
            _seed_stats_for_resume(str(out), stats)
            self.assertEqual(stats.n_llm_calls, 2)
            self.assertEqual(stats.llm_seconds, 3.5)
            self.assertEqual(stats.llm_seconds_incomplete_attempts, 1)
            self.assertEqual(stats.resume_runs, 1)

    def test_graph_contract_compares_distinct_ids_and_catches_missing_node(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            validated, graph, kge = root / "validated", root / "graph", root / "kge"
            write_jsonl(validated / "entities.jsonl", [
                {"canonical_id": "a"}, {"canonical_id": "a"}, {"canonical_id": "b"},
            ])
            write_jsonl(validated / "edges.jsonl", [])
            write_jsonl(graph / "nodes.jsonl", [{"entity_id": "a"}, {"entity_id": "b"}])
            write_jsonl(graph / "graph_edges.jsonl", [])
            write_jsonl(graph / "graph_mentions.jsonl", [{"entity_id": "a"}])
            write_jsonl(graph / "node_text.jsonl", [{"entity_id": "a"}, {"entity_id": "b"}])
            write_jsonl(kge / "entity_vocabulary.jsonl", [{"id": "a"}, {"id": "b"}])
            write_jsonl(kge / "triples.jsonl", [])
            write_jsonl(kge / "triples_provenance.jsonl", [])
            self.assertEqual(verify(validated, graph, kge)["status"], "PASS")
            write_jsonl(kge / "entity_vocabulary.jsonl", [{"id": "a"}])
            self.assertIn("graph_to_kge_vocabulary_mismatch",
                          verify(validated, graph, kge)["issues"])


if __name__ == "__main__":
    unittest.main()
