"""Regression cases based on failures seen in the JinGuan archived sample."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_context import build_context_for_entities  # noqa: E402
from extract_batch import (_replay_pending, ensure_full_sentence,
                           extract_one_company, read_company_csv)  # noqa: E402
from normalize_pred import lookup_bucket  # noqa: E402
from quality_rules import edge_grounding_reasons, md5_id  # noqa: E402
from refine_output import refine, read_jsonl  # noqa: E402
from strict_audit import run_audit as strict_run_audit  # noqa: E402
from build_global_graph import build_graph  # noqa: E402


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")


class QualityRepairTests(unittest.TestCase):
    def test_pending_replay_replaces_partial_article_without_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            ckpt = out / "checkpoint"
            pending = ckpt / "pending"
            pending.mkdir(parents=True)
            first = {"news_id": "甲公司_0001", "canonical_name": "甲公司"}
            second = {"news_id": "甲公司_0001", "canonical_name": "系统"}
            edge = {"news_id": "甲公司_0001", "subject_name": "甲公司", "object_name": "系统"}
            write_jsonl(out / "entities.jsonl", [first])  # crash after first append
            (pending / "甲公司_0001.json").write_text(json.dumps({
                "news_id": "甲公司_0001", "entities": [first, second], "edges": [edge], "dropped": []
            }, ensure_ascii=False), encoding="utf-8")
            _replay_pending(str(out), str(ckpt), set(), {"甲公司_0001"})
            self.assertEqual(read_jsonl(out / "entities.jsonl"), [first, second])
            self.assertEqual(read_jsonl(out / "edges.jsonl"), [edge])
            self.assertFalse((pending / "甲公司_0001.json").exists())

    def test_extraction_calls_llm_once_per_unique_article(self):
        class CountingClient:
            def __init__(self):
                self.calls = 0

            def generate(self, prompt, **kwargs):
                self.calls += 1
                return json.dumps({"entities": [{"mention_name": "甲公司", "type": "企业主体",
                                                  "evidence_full_sent": "甲公司部署系统。"}],
                                   "edges": []}, ensure_ascii=False)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "甲公司.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["行业", "公司名称", "新闻日期", "新闻标题", "新闻正文", "新闻链接"])
                writer.writeheader()
                for link, body in [("https://example.org/a", "甲公司部署系统。"),
                                   ("https://example.org/a", "甲公司部署系统。"),
                                   ("https://example.org/b", "甲公司部署系统。其他消息。")]:
                    writer.writerow({"行业": "制造", "公司名称": "甲公司", "新闻正文": body,
                                     "新闻链接": link})
            client = CountingClient()
            stats = extract_one_company(str(path), str(root / "run"), client=client)
            self.assertEqual(client.calls, 2)
            self.assertEqual(stats.n_duplicate, 1)
            self.assertEqual(stats.n_entities, 2)
            self.assertEqual(len(read_jsonl(root / "run" / "entities.jsonl")), 2)
            raw_models = read_jsonl(root / "run" / "model_outputs.jsonl")
            self.assertEqual(len(raw_models), 2)
            self.assertEqual(raw_models[0]["output"]["entities"][0]["mention_name"], "甲公司")

    def test_duplicate_rows_and_article_versions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "甲公司.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["行业", "公司名称", "新闻日期", "新闻标题", "新闻正文", "新闻链接"])
                writer.writeheader()
                for body, link in [("甲公司部署系统。", "https://example.org/a?utm_source=x"),
                                   ("甲公司部署系统。", "https://example.org/republished"),
                                   ("甲公司部署新系统。", "https://example.org/a?utm_source=x")]:
                    writer.writerow({"行业": "制造", "公司名称": "甲公司", "新闻正文": body,
                                     "新闻链接": link})
            rows = read_company_csv(str(path))
            self.assertEqual(rows[1].duplicate_of, rows[0].news_id)
            self.assertEqual(rows[2].duplicate_of, "")
            self.assertNotEqual(rows[0].article_id, rows[2].article_id)

    def test_evidence_must_be_literal_source_text(self):
        body = "甲公司部署系统。\n该系统改善调度。"
        self.assertEqual(ensure_full_sentence("甲公司部署", body), "甲公司部署系统。")
        self.assertEqual(ensure_full_sentence("乙公司部署系统。", body), "")

    def test_context_does_not_cross_paragraph(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            entity = {"canonical_id": "e1", "news_id": "甲公司_0001", "company": "甲公司",
                      "evidence_full_sent": "甲公司部署系统。", "is_auto": False}
            write_jsonl(root / "entities.jsonl", [entity])
            result = build_context_for_entities(str(root / "entities.jsonl"),
                                                {"甲公司_0001": "上一段句子。\n甲公司部署系统。下一句说明。"},
                                                str(root / "context.jsonl"))
            context = read_jsonl(root / "context.jsonl")[0]
            self.assertEqual(context["s_minus1"], "")
            self.assertEqual(context["s_plus1"], "下一句说明。")
            self.assertEqual(result["n_s0_not_found"], 0)

    def test_predicate_substring_is_not_an_automatic_mapping(self):
        self.assertEqual(lookup_bucket("推出新产品", {"推出": "发布"}), ("OTHER", False))

    def test_unstated_subject_is_reviewed(self):
        edge = {"subject_name": "甲公司", "object_name": "乙公司", "pred_raw": "推出",
                "evidence_full_sent": "乙公司推出充电站。"}
        self.assertIn("subject_not_in_evidence_coreference_unresolved",
                      edge_grounding_reasons(edge, "乙公司推出充电站。"))

    def test_refine_keeps_raw_and_quarantines_wrong_direction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, dst = root / "raw", root / "accepted"
            src.mkdir()
            csv_path = root / "甲公司.csv"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["公司名称", "新闻正文", "新闻链接"])
                writer.writeheader()
                writer.writerow({"公司名称": "甲公司", "新闻正文": "乙公司推出充电站。甲公司采用人工智能。",
                                 "新闻链接": "https://example.org/a"})
            entities = [
                {"canonical_id": "old_a", "canonical_name": "甲公司", "mention_name": "甲公司", "type": "企业主体",
                 "news_id": "甲公司_0001", "evidence_full_sent": "甲公司采用人工智能。"},
                {"canonical_id": "old_b", "canonical_name": "乙公司", "mention_name": "乙公司", "type": "企业主体",
                 "news_id": "甲公司_0001", "evidence_full_sent": "乙公司推出充电站。"},
                {"canonical_id": "old_c", "canonical_name": "充电站", "mention_name": "充电站", "type": "产品",
                 "news_id": "甲公司_0001", "evidence_full_sent": "乙公司推出充电站。"},
            ]
            edges = [
                {"subject_canonical_id": "old_a", "subject_name": "甲公司", "subject_type": "企业主体",
                 "object_canonical_id": "old_b", "object_name": "乙公司", "object_type": "企业主体",
                 "pred_raw": "推出", "predicate": "OTHER", "news_id": "甲公司_0001",
                 "evidence_full_sent": "乙公司推出充电站。"},
                {"subject_canonical_id": "old_b", "subject_name": "乙公司", "subject_type": "企业主体",
                 "object_canonical_id": "old_c", "object_name": "充电站", "object_type": "产品",
                 "pred_raw": "推出", "predicate": "OTHER", "news_id": "甲公司_0001",
                 "evidence_full_sent": "乙公司推出充电站。"},
            ]
            write_jsonl(src / "entities.jsonl", entities)
            write_jsonl(src / "edges.jsonl", edges)
            concepts = root / "concepts.json"
            concepts.write_text('{"人工智能":{"aliases":["AI"],"domain":"人工智能与机器学习"}}', encoding="utf-8")
            affiliates = root / "affiliates.json"
            affiliates.write_text('{}', encoding="utf-8")
            result = refine(src, csv_path, dst, concepts, affiliates)
            self.assertEqual(result["accepted_edges"], 1)
            self.assertEqual(result["review_edges"], 1)
            accepted = read_jsonl(dst / "entities.jsonl")
            third_party = next(x for x in accepted if x["canonical_name"] == "乙公司")
            self.assertIsNone(third_party["corp_id"])
            self.assertEqual(third_party["canonical_id"],
                             "e_" + md5_id("EXTERNAL::甲公司::乙公司"))
            self.assertEqual(read_jsonl(src / "edges.jsonl"), edges)
            build_context_for_entities(str(dst / "entities.jsonl"),
                                       {"甲公司_0001": "乙公司推出充电站。甲公司采用人工智能。"},
                                       str(dst / "context_window.jsonl"))
            report = strict_run_audit(dst, csv_path)
            self.assertEqual(report["status"], "REVIEW_REQUIRED")
            graph = build_graph(dst, root / "graph")
            self.assertEqual(graph["external_nodes"], 1)
            self.assertEqual(graph["corp_slices"]["甲公司"]["edges"], 0)


if __name__ == "__main__":
    unittest.main()
