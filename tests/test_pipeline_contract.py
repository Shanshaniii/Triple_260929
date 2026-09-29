from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from concept_catalog import ConceptCatalog
from company_aliases import aliases_for, canonical_company_name
from disambiguation import generate_candidates
from export_kge import export
from extract_batch import chunk_body, read_company_csv
from normalize_pred import normalize_edge_design
from prepare_input import prepare
from quality_rules import relation_modality_reasons
from refine_output import csv_index, write_jsonl


class PipelineContractTests(unittest.TestCase):
    def test_preparation_deduplicates_before_sharding_and_preserves_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "甲公司.csv"
            with src.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "行业", "公司名称", "新闻日期", "新闻标题", "新闻正文", "新闻链接"])
                writer.writeheader()
                for url, body in [("https://a.cn/1", "甲公司采用人工智能。"),
                                  ("https://b.cn/2", "甲公司采用人工智能。"),
                                  ("https://a.cn/3", "甲公司部署云计算。")]:
                    writer.writerow({"行业": "行业甲", "公司名称": "甲公司", "新闻日期": "2026-01-01",
                                     "新闻标题": "标题", "新闻正文": body, "新闻链接": url})
            report = prepare([src], root / "prepared")
            self.assertEqual((report["unique_articles"], report["duplicate_rows"]), (2, 1))
            rows = read_company_csv(str(root / "prepared" / "甲公司.csv"))
            self.assertEqual([row.news_id for row in rows], ["甲公司_0001", "甲公司_0003"])
            self.assertEqual(len({row.article_id for row in rows}), 2)
            source, duplicate, exposure = csv_index(root / "prepared" / "甲公司.csv")
            self.assertFalse(duplicate)
            self.assertEqual(set(source), {"甲公司_0001", "甲公司_0003"})
            self.assertEqual(exposure["unique_articles"], 2)

    def test_long_article_chunking_keeps_every_sentence(self):
        sentences = [f"甲公司采用第{i}项技术。" for i in range(180)]
        body = "".join(sentences)
        chunks = chunk_body(body, 500)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), body)

    def test_predicate_keeps_fine_class_and_marks_unlicensed_span(self):
        base = {"subject_name": "甲公司", "object_name": "人工智能",
                "evidence_full_sent": "甲公司采用人工智能。", "pred_raw": "采用",
                "predicate": "采用"}
        good = normalize_edge_design(base, {})
        self.assertEqual((good["predicate"], good["predicate_class"]),
                         ("采用", "技术应用"))
        self.assertFalse(good["predicate_pending"])
        bad = normalize_edge_design({**base, "pred_raw": "甲公司采用人工智能"}, {})
        self.assertTrue(bad["predicate_pending"])
        self.assertEqual(bad["predicate_norm_status"], "raw_span_suspicious")
        recovered = normalize_edge_design({**base, "pred_raw": "甲公司...采用"}, {})
        self.assertEqual(recovered["pred_raw"], "采用")
        self.assertEqual(recovered["pred_raw_model"], "甲公司...采用")
        self.assertFalse(recovered["predicate_pending"])
        misleading = normalize_edge_design({
            **base, "evidence_full_sent": "甲公司深耕人工智能。",
            "pred_raw": "深耕", "predicate": "应用"}, {})
        self.assertTrue(misleading["predicate_pending"])
        self.assertEqual(misleading["predicate_norm_status"], "semantic_mapping_unlicensed")
        list_number = normalize_edge_design({
            **base, "evidence_full_sent": "1、甲公司采用人工智能。",
            "pred_raw": "1、", "predicate": "拥有"}, {})
        self.assertTrue(list_number["predicate_pending"])

    def test_concept_is_exact_typed_and_industry_extensible(self):
        catalog = ConceptCatalog({
            "schema_version": 1,
            "shared": {"人工智能": {"aliases": ["AI"], "entity_types": ["技术"],
                                   "broad_label": "数智技术"}},
            "industries": {"新材料产业": {
                "高分子材料": {"aliases": ["聚合物材料"], "entity_types": ["技术"],
                          "broad_label": "材料技术"}}},
        })
        self.assertEqual(catalog.lookup("AI", "技术")["concept_label"], "人工智能")
        self.assertIsNone(catalog.lookup("AI", "产品"))
        self.assertIsNone(catalog.lookup("智能控制", "技术"))
        self.assertIsNone(catalog.lookup("聚合物材料", "技术", "新能源产业"))
        self.assertEqual(catalog.lookup("聚合物材料", "技术", "新材料产业")["concept_label"],
                         "高分子材料")

    def test_curated_company_alias_does_not_change_unrelated_entities(self):
        aliases = aliases_for("光莆股份")
        self.assertEqual(
            canonical_company_name("光莆", "企业主体", "光莆股份", aliases),
            "光莆股份")
        self.assertEqual(
            canonical_company_name("光莆", "产品", "光莆股份", aliases),
            "光莆")
        self.assertEqual(
            canonical_company_name("光莆", "企业主体", "另一公司", ()),
            "光莆")

    def test_kge_export_keeps_isolated_nodes_and_edge_lineage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            graph, out = root / "graph", root / "out"
            graph.mkdir()
            write_jsonl(graph / "nodes.jsonl", [
                {"entity_id": "a", "canonical_name": "甲", "entity_type": "企业主体"},
                {"entity_id": "b", "canonical_name": "乙", "entity_type": "技术"},
                {"entity_id": "c", "canonical_name": "丙", "entity_type": "技术"},
            ])
            write_jsonl(graph / "graph_edges.jsonl", [
                {"head_id": "a", "tail_id": "b", "predicate": "采用",
                 "article_id": "x", "evidence": "甲采用乙。"},
                {"head_id": "a", "tail_id": "b", "predicate": "采用",
                 "article_id": "y", "evidence": "甲继续采用乙。"},
            ])
            report = export(graph, out)
            self.assertEqual(report["node_loss"], 0)
            self.assertEqual(report["isolated_nodes_retained"], 1)
            self.assertEqual(report["repeated_fact_evidence"], 1)
            row = json.loads((out / "triples_provenance.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["evidence_count"], 2)

    def test_disambiguation_recall_never_merges_or_crosses_company_and_type(self):
        entities = [
            {"canonical_id": "a", "corp_id": "甲公司", "type": "技术",
             "canonical_name": "人工智能", "evidence_full_sent": "甲公司采用人工智能。"},
            {"canonical_id": "b", "corp_id": "甲公司", "type": "技术",
             "canonical_name": "机器智能", "evidence_full_sent": "甲公司使用机器智能。"},
            {"canonical_id": "c", "corp_id": "乙公司", "type": "技术",
             "canonical_name": "机器智能"},
            {"canonical_id": "d", "corp_id": "甲公司", "type": "产品",
             "canonical_name": "机器智能"},
        ]
        pairs = generate_candidates(entities, {"a": [1.0, 0.0],
                                                "b": [0.95, 0.05]}, tau_c=0.8)
        self.assertEqual(len(pairs), 1)
        self.assertEqual({pairs[0]["left_id"], pairs[0]["right_id"]}, {"a", "b"})
        self.assertFalse(pairs[0]["merge_applied"])

    def test_planned_and_negated_actions_do_not_become_positive_edges(self):
        self.assertEqual(
            relation_modality_reasons("联合开发", "甲公司与乙公司计划联合开发芯片。"),
            ["planned_relation_not_realized"])
        self.assertEqual(
            relation_modality_reasons("部署", "甲公司尚未部署该系统。"),
            ["negated_relation"])
        self.assertEqual(relation_modality_reasons("部署", "甲公司已部署该系统。"), [])


if __name__ == "__main__":
    unittest.main()
