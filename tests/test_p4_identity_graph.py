"""P4 contract regressions; synthetic facts, no model calls or KB publication."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_global_graph import build_graph_v2  # noqa: E402
from concept_catalog import ReviewedPropertyCatalog  # noqa: E402
from disambiguation import generate_identity_candidates  # noqa: E402
from export_kge import export_v2  # noqa: E402
from graph_contract import company_slices, project_graph  # noqa: E402
from identity_ledger import (append_decision_event, canonical_id, materialize, mention_id,
                             migration_rows, seed_news_entity, write_migration_table,
                             stable_id)  # noqa: E402
from refine_output import write_jsonl  # noqa: E402


def mention(article: str, extraction: str, name: str, corp: str,
            ordinal: int = 0) -> dict:
    row = {"article_id": article, "raw_extraction_id": extraction,
           "endpoint_role": "head", "occurrence_ordinal": ordinal,
           "start": 0, "end": len(name), "surface": name,
           "source_anchor_status": "exact", "corp_id": corp,
           "corp_observation_id": "obs-" + corp, "parsed_type": "企业主体"}
    row["mention_id"] = mention_id(row)
    return row


def event(row: dict, did: str, *, scope: str, company_id: str | None,
          corp: str | None = None, key: str | None = None,
          supersedes: str | None = None, action: str | None = None,
          news_id: str | None = None) -> dict:
    after = {"scope": scope, "company_entity_id": company_id,
             "corp_id": corp, "external_identity_key": key,
             "news_entity_id": news_id}
    if action:
        after = {"action": action}
    return {"decision_id": did, "target_kind": "mention",
            "target_id": row["mention_id"], "stage": "company_identity",
            "before": {}, "after": after, "candidate_ids": [],
            "evidence_ids": ["ev-fixture"], "method": "human_review_fixture",
            "rule_id": "fixture", "kb_version": None, "reviewer": "fixture",
            "decided_at": "2026-09-29T00:00:00+08:00",
            "status": "active", "supersedes": supersedes,
            "reason_code": "fixture"}


class IdentityLedgerTests(unittest.TestCase):
    def test_source_anchor_id_and_candidates_never_merge(self):
        a = mention("art-1", "raw-1", "同名机构", "甲")
        b = mention("art-1", "raw-2", "同名机构", "甲")
        c = mention("art-2", "raw-3", "同名机构", "乙")
        self.assertEqual(a["mention_id"], mention_id({**a, "canonical_id": "old"}))
        self.assertNotEqual(a["mention_id"], b["mention_id"])
        candidates = generate_identity_candidates([a, b, c], stage="news_identity")
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["decision"], "pending")
        self.assertFalse(candidates[0]["merge_applied"])
        self.assertEqual(generate_identity_candidates([a, b, c], stage="company_identity",
                       corp_id="乙"), [])
        d = mention("art-3", "raw-4", "同名机构", "甲")
        cross_article = generate_identity_candidates([a, d], stage="company_identity",
                                                     corp_id="甲")
        self.assertEqual(len(cross_article), 1)
        self.assertFalse(cross_article[0]["merge_applied"])
        self.assertNotEqual(seed_news_entity(a), seed_news_entity(b))

    def test_reviewed_external_key_is_only_cross_company_join_and_split_is_reversible(self):
        a = mention("art-a", "raw-a", "深圳证券交易所", "依米康")
        b = mention("art-b", "raw-b", "深圳证券交易所", "精测电子")
        private_a, private_b = stable_id("companyent", "a"), stable_id("companyent", "b")
        without_key = materialize([a, b], [
            event(a, "private-1", scope="third_party", company_id=private_a),
            event(b, "private-2", scope="third_party", company_id=private_a)],
            run_id="fixture-private")
        self.assertNotEqual(without_key[0]["canonical_id"], without_key[1]["canonical_id"])
        key = "fixture:reviewed:szse"
        events = [event(a, "dec-1", scope="third_party", company_id=private_a, key=key),
                  event(b, "dec-2", scope="third_party", company_id=private_b, key=key)]
        current = materialize([a, b], events, run_id="fixture-external")
        self.assertEqual(current[0]["canonical_id"], current[1]["canonical_id"])
        self.assertTrue(all(row["corp_id"] is None for row in current))
        # Revocation never edits dec-2; a later split can use a distinct key.
        events.append(event(b, "dec-3", scope="unresolved", company_id=None,
                            supersedes="dec-2", action="revoke"))
        revoked = materialize([a, b], events, run_id="fixture-external")
        self.assertIsNone(revoked[1]["canonical_id"])
        events.append(event(b, "dec-4", scope="third_party", company_id=private_b,
                            key="fixture:reviewed:other", supersedes="dec-3"))
        split = materialize([a, b], events, run_id="fixture-external")
        self.assertNotEqual(split[0]["canonical_id"], split[1]["canonical_id"])
        table = migration_rows([{"legacy_canonical_id": "legacy-shared",
                                 "mention_id": a["mention_id"]},
                                {"legacy_canonical_id": "legacy-shared",
                                 "mention_id": b["mention_id"]}], split, run_id="fixture-split")
        self.assertEqual(table[0]["status"], "split")
        self.assertEqual(len(table[0]["new_canonical_ids"]), 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "migration.jsonl"
            write_migration_table(path, table)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["run_id"],
                             "fixture-split")
            with self.assertRaises(FileExistsError):
                write_migration_table(path, table)

    def test_same_name_and_subsidiary_do_not_inherit_target_identity(self):
        target = mention("art-x", "raw-1", "依米康", "依米康")
        subsidiary = mention("art-x", "raw-2", "依米康智能工程有限公司", "依米康")
        target_id = stable_id("companyent", "target")
        subsidiary_id = stable_id("companyent", "subsidiary")
        states = materialize([target, subsidiary], [
            event(target, "dec-target", scope="enterprise", company_id=target_id,
                  corp="依米康"),
            event(subsidiary, "dec-sub", scope="third_party", company_id=subsidiary_id)],
            run_id="fixture-subsidiary")
        self.assertNotEqual(states[0]["canonical_id"], states[1]["canonical_id"])
        self.assertEqual(states[1]["corp_id"], None)
        self.assertEqual(states[0]["scope"], "enterprise")
        with self.assertRaises(ValueError):
            materialize([target], [event(target, "bad", scope="enterprise",
                                         company_id=target_id, corp="另一公司")],
                        run_id="fixture-bad")

    def test_decision_file_appends_revocation_without_rewriting_history(self):
        row = mention("art-a", "raw-a", "未决机构", "甲")
        first = event(row, "dec-1", scope="third_party",
                      company_id=stable_id("companyent", "first"))
        revoke = event(row, "dec-2", scope="unresolved", company_id=None,
                       supersedes="dec-1", action="revoke")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "identity_events.jsonl"
            append_decision_event(path, first, [row])
            first_bytes = path.read_bytes()
            append_decision_event(path, revoke, [row])
            self.assertTrue(path.read_bytes().startswith(first_bytes))
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 2)
            with self.assertRaises(ValueError):
                append_decision_event(path, revoke, [row])

    def test_news_level_merge_and_revoke_are_separate_from_company_resolution(self):
        a = mention("art-one", "raw-a", "九联科技", "九联科技")
        b = mention("art-one", "raw-b", "广东九联科技股份有限公司", "九联科技")
        common = seed_news_entity(a)
        reviewed = event(b, "news-merge", scope="unresolved", company_id=None,
                         news_id=common)
        reviewed["stage"] = "news_identity"
        states = materialize([a, b], [reviewed], run_id="fixture-news")
        self.assertEqual(states[0]["news_entity_id"], states[1]["news_entity_id"])
        self.assertTrue(all(row["canonical_id"] is None for row in states))
        revoke = event(b, "news-revoke", scope="unresolved", company_id=None,
                       action="revoke", supersedes="news-merge")
        revoke["stage"] = "news_identity"
        undone = materialize([a, b], [reviewed, revoke], run_id="fixture-news")
        self.assertNotEqual(undone[0]["news_entity_id"], undone[1]["news_entity_id"])

    def test_corrected_c01_csv_is_candidate_evidence_only(self):
        path = ROOT.parents[1] / "reviews" / "C01_第三方ID迁移案例.csv"
        if not path.exists():
            self.skipTest("总控核正 C01 CSV 未挂载")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 21)
        by_name = {row["旧名称"]: row for row in rows if row["旧名称"]}
        self.assertEqual(by_name["广东九联科技股份有限公司"]["旧canonical_id"],
                         "e_57a8f1248553bf82c31964e41c3c78d3")
        for name in ("依米康科技集团", "光莆照明", "武汉小米总部", "通鼎集团",
                     "华为上海研究所"):
            self.assertIn("待决", by_name[name]["合并/拆分依据（含决策）"])
        self.assertIn("子公司", by_name["依米康智能工程有限公司"]["冲突类型"])
        self.assertNotEqual(by_name["依米康智能工程有限公司"]["旧canonical_id"],
                            by_name["依米康科技集团股份有限公司"]["旧canonical_id"])


class GraphContractTests(unittest.TestCase):
    def fixture(self):
        fixture = json.loads((ROOT / "contracts" / "fixtures" / "trace_minimal.json").read_text(encoding="utf-8"))
        observations = [{"mention_id": row["mention_id"], "article_id": row["article_id"],
                         "canonical_name": row["surface"], "type": row["parsed_type"],
                         "source_anchor_status": row["source_anchor_status"],
                         "corp_observation_id": fixture["source_rows"][0]["corp_observation_id"]}
                        for row in fixture["mentions"]]
        return fixture, observations

    def test_minimal_fixture_reconciles_accepted_only_and_null_properties(self):
        fixture, observations = self.fixture()
        approved = {fixture["fixture_predicate_kb"][0]["predicate_id"]}
        graph = project_graph(observations, fixture["identity_decisions"], fixture["facts"],
                              approved, run_id="fixture-run", fixture_only=True)
        self.assertEqual(graph["reconciliation"]["accepted_facts"], 1)
        self.assertEqual(graph["reconciliation"]["graph_edges"], 1)
        self.assertEqual(len(graph["nodes"]), 2)
        self.assertTrue(all(node["concept_id"] is None for node in graph["nodes"]))
        slices, report = company_slices(graph["nodes"], graph["edges"])
        self.assertEqual(report["enterprise_denominator_nodes"], 1)
        self.assertEqual(slices["fixture-corp"]["counts"],
                         {"denominator_nodes": 1, "connected_external_nodes": 1,
                          "slice_nodes": 2, "edges": 1})
        pending_facts = [{**fact, "status": "review"} for fact in fixture["facts"]]
        pending_graph = project_graph(observations, fixture["identity_decisions"],
                                      pending_facts, set(), run_id="fixture-pending",
                                      fixture_only=True)
        self.assertEqual(pending_graph["edges"], [])
        with self.assertRaisesRegex(ValueError, "重复"):
            project_graph(observations, fixture["identity_decisions"],
                          [fixture["facts"][0], fixture["facts"][0]], approved,
                          run_id="fixture-run", fixture_only=True)
        with self.assertRaisesRegex(ValueError, "谓词未审"):
            project_graph(observations, fixture["identity_decisions"], fixture["facts"],
                          {"OTHER"}, run_id="fixture-run", fixture_only=True)

    def test_c01_jiulian_five_edge_migration_and_r5(self):
        # C01 §1.1: five old edges from e_57a8... must point at reviewed
        # enterprise identity. Predicate is synthetic and fixture-approved.
        source = mention("art-jiulian", "raw-jiulian", "广东九联科技股份有限公司", "九联科技")
        company_id = stable_id("companyent", "jiulian-reviewed")
        head = materialize([source], [event(source, "dec-jiulian", scope="enterprise",
                                            company_id=company_id, corp="九联科技")],
                           run_id="fixture-jiulian")[0]
        tails = []
        tail_obs = []
        for i, name in enumerate(("智慧城市解决方案", "5G+8K商业显示屏", "边缘计算", "信创", "鸿蒙AI产业")):
            row = mention("art-jiulian", f"raw-tail-{i}", name, "九联科技", i)
            state = materialize([row], [event(row, f"dec-tail-{i}", scope="enterprise",
                                              company_id=stable_id("companyent", "tail", i),
                                              corp="九联科技")],
                                run_id="fixture-jiulian")[0]
            tails.append((row, state))
            tail_obs.append({"mention_id": row["mention_id"], "article_id": row["article_id"],
                             "canonical_name": name, "type": "技术",
                             "source_anchor_status": "exact"})
        facts = [{"fact_id": f"fact-{i}", "raw_triple_id": f"triple-{i}",
                  "article_id": "art-jiulian", "head_mention_id": source["mention_id"],
                  "tail_mention_id": row["mention_id"],
                  "head_canonical_id": head["canonical_id"],
                  "tail_canonical_id": state["canonical_id"],
                  "final_predicate_id": "pred-fixture-participates", "status": "accepted",
                  "evidence_ids": [f"ev-{i}"], "decision_ids": [f"fact-dec-{i}"],
                  "upper_class": "fixture-upper", "direction": "head_to_tail",
                  "modality": "actual"}
                 for i, (row, state) in enumerate(tails)]
        observations = [{"mention_id": source["mention_id"], "article_id": "art-jiulian",
                         "canonical_name": source["surface"], "type": "企业主体",
                         "source_anchor_status": "exact"}, *tail_obs]
        identities = [head, *(state for _, state in tails)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inp, out, r5 = root / "input", root / "graph", root / "r5"
            inp.mkdir()
            write_jsonl(inp / "entities.jsonl", observations)
            write_jsonl(inp / "identity_decisions.jsonl", identities)
            write_jsonl(inp / "facts.jsonl", facts)
            write_jsonl(inp / "predicate_kb.jsonl", [
                {"predicate_id": "pred-fixture-participates", "review_status": "fixture_approved"}])
            result = build_graph_v2(inp, out, run_id="fixture-jiulian", fixture_only=True)
            self.assertEqual(result["graph_edges"], 5)
            self.assertEqual(result["corp_slices"]["九联科技"]["edges"], 5)
            self.assertEqual(result["corp_slices"]["九联科技"]["denominator_nodes"], 6)
            exported = export_v2(out, r5)
            self.assertEqual(exported["r5_positive_edges"], 5)
            self.assertIsInstance(json.loads((r5 / "r5_export.json").read_text(encoding="utf-8")), list)
        table = migration_rows([{"legacy_canonical_id": "e_57a8f1248553bf82c31964e41c3c78d3",
                                 "mention_id": source["mention_id"]}], identities,
                               run_id="fixture-jiulian")
        self.assertEqual(table[0]["new_canonical_ids"], [head["canonical_id"]])

    def test_unapproved_properties_are_null_or_rejected(self):
        catalog = ReviewedPropertyCatalog.from_path(None)
        self.assertTrue(all(catalog.lookup("men:none")[key] is None for key in
                            ("concept_id", "specific_forms", "general_tech_domain",
                             "induced_tech_domain")))
        with self.assertRaises(ValueError):
            ReviewedPropertyCatalog([{"mention_id": "men:x", "review_status": "pending",
                                      "concept_id": "concept:fake"}])
        with self.assertRaises(ValueError):
            ReviewedPropertyCatalog([{"mention_id": "men:x", "review_status": "approved",
                                      "decision_id": "dec:x", "specific_forms": ["foo"]}])
        approved = ReviewedPropertyCatalog([{"mention_id": "men:x",
            "review_status": "approved", "decision_id": "dec:x",
            "concept_id": "concept:fixture", "concept_label": "测试概念",
            "concept_version": "fixture-v1", "specific_forms": ["具体形态"],
            "evidence_ids": ["ev:x"], "general_tech_domain": "测试通用域",
            "general_domain_version": "fixture-v1"}])
        self.assertEqual(approved.lookup("men:x")["specific_forms"], ["具体形态"])
        self.assertIsNone(approved.lookup("men:x")["induced_tech_domain"])


if __name__ == "__main__":
    unittest.main()
