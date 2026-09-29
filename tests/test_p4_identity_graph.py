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
from identity_ledger import (append_decision_event, append_external_identity_event,
                             canonical_id, materialize, materialize_external_registry, mention_id,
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
             "news_entity_id": news_id,
             "canonical_id": canonical_id(scope, company_id, corp, key, row.get("corp_id"))
             if scope != "unresolved" else None}
    if action:
        after = {"action": action, "canonical_id": None, "scope": None,
                 "corp_id": None, "external_identity_key": None}
    return {"decision_id": did, "target_kind": "mention",
            "target_id": row["mention_id"], "stage": "company_identity",
            "before": {}, "after": after, "candidate_ids": [],
            "evidence_ids": ["ev-fixture"], "method": "human_review_fixture",
            "rule_id": "fixture", "kb_version": None, "reviewer": "fixture",
            "decided_at": "2026-09-29T00:00:00+08:00",
            "status": "active", "supersedes": supersedes,
            "reason_code": "fixture"}


def registry_event(key: str, did: str, *, status: str = "approved",
                   supersedes: str | None = None) -> dict:
    return {"external_identity_key": key, "identity_kind": "organization",
            "legal_identifier": None, "missing_reason": "not_stated_in_fixture",
            "normalized_name": key, "evidence_ids": ["ev-fixture"],
            "decision_id": did, "review_status": status, "supersedes": supersedes,
            "version": "fixture-v1", "reviewer": "fixture",
            "decided_at": "2026-09-29T00:00:00+08:00"}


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
        registry = materialize_external_registry([registry_event(key, "reg-1"),
            registry_event("fixture:reviewed:other", "reg-2")])
        events = [event(a, "dec-1", scope="third_party", company_id=private_a, key=key),
                  event(b, "dec-2", scope="third_party", company_id=private_b, key=key)]
        current = materialize([a, b], events, run_id="fixture-external",
                              external_registry=registry)
        self.assertEqual(current[0]["canonical_id"], current[1]["canonical_id"])
        self.assertTrue(all(row["corp_id"] is None for row in current))
        # Revocation never edits dec-2; a later split can use a distinct key.
        events.append(event(b, "dec-3", scope="unresolved", company_id=None,
                            supersedes="dec-2", action="revoke"))
        revoked = materialize([a, b], events, run_id="fixture-external",
                              external_registry=registry)
        self.assertIsNone(revoked[1]["canonical_id"])
        events.append(event(b, "dec-4", scope="third_party", company_id=private_b,
                            key="fixture:reviewed:other", supersedes="dec-3"))
        split = materialize([a, b], events, run_id="fixture-external",
                            external_registry=registry)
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
        revoked_registry = materialize_external_registry([
            registry_event(key, "reg-1"), registry_event(key, "reg-3", status="revoked",
                                                      supersedes="reg-1")])
        with self.assertRaisesRegex(ValueError, "未在有效注册账批准"):
            materialize([a, b], events[:2], run_id="fixture-revoked-key",
                        external_registry=revoked_registry)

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
        case_path = ROOT.parents[1] / "reviews" / "C01_身份案例.csv"
        with case_path.open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 24)
        by_name = {row["旧名称"]: row for row in rows if row["旧名称"]}
        self.assertEqual(by_name["广东九联科技股份有限公司"]["旧canonical_id"],
                         "e_57a8f1248553bf82c31964e41c3c78d3")
        for name in ("依米康科技集团", "光莆照明", "武汉小米总部", "通鼎集团",
                     "华为上海研究所"):
            self.assertIn("待决", by_name[name]["合并/拆分依据（含决策）"])
        self.assertIn("子公司", by_name["依米康智能工程有限公司"]["冲突类型"])
        self.assertNotEqual(by_name["依米康智能工程有限公司"]["旧canonical_id"],
                            by_name["依米康科技集团股份有限公司"]["旧canonical_id"])
        unresolved = [mention("art-pending", f"raw-{i}", name, corp)
                      for i, (name, corp) in enumerate((
                          ("通鼎集团", "通鼎互联"), ("光莆照明", "光莆股份"),
                          ("依米康科技集团", "依米康")))]
        self.assertTrue(all(row["canonical_id"] is None for row in
                            materialize(unresolved, [], run_id="fixture-pending-identities")))

    def test_h03_h04_are_evidence_pools_not_registry_or_kb(self):
        reviews = ROOT.parents[1] / "reviews"
        h03 = reviews / "P6_H03_身份" / "H03_cases.csv"
        h04 = reviews / "P6_H04_concept" / "H04_cases.csv"
        if not h03.exists() or not h04.exists():
            self.skipTest("H03/H04 只读取证目录未挂载")
        with h03.open(encoding="utf-8-sig", newline="") as stream:
            identity_cases = list(csv.DictReader(stream))
        with h04.open(encoding="utf-8-sig", newline="") as stream:
            property_cases = list(csv.DictReader(stream))
        self.assertEqual(len(identity_cases), 11)
        self.assertEqual(len(property_cases), 29)
        self.assertEqual(sum(row["char_span"] != "—" for row in property_cases), 28)
        self.assertIn("待总控批准", next(row["review_status"] for row in identity_cases
                                      if row["case_id"] == "H03-02"))
        self.assertTrue(all(row["human_standard_still_needed"] for row in property_cases))
        source_csv = Path(r"D:\【博士】二年级\digital\01_data\0910新一代信息技术产业10个企业\V1_full_56_newIT.csv")
        if source_csv.exists():
            with source_csv.open(encoding="utf-8-sig", newline="") as stream:
                source_rows = list(csv.reader(stream))
            for case in property_cases:
                if case["char_span"] == "—":
                    continue
                start, end = map(int, case["char_span"].split(","))
                body = source_rows[int(case["source_row_id"]) - 1][4]
                self.assertEqual(body[start:end], case["original_evidence"], case["case_id"])
        # Neither source is in the approved assignment or registry schema.
        self.assertEqual(ReviewedPropertyCatalog.from_path(None).lookup("men:none")["concept_id"], None)

    def test_external_registry_append_revoke_and_no_formula_approval(self):
        key = "fixture:szse"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "external_identity_registry.jsonl"
            first = registry_event(key, "reg-a")
            append_external_identity_event(path, first)
            original = path.read_bytes()
            revoke = registry_event(key, "reg-b", status="revoked", supersedes="reg-a")
            append_external_identity_event(path, revoke)
            self.assertTrue(path.read_bytes().startswith(original))
            current = materialize_external_registry([
                json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()])
            self.assertEqual(current[key]["review_status"], "revoked")
            with self.assertRaises(ValueError):
                append_external_identity_event(path, registry_event(key, "reg-c"))
            with self.assertRaises(ValueError):
                materialize_external_registry([{"external_identity_key": "EXTERNAL::通鼎集团",
                                                "review_status": "candidate"}])


class GraphContractTests(unittest.TestCase):
    def two_article_case(self):
        rows = [mention(article, f"raw-{article}-{role}", name, "甲公司")
                for article in ("art-1", "art-2")
                for role, name in (("h", "甲公司"), ("t", "外部机构"))]
        company = stable_id("companyent", "target-company")
        external = stable_id("companyent", "external-private")
        events = [event(row, f"dec-{index}",
                        scope="enterprise" if index % 2 == 0 else "third_party",
                        company_id=company if index % 2 == 0 else external,
                        corp="甲公司" if index % 2 == 0 else None)
                  for index, row in enumerate(rows)]
        states = materialize(rows, events, run_id="fixture-two")
        observations = [{"mention_id": row["mention_id"], "article_id": row["article_id"],
                         "canonical_name": row["surface"], "type": "企业主体",
                         "source_anchor_status": "exact", "corp_observation_id": "obs-a"}
                        for row in rows]
        facts = [{"fact_id": f"fact-{i}", "raw_triple_id": f"triple-{i}",
                  "article_id": f"art-{i}", "corp_observation_id": "obs-a",
                  "source_row_ids": [f"src-{i}"],
                  "head_mention_id": rows[2 * (i - 1)]["mention_id"],
                  "tail_mention_id": rows[2 * (i - 1) + 1]["mention_id"],
                  "head_canonical_id": states[2 * (i - 1)]["canonical_id"],
                  "tail_canonical_id": states[2 * (i - 1) + 1]["canonical_id"],
                  "final_predicate_id": "pred:fixture", "upper_class": "fixture-upper",
                  "direction": "head_to_tail", "value": i * 10, "unit": "单位",
                  "modality": "actual", "evidence_ids": [f"ev-{i}"],
                  "decision_ids": [f"fact-dec-{i}"], "status": "accepted"}
                 for i in (1, 2)]
        return observations, states, facts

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
        artificial = [{**fixture["facts"][0], "final_predicate_id": "has_form"}]
        with self.assertRaisesRegex(ValueError, "谓词未审"):
            project_graph(observations, fixture["identity_decisions"], artificial,
                          {"has_form"}, run_id="fixture-no-hub", fixture_only=True)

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
        approved = ReviewedPropertyCatalog([{"mention_id": "men:x", "article_id": "art:x",
            "review_status": "approved", "decision_id": "dec:x",
            "concept_id": "concept:fixture", "concept_label": "测试概念",
            "concept_version": "fixture-v1", "specific_forms": ["具体形态"],
            "specific_forms_version": "fixture-v1",
            "evidence_ids": ["ev:x"], "general_tech_domain": "测试通用域",
            "general_domain_version": "fixture-v1"}])
        self.assertEqual(approved.lookup("men:x")["specific_forms"], ["具体形态"])
        self.assertIsNone(approved.lookup("men:x")["induced_tech_domain"])

    def test_duplicate_triple_row_ledger_and_fact_revocation(self):
        observations, states, facts = self.two_article_case()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inp = root / "input"
            inp.mkdir()
            write_jsonl(inp / "entities.jsonl", observations)
            write_jsonl(inp / "identity_decisions.jsonl", states)
            write_jsonl(inp / "facts.jsonl", facts)
            write_jsonl(inp / "predicate_kb.jsonl", [
                {"predicate_id": "pred:fixture", "review_status": "fixture_approved"}])
            first = build_graph_v2(inp, root / "graph-1", run_id="fixture-two", fixture_only=True)
            self.assertEqual(first["graph_edges"], 2)
            edges = [json.loads(line) for line in (root / "graph-1" / "graph_edges.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len({edge["canonical_fact_key"] for edge in edges}), 2)
            self.assertEqual(len({edge["split_group_key"] for edge in edges}), 1)
            export_v2(root / "graph-1", root / "r5-1")
            rows = [json.loads(line) for line in (root / "r5-1" / "r5_row_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["row_index"], 0)
            self.assertEqual(rows[0]["fact_ids"], ["fact-1", "fact-2"])
            self.assertEqual(rows[0]["article_ids"], ["art-1", "art-2"])
            first_events = [{"decision_id": f"fact-dec-{i}", "target_kind": "fact",
                             "target_id": f"fact-{i}", "stage": "fact_status",
                             "after": {"status": "accepted"}, "supersedes": None,
                             "reviewer": "fixture", "decided_at": "2026-09-29T00:00:00+08:00",
                             "status": "active"} for i in (1, 2)]
            revoke = {"decision_id": "fact-revoke-2", "target_kind": "fact",
                      "target_id": "fact-2", "stage": "fact_status",
                      "after": {"action": "revoke"}, "supersedes": "fact-dec-2",
                      "reviewer": "fixture", "decided_at": "2026-09-29T01:00:00+08:00",
                      "status": "active"}
            write_jsonl(inp / "decision_events.jsonl", [*first_events, revoke])
            second = build_graph_v2(inp, root / "graph-2", run_id="fixture-two", fixture_only=True)
            self.assertEqual(second["revoked_or_downgraded_facts"], 1)
            self.assertEqual(second["graph_edges"], 1)
            export_v2(root / "graph-2", root / "r5-2")
            remaining = json.loads((root / "r5-2" / "r5_row_ledger.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(remaining["fact_ids"], ["fact-1"])

    def test_cross_company_repost_preserves_observations_without_slice_leak(self):
        observations, states, facts = self.two_article_case()
        first = facts[0]
        repost = {**first, "fact_id": "fact-repost", "raw_triple_id": "triple-repost",
                  "corp_observation_id": "obs-b", "source_row_ids": ["src-b"],
                  "evidence_ids": ["ev-repost"], "decision_ids": ["fact-dec-repost"]}
        graph = project_graph(observations, states, [first, repost], {"pred:fixture"},
                              run_id="fixture-repost", fixture_only=True)
        self.assertEqual(len(graph["edges"]), 1)
        self.assertEqual(graph["edges"][0]["corp_observation_ids"], ["obs-a", "obs-b"])
        self.assertEqual(graph["edges"][0]["source_row_ids"], ["src-1", "src-b"])
        slices, report = company_slices(graph["nodes"], graph["edges"])
        self.assertEqual(report["enterprise_denominator_nodes"], 1)
        self.assertEqual(slices["甲公司"]["counts"]["edges"], 1)
        self.assertNotIn("乙公司", slices)

    def test_two_articles_keep_distinct_approved_forms_and_conflict_closed(self):
        observations, states, _ = self.two_article_case()
        tech_rows = [observations[1], observations[3]]
        tech_states = [states[1], states[3]]
        for i, row in enumerate(tech_rows):
            row["type"] = "技术"
            row["property_assertions"] = [{"mention_id": row["mention_id"],
                "article_id": row["article_id"], "property_name": "specific_forms",
                "value": [f"具体形态{i + 1}"], "version": "fixture-v1",
                "evidence_ids": [f"ev-form-{i}"], "decision_id": f"dec-form-{i}",
                "review_status": "approved"}]
        graph = project_graph(tech_rows, tech_states, [], set(),
                              run_id="fixture-forms", fixture_only=True)
        node = graph["nodes"][0]
        self.assertEqual(node["specific_forms"], ["具体形态1", "具体形态2"])
        self.assertEqual(len(node["property_assertions"]), 2)
        self.assertIsNone(node["general_tech_domain"])
        for i, row in enumerate(tech_rows):
            row["property_assertions"].append({"mention_id": row["mention_id"],
                "article_id": row["article_id"], "property_name": "concept_label",
                "value": f"不同概念{i}", "version": "fixture-v1",
                "evidence_ids": [f"ev-concept-{i}"], "decision_id": f"dec-concept-{i}",
                "review_status": "approved"})
        with self.assertRaisesRegex(ValueError, "属性冲突"):
            project_graph(tech_rows, tech_states, [], set(),
                          run_id="fixture-conflict", fixture_only=True)

    def test_formal_graph_replays_identity_and_registry_before_acceptance(self):
        head = mention("art-formal", "raw-h", "甲公司", "甲公司")
        tail = mention("art-formal", "raw-t", "外部机构", "甲公司")
        key = "fixture:reviewed:external"
        registry = [registry_event(key, "reg-formal")]
        events = [event(head, "id-head", scope="enterprise",
                        company_id=stable_id("companyent", "formal-head"), corp="甲公司"),
                  event(tail, "id-tail", scope="third_party",
                        company_id=stable_id("companyent", "formal-tail"), key=key)]
        identities = materialize([head, tail], events, run_id="identity-formal",
                                 external_registry=materialize_external_registry(registry))
        observations = [{"mention_id": row["mention_id"], "article_id": row["article_id"],
                         "canonical_name": row["surface"], "type": "企业主体",
                         "source_anchor_status": "exact", "run_id": "entity-formal",
                         "contract_version": "P1-v1.1"} for row in (head, tail)]
        fact = {"fact_id": "fact-formal", "raw_triple_id": "triple-formal",
                "article_id": "art-formal", "corp_observation_id": "obs-formal",
                "modality": "actual", "head_mention_id": head["mention_id"],
                "tail_mention_id": tail["mention_id"],
                "head_canonical_id": identities[0]["canonical_id"],
                "tail_canonical_id": identities[1]["canonical_id"],
                "final_predicate_id": "pred:fixture", "upper_class": "fixture-upper",
                "direction": "head_to_tail", "status": "accepted",
                "evidence_ids": ["ev-formal"], "decision_ids": ["fact-approve"],
                "run_id": "fact-formal", "contract_version": "P1-v1.1"}
        fact_event = {"decision_id": "fact-approve", "target_kind": "fact",
                      "target_id": "fact-formal", "stage": "fact_status",
                      "after": {"status": "accepted"}, "supersedes": None,
                      "reviewer": "fixture", "decided_at": "2026-09-29T00:00:00+08:00",
                      "status": "active"}
        with tempfile.TemporaryDirectory() as folder:
            inp = Path(folder) / "input"
            inp.mkdir()
            for name, rows in (("entities", observations), ("mentions", [head, tail]),
                               ("identity_events", events),
                               ("external_identity_registry", registry),
                               ("identity_decisions", identities), ("facts", [fact]),
                               ("decision_events", [fact_event]),
                               ("predicate_kb", [{"predicate_id": "pred:fixture",
                                                  "canonical_name": "合成关系",
                                                  "definition": "合成测试关系",
                                                  "upper_class": "fixture-upper",
                                                  "allowed_head_types": ["企业主体"],
                                                  "allowed_tail_types": ["企业主体"],
                                                  "direction": "head_to_tail",
                                                  "positive_examples": ["fixture positive"],
                                                  "negative_examples": ["fixture negative"],
                                                  "allowed_expressions": ["合成关系"],
                                                  "exclusion_context": ["未发生"],
                                                  "modality_policy": "actual_only",
                                                  "industry_scope": "fixture",
                                                  "version": "fixture-v1",
                                                  "decision_id": "pred-dec-fixture",
                                                  "review_status": "approved"}])):
                write_jsonl(inp / f"{name}.jsonl", rows)
            self.assertEqual(build_graph_v2(inp, Path(folder) / "graph",
                                            run_id="graph-formal")["graph_edges"], 1)
            changed = [{**identities[0], "canonical_id": "ent:stale"}, identities[1]]
            write_jsonl(inp / "identity_decisions.jsonl", changed)
            with self.assertRaisesRegex(ValueError, "重放不一致"):
                build_graph_v2(inp, Path(folder) / "stale", run_id="graph-stale")
            write_jsonl(inp / "identity_decisions.jsonl", identities)
            write_jsonl(inp / "external_identity_registry.jsonl", [
                registry[0], registry_event(key, "reg-revoked", status="revoked",
                                            supersedes="reg-formal")])
            with self.assertRaisesRegex(ValueError, "未在有效注册账批准"):
                build_graph_v2(inp, Path(folder) / "revoked-key", run_id="graph-revoked")


if __name__ == "__main__":
    unittest.main()
