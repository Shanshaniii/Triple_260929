"""Contract-level P4 checks against the frozen P1-v1.2 synthetic trace."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from build_global_graph import build_graph_v1_2
from contracts.v1_2_identity import (CONTRACT, VERSION, append_decision_event,
                                     canonical_fact_key, stable_id)
from export_kge import export_v1_2
from graph_contract_v1_2 import project_graph_v1_2
from identity_ledger_v1_2 import (canonical_id_v1_2, company_entity_id_v1_2,
                                  append_event_file_v1_2, mention_id_v1_2,
                                  migration_rows_v1_2,
                                  replay_events_v1_2)
from refine_output import write_jsonl

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
TRACE = ROOT / "contracts" / "fixtures" / "trace_v1_2.json"


def fixture() -> dict:
    return json.loads(TRACE.read_text(encoding="utf-8"))


def append_review(data: dict, target_kind: str, target_id: str, stage: str,
                  after: dict, *, origin_ref: str) -> dict:
    template = data["decision_events"][-1]
    generated = {"ledger_seq", "target_seq", "supersedes", "before", "decision_id",
                 "source_event_key", "request_fingerprint"}
    request = {key: copy.deepcopy(value) for key, value in template.items()
               if key not in generated}
    request.update({"target_kind": target_kind, "target_id": target_id,
                    "stage": stage, "after": after, "request_value": after,
                    "origin_ref": origin_ref, "origin_kind": "synthetic_p4_review",
                    "origin_action_ordinal": 1, "step": "p4_v1_2_test",
                    "candidate_ids": [], "evidence_ids": [],
                    "decided_at": "2026-09-29T00:00:00Z"})
    event = append_decision_event(data["decision_events"], request)
    data["decision_cutoff_seq"] = len(data["decision_events"])
    return event


class P4V12Tests(unittest.TestCase):
    def test_reference_projection_cutoffs_and_observation_scope(self):
        data = fixture()
        relevance_start = min(e["ledger_seq"] for e in data["decision_events"]
                              if e["stage"] == "relevance")
        fact_revocation = max(e["ledger_seq"] for e in data["decision_events"]
                              if e["stage"] == "fact_status")
        early = project_graph_v1_2(data, cutoff_seq=relevance_start - 1)
        self.assertEqual(len(early["edges"]), 0)
        self.assertEqual(len(early["held_fact_occurrences"]), 3)
        before = project_graph_v1_2(data, cutoff_seq=fact_revocation - 1)
        after = project_graph_v1_2(data)
        self.assertEqual((len(before["edges"]), len(after["edges"])), (3, 2))
        self.assertEqual([e["graph_edge_id"] for e in after["edges"]],
                         [e["graph_edge_id"] for e in data["graph_edges"]])
        self.assertEqual(len({e["split_group_key"] for e in before["edges"] if
                              e["predicate"] == next(f["predicate_id"] for f in
                              data["fact_occurrences"] if f["value"] is not None)}), 1)
        backlinks = after["fact_observation_backlinks"]
        self.assertTrue(any(b["relevance_status"] == "irrelevant" for b in backlinks))
        self.assertNotIn("synthetic-corp-B", after["company_slices"])
        self.assertEqual(after["reconciliation"]["enterprise_denominator_nodes"], 1)

    def test_reviewed_type_events_drive_nodes_and_reject_invalid_replay(self):
        base = fixture()
        states, _ = replay_events_v1_2(base["decision_events"],
                                        run_id=base["run_id"],
                                        cutoff_seq=base["decision_cutoff_seq"])
        accepted = next(f for f in base["fact_occurrences"]
                        if f.get("numeric_evidence") and states.get((
                            "fact_occurrence", f["fact_occurrence_id"],
                            "fact_status"), {}).get("status") == "accepted")
        mid = accepted["tail_mention_id"]
        row = next(m for m in base["mentions"] if m["mention_id"] == mid)
        self.assertEqual(row["final_type"], "指标")
        parsed = copy.deepcopy(base)
        next(m for m in parsed["mentions"] if m["mention_id"] == mid)["parsed_type"] = "未知"
        graph = project_graph_v1_2(parsed)
        self.assertEqual(next(n for n in graph["nodes"]
                              if mid in n["mention_ids"])["entity_type"], "指标")

        dangling = copy.deepcopy(base)
        append_review(dangling, "mention", "men:missing", "type",
                      {"final_type": "指标", "type_reason_code": "reviewed"},
                      origin_ref="missing-mention")
        with self.assertRaisesRegex(ValueError, "target/stage has no source row"):
            project_graph_v1_2(dangling)

        mismatched = copy.deepcopy(base)
        next(m for m in mismatched["mentions"] if m["mention_id"] == mid)[
            "final_type"] = "未知"
        with self.assertRaisesRegex(ValueError, "type row differs"):
            project_graph_v1_2(mismatched)

        invalid = copy.deepcopy(base)
        append_review(invalid, "mention", mid, "type",
                      {"final_type": "未知", "type_reason_code": ""}, origin_ref=mid)
        next(m for m in invalid["mentions"] if m["mention_id"] == mid).update(
            final_type="未知", type_reason_code="")
        with self.assertRaisesRegex(ValueError, "type decision invalid"):
            project_graph_v1_2(invalid)

        revised = copy.deepcopy(base)
        append_review(revised, "mention", mid, "type",
                      {"final_type": "企业主体", "type_reason_code": "reviewed"},
                      origin_ref=mid)
        next(m for m in revised["mentions"] if m["mention_id"] == mid).update(
            final_type="企业主体", type_reason_code="reviewed")
        self.assertEqual(len(project_graph_v1_2(
            revised, cutoff_seq=base["decision_cutoff_seq"])["edges"]), 2)
        with self.assertRaisesRegex(ValueError, "numeric fact tail"):
            project_graph_v1_2(revised)

    def test_r5_rows_hash_and_path_correspondence(self):
        with tempfile.TemporaryDirectory(dir=PROJECT / "work") as tmp:
            graph = Path(tmp) / "synthetic-graph"
            r5 = Path(tmp) / "synthetic-r5"
            summary = build_graph_v1_2(TRACE, graph, fixture_only=True)
            report = export_v1_2(graph, r5, fixture_only=True)
            artifact = (r5 / "r5_export.json").read_bytes()
            self.assertEqual(hashlib.sha256(artifact).hexdigest(),
                             fixture()["r5_artifact_sha256"])
            self.assertEqual(report["r5_rows"], 2)
            self.assertEqual(summary["global_edges"], 2)
            triples = json.loads(artifact)
            ledger = [json.loads(line) for line in
                      (r5 / "r5_row_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
            for row in ledger:
                self.assertEqual(triples[row["export_row_index"]],
                                 [row["head"], row["predicate"], row["tail"]])
                self.assertEqual(row["export_key"], row["split_group_key"])
                self.assertEqual(row["artifact_sha256"], report["r5_export_sha256"])
                self.assertTrue(row["provenance_paths"])
                for path in row["provenance_paths"]:
                    self.assertIn(path["graph_edge_id"], row["graph_edge_ids"])
                    self.assertIn(path["source_row_id"], row["source_row_ids"])

    def test_bridge_cross_article_and_wrong_source_row_rejected(self):
        base = fixture()
        first = copy.deepcopy(base)
        bridge = first["fact_observations"][0]
        other = next(o for o in first["corp_observations"] if
                     o["article_id"] != first["fact_occurrences"][0]["article_id"])
        bridge["corp_observation_id"] = other["corp_observation_id"]
        bridge["fact_observation_id"] = stable_id("fact_observation",
            bridge["fact_occurrence_id"], other["corp_observation_id"])
        with self.assertRaisesRegex(ValueError, "cross-article/source"):
            project_graph_v1_2(first)
        second = copy.deepcopy(base)
        second["fact_observations"][0]["source_row_id"] = other["source_row_id"]
        with self.assertRaisesRegex(ValueError, "cross-article/source"):
            project_graph_v1_2(second)

    def test_mixed_generation_fixture_and_unreviewed_predicate_rejected(self):
        base = fixture()
        mixed = copy.deepcopy(base)
        mixed["fact_occurrences"][0]["run_id"] = "other-run"
        with self.assertRaisesRegex(ValueError, "mixed generation"):
            project_graph_v1_2(mixed)
        unreviewed = copy.deepcopy(base)
        unreviewed["fixture_predicate_kb"][0]["review_status"] = "pending"
        with self.assertRaisesRegex(ValueError, "predicate not approved"):
            project_graph_v1_2(unreviewed)
        with tempfile.TemporaryDirectory(dir=PROJECT / "work") as tmp:
            with self.assertRaisesRegex(ValueError, "fixture flag"):
                build_graph_v1_2(TRACE, Path(tmp) / "formal-graph")
            graph = Path(tmp) / "synthetic-graph"
            build_graph_v1_2(TRACE, graph, fixture_only=True)
            with self.assertRaisesRegex(ValueError, "fixture mode"):
                export_v1_2(graph, Path(tmp) / "formal-r5")
        spoofed = copy.deepcopy(base)
        spoofed["fixture_only"] = False
        spoofed["fixture_namespace"] = None
        for value in spoofed.values():
            if isinstance(value, list):
                for row in value:
                    if isinstance(row, dict):
                        row["fixture_only"] = False
                        row["fixture_namespace"] = None
        with self.assertRaisesRegex(ValueError, "synthetic asset"):
            project_graph_v1_2(spoofed)

    def test_event_order_retry_and_fact_revocation(self):
        data = fixture()
        first_edge = sorted(project_graph_v1_2(data)["edges"],
                            key=lambda e: (e["head"], e["predicate"], e["tail"]))[0]
        fid = first_edge["fact_occurrence_ids"][0]
        revoke = append_review(data, "fact_occurrence", fid, "fact_status",
                               {"status": "review"}, origin_ref=fid)
        self.assertEqual(revoke["ledger_seq"], len(fixture()["decision_events"]) + 1)
        states, _ = replay_events_v1_2(data["decision_events"],
                                        run_id=data["run_id"], cutoff_seq=revoke["ledger_seq"])
        self.assertEqual(states[("fact_occurrence", fid, "fact_status")],
                         {"status": "review"})
        after = project_graph_v1_2(data)
        self.assertNotIn(first_edge["graph_edge_id"],
                         {e["graph_edge_id"] for e in after["edges"]})
        with tempfile.TemporaryDirectory(dir=PROJECT / "work") as tmp:
            source = Path(tmp) / "synthetic-trace.json"
            source.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            graph, r5 = Path(tmp) / "synthetic-graph", Path(tmp) / "synthetic-r5"
            build_graph_v1_2(source, graph, fixture_only=True)
            export_v1_2(graph, r5, fixture_only=True)
            remaining = json.loads((r5 / "r5_row_ledger.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(remaining["export_row_index"], 0)
            self.assertNotEqual(remaining["export_key"], first_edge["split_group_key"])
        broken = copy.deepcopy(data)
        broken["decision_events"][-1]["target_seq"] += 1
        with self.assertRaisesRegex(ValueError, "sequence"):
            project_graph_v1_2(broken)

    def test_relevance_revision_does_not_rewrite_fact_truth(self):
        data = fixture()
        bridge = next(b for b in data["fact_observations"] if
                      b["relevance_status"] == "relevant")
        fid = bridge["fact_occurrence_id"]
        append_review(data, "fact_observation", bridge["fact_observation_id"],
                      "relevance", {"status": "irrelevant"},
                      origin_ref=bridge["fact_observation_id"])
        graph = project_graph_v1_2(data)
        self.assertNotIn(fid, {path["fact_occurrence_id"] for edge in graph["edges"]
                                for path in edge["provenance_paths"]})
        self.assertIn(fid, {row["fact_occurrence_id"]
                            for row in graph["held_fact_occurrences"]})
        states, _ = replay_events_v1_2(data["decision_events"],
                                        run_id=data["run_id"],
                                        cutoff_seq=data["decision_cutoff_seq"])
        self.assertEqual(states[("fact_occurrence", fid, "fact_status")]["status"],
                         "accepted")

    def test_external_revocation_and_identity_split_block_old_positive(self):
        base = fixture()
        key = base["external_identity_registry"][0]["external_identity_key"]
        revoked = copy.deepcopy(base)
        append_review(revoked, "external_identity_key", key, "identity_registry",
                      {"status": "revoked"}, origin_ref=key)
        self.assertEqual(len(project_graph_v1_2(
            revoked, cutoff_seq=base["decision_cutoff_seq"])["edges"]), 2)
        with self.assertRaisesRegex(ValueError, "external key not approved"):
            project_graph_v1_2(revoked)
        split = copy.deepcopy(base)
        mid = split["fact_occurrences"][0]["head_mention_id"]
        unresolved = stable_id("canonical_unresolved", "synthetic:p1-v1.2",
                               split["fact_occurrences"][0]["article_id"], mid)
        append_review(split, "mention", mid, "identity",
                      {"canonical_id": unresolved, "scope": "unresolved",
                       "corp_id": None, "external_identity_key": None}, origin_ref=mid)
        with self.assertRaisesRegex(ValueError, "unreviewed predicate/identity"):
            project_graph_v1_2(split)

    def test_same_timestamp_order_and_source_retry_conflict(self):
        data = fixture()
        fid = data["fact_occurrences"][0]["fact_occurrence_id"]
        first = append_review(data, "fact_occurrence", fid, "fact_status",
                              {"status": "review"}, origin_ref="same-clock-1")
        second = append_review(data, "fact_occurrence", fid, "fact_status",
                               {"status": "accepted"}, origin_ref="same-clock-2")
        self.assertEqual(first["decided_at"], second["decided_at"])
        self.assertEqual(second["target_seq"], first["target_seq"] + 1)
        self.assertEqual(second["supersedes"], first["decision_id"])
        self.assertEqual(len(project_graph_v1_2(data)["edges"]), 2)
        original = len(data["decision_events"])
        request = {k: copy.deepcopy(v) for k, v in second.items() if k not in {
            "ledger_seq", "target_seq", "supersedes", "before", "decision_id",
            "source_event_key", "request_fingerprint"}}
        self.assertEqual(append_decision_event(data["decision_events"], request), second)
        self.assertEqual(len(data["decision_events"]), original)
        request["request_value"] = {"status": "noise"}
        with self.assertRaisesRegex(ValueError, "conflicting retry"):
            append_decision_event(data["decision_events"], request)

    def test_append_only_event_file_is_idempotent(self):
        original = fixture()["decision_events"][0]
        request = {key: copy.deepcopy(value) for key, value in original.items()
                   if key not in {"ledger_seq", "target_seq", "supersedes", "before",
                                  "decision_id", "source_event_key", "request_fingerprint"}}
        with tempfile.TemporaryDirectory(dir=PROJECT / "work") as tmp:
            path = Path(tmp) / "synthetic-decision-events.jsonl"
            first = append_event_file_v1_2(path, request)
            content = path.read_bytes()
            self.assertEqual(first["decision_id"], original["decision_id"])
            self.assertEqual(append_event_file_v1_2(path, request), first)
            self.assertEqual(path.read_bytes(), content)
            request["request_value"] = {"status": "skipped"}
            with self.assertRaisesRegex(ValueError, "conflicting retry"):
                append_event_file_v1_2(path, request)

    def test_unreviewed_identity_and_other_do_not_enter_positive_graph(self):
        unresolved = copy.deepcopy(fixture())
        unresolved_ids = {e["target_id"] for e in unresolved["decision_events"]
                          if e["target_kind"] == "mention" and
                          e["after"].get("scope") == "unresolved"}
        fact = next(f for f in unresolved["fact_occurrences"] if
                    f["head_mention_id"] in unresolved_ids or
                    f["tail_mention_id"] in unresolved_ids)
        append_review(unresolved, "fact_occurrence", fact["fact_occurrence_id"],
                      "fact_status", {"status": "accepted"},
                      origin_ref=fact["fact_occurrence_id"])
        with self.assertRaisesRegex(ValueError, "unreviewed predicate/identity"):
            project_graph_v1_2(unresolved)
        other = copy.deepcopy(fixture())
        accepted = other["fact_occurrences"][0]
        accepted["predicate_id"] = "OTHER"
        accepted["canonical_fact_key"] = canonical_fact_key(accepted)
        accepted["split_group_key"] = stable_id(
            "split_group", accepted["head_canonical_id"], "OTHER",
            accepted["tail_canonical_id"])
        with self.assertRaisesRegex(ValueError, "unreviewed predicate/identity"):
            project_graph_v1_2(other)

    def test_attribute_two_sources_revocation_and_scalar_conflict(self):
        data = fixture()
        attr_revocation = max(e["ledger_seq"] for e in data["decision_events"]
                              if e["stage"] == "attribute_status")
        before_revocation = project_graph_v1_2(data, cutoff_seq=attr_revocation - 1)
        after_revocation = project_graph_v1_2(data)
        self.assertEqual(sum(a["active_at_cutoff"] for a in before_revocation["attribute_assertions"]), 2)
        self.assertEqual(sum(a["active_at_cutoff"] for a in after_revocation["attribute_assertions"]), 1)
        self.assertEqual(len({a["article_id"] for a in before_revocation["attribute_assertions"]}), 2)
        for value in ("concept-one", "concept-two"):
            attr = copy.deepcopy(data["attribute_assertions"][0])
            attr["attribute_kind"] = "concept_label"
            attr["value_id_or_literal"] = value
            attr["attribute_assertion_id"] = stable_id(
                "attribute_assertion", attr["canonical_id"], attr["attribute_kind"],
                value, attr["mention_id"], attr["article_id"], attr["corp_observation_id"])
            event = append_review(data, "attribute_assertion", attr["attribute_assertion_id"],
                                  "attribute_status", {"status": "approved"},
                                  origin_ref=attr["attribute_assertion_id"])
            attr.update({"decision_id": event["decision_id"], "status": "approved",
                         "valid_from_seq": event["ledger_seq"], "valid_through_seq": None})
            data["attribute_assertions"].append(attr)
        graph = project_graph_v1_2(data)
        node = next(n for n in graph["nodes"] if n["scope"] == "enterprise")
        self.assertIsNone(node["concept_label"])
        self.assertEqual(node["property_review_status"], "review")
        self.assertIn("concept_label", node["attribute_conflicts"])
        self.assertEqual(len([a for a in graph["attribute_assertions"] if
                              a["attribute_kind"] == "concept_label"]), 2)

    def test_id_null_nfc_migration_and_h04_legacy_row(self):
        mention = fixture()["mentions"][0]
        self.assertEqual(mention_id_v1_2(mention), mention["mention_id"])
        unresolved = next(m for m in fixture()["mentions"] if
                          m["source_anchor_status"] == "unresolved")
        self.assertEqual(mention_id_v1_2(unresolved), unresolved["mention_id"])
        changed = {**unresolved, "start": "unresolved"}
        with self.assertRaisesRegex(ValueError, "JSON null"):
            mention_id_v1_2(changed)
        self.assertEqual(stable_id("company_entity", "ns", "corp", "é"),
                         company_entity_id_v1_2("ns", "corp", "e\u0301"))
        self.assertNotEqual(stable_id("mention", "a", "b", "head", None, None, None),
                            stable_id("mention", "a", "b", "head", "unresolved", None, None))
        self.assertTrue(canonical_id_v1_2("enterprise", "ns", corp_id="corp",
                                           approved_entity_key="reviewed").startswith("ent:"))
        links = [
            {"old_id": "old:a", "new_id": "ent:new1", "old_version": "identity-v1",
             "new_version": VERSION, "reason": "split", "source_anchor": "men:a",
             "affected_artifact": "graph"},
            {"old_id": "old:a", "new_id": "ent:new2", "old_version": "identity-v1",
             "new_version": VERSION, "reason": "split", "source_anchor": "men:b",
             "affected_artifact": "r5"},
            {"old_id": "old:b", "new_id": "ent:new1", "old_version": "identity-v1",
             "new_version": VERSION, "reason": "merge", "source_anchor": "men:c",
             "affected_artifact": "graph"},
            {"old_id": "old:c", "new_id": None, "old_version": "identity-v1",
             "new_version": VERSION, "reason": "pending", "source_anchor": "men:d",
             "affected_artifact": "graph"},
        ]
        result = migration_rows_v1_2(links, run_id="migration-run")
        self.assertEqual(len(result), 4)
        self.assertEqual(sum(row["status"] == "pending" for row in result), 1)
        h04 = PROJECT / "reviews" / "P6_H04_concept" / "H04_cases.csv"
        source = Path(r"D:\【博士】二年级\digital\01_data\0910新一代信息技术产业10个企业\V1_full_56_newIT.csv")
        if source.exists() and h04.exists():
            with source.open(encoding="utf-8-sig", newline="") as stream:
                source_rows = list(csv.reader(stream))
            with h04.open(encoding="utf-8-sig", newline="") as stream:
                cases = list(csv.DictReader(stream))
            for case in cases:
                if case["char_span"] == "—":
                    continue
                start, end = map(int, case["char_span"].split(","))
                k = int(case["source_row_id"])
                self.assertEqual(source_rows[k - 1][4][start:end],
                                 case["original_evidence"])
            self.assertEqual(int(cases[0]["source_row_id"]) - 1, 1741)

    def test_r5_rejects_corrupted_relevance_even_with_updated_file_hash(self):
        with tempfile.TemporaryDirectory(dir=PROJECT / "work") as tmp:
            graph = Path(tmp) / "synthetic-graph"
            build_graph_v1_2(TRACE, graph, fixture_only=True)
            path = graph / "fact_observation_backlinks.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            row = next(r for r in rows if r["relevance_status"] == "relevant")
            row["relevance_status"] = "irrelevant"
            write_jsonl(path, rows)
            summary_path = graph / "graph_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["asset_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            summary_path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "relevant observation"):
                export_v1_2(graph, Path(tmp) / "synthetic-r5", fixture_only=True)


if __name__ == "__main__":
    unittest.main()
