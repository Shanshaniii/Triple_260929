"""P3 gates against the immutable synthetic P1-v1.2 contract fixture."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts.v1_2_identity import CONTRACT, decision_id, request_fingerprint
from decision_ledger import append_decision_request, append_transition, read_events, replay_decisions
from fact_resolution import _canonical_numeric_literal, assert_exportable, resolve_fact
from kb_loader import load_predicate_kb


class P3V12ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT / "contracts/fixtures/trace_v1_2.json").read_text(encoding="utf-8"))
        old = json.loads((ROOT / "contracts/fixtures/trace_minimal.json").read_text(encoding="utf-8"))
        template = old["fixture_predicate_kb"][0]
        rows = []
        for index, source in enumerate(cls.data["fixture_predicate_kb"]):
            fact = next(f for f in cls.data["fact_occurrences"] if f["predicate_id"] == source["predicate_id"])
            raw = next(r for r in cls.data["raw_extractions"] if r["raw_triple_id"] == fact["raw_triple_id"])
            head = next(m for m in cls.data["mentions"] if m["mention_id"] == fact["head_mention_id"])
            tail = next(m for m in cls.data["mentions"] if m["mention_id"] == fact["tail_mention_id"])
            entry = {**template,
                     "predicate_id": source["predicate_id"],
                     "canonical_name": source["canonical_name"],
                     "definition": "synthetic v1.2 predicate",
                     "upper_class": "合作协同" if index == 0 else "成效产出",
                     "allowed_head_types": [head["parsed_type"]],
                     "allowed_tail_types": [tail["parsed_type"]],
                     "positive_examples": [raw["raw_predicate"]],
                     "negative_examples": ["synthetic counterexample"],
                     "allowed_expressions": [raw["raw_predicate"]],
                     "exclusion_context": [],
                     "allowed_numeric_roles": source["allowed_numeric_roles"],
                     "review_status": "fixture_approved",
                     "decision_id": source["decision_id"],
                     "version": source["version"]}
            rows.append(entry)
        cls.kb = load_predicate_kb({"version": "fixture-v1.2", "fixture_only": True,
                                    "predicates": rows}, allow_fixture=True)

    def _resolve(self, index=0, *, fact_updates=None, raw_updates=None,
                 head_updates=None, tail_updates=None, evidence_updates=None,
                 manifest_updates=None, events=None, kb_override=None):
        data = self.data
        fact = copy.deepcopy(data["fact_occurrences"][index])
        fact.update(fact_updates or {})
        raw = next(r for r in data["raw_extractions"] if r["raw_triple_id"] ==
                   data["fact_occurrences"][index]["raw_triple_id"])
        raw = {**raw, **(raw_updates or {})}
        head = next(m for m in data["mentions"] if m["mention_id"] ==
                    data["fact_occurrences"][index]["head_mention_id"])
        head = {**head, **(head_updates or {})}
        tail = next(m for m in data["mentions"] if m["mention_id"] ==
                    data["fact_occurrences"][index]["tail_mention_id"])
        tail = {**tail, **(tail_updates or {})}
        evidence = next(e for e in data["evidence"] if e["evidence_id"] ==
                        data["fact_occurrences"][index]["evidence_ids"][0])
        evidence = {**evidence, **(evidence_updates or {})}
        article = next(a for a in data["articles"] if a["article_id"] == fact["article_id"])
        manifest = {key: data[key] for key in (
            "run_id", "as_of_run_id", "contract_version", "input_sha256",
            "code_commit", "kb_versions", "fixture_only", "fixture_namespace",
            "decision_cutoff_seq")}
        manifest.update(manifest_updates or {})
        return resolve_fact(fact, raw_extraction=raw, head=head, tail=tail,
                            evidence=evidence, body=article["body"],
                            head_identity=None, tail_identity=None, kb=kb_override or self.kb,
                            decision_events=events if events is not None else data["decision_events"],
                            manifest=manifest)

    def test_normative_decision_replay_and_cutoff(self):
        events = self.data["decision_events"]
        self.assertEqual(len(replay_decisions(events, cutoff_seq=len(events))), 36)
        with self.assertRaisesRegex(ValueError, "cutoff"):
            replay_decisions(events, cutoff_seq=len(events) + 1)
        with self.assertRaisesRegex(ValueError, "cutoff"):
            replay_decisions([], cutoff_seq=1)
        broken = copy.deepcopy(events)
        broken[3]["after"] = {"status": "review"}
        with self.assertRaises(ValueError):
            replay_decisions(broken)

    def test_normative_append_is_idempotent_and_conflict_safe(self):
        original = self.data["decision_events"][0]
        request = {key: original[key] for key in (
            "run_id", "contract_version", "target_kind", "target_id", "stage",
            "after", "candidate_ids", "evidence_ids", "method", "rule_id",
            "kb_version", "reviewer", "decided_at", "status", "reason_code",
            "step", "origin_kind", "origin_ref", "origin_action_ordinal",
            "request_value")}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.jsonl"
            first = append_decision_request(path, request)
            self.assertEqual(first["decision_id"], original["decision_id"])
            retry = {**request, "decided_at": "2026-09-29T08:00:00+08:00"}
            self.assertEqual(append_decision_request(path, retry)["decision_id"], first["decision_id"])
            self.assertEqual(len(read_events(path)), 1)
            with self.assertRaises(ValueError):
                append_decision_request(path, {**request, "evidence_ids": ["ev:changed"]})

    def test_p3_transition_adapter_uses_v12_identity_and_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.jsonl"
            common = {"target_kind": "fact_occurrence", "target_id": "occ:synthetic",
                      "stage": "fact_status", "run_id": "synthetic-run",
                      "contract_version": CONTRACT, "rule_id": "synthetic-rule",
                      "reviewer": "synthetic-reviewer", "evidence_ids": ["ev:synthetic"],
                      "origin_kind": "synthetic_case", "origin_ref": "transition-test"}
            with self.assertRaises(ValueError):
                append_transition(path, **common, step="final", value="accepted",
                                  method="human_review", origin_action_ordinal=1)
            rows = []
            for ordinal, (step, value) in enumerate((
                    ("raw", "review"), ("parsed", "review"),
                    ("reviewed", "accepted"), ("final", "accepted")), 1):
                rows.append(append_transition(path, **common, step=step, value=value,
                                              method="source_import" if step == "raw" else
                                              "human_review", origin_action_ordinal=ordinal))
            self.assertEqual([row["ledger_seq"] for row in rows], [1, 2, 3, 4])
            self.assertEqual(rows[-1]["decision_id"], decision_id(rows[-1]))
            self.assertEqual(rows[-1]["request_fingerprint"], request_fingerprint(rows[-1]))
            self.assertEqual(len(replay_decisions(read_events(path))), 1)
            repeated = append_transition(path, **common, step="raw", value="review",
                                         method="source_import", origin_action_ordinal=1)
            self.assertEqual(repeated["decision_id"], rows[0]["decision_id"])
            with self.assertRaises(ValueError):
                append_transition(path, **{**common, "evidence_ids": ["ev:changed"]},
                                  step="raw", value="review", method="source_import",
                                  origin_action_ordinal=1)

    def test_v12_fixture_occurrence_and_revocation(self):
        actual = self._resolve()
        self.assertEqual(actual["status"], "accepted", actual["reason_codes"])
        with self.assertRaisesRegex(ValueError, "fixture"):
            assert_exportable(actual, self.kb)
        assert_exportable(actual, self.kb, allow_fixture=True)
        with self.assertRaisesRegex(ValueError, "generation"):
            assert_exportable({**actual, "p3_gate": {**actual["p3_gate"],
                                                     "run_id": "other-run"}},
                              self.kb, allow_fixture=True)
        before = self._resolve(1, manifest_updates={
            "decision_cutoff_seq": self.data["before_revocation_cutoff_seq"]})
        self.assertEqual(before["status"], "accepted", before["reason_codes"])
        unknown = self._resolve(1, tail_updates={
            "parsed_type": "未知", "final_type": None, "type_reason_code": None},
            manifest_updates={"decision_cutoff_seq":
                              self.data["before_revocation_cutoff_seq"]})
        self.assertEqual(unknown["status"], "review")
        self.assertIn("tail_unknown_type_unreviewed", unknown["reason_codes"])
        self.assertIn("tail_type_decision_missing_or_mismatch", unknown["reason_codes"])
        reasoned_unknown = self._resolve(1, tail_updates={
            "parsed_type": "未知", "final_type": "未知",
            "type_reason_code": "reviewed_unknown"},
            manifest_updates={"decision_cutoff_seq":
                              self.data["before_revocation_cutoff_seq"]})
        self.assertEqual(reasoned_unknown["status"], "review")
        self.assertIn("tail_type_unresolved", reasoned_unknown["reason_codes"])
        after = self._resolve(1)
        self.assertEqual(after["status"], "review")
        later_numeric = self._resolve(3)
        self.assertEqual(later_numeric["status"], "accepted", later_numeric["reason_codes"])
        planned = self._resolve(2)
        self.assertEqual(planned["status"], "review")
        self.assertIn("relation_event_not_actual", planned["reason_codes"])

    def test_generation_lineage_and_event_foreign_keys_fail_closed(self):
        for kwargs, expected in (
            ({"manifest_updates": {"as_of_run_id": "other-run"}}, "as_of_run_id_mismatch"),
            ({"manifest_updates": {"decision_cutoff_seq": 999}}, "decision_replay_invalid"),
            ({"fact_updates": {"corp_observation_id": "obs:wrong"}},
             "fact_occurrence_id_or_scope_mismatch"),
            ({"raw_updates": {"json_path": "$.triples[9]"}}, "raw_triple_id_mismatch"),
            ({"fact_updates": {"relation_event": {
                **self.data["fact_occurrences"][0]["relation_event"],
                "head_mention_id": "men:wrong"}}}, "relation_event_foreign_key_mismatch"),
        ):
            with self.subTest(expected=expected):
                result = self._resolve(**kwargs)
                self.assertEqual(result["status"], "review")
                self.assertIn(expected, result["reason_codes"])

    def test_unit_only_and_special_numeric_roles_stay_review(self):
        numeric = self.data["fact_occurrences"][1]
        unit_span = numeric["numeric_evidence"]["unit_span"]
        altered = copy.deepcopy(numeric["numeric_evidence"])
        altered["number_span"] = unit_span
        unit_only = self._resolve(1, fact_updates={"numeric_evidence": altered},
                                  manifest_updates={"decision_cutoff_seq":
                                                    self.data["before_revocation_cutoff_seq"]})
        self.assertIn("numeric_literal_unanchored", unit_only["reason_codes"])
        for role in ("range", "share", "change_amount", "target", "forecast"):
            with self.subTest(role=role):
                special = self._resolve(1, fact_updates={
                    "value_role": role,
                    "numeric_evidence": {**numeric["numeric_evidence"], "value_role": role}},
                    manifest_updates={"decision_cutoff_seq":
                                      self.data["before_revocation_cutoff_seq"]})
                self.assertIn("numeric_role_requires_special_review", special["reason_codes"])

    def test_decimal_value_is_canonical_but_source_literal_is_preserved(self):
        self.assertEqual(_canonical_numeric_literal("013.00"), "13")
        self.assertEqual(_canonical_numeric_literal("1,000"), "1000")
        self.assertIsNone(_canonical_numeric_literal("1,5"))
        self.assertIsNone(_canonical_numeric_literal("万"))

    def test_numeric_time_cannot_be_filled_without_selected_source_role(self):
        result = self._resolve(1, fact_updates={"time": "2026-09-29"},
                               manifest_updates={"decision_cutoff_seq":
                                                 self.data["before_revocation_cutoff_seq"]})
        self.assertEqual(result["status"], "review")
        self.assertIn("numeric_selected_time_unresolved", result["reason_codes"])


if __name__ == "__main__":
    unittest.main()
