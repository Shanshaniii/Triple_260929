from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decision_ledger import append_transition, current_value, read_events
from fact_resolution import assert_exportable, numeric_evidence_reasons, resolve_fact
from kb_loader import kb_digest, load_predicate_kb
from normalize_pred import normalize_edge_design, predicate_review_leads
from predicate_schema import SIX_AMBIGUOUS, fine_from_raw
from type_schema import TYPE_24, parse_type, validate_type_chain


class P3SemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads((ROOT / "contracts/fixtures/trace_minimal.json").read_text(encoding="utf-8"))
        cls.kb = load_predicate_kb({"version": "fixture-v1", "fixture_only": True,
                                    "predicates": cls.fixture["fixture_predicate_kb"]},
                                   allow_fixture=True)

    def _resolve(self, index=0, *, events=None, head_override=None, tail_override=None,
                 evidence_override=None, kb_override=None,
                 **overrides):
        fixture = self.fixture
        fact = copy.deepcopy(fixture["facts"][index])
        fact.update(overrides)
        head, tail = fixture["mentions"][index * 2:index * 2 + 2]
        head = {**head, **(head_override or {})}
        tail = {**tail, **(tail_override or {})}
        identities = fixture["identity_decisions"][index * 2:index * 2 + 2]
        return resolve_fact(fact, raw_extraction=fixture["raw_extractions"][index],
                            head=head, tail=tail,
                            evidence=({**fixture["evidence"][index], **evidence_override}
                                      if evidence_override is not None else fixture["evidence"][index]),
                            body=fixture["articles"][0]["body"],
                            head_identity=identities[0], tail_identity=identities[1],
                            kb=(kb_override or self.kb),
                            decision_events=(events if events is not None else fixture["decision_events"]))

    def test_type_closure_preserves_raw_and_unknown(self):
        self.assertEqual(len(TYPE_24), 24)
        from extract_batch import TYPE_24 as handoff_types
        self.assertEqual(TYPE_24, handoff_types)
        record = parse_type("行业标准")
        self.assertEqual(record["raw_type"], "行业标准")
        self.assertEqual(record["parsed_type"], "未知")
        validate_type_chain(record)
        with self.assertRaises(ValueError):
            validate_type_chain({**record, "final_type": "行业标准"})

    def test_b01_invalid_endpoint_types_cannot_publish(self):
        base = dict(self.fixture["fixture_predicate_kb"][0])
        base.update(review_status="approved", decision_id="dec:" + "a" * 64, version="v1")
        for illegal in ("平台", "机构", "资金", "子公司", "功能", "领域"):
            bad = {**base, "allowed_tail_types": [illegal]}
            with self.subTest(illegal=illegal), self.assertRaises(ValueError):
                load_predicate_kb({"version": "v1", "predicates": [bad]})
        with self.assertRaises(ValueError):
            load_predicate_kb({"version": "fixture-v1", "fixture_only": True,
                               "predicates": self.fixture["fixture_predicate_kb"]})

    def test_formal_kb_requires_publication_provenance_and_digest(self):
        entry = {**self.fixture["fixture_predicate_kb"][0],
                 "review_status": "approved", "decision_id": "dec:" + "a" * 64,
                 "version": "v1"}
        base = {"version": "v1", "predicates": [entry]}
        with self.assertRaises(ValueError):
            load_predicate_kb(base)
        package = {**base, "publication_decision_id": "dec:" + "b" * 64,
                   "migration_impact": {"affected_facts": "review required"}}
        package["sha256"] = kb_digest(package)
        self.assertEqual(load_predicate_kb(package).sha256, package["sha256"])
        with self.assertRaises(ValueError):
            load_predicate_kb({**package, "migration_impact": {"affected_facts": "all"}})

        formal = load_predicate_kb(package)
        fact = self.fixture["facts"][0]
        status = {**self.fixture["decision_events"][0], "method": "human_review",
                  "reviewer": "reviewer-1"}
        pred = {**status, "decision_id": "dec:predicate-final", "stage": "predicate",
                "after": {"step": "final", "value": fact["final_predicate_id"]},
                "candidate_ids": [fact["final_predicate_id"]], "kb_version": "v1"}
        result = self._resolve(events=[status, pred], kb_override=formal)
        self.assertEqual(result["status"], "accepted", result["reason_codes"])
        stale = self._resolve(events=[status, {**pred, "kb_version": "stale"}],
                              kb_override=formal)
        self.assertIn("predicate_final_decision_missing", stale["reason_codes"])
        ruled = self._resolve(events=[{**status, "method": "deterministic_rule"},
                                       {**pred, "method": "approved_kb_rule"}],
                               kb_override=formal)
        self.assertEqual(ruled["status"], "accepted", ruled["reason_codes"])

    def test_six_ambiguous_words_keep_candidates_and_counterexamples(self):
        self.assertEqual(len(SIX_AMBIGUOUS), 6)
        for word in SIX_AMBIGUOUS:
            with self.subTest(word=word):
                self.assertEqual(fine_from_raw(word), (None, "context_required"))
                lead = predicate_review_leads(word, self.kb, f"甲公司{word}乙公司。")
                self.assertEqual(lead["pred_raw"], word)
                self.assertEqual(lead["predicate_status"], "pending")
                self.assertTrue(lead["review_leads"].get("counterexamples") or
                                lead["review_leads"].get("evidence_gaps"))
                legacy = normalize_edge_design({"pred_raw": word, "predicate": word,
                                                "evidence_full_sent": f"甲公司{word}乙公司。",
                                                "subject_name": "甲公司", "object_name": "乙公司"}, {})
                self.assertTrue(legacy["predicate_pending"])
        self.assertEqual(predicate_review_leads("未定真实谓词", self.kb)["reason_code"], "unmapped")
        self.assertEqual(fine_from_raw("包括"), (None, "context_required"))
        duplicate = {**self.fixture["fixture_predicate_kb"][0],
                     "predicate_id": "pred:" + "c" * 64, "canonical_name": "协作"}
        conflict_kb = load_predicate_kb({"version": "fixture-v1", "fixture_only": True,
                                         "predicates": [self.fixture["fixture_predicate_kb"][0], duplicate]},
                                        allow_fixture=True)
        self.assertEqual(predicate_review_leads("合作", conflict_kb)["reason_code"],
                         "candidate_conflict")
        self.assertEqual(normalize_edge_design({"pred_raw": " 合作 ", "predicate": "合作",
                                                "evidence_full_sent": "甲公司合作乙公司。"}, {})
                         ["pred_raw_original"], " 合作 ")

    def test_append_only_transition_and_final_review(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "decisions.jsonl"
            args = {"target_kind": "mention", "target_id": "men:test", "stage": "type",
                    "rule_id": "type-24", "evidence_ids": ["ev:test"],
                    "reviewer": "tester", "reason_code": "standard_has_no_approved_type"}
            for step, value, method in (("raw", "行业标准", "model_output"),
                                        ("parsed", "未知", "closed_type_parse"),
                                        ("reviewed", "未知", "human_review"),
                                        ("final", "未知", "human_review")):
                append_transition(path, step=step, value=value, method=method, **args)
            events = read_events(path)
            self.assertEqual(len(events), 4)
            self.assertEqual(events[0]["after"]["value"], "行业标准")
            self.assertEqual(events[-1]["supersedes"], events[-2]["decision_id"])
            self.assertEqual(current_value(events, "mention", "men:test", "type"), "未知")
            with self.assertRaises(ValueError):
                append_transition(path, step="final", value="技术", method="model_output", **args)
            self.assertEqual(len(read_events(path)), 4)

    def test_fixture_accepted_and_planned_review(self):
        accepted = self._resolve()
        self.assertEqual(accepted["status"], "accepted", accepted["reason_codes"])
        assert_exportable(accepted, self.kb)
        with self.assertRaises(ValueError):
            assert_exportable(self.fixture["facts"][0], self.kb)
        with self.assertRaises(ValueError):
            assert_exportable({**accepted, "pred_raw": "伪改"}, self.kb)
        planned = self._resolve(1)
        self.assertEqual(planned["status"], "review")
        self.assertIn("relation_not_actual", planned["reason_codes"])
        claimed_actual = self._resolve(1, modality="actual")
        self.assertIn("planned_relation_not_realized", claimed_actual["reason_codes"])
        with self.assertRaises(ValueError):
            assert_exportable(planned, self.kb)

    def test_other_unmapped_and_missing_source_never_export(self):
        for overrides in ({"pred_raw": "OTHER", "final_predicate_id": None},
                          {"pred_raw": "真实未定谓词", "final_predicate_id": None},
                          {"evidence_ids": []},
                          {"modality": "negated"}):
            with self.subTest(overrides=overrides):
                result = self._resolve(**overrides)
                self.assertEqual(result["status"], "review")
                with self.assertRaises(ValueError):
                    assert_exportable(result, self.kb)
        no_source = self._resolve(evidence_override={"start": None, "end": None,
                                                     "text": None})
        self.assertEqual(no_source["status"], "review")
        self.assertIn("source_evidence_unresolved", no_source["reason_codes"])

    def test_illegal_final_endpoint_type_and_documented_noise(self):
        invalid = self._resolve(head_override={"final_type": "机构"})
        self.assertEqual(invalid["status"], "review")
        self.assertIn("endpoint_type_outside_24", invalid["reason_codes"])
        fact = self.fixture["facts"][0]
        noise = {**self.fixture["decision_events"][0],
                 "decision_id": "dec:documented-noise", "after": {"status": "noise"},
                 "reason_code": "confirmed_hallucination", "reviewer": "human"}
        result = self._resolve(events=[noise], decision_ids=[noise["decision_id"]])
        self.assertEqual(result["status"], "noise")
        self.assertEqual(fact["status"], "accepted")  # input remains immutable
        with self.assertRaises(ValueError):
            assert_exportable(result, self.kb)

    def test_numeric_three_conditions_and_literal_span(self):
        fact = copy.deepcopy(self.fixture["facts"][0])
        fact["value"] = "13"
        result = self._resolve(**fact)
        self.assertIn("numeric_tail_not_abstract_indicator", result["reason_codes"])
        self.assertIn("numeric_literal_unanchored", result["reason_codes"])
        self.assertEqual(result["status"], "review")

        body = "甲公司营收达到13亿元。"
        number_start = body.index("13")
        unit_start = body.index("亿元")
        head = {"surface": "甲公司", "start": 0, "end": 3,
                "source_anchor_status": "exact"}
        tail = {"surface": "营收", "start": 3, "end": 5,
                "parsed_type": "指标", "source_anchor_status": "exact"}
        evidence = {"start": 0, "end": len(body), "text": body}
        numeric = {"value": "13", "unit": "亿元", "time": None,
                   "modality": "actual",
                   "numeric_evidence": {
                       "number_span": [number_start, number_start + 2],
                       "quantity_span": [number_start, unit_start + 2],
                       "unit_span": [unit_start, unit_start + 2],
                       "time_span": None, "modality_span": None,
                       "missing_reasons": {"time_span": "not_stated",
                                           "modality_span": "no_explicit_marker"}}}
        self.assertEqual(numeric_evidence_reasons(numeric, head, tail, evidence, body), [])
        bad = {**numeric, "numeric_evidence": {
            **numeric["numeric_evidence"], "number_span": None}}
        self.assertIn("numeric_literal_unanchored",
                      numeric_evidence_reasons(bad, head, tail, evidence, body))
        self.assertIn("numeric_tail_not_abstract_indicator",
                      numeric_evidence_reasons(numeric, head,
                                               {**tail, "parsed_type": "产品"},
                                               evidence, body))
        self.assertIn("numeric_head_not_referable",
                      numeric_evidence_reasons(numeric, {**head, "surface": ""},
                                               tail, evidence, body))


if __name__ == "__main__":
    unittest.main()
