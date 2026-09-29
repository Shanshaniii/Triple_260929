from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "contracts"))

from build_v1_2_fixture import build
from v1_2_identity import (append_decision_event, canonical_bytes, decision_id,
                           request_fingerprint, stable_id)
from validate_v1_2_fixture import (REAL_INPUT_SHA256, make_r5,
                                    project_snapshot, reject_formal_pollution, replay_events,
                                    validate)


class P1V12ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = build()

    def test_checked_in_fixture_is_reproducible_and_closed(self):
        saved = json.loads((ROOT / "contracts" / "fixtures" / "trace_v1_2.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, self.fixture)
        self.assertEqual(validate(saved), {"source_rows": 3, "articles": 2, "facts": 4,
                                           "graph_edges": 2, "r5_rows": 2,
                                           "decision_events": len(saved["decision_events"])})
        self.assertEqual(len(saved["model_calls"]), 3)
        self.assertEqual(len(saved["model_response_raw"]), 3)
        self.assertEqual(len(saved["parse_attempts"]), 3)
        self.assertEqual(len(saved["r5_row_ledger"]), len(saved["r5_export"]))
        self.assertEqual(saved["expected"]["decision_events"], len(saved["decision_events"]))
        physical_r5 = (ROOT / "contracts" / "fixtures" / "r5_v1_2.json").read_bytes()
        self.assertEqual(json.loads(physical_r5.decode("utf-8")), saved["r5_export"])
        from v1_2_identity import sha256_bytes
        self.assertEqual(sha256_bytes(physical_r5), saved["r5_artifact_sha256"])

    def test_identity_bytes_nfc_null_and_nfkc_boundary(self):
        vector = stable_id("mention", "é", None, "", 0, None, None)
        self.assertEqual(vector, "men:4225a935ad338e0e9c2e6e0f966a21cce3c37c49232eb29c7153b64b53274309")
        self.assertEqual(vector, stable_id("mention", "e\u0301", None, "", 0, None, None))
        self.assertNotEqual(vector, stable_id("mention", "é", "", "", 0, None, None))
        self.assertNotEqual(vector, stable_id("mention", "é", "unresolved", "", 0, None, None))
        self.assertNotEqual(stable_id("mention", "Ａ", None), stable_id("mention", "A", None))
        self.assertEqual(canonical_bytes({"b": 2, "a": 1}), b'{"a":1,"b":2}')

    def test_two_corp_same_article_relevance_is_independent(self):
        data = self.fixture
        first_article = data["articles"][0]["article_id"]
        observations = [r for r in data["corp_observations"] if r["article_id"] == first_article]
        self.assertEqual(len(observations), 2)
        collab = next(f for f in data["fact_occurrences"] if f["relation_event"]["predicate_surface"] == "合作")
        bridge = [r for r in data["fact_observations"]
                  if r["fact_occurrence_id"] == collab["fact_occurrence_id"]]
        self.assertEqual({r["relevance_status"] for r in bridge}, {"relevant", "irrelevant"})
        projected = project_snapshot(data, data["decision_cutoff_seq"])
        collab_edge = next(e for e in projected if e["predicate"] == collab["predicate_id"])
        self.assertEqual(len(collab_edge["observation_ids"]), 1)
        self.assertEqual(collab_edge["observation_ids"][0],
                         next(r["corp_observation_id"] for r in bridge if r["relevance_status"] == "relevant"))

    def test_revocation_removes_only_one_occurrence_and_keeps_split_group(self):
        data = self.fixture
        prior = project_snapshot(data, data["before_revocation_cutoff_seq"])
        current = project_snapshot(data, data["decision_cutoff_seq"])
        self.assertEqual((len(prior), len(current)), (3, 2))
        previous_triples, previous_ledger, _ = make_r5(prior, data["run_id"])
        current_triples, current_ledger, _ = make_r5(current, data["run_id"])
        self.assertEqual(previous_triples, current_triples)
        numeric_row_before = next(r for r in previous_ledger if len(r["canonical_fact_keys"]) == 2)
        numeric_row_after = next(r for r in current_ledger if r["export_key"] == numeric_row_before["export_key"])
        self.assertEqual(len(numeric_row_after["canonical_fact_keys"]), 1)
        self.assertEqual(numeric_row_after["export_key"], numeric_row_before["export_key"])
        self.assertEqual(len(numeric_row_after["provenance_paths"]), 1)
        with self.assertRaisesRegex(ValueError, "cutoff not in ledger"):
            project_snapshot(data, len(data["decision_events"]) + 1)

    def test_conflicting_same_source_retry_is_rejected(self):
        data = copy.deepcopy(self.fixture)
        old = data["decision_events"][0]
        new = copy.deepcopy(old)
        new["ledger_seq"] = len(data["decision_events"]) + 1
        new["target_seq"] = 2
        new["supersedes"] = old["decision_id"]
        new["before"] = old["after"]
        new["after"] = {"status": "review_input"}
        new["request_value"] = new["after"]
        new["request_fingerprint"] = request_fingerprint(new)
        new["decision_id"] = decision_id(new)
        data["decision_events"].append(new)
        with self.assertRaisesRegex(ValueError, "conflicting retry"):
            replay_events(data)

    def test_idempotent_append_returns_original_event_and_conflict_fails(self):
        ledger = copy.deepcopy(self.fixture["decision_events"])
        original = ledger[0]
        request = {key: original[key] for key in (
            "run_id", "contract_version", "target_kind", "target_id", "stage", "after",
            "candidate_ids", "evidence_ids", "method", "rule_id", "kb_version",
            "reviewer", "decided_at", "status", "reason_code", "step",
            "origin_kind", "origin_ref", "origin_action_ordinal", "request_value")}
        request["decided_at"] = "2026-09-29T08:00:00+08:00"
        self.assertEqual(append_decision_event(ledger, request), original)
        self.assertEqual(len(ledger), len(self.fixture["decision_events"]))
        request["request_value"] = {"status": "review_input"}
        with self.assertRaisesRegex(ValueError, "conflicting retry"):
            append_decision_event(ledger, request)

    def test_attribute_assertions_keep_separate_articles_and_revocation(self):
        attrs = self.fixture["attribute_assertions"]
        self.assertEqual(len(attrs), 2)
        self.assertEqual({r["status"] for r in attrs}, {"approved", "revoked"})
        self.assertEqual(len({r["article_id"] for r in attrs}), 2)
        self.assertEqual(len({r["attribute_assertion_id"] for r in attrs}), 2)
        self.assertEqual({r["canonical_id"] for r in attrs}, {attrs[0]["canonical_id"]})

    def test_unresolved_canonical_uses_mention_anchor(self):
        data = self.fixture
        planned = next(f for f in data["fact_occurrences"] if f["assertion_state"] == "planned")
        mention = next(m for m in data["mentions"] if m["mention_id"] == planned["tail_mention_id"])
        expected = stable_id("canonical_unresolved", data["fixture_namespace"],
                             planned["article_id"], mention["mention_id"])
        self.assertEqual(planned["tail_canonical_id"], expected)
        decision = next(e for e in data["decision_events"] if
                        e["target_kind"] == "mention" and e["target_id"] == mention["mention_id"]
                        and e["stage"] == "identity")
        self.assertEqual(decision["after"]["canonical_id"], expected)
        self.assertEqual(decision["after"]["scope"], "unresolved")

    def test_accepted_numeric_indicator_has_type_and_external_key_decisions(self):
        data = self.fixture
        registry = {r["external_identity_key"]: r for r in data["external_identity_registry"]}
        numeric_facts = [f for f in data["fact_occurrences"] if f["numeric_evidence"]]
        self.assertEqual(len(numeric_facts), 2)
        for fact in numeric_facts:
            tail = next(m for m in data["mentions"] if m["mention_id"] == fact["tail_mention_id"])
            self.assertEqual((tail["raw_type"], tail["parsed_type"], tail["final_type"]),
                             (None, "指标", "指标"))
            self.assertEqual(tail["type_reason_code"], "synthetic_type_reviewed")
            type_event = next(e for e in data["decision_events"] if
                              e["target_kind"] == "mention" and e["target_id"] == tail["mention_id"]
                              and e["stage"] == "type")
            self.assertEqual(type_event["after"]["final_type"], "指标")
            identity = next(e for e in data["decision_events"] if
                            e["target_kind"] == "mention" and e["target_id"] == tail["mention_id"]
                            and e["stage"] == "identity")
            key = identity["after"]["external_identity_key"]
            self.assertIn(key, registry)
            self.assertEqual(registry[key]["canonical_id"], fact["tail_canonical_id"])
            self.assertEqual(fact["tail_canonical_id"], stable_id(
                "canonical_third_party", data["fixture_namespace"], key))

    def test_formal_gate_rejects_fixture_even_when_root_marker_removed(self):
        with self.assertRaisesRegex(ValueError, "fixture asset"):
            reject_formal_pollution(self.fixture)
        altered = copy.deepcopy(self.fixture)
        altered["fixture_only"] = False
        altered["fixture_namespace"] = None
        with self.assertRaisesRegex(ValueError, "synthetic input digest"):
            reject_formal_pollution(altered)
        altered["input_sha256"] = REAL_INPUT_SHA256
        with self.assertRaisesRegex(ValueError, "fixture KB"):
            reject_formal_pollution(altered)
        altered["kb_versions"] = {"predicate": "approved-v12"}
        with self.assertRaisesRegex(ValueError, "synthetic row"):
            reject_formal_pollution(altered)

    def test_negative_integrity_mutations(self):
        cases = [
            (lambda d: d.update(input_sha256=REAL_INPUT_SHA256), "fixture aliases real input"),
            (lambda d: d["corp_observations"][1].update(article_id=d["articles"][1]["article_id"]),
             "observation source article mismatch"),
            (lambda d: d["model_response_raw"][1].update(raw_bytes_b64="e30="), "raw bytes changed"),
            (lambda d: d["decision_events"][3].update(ledger_seq=40), "ledger sequence gap"),
            (lambda d: d["decision_events"][3].update(before={"status": "accepted"}),
             "before state mismatch"),
            (lambda d: d["decision_events"][3].update(run_id="other-run"),
             "cross-generation decision"),
            (lambda d: d["mentions"][-1].update(start=3),
             "unresolved mention has fabricated anchor"),
            (lambda d: d["r5_row_ledger"][0]["provenance_paths"][0].update(source_row_id="wrong"),
             "R5 row provenance mismatch"),
            (lambda d: d["fact_occurrences"][1]["numeric_evidence"].update(number_span=None),
             "missing reason: number_span"),
            (lambda d: next(m for m in d["mentions"] if
                            m["mention_id"] == d["fact_occurrences"][1]["tail_mention_id"])
                .update(final_type="未知"), "accepted mention type decision missing"),
            (lambda d: d["external_identity_registry"][1].update(canonical_id="ent:wrong"),
             "third-party canonical/key mismatch"),
            (lambda d: d.update(decision_cutoff_seq=len(d["decision_events"]) + 1),
             "fixture cutoff mismatch"),
        ]
        for mutate, expected in cases:
            with self.subTest(expected=expected):
                data = copy.deepcopy(self.fixture)
                mutate(data)
                with self.assertRaisesRegex(ValueError, expected):
                    validate(data)


if __name__ == "__main__":
    unittest.main()
