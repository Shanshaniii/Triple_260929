"""P5's independent v1.2 projection and negative gates."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import r5_adapter
from contracts.v1_2_identity import append_decision_event
from contracts.validate_v1_2_fixture import make_r5, project_snapshot
from r5_adapter import ContractError, validate_v1_2_source, write_export_v1_2


def sample():
    return json.loads((ROOT / "contracts/fixtures/trace_v1_2.json").read_text(encoding="utf-8"))


def before_revocation():
    data = sample()
    data["decision_cutoff_seq"] = data["before_revocation_cutoff_seq"]
    graph = project_snapshot(data, data["decision_cutoff_seq"])
    triples, ledger, raw = make_r5(graph, data["run_id"])
    meta = {k: data[k] for k in ("run_id", "contract_version", "input_sha256", "code_commit",
                                  "kb_versions", "fixture_only", "fixture_namespace")}
    data["graph_edges"] = [dict(row, **meta) for row in graph]
    data["r5_export"] = triples
    data["r5_row_ledger"] = [dict(row, **meta) for row in ledger]
    data["r5_artifact_sha256"] = hashlib.sha256(raw).hexdigest()
    data["r5_entities"] = sorted({item for row in triples for item in (row[0], row[2])})
    data["r5_relations"] = sorted({row[1] for row in triples})
    return data


def append_review_decision(data, mention_id, stage, after):
    old_event = next(e for e in data["decision_events"]
                     if e["target_kind"] == "mention" and e["target_id"] == mention_id
                     and e["stage"] == stage)
    request = {k: v for k, v in old_event.items() if k not in
               ("source_event_key", "request_fingerprint", "ledger_seq", "target_seq",
                "supersedes", "before", "decision_id")}
    request.update(step=f"P5-{stage}-negative", origin_action_ordinal=98,
                   after=after, request_value=after, reason_code="p5_negative_review")
    event = append_decision_event(data["decision_events"], request)
    data["decision_cutoff_seq"] = event["ledger_seq"]


def test_v12_fixture_exact_physical_array_and_row_ledger(tmp_path):
    data = sample()
    manifest = write_export_v1_2(data, tmp_path, fixture_only=True)
    physical = (tmp_path / "r5_v1_2.json").read_bytes()
    assert physical == (ROOT / "contracts/fixtures/r5_v1_2.json").read_bytes()
    assert hashlib.sha256(physical).hexdigest() == manifest["r5_artifact_sha256"]
    assert manifest["contract_version"] == "P1-v1.2"
    assert manifest["decision_cutoff_seq"] == len(data["decision_events"]) == 38
    assert manifest["r5_artifact_sha256"] == "bf44080d673b2d3987ea8bfb61f51b2ecb4a14a0e1ce624f6f97aafbb309f009"
    assert manifest["counts"]["graph_edges"] == manifest["counts"]["r5_rows"] == 2
    assert manifest["counts"]["enterprise_denominator_by_corp"] == {"synthetic-corp-A": 1}
    assert manifest["migration_scope_sha256"] == manifest["artifact_sha256"]["migration_scope.json"]
    migration = json.loads((tmp_path / "migration_scope.json").read_text(encoding="utf-8"))
    assert migration["enumerated_new_ids"]["canonical_entity"] == sorted(
        {item for row in data["r5_export"] for item in (row[0], row[2])})
    assert migration["enumerated_new_ids"]["external_identity_key"] == sorted(
        r["external_identity_key"] for r in data["external_identity_registry"])
    assert {"external_identity_registry", "decision_events", "canonical_nodes",
            "entities_v3.json", "edges_v3.json"} <= set(migration["affected_artifacts"])
    rows = [json.loads(line) for line in (tmp_path / "r5_row_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    triples = json.loads(physical)
    for i, row in enumerate(rows):
        assert row["export_row_index"] == i
        assert [row["head"], row["predicate"], row["tail"]] == triples[i]
        assert row["export_key"] == row["split_group_key"]
        assert row["artifact_sha256"] == manifest["r5_artifact_sha256"]
        assert row["provenance_paths"]
        for path in row["provenance_paths"]:
            assert path["graph_edge_id"] in row["graph_edge_ids"]
            assert path["fact_occurrence_id"] in row["fact_occurrence_ids"]
            assert path["corp_observation_id"] in row["observation_ids"]
    entities = json.loads((tmp_path / "entities_v3.json").read_text(encoding="utf-8"))
    edges = json.loads((tmp_path / "edges_v3.json").read_text(encoding="utf-8"))
    assert all(row["type_review_status"] == "fixture_approved" and row["type_decision_ids"]
               for row in entities)
    assert all(row["external_identity_decision_id"] for row in entities
               if row["scope"] == "third_party")
    assert all(row["head_type_decision_ids"] and row["tail_type_decision_ids"] for row in edges)


def test_v12_revocation_rebuilds_paths_but_preserves_split_key(tmp_path):
    before = before_revocation()
    prior = write_export_v1_2(before, tmp_path / "before", fixture_only=True)
    after = write_export_v1_2(sample(), tmp_path / "after", fixture_only=True)
    old = [json.loads(line) for line in (tmp_path / "before/r5_row_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    new = [json.loads(line) for line in (tmp_path / "after/r5_row_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert prior["counts"]["graph_edges"] == 3 and prior["counts"]["r5_rows"] == 2
    assert after["counts"]["graph_edges"] == 2 and after["counts"]["r5_rows"] == 2
    grouped = next(row for row in old if len(row["canonical_fact_keys"]) == 2)
    survivor = next(row for row in new if row["export_key"] == grouped["export_key"])
    assert len(survivor["canonical_fact_keys"]) == 1
    assert len(survivor["provenance_paths"]) == 1
    assert set(survivor["graph_edge_ids"]).issubset(grouped["graph_edge_ids"])


def test_v12_accepted_without_relevant_observation_is_held():
    data = sample()
    fact_id = data["fact_occurrences"][0]["fact_occurrence_id"]
    bridge = next(b for b in data["fact_observations"]
                  if b["fact_occurrence_id"] == fact_id and b["relevance_status"] == "relevant")
    old_event = next(e for e in data["decision_events"] if e["decision_id"] == bridge["decision_id"])
    request = {k: v for k, v in old_event.items() if k not in
               ("source_event_key", "request_fingerprint", "ledger_seq", "target_seq",
                "supersedes", "before", "decision_id")}
    request.update(step="P5-held-negative", origin_action_ordinal=99,
                   after={"status": "irrelevant"}, request_value="irrelevant",
                   reason_code="p5_held_test")
    event = append_decision_event(data["decision_events"], request)
    bridge.update(relevance_status="irrelevant", decision_id=event["decision_id"],
                  decision_cutoff_seq=event["ledger_seq"])
    data["decision_cutoff_seq"] = event["ledger_seq"]
    graph = project_snapshot(data, data["decision_cutoff_seq"])
    triples, ledger, raw = make_r5(graph, data["run_id"])
    meta = {k: data[k] for k in ("run_id", "contract_version", "input_sha256", "code_commit",
                                  "kb_versions", "fixture_only", "fixture_namespace")}
    data["graph_edges"] = [dict(row, **meta) for row in graph]
    data["r5_export"] = triples
    data["r5_row_ledger"] = [dict(row, **meta) for row in ledger]
    data["r5_artifact_sha256"] = hashlib.sha256(raw).hexdigest()
    data["r5_entities"] = sorted({item for row in triples for item in (row[0], row[2])})
    data["r5_relations"] = sorted({row[1] for row in triples})
    _, _, _, counts = validate_v1_2_source(data, fixture_only=True)
    assert counts["held_no_relevant_observation"] == [fact_id]
    assert counts["fact_status_counts"]["accepted"] == 2
    assert len(graph) == len(triples) == 1


@pytest.mark.parametrize("change,pattern", [
    (lambda d: d["graph_edges"][0].update(split_group_key="split:wrong"), "graph projection"),
    (lambda d: d["r5_row_ledger"][0]["provenance_paths"].clear(), "row provenance"),
    (lambda d: d["source_rows"][0].update(run_id="another-run"), "mixed"),
    (lambda d: d["fact_occurrences"][0].update(value="13.0"), "fact key|decimal"),
    (lambda d: d["fact_observations"][0].update(source_row_id="src:wrong"), "bridge|source"),
    (lambda d: d["external_identity_registry"][0].update(review_status="pending"),
     "external identity|registry|third party lacks reviewed external key"),
])
def test_v12_provenance_and_generation_fail_closed(change, pattern):
    data = sample()
    change(data)
    with pytest.raises((ContractError, ValueError), match=pattern):
        validate_v1_2_source(data, fixture_only=True)


def test_v12_fixture_cannot_become_formal_by_removing_marker():
    data = sample()
    data["fixture_only"] = False
    with pytest.raises(ContractError, match="formal generation or synthetic digest"):
        validate_v1_2_source(data, fixture_only=False)
    data = sample()
    data["fixture_namespace"] = None
    with pytest.raises(ContractError, match="synthetic namespace"):
        validate_v1_2_source(data, fixture_only=True)


def test_v12_invalid_migration_has_no_output(tmp_path):
    data = sample()
    data["id_migrations"] = [{"old_id": "src:old", "new_id": "src:new"}]
    with pytest.raises(ContractError, match="invalid ID migration"):
        write_export_v1_2(data, tmp_path / "bad", fixture_only=True)
    assert not (tmp_path / "bad").exists()


def test_v12_adapter_rejects_numeric_tail_without_reviewed_indicator(monkeypatch):
    data = sample()
    fact = next(f for f in reversed(data["fact_occurrences"]) if f.get("numeric_evidence"))
    mention = next(m for m in data["mentions"] if m["mention_id"] == fact["tail_mention_id"])
    mention["final_type"] = "未知"
    mention["type_reason_code"] = "reviewed_unknown"
    append_review_decision(data, mention["mention_id"], "type",
                           {"final_type": "未知", "type_reason_code": "reviewed_unknown"})
    # Isolate P5's gate; the normative fixture validator has its own test suite.
    monkeypatch.setattr(r5_adapter, "validate_v12_fixture", lambda _: None)
    with pytest.raises(ContractError, match="numeric tail"):
        validate_v1_2_source(data, fixture_only=True)


def test_v12_adapter_rejects_unkeyed_third_party_even_in_one_corp(monkeypatch):
    data = sample()
    fact = next(f for f in reversed(data["fact_occurrences"]) if f.get("numeric_evidence"))
    mention = next(m for m in data["mentions"] if m["mention_id"] == fact["tail_mention_id"])
    identity = next(e["after"] for e in data["decision_events"]
                    if e["target_kind"] == "mention" and e["target_id"] == mention["mention_id"]
                    and e["stage"] == "identity")
    append_review_decision(data, mention["mention_id"], "identity",
                           {**identity, "external_identity_key": None})
    monkeypatch.setattr(r5_adapter, "validate_v12_fixture", lambda _: None)
    with pytest.raises(ContractError, match="third party lacks reviewed external key"):
        validate_v1_2_source(data, fixture_only=True)
