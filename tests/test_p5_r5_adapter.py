"""Contract and real-loader smoke tests for the P5 export."""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from r5_adapter import INPUT_SHA256, ContractError, build_export, write_export

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "contracts" / "fixtures" / "trace_minimal.json"


def fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def production_form():
    data = fixture()
    data["fixture_only"] = False
    data["source_rows"][0]["source"] = "redacted-test"
    data["predicate_kb"] = data.pop("fixture_predicate_kb")
    data["predicate_kb"][0]["review_status"] = "approved"
    data["predicate_kb"][0]["version"] = "approved-v1"
    data["graph_nodes"][0].update(canonical_name="甲公司", type="企业主体")
    data["graph_nodes"][1].update(canonical_name="乙公司", type="企业主体")
    for decision in data["identity_decisions"]:
        if decision["canonical_id"] is not None:
            data["decision_events"].append({
                "decision_id": decision["decision_id"], "target_kind": "identity",
                "target_id": decision["mention_id"], "status": "active",
                "after": {key: decision.get(key) for key in
                          ("canonical_id", "scope", "corp_id", "external_identity_key")},
            })
    return data


def test_fixture_conservation_and_real_r5_loader(tmp_path):
    data = fixture()
    manifest = write_export(data, tmp_path, run_id="test", fixture_only=True)
    assert manifest["conservation"]["fact_status_counts"] == {"accepted": 1, "review": 1}
    assert manifest["r5_counts"] == {"positive_edges": 1, "row_provenance": 1,
                                     "entity_vocab": 2, "relation_vocab": 1}
    assert manifest["graph_counts"]["enterprise_denominator_nodes"] == 1
    assert manifest["graph_counts"]["enterprise_denominator_by_corp"] == {"fixture-corp": 1}
    assert manifest["graph_counts"]["third_party_nodes"] == 1
    edge = json.loads((tmp_path / "edges_v3.json").read_text(encoding="utf-8"))[0]
    assert edge["fact_ids"] == [data["facts"][0]["fact_id"]]
    assert edge["canonical_fact_key"].startswith("cfact:")
    assert edge["split_group_key"].startswith("split:")
    assert edge["canonical_fact_keys"] == [edge["canonical_fact_key"]]
    assert edge["provenance_rows"][0]["fact_id"] == data["facts"][0]["fact_id"]
    row_sidecar = json.loads((tmp_path / "r5_row_provenance.jsonl").read_text(encoding="utf-8"))
    assert row_sidecar["row_index"] == 0 and row_sidecar["split_group_key"] == edge["split_group_key"]
    assert row_sidecar["export_row_index"] == 0 and row_sidecar["export_key"] == edge["export_key"]
    assert row_sidecar["graph_edge_ids"] == edge["fact_ids"]
    assert row_sidecar["fact_occurrence_ids"] == edge["fact_ids"]
    assert row_sidecar["article_ids"] == edge["article_ids"]
    assert row_sidecar["evidence_ids"] == edge["evidence_ids"]
    assert row_sidecar["observation_ids"] == edge["corp_observation_ids"]
    assert row_sidecar["run_id"] == manifest["run_id"]
    assert row_sidecar["artifact_sha256"] == hashlib.sha256(
        (tmp_path / "edges_v3.json").read_bytes()).hexdigest()
    assert manifest["input_sha256"] != INPUT_SHA256
    assert manifest["fixture_namespace"] == "synthetic:p1-v1"
    assert edge["fixture_only"] is True and edge["fixture_namespace"] == "synthetic:p1-v1"
    assert edge["predicate"] == data["facts"][0]["final_predicate_id"]
    assert "OTHER" not in (tmp_path / "triples_no_selfloop.txt").read_text(encoding="utf-8")
    with pytest.raises(ContractError, match="not empty"):
        write_export(data, tmp_path, run_id="same-output", fixture_only=True)

    # Import the actual read-only R5 source, not a mock loader.
    r5 = Path(r"D:\digitalwork\05_kg_embedding\0924图嵌入框架设计")
    if not r5.is_dir():
        pytest.skip("R5 checkout unavailable on this host")
    code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
            "from pipeline.io.load_v7 import load_entities, load_edges; "
            "from pipeline.io.validate import validate_pair; "
            "p=Path(sys.argv[2]); e=load_entities(p/'entities_v3.json'); x=load_edges(p/'edges_v3.json'); "
            "r=validate_pair(e,x); assert r.ok, r.errors; assert len(e)==2 and len(x)==1")
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(r5), str(tmp_path)],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_jsonl_to_array_production_shape(tmp_path):
    data = production_form()
    command = [sys.executable, "-B", str(ROOT / "r5_adapter.py")]
    for name in ("source_rows", "graph_nodes", "graph_edges", "facts", "predicate_kb",
                 "identity_decisions", "decision_events", "mentions", "evidence"):
        path = tmp_path / (name + ".jsonl")
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data[name]), encoding="utf-8")
        command.extend(("--" + name.replace("_", "-"), str(path)))
    command.extend(("--output-dir", str(tmp_path / "out"), "--run-id", "jsonl-test",
                    "--code-commit", "0" * 40))
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["fixture_only"] is False
    assert len(json.loads((tmp_path / "out" / "entities_v3.json").read_text(encoding="utf-8"))) == 2
    assert (tmp_path / "out" / "relation2id.txt").read_text(encoding="utf-8").startswith("1\n")


def test_review_and_other_never_exported():
    data = fixture()
    _, edges, _, counts = build_export(data, fixture_only=True)
    assert len(edges) == 1 and counts["fact_status_counts"]["review"] == 1
    data = production_form()
    data["facts"][0]["final_predicate_id"] = "OTHER"
    with pytest.raises(ContractError, match="unlicensed"):
        build_export(data)


def test_unapproved_predicate_and_enterprise_cross_company_fail():
    data = production_form()
    data["predicate_kb"][0]["review_status"] = "pending"
    with pytest.raises(ContractError, match="unapproved"):
        build_export(data)
    data = production_form()
    data["source_rows"][0]["corp_id"] = "another-corp"
    with pytest.raises(ContractError, match="enterprise shared"):
        build_export(data)


def test_third_party_shared_identity_requires_same_reviewed_key():
    data = production_form()
    data["identity_decisions"][1]["external_identity_key"] = "another-key"
    event = next(e for e in data["decision_events"]
                 if e["decision_id"] == data["identity_decisions"][1]["decision_id"])
    event["after"]["external_identity_key"] = "another-key"
    with pytest.raises(ContractError, match="external key mismatch"):
        build_export(data)


def test_duplicate_canonical_fact_collapses_with_provenance():
    data = production_form()
    duplicate = copy.deepcopy(data["facts"][0])
    duplicate["fact_id"] = "fact:duplicate"
    duplicate["decision_ids"] = ["dec:duplicate"]
    data["facts"].append(duplicate)
    event = copy.deepcopy(data["decision_events"][0])
    event["decision_id"] = "dec:duplicate"
    event["target_id"] = duplicate["fact_id"]
    data["decision_events"].append(event)
    duplicate_edge = copy.deepcopy(data["graph_edges"][0])
    duplicate_edge["fact_id"] = duplicate["fact_id"]
    data["graph_edges"].append(duplicate_edge)
    _, edges, _, counts = build_export(data)
    assert len(edges) == 1
    assert counts["deduplicated_accepted_facts"] == 1
    assert counts["duplicate_fact_occurrences"] == 1
    assert counts["split_group_collapses"] == 0
    assert len(edges[0]["fact_ids"]) == 2


def test_distinct_time_fact_keys_share_one_train_split_group():
    data = production_form()
    later = copy.deepcopy(data["facts"][0])
    later.update(fact_id="fact:later", time="2026-10-01", decision_ids=["dec:later"])
    data["facts"].append(later)
    event = copy.deepcopy(data["decision_events"][0])
    event.update(decision_id="dec:later", target_id="fact:later")
    data["decision_events"].append(event)
    edge = copy.deepcopy(data["graph_edges"][0])
    edge["fact_id"] = "fact:later"
    data["graph_edges"].append(edge)
    _, edges, _, counts = build_export(data)
    assert len(edges) == 1 and counts["canonical_fact_groups"] == 2
    assert counts["split_group_collapses"] == 1
    assert edges[0]["canonical_fact_key"] is None
    assert len(edges[0]["canonical_fact_keys"]) == 2
    assert {row["time"] for row in edges[0]["provenance_rows"]} == {None, "2026-10-01"}


def test_upstream_group_key_collision_or_drift_fails():
    data = production_form()
    data["graph_edges"][0]["split_group_key"] = ""
    with pytest.raises(ContractError, match="invalid graph grouping key"):
        build_export(data)
    data = production_form()
    data["graph_edges"][0]["split_group_key"] = "arbitrary-but-unique"
    with pytest.raises(ContractError, match="differs from P1-v1 canonical triple"):
        build_export(data)
    data = production_form()
    duplicate = copy.deepcopy(data["facts"][0])
    duplicate.update(fact_id="fact:drift", decision_ids=["dec:drift"])
    data["facts"].append(duplicate)
    event = copy.deepcopy(data["decision_events"][0])
    event.update(decision_id="dec:drift", target_id="fact:drift")
    data["decision_events"].append(event)
    edge = copy.deepcopy(data["graph_edges"][0])
    edge.update(fact_id="fact:drift", canonical_fact_key="cfact:wrong")
    data["graph_edges"].append(edge)
    with pytest.raises(ContractError, match="canonical_fact_key collision or drift"):
        build_export(data)


def test_direction_and_evidence_mismatch_fail_closed():
    data = production_form()
    data["facts"][0]["direction"] = "tail_to_head"
    with pytest.raises(ContractError, match="direction mismatch"):
        build_export(data)
    data = production_form()
    data["facts"][0]["evidence_ids"] = ["ev:absent"]
    with pytest.raises(ContractError, match="invalid accepted evidence"):
        build_export(data)


def test_accepted_decision_event_and_input_generation_required(tmp_path):
    data = production_form()
    data["decision_events"] = [event for event in data["decision_events"]
                               if event["target_kind"] != "fact"]
    with pytest.raises(ContractError, match="active decision event"):
        build_export(data)
    data = production_form()
    data["source_rows"][0]["input_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="frozen ten-company"):
        write_export(data, tmp_path / "out", run_id="wrong-input", code_commit="0" * 40)


def test_third_party_identity_event_must_approve_same_external_key():
    data = production_form()
    third_party = data["identity_decisions"][1]
    event = next(e for e in data["decision_events"] if e["decision_id"] == third_party["decision_id"])
    event["after"]["external_identity_key"] = "unreviewed-other-key"
    with pytest.raises(ContractError, match="identity lacks active matching"):
        build_export(data)


def test_synthetic_and_pending_production_edges_fail_closed():
    data = production_form()
    data["source_rows"][0]["source"] = "synthetic"
    with pytest.raises(ContractError, match="synthetic production"):
        build_export(data)
    data = production_form()
    data["fixture_namespace"] = "synthetic:p1-v1.2"
    with pytest.raises(ContractError, match="synthetic fixture marker"):
        build_export(data)
    data = production_form()
    data["predicate_kb"][0]["version"] = "fixture-v1"
    with pytest.raises(ContractError, match="fixture predicate KB"):
        build_export(data)
    data = production_form()
    data["graph_edges"][0]["predicate_pending"] = True
    with pytest.raises(ContractError, match="pending or OTHER graph edge"):
        build_export(data)
    data = production_form()
    data["facts"][0]["pred_raw"] = "OTHER"
    with pytest.raises(ContractError, match="pending or OTHER accepted fact"):
        build_export(data)


def test_two_observation_companies_share_only_reviewed_third_party():
    data = production_form()
    second_source = copy.deepcopy(data["source_rows"][0])
    second_source.update(source_row_id="src:second", corp_observation_id="obs:second", corp_id="corp-second")
    data["source_rows"].append(second_source)
    second_evidence = copy.deepcopy(data["evidence"][0])
    second_evidence.update(evidence_id="ev:second", article_id="art:second",
                           text="丙公司与乙公司合作。", source_row_ids=["src:second"])
    data["evidence"].append(second_evidence)
    head = copy.deepcopy(data["mentions"][0])
    head.update(mention_id="men:second-head", article_id="art:second", surface="丙公司")
    tail = copy.deepcopy(data["mentions"][1])
    tail.update(mention_id="men:second-tail", article_id="art:second")
    data["mentions"].extend((head, tail))
    data["graph_nodes"].append({"canonical_id": "ent:second-enterprise", "scope": "enterprise",
                                "corp_id": "corp-second", "canonical_name": "丙公司", "type": "企业主体"})
    for old, mention, canonical, corp, event_id in (
        (data["identity_decisions"][0], head, "ent:second-enterprise", "corp-second", "dec:second-head"),
        (data["identity_decisions"][1], tail, data["identity_decisions"][1]["canonical_id"], None, "dec:second-tail"),
    ):
        decision = copy.deepcopy(old)
        decision.update(mention_id=mention["mention_id"], canonical_id=canonical, corp_id=corp,
                        evidence_ids=["ev:second"], decision_id=event_id)
        data["identity_decisions"].append(decision)
        data["decision_events"].append({
            "decision_id": event_id, "target_kind": "identity", "target_id": mention["mention_id"],
            "status": "active", "after": {key: decision.get(key) for key in
                                          ("canonical_id", "scope", "corp_id", "external_identity_key")},
        })
    fact = copy.deepcopy(data["facts"][0])
    fact.update(fact_id="fact:second", article_id="art:second", corp_observation_id="obs:second",
                head_mention_id=head["mention_id"], tail_mention_id=tail["mention_id"],
                head_canonical_id="ent:second-enterprise", evidence_ids=["ev:second"],
                decision_ids=["dec:second-fact"])
    data["facts"].append(fact)
    graph_edge = copy.deepcopy(data["graph_edges"][0])
    graph_edge.update(fact_id="fact:second", head_canonical_id="ent:second-enterprise",
                      article_ids=["art:second"], evidence_ids=["ev:second"])
    data["graph_edges"].append(graph_edge)
    data["decision_events"].append({"decision_id": "dec:second-fact", "target_kind": "fact",
                                    "target_id": "fact:second", "stage": "fact_status",
                                    "after": {"status": "accepted"}, "status": "active"})
    nodes, edges, _, counts = build_export(data)
    assert counts["enterprise_denominator_nodes"] == 2
    assert counts["enterprise_denominator_by_corp"] == {"corp-second": 1, "fixture-corp": 1}
    assert counts["third_party_nodes"] == 1
    assert len(edges) == 2 and len({e["object_canonical_id"] for e in edges}) == 1
    assert next(n for n in nodes if n["scope"] == "third_party")["company"] is None
    assert {e["provenance_rows"][0]["source_row_ids"][0] for e in edges} == {
        data["source_rows"][0]["source_row_id"], "src:second"}


def test_h06_real_r5_baseline_failures_are_reproduced():
    r5 = Path(r"D:\digitalwork\05_kg_embedding\0924图嵌入框架设计")
    h06 = ROOT.parents[1] / "reviews" / "P6_H06_R5预检" / "input_tmp"
    if not r5.is_dir() or not h06.is_dir():
        pytest.skip("R5 or H06 local read-only material unavailable")
    baseline = "6c4071c07590f393dca5712957cbf4f4832a31313590ff5a6ba74c265e6ffc61"
    if hashlib.sha256((r5 / "pipeline/kg/build_train_view.py").read_bytes()).hexdigest() != baseline:
        pytest.skip("R5 source changed since H06")
    code = ("import json,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
            "from pipeline.io.load_v7 import load_entities,load_edges; "
            "from pipeline.kg.build_train_view import build_view; "
            "p=Path(sys.argv[2]); "
            "try_jsonl=False; "
            "exec('try:\\n load_entities(p/\"entities.jsonl\")\\nexcept json.JSONDecodeError:\\n try_jsonl=True'); "
            "assert try_jsonl; e=load_edges(p/'edges.json'); "
            "m=json.loads((p/'_bucket_map.json').read_text(encoding='utf-8')); "
            "t,s=build_view(e,m,[],[],set()); "
            "assert len(t)==4 and any(row[1]=='OTHER' for row in t) and s.conservation_ok; "
            "assert len(load_entities(p/'entities.json'))==4")
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(r5), str(h06)],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_h06_real_r5_secondary_gate_branches():
    r5 = Path(r"D:\digitalwork\05_kg_embedding\0924图嵌入框架设计")
    h06 = ROOT.parents[1] / "reviews" / "P6_H06_R5预检" / "input_tmp"
    if not r5.is_dir() or not h06.is_dir():
        pytest.skip("R5 or H06 local read-only material unavailable")
    code = """
import copy, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from pipeline.io.gates import run_gates
from pipeline.kg.build_train_view import build_view
p = Path(sys.argv[2])
entities = json.loads((p/'entities.json').read_text(encoding='utf-8'))
edges = json.loads((p/'edges.json').read_text(encoding='utf-8'))
bucket = json.loads((p/'_bucket_map.json').read_text(encoding='utf-8'))
synthetic = copy.deepcopy(edges[0]); synthetic['is_synthetic'] = True
assert not run_gates(entities, [synthetic]).ok
loop = copy.deepcopy(edges[0]); loop['object_canonical_id'] = loop['subject_canonical_id']
assert not run_gates(entities, [loop], max_self_loops=0).ok
_, loop_stats = build_view([loop], bucket, [loop], [], set())
assert loop_stats.n_self_loops_quarantined == 1 and loop_stats.conservation_ok
filtered, filtered_stats = build_view([edges[0]], bucket, [], [], {'合作'}, bg_mode='filter')
down, down_stats = build_view([edges[0]], bucket, [], [], {'合作'}, bg_mode='downweight', lambda_bg=0.2)
assert not filtered and filtered_stats.n_bg_filtered == 1
assert len(down) == 1 and down[0][3] == 0.2 and down_stats.conservation_ok
third = copy.deepcopy(entities[2]); third.update(company='甲公司', scope='third_party', corp_id=None,
    identity_review_status='approved', identity_decision_ids=['dec:1'], external_identity_key='reviewed-key')
third2 = copy.deepcopy(third); third2.update(company='丙公司', identity_decision_ids=['dec:2'])
assert not run_gates([third, third2], [edges[0]]).ok
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(r5), str(h06)],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
