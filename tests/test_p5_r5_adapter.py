"""Contract and real-loader smoke tests for the P5 export."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from r5_adapter import ContractError, build_export, write_export

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "contracts" / "fixtures" / "trace_minimal.json"


def fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def production_form():
    data = fixture()
    data["fixture_only"] = False
    data["predicate_kb"] = data.pop("fixture_predicate_kb")
    data["predicate_kb"][0]["review_status"] = "approved"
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
    assert manifest["r5_counts"] == {"positive_edges": 1, "entity_vocab": 2, "relation_vocab": 1}
    assert manifest["graph_counts"]["enterprise_denominator_nodes"] == 1
    assert manifest["graph_counts"]["third_party_nodes"] == 1
    edge = json.loads((tmp_path / "edges_v3.json").read_text(encoding="utf-8"))[0]
    assert edge["fact_ids"] == [data["facts"][0]["fact_id"]]
    assert edge["canonical_fact_key"].startswith("cfact:")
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
    assert len(edges[0]["fact_ids"]) == 2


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
