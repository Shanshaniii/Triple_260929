"""P1 graph/fact JSONL to a guarded, same-generation R5 JSON-array export.

No legacy R5 vocabulary or semantic bucket map is read. Fixture mode only
accepts the synthetic P1 fixture and must never be used as production input.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from contracts.v1_2_identity import (canonical_bytes, canonical_fact_key as v12_fact_key,
                                     sha256_bytes, sha256_text, split_group_key as v12_split_key,
                                     stable_id)
from contracts.validate_v1_2_fixture import (REAL_INPUT_SHA256, SYNTHETIC_NAMESPACE,
                                              make_r5, project_snapshot, replay_events,
                                              validate as validate_v12_fixture)
from refine_output import TYPE_24

CONTRACT_VERSION = "P1-v1"
INPUT_SHA256 = "ec1145c6c8c65e099f1403efa1ecd61bb504729cd9fbc7a86c85bbb1427bdec1"
OUTPUTS = ("entities_v3.json", "edges_v3.json", "_bucket_map.json",
           "entity2id.txt", "relation2id.txt", "triples_no_selfloop.txt",
           "r5_row_provenance.jsonl", "manifest.json")
SECTIONS = ("source_rows", "graph_nodes", "graph_edges", "facts", "predicate_kb",
            "identity_decisions", "decision_events", "mentions", "evidence")
V12_CONTRACT = "P1-v1.2"
V12_META = ("run_id", "contract_version", "input_sha256", "code_commit", "kb_versions")
V12_TABLES = ("source_rows", "corp_observations", "articles", "article_qualifications",
              "sentences", "model_calls", "model_response_raw", "parse_attempts",
              "raw_extractions", "mentions", "evidence", "fact_occurrences",
              "fact_observations", "attribute_assertions", "decision_events", "external_identity_registry",
              "graph_edges")


class ContractError(ValueError):
    """Unsafe or inconsistent upstream export."""


def _required(row: dict, key: str, where: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{where}: missing {key}")
    return value


def _unique(rows: list[dict], key: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        ident = _required(row, key, key)
        if ident in result:
            raise ContractError(f"duplicate {key}: {ident}")
        result[ident] = row
    return result


def _json_no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ContractError(f"blank JSONL line {path}:{number}")
            value = json.loads(line, object_pairs_hook=_json_no_duplicates)
            if not isinstance(value, dict):
                raise ContractError(f"JSONL object required {path}:{number}")
            rows.append(value)
    return rows


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split_key(head: str, predicate: str, tail: str) -> str:
    payload = json.dumps([head, predicate, tail], ensure_ascii=False, separators=(",", ":"))
    return "split:" + hashlib.sha256(("P1-v1/split-group/" + payload).encode("utf-8")).hexdigest()


def _canonical_fact_key(head: str, predicate: str, tail: str, fact: dict) -> tuple[str, str]:
    payload = json.dumps([head, predicate, tail, fact.get("value"), fact.get("unit"),
                          fact.get("time"), fact.get("modality")],
                         ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "cfact:" + hashlib.sha256(("P1-v1/canonical-fact/" + payload).encode("utf-8")).hexdigest(), payload


def build_export(data: dict, *, fixture_only: bool = False) -> tuple[list[dict], list[dict], dict, dict]:
    """Validate the complete P1 link chain and return R5 arrays plus accounting."""
    if data.get("contract_version") not in (None, CONTRACT_VERSION):
        raise ContractError("contract_version mismatch")
    if bool(data.get("fixture_only")) != fixture_only:
        raise ContractError("fixture_only input/mode mismatch")
    if not fixture_only:
        if data.get("fixture_namespace") or data.get("synthetic_input_sha256"):
            raise ContractError("synthetic fixture marker in production input")
        for section in ("source_rows", "graph_nodes", "graph_edges", "facts"):
            for row in data[section]:
                if (row.get("is_synthetic") is True or row.get("fixture_only") is True
                        or row.get("fixture_namespace") or row.get("synthetic_input_sha256")
                        or str(row.get("source", "")).strip().lower() in {"synthetic", "mock", "fake"}):
                    raise ContractError(f"synthetic production input in {section}")
        if any(str(p.get("version", "")).lower().startswith(("fixture", "test", "synthetic"))
               for p in data["predicate_kb"]):
            raise ContractError("fixture predicate KB in production input")
    source_rows = data["source_rows"]
    _unique(source_rows, "source_row_id")
    nodes = _unique(data["graph_nodes"], "canonical_id")
    facts = _unique(data["facts"], "fact_id")
    graph_edges = _unique(data["graph_edges"], "fact_id")
    mentions = _unique(data["mentions"], "mention_id")
    evidence = _unique(data["evidence"], "evidence_id")
    identities = _unique(data["identity_decisions"], "mention_id")
    decision_events = _unique(data["decision_events"], "decision_id")
    predicates = _unique(data["fixture_predicate_kb" if fixture_only else "predicate_kb"], "predicate_id")
    observations = {}
    observation_source_rows = defaultdict(set)
    for row in source_rows:
        obs = _required(row, "corp_observation_id", "source_row")
        corp = _required(row, "corp_id", "source_row")
        if obs in observations and observations[obs] != corp:
            raise ContractError(f"observation maps to multiple companies: {obs}")
        observations[obs] = corp
        observation_source_rows[obs].add(row["source_row_id"])

    # Identity decisions, rather than names or observation company, determine scope.
    identity_by_node = defaultdict(list)
    key_to_node = {}
    for mention_id, decision in identities.items():
        if mention_id not in mentions:
            raise ContractError(f"identity has no mention: {mention_id}")
        canonical_id = decision.get("canonical_id")
        if canonical_id is None:
            continue  # unresolved review mention
        if canonical_id not in nodes:
            raise ContractError(f"identity has no graph node: {canonical_id}")
        identity_event_id = _required(decision, "decision_id", "identity_decision")
        if not fixture_only:
            event = decision_events.get(identity_event_id)
            after = event.get("after") if event else None
            if (not event or event.get("status") != "active" or
                    event.get("target_id") != mention_id or
                    event.get("target_kind") not in {"identity", "mention"} or
                    not isinstance(after, dict) or
                    any(after.get(field) != decision.get(field) for field in
                        ("canonical_id", "scope", "corp_id", "external_identity_key"))):
                raise ContractError(f"identity lacks active matching decision event: {mention_id}")
        node = nodes[canonical_id]
        if decision.get("scope") != node.get("scope") or decision.get("corp_id") != node.get("corp_id"):
            raise ContractError(f"identity/node scope mismatch: {mention_id}")
        if node["scope"] == "third_party":
            if decision.get("corp_id") is not None:
                raise ContractError(f"third party has corp_id: {canonical_id}")
            key = _required(decision, "external_identity_key", "third_party identity")
            if key != _required(node, "external_identity_key", "third_party node"):
                raise ContractError(f"external key mismatch: {canonical_id}")
            prior = key_to_node.setdefault(key, canonical_id)
            if prior != canonical_id:
                raise ContractError(f"approved external key maps to multiple nodes: {key}")
        elif node["scope"] == "enterprise":
            _required(decision, "corp_id", "enterprise identity")
            if decision.get("external_identity_key") is not None:
                raise ContractError(f"enterprise has external key: {canonical_id}")
        else:
            raise ContractError(f"unresolved graph node: {canonical_id}")
        identity_by_node[canonical_id].append((mentions[mention_id], decision))

    r5_nodes = []
    for canonical_id, node in sorted(nodes.items()):
        matches = sorted(identity_by_node[canonical_id], key=lambda pair: pair[0]["mention_id"])
        if not matches:
            raise ContractError(f"node lacks reviewed identity/mention: {canonical_id}")
        mention, decision = matches[0]
        if mention.get("source_anchor_status") != "exact":
            raise ContractError(f"node lacks exact mention: {canonical_id}")
        ev_rows = [evidence[eid] for eid in decision.get("evidence_ids", []) if eid in evidence]
        if not ev_rows:
            raise ContractError(f"node lacks evidence: {canonical_id}")
        source_text = _required(ev_rows[0], "text", "node evidence")
        name = node.get("canonical_name")
        kind = node.get("entity_type") or node.get("type") or node.get("final_type")
        if fixture_only:
            name = name or mention.get("surface")
            kind = kind or mention.get("parsed_type")
        name = _required({"canonical_name": name}, "canonical_name", "graph_node")
        kind = _required({"type": kind}, "type", "graph_node")
        if node["scope"] == "enterprise":
            _required(node, "corp_id", "enterprise node")
        elif node["scope"] != "third_party" or node.get("corp_id") is not None:
            raise ContractError(f"invalid node scope: {canonical_id}")
        r5_nodes.append({"canonical_id": canonical_id, "canonical_name": name,
                         "company": node.get("corp_id"), "corp_id": node.get("corp_id"),
                         "scope": node["scope"], "external_identity_key": node.get("external_identity_key"),
                         "identity_review_status": "fixture_approved" if fixture_only else "approved",
                         "is_synthetic": False,
                         "type": kind, "mention_name": mention["surface"],
                         "news_id": mention["article_id"], "source_text": source_text,
                         "identity_decision_ids": sorted({d["decision_id"] for _, d in matches})})

    status_counts = Counter(f.get("status") for f in facts.values())
    if set(status_counts) - {"accepted", "review", "noise"}:
        raise ContractError("unknown fact status")
    if set(graph_edges) != {fid for fid, f in facts.items() if f["status"] == "accepted"}:
        raise ContractError("graph edge IDs must equal accepted fact IDs")
    grouped = {}
    relation_names = {}
    triple_to_split = {}
    split_to_triple = {}
    payload_to_canonical = {}
    canonical_to_payload = {}
    for fact_id, fact in sorted(facts.items()):
        if fact["status"] != "accepted":
            continue
        obs = _required(fact, "corp_observation_id", "accepted fact")
        corp = observations.get(obs)
        if corp is None:
            raise ContractError(f"missing observation: {obs}")
        pred_id = _required(fact, "final_predicate_id", "accepted fact")
        if pred_id.upper() == "OTHER" or pred_id not in predicates:
            raise ContractError(f"unlicensed accepted predicate: {fact_id}")
        if fact.get("predicate_pending") is True or str(fact.get("pred_raw", "")).strip().upper() in {"OTHER", "UNMAPPED", "PENDING"}:
            raise ContractError(f"pending or OTHER accepted fact: {fact_id}")
        pred = predicates[pred_id]
        allowed = {"fixture_approved"} if fixture_only else {"approved"}
        if pred.get("review_status") not in allowed:
            raise ContractError(f"unapproved accepted predicate: {fact_id}")
        _required(pred, "canonical_name", "approved predicate")
        _required(pred, "upper_class", "approved predicate")
        _required(pred, "version", "approved predicate")
        if fact.get("upper_class") != pred.get("upper_class") or fact.get("direction") != pred.get("direction"):
            raise ContractError(f"predicate class/direction mismatch: {fact_id}")
        if not fact.get("decision_ids"):
            raise ContractError(f"accepted fact lacks decision: {fact_id}")
        if not any(decision_events.get(did, {}).get("target_id") == fact_id and
                   decision_events[did].get("target_kind") == "fact" and
                   decision_events[did].get("stage") == "fact_status" and
                   decision_events[did].get("after", {}).get("status") == "accepted" and
                   decision_events[did].get("status") == "active"
                   for did in fact["decision_ids"] if did in decision_events):
            raise ContractError(f"accepted fact lacks active decision event: {fact_id}")
        head, tail = fact.get("head_canonical_id"), fact.get("tail_canonical_id")
        if head not in nodes or tail not in nodes:
            raise ContractError(f"dangling accepted fact: {fact_id}")
        for role, canonical_id in (("head", head), ("tail", tail)):
            mention_id = _required(fact, role + "_mention_id", "accepted fact")
            decision = identities.get(mention_id)
            if not decision or decision.get("canonical_id") != canonical_id:
                raise ContractError(f"unreviewed {role} identity: {fact_id}")
            mention = mentions[mention_id]
            if (mention.get("article_id") != fact.get("article_id") or
                    mention.get("endpoint_role") != role or
                    mention.get("source_anchor_status") != "exact"):
                raise ContractError(f"invalid {role} source anchor: {fact_id}")
            if mention.get("parsed_type") not in pred.get("allowed_" + role + "_types", []):
                raise ContractError(f"predicate {role} type not licensed: {fact_id}")
            if nodes[canonical_id]["scope"] == "enterprise" and nodes[canonical_id]["corp_id"] != corp:
                raise ContractError(f"enterprise shared across observation companies: {fact_id}")
        if pred.get("modality_policy") == "actual_only" and fact.get("modality") != "actual":
            raise ContractError(f"non-actual fact under actual_only predicate: {fact_id}")
        ge = graph_edges[fact_id]
        if (ge.get("head_canonical_id"), ge.get("predicate_id"), ge.get("tail_canonical_id"), ge.get("status")) != (head, pred_id, tail, "accepted"):
            raise ContractError(f"graph/fact disagreement: {fact_id}")
        if ge.get("predicate_pending") is True or str(ge.get("predicate", "")).strip().upper() == "OTHER":
            raise ContractError(f"pending or OTHER graph edge: {fact_id}")
        direction = fact["direction"]
        if direction == "head_to_tail":
            subject, obj = head, tail
        elif direction == "tail_to_head":
            subject, obj = tail, head
        else:
            raise ContractError(f"unsupported direction: {fact_id}")
        if subject == obj:
            raise ContractError(f"self-loop accepted fact: {fact_id}")
        evidence_ids = fact.get("evidence_ids") or []
        if not evidence_ids or any(eid not in evidence or evidence[eid].get("article_id") != fact.get("article_id") for eid in evidence_ids):
            raise ContractError(f"invalid accepted evidence: {fact_id}")
        source_text = _required(evidence[evidence_ids[0]], "text", "fact evidence")
        if fact.get("article_id") not in ge.get("article_ids", []) or not set(evidence_ids).issubset(ge.get("evidence_ids", [])):
            raise ContractError(f"graph provenance disagreement: {fact_id}")
        if ge.get("decision_ids") is not None and not set(fact["decision_ids"]).issubset(ge["decision_ids"]):
            raise ContractError(f"graph decision provenance disagreement: {fact_id}")
        triple = (subject, pred_id, obj)
        if "split_group_key" in ge and not isinstance(ge["split_group_key"], str):
            raise ContractError(f"invalid graph split_group_key: {fact_id}")
        if "canonical_fact_key" in ge and not isinstance(ge["canonical_fact_key"], str):
            raise ContractError(f"invalid graph canonical_fact_key: {fact_id}")
        key = ge.get("split_group_key") if "split_group_key" in ge else _split_key(*triple)
        canonical_key, canonical_payload = _canonical_fact_key(*triple, fact)
        canonical_key = ge["canonical_fact_key"] if "canonical_fact_key" in ge else canonical_key
        if not isinstance(key, str) or not key or not isinstance(canonical_key, str) or not canonical_key:
            raise ContractError(f"invalid graph grouping key: {fact_id}")
        if key != _split_key(*triple):
            raise ContractError(f"split_group_key differs from P1-v1 canonical triple: {fact_id}")
        if triple_to_split.setdefault(triple, key) != key or split_to_triple.setdefault(key, triple) != triple:
            raise ContractError(f"split_group_key inconsistent with canonical triple: {fact_id}")
        if (payload_to_canonical.setdefault(canonical_payload, canonical_key) != canonical_key or
                canonical_to_payload.setdefault(canonical_key, canonical_payload) != canonical_payload):
            raise ContractError(f"canonical_fact_key collision or drift: {fact_id}")
        relation_names[pred_id] = pred["canonical_name"]
        if key not in grouped:
            grouped[key] = {"subject_canonical_id": subject, "subject_name": next(n["canonical_name"] for n in r5_nodes if n["canonical_id"] == subject),
                            "subject_type": next(n["type"] for n in r5_nodes if n["canonical_id"] == subject),
                            "object_canonical_id": obj, "object_name": next(n["canonical_name"] for n in r5_nodes if n["canonical_id"] == obj),
                            "object_type": next(n["type"] for n in r5_nodes if n["canonical_id"] == obj),
                            "predicate": pred_id, "predicate_name": pred["canonical_name"], "pred_raw": fact.get("pred_raw"),
                            "predicate_pending": False, "predicate_review_status": "fixture_approved" if fixture_only else "approved",
                            "status": "accepted", "is_synthetic": False,
                            "source_text": source_text, "news_id": fact["article_id"], "company": corp,
                            "canonical_fact_key": canonical_key, "canonical_fact_keys": [],
                            "split_group_key": key,
                            "fact_ids": [], "graph_edge_ids": [], "article_ids": [], "evidence_ids": [], "corp_observation_ids": [],
                            "provenance_rows": []}
        row = grouped[key]
        row["fact_ids"].append(fact_id)
        row["graph_edge_ids"].append(ge.get("graph_edge_id") or fact_id)
        row["article_ids"].append(fact["article_id"])
        row["evidence_ids"].extend(evidence_ids)
        row["corp_observation_ids"].append(obs)
        row["canonical_fact_keys"].append(canonical_key)
        evidence_source_rows = sorted({sid for eid in evidence_ids for sid in evidence[eid].get("source_row_ids", [])})
        observed_source_rows = sorted(observation_source_rows[obs])
        row["provenance_rows"].append({
            "fact_id": fact_id, "corp_observation_id": obs, "article_id": fact["article_id"],
            "canonical_fact_key": canonical_key,
            "value": fact.get("value"), "unit": fact.get("unit"),
            "time": fact.get("time"), "modality": fact.get("modality"),
            "evidence_ids": sorted(set(evidence_ids)),
            "evidence_source_row_ids": evidence_source_rows,
            "observation_source_row_ids": observed_source_rows,
            "source_row_ids": sorted(set(evidence_source_rows) | set(observed_source_rows)),
            "decision_ids": sorted(set(fact["decision_ids"])),
        })
    for row in grouped.values():
        for field in ("fact_ids", "graph_edge_ids", "article_ids", "evidence_ids", "corp_observation_ids"):
            row[field] = sorted(set(row[field]))
        row["canonical_fact_keys"] = sorted(set(row["canonical_fact_keys"]))
        row["canonical_fact_key"] = row["canonical_fact_keys"][0] if len(row["canonical_fact_keys"]) == 1 else None
        row["provenance_rows"].sort(key=lambda item: item["fact_id"])
    r5_edges = [grouped[key] for key in sorted(grouped)]
    for row in r5_edges:
        if len(row["corp_observation_ids"]) > 1:
            row["company"] = None  # provenance has the actual observation companies
    counts = {"source_rows": len(source_rows), "facts": len(facts), "fact_status_counts": dict(status_counts),
              "graph_nodes": len(nodes), "graph_edges": len(graph_edges), "r5_positive_edges": len(r5_edges),
              "deduplicated_accepted_facts": status_counts["accepted"] - len(r5_edges),
              "canonical_fact_groups": len(canonical_to_payload),
              "duplicate_fact_occurrences": status_counts["accepted"] - len(canonical_to_payload),
              "split_group_collapses": len(canonical_to_payload) - len(r5_edges),
              "enterprise_denominator_nodes": sum(n["scope"] == "enterprise" for n in nodes.values()),
              "enterprise_denominator_by_corp": dict(sorted(Counter(
                  n["corp_id"] for n in nodes.values() if n["scope"] == "enterprise").items())),
              "third_party_nodes": sum(n["scope"] == "third_party" for n in nodes.values()),
              "relations": len(relation_names)}
    if sum(status_counts.values()) != len(facts) or status_counts["accepted"] != len(graph_edges) or len(r5_edges) + counts["deduplicated_accepted_facts"] != status_counts["accepted"]:
        raise ContractError("count conservation failed")
    return r5_nodes, r5_edges, {key: key for key in sorted(relation_names)}, counts


def write_export(data: dict, output_dir: Path, *, run_id: str, fixture_only: bool = False,
                 code_commit: str | None = None) -> dict:
    if not run_id.strip():
        raise ContractError("run_id required")
    if not fixture_only and not code_commit:
        raise ContractError("code_commit required in production mode")
    if code_commit and (len(code_commit) != 40 or any(c not in "0123456789abcdef" for c in code_commit.lower())):
        raise ContractError("code_commit must be a full 40-character Git SHA")
    nodes, edges, relation_map, counts = build_export(data, fixture_only=fixture_only)
    if not nodes or not edges:
        raise ContractError("R5 loader requires nonempty entity and edge arrays")
    input_hashes = sorted({r["input_sha256"] for r in data["source_rows"]})
    if not fixture_only and input_hashes != [INPUT_SHA256]:
        raise ContractError("source rows do not match the frozen ten-company input_sha256")
    export_input_sha = (hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":")).encode("utf-8")).hexdigest()
                        if fixture_only else input_hashes[0])
    export_commit = code_commit or "fixture-only"
    kb_versions = sorted({p["version"] for p in data["fixture_predicate_kb" if fixture_only else "predicate_kb"]
                          if p["predicate_id"] in relation_map})
    fixture_namespace = "synthetic:p1-v1" if fixture_only else None
    generation = {"run_id": run_id, "contract_version": CONTRACT_VERSION,
                  "input_sha256": export_input_sha, "code_commit": export_commit,
                  "kb_versions": kb_versions, "fixture_only": fixture_only,
                  "fixture_namespace": fixture_namespace}
    for row in nodes + edges:
        row.update(generation)
    for edge in edges:
        payload = json.dumps([run_id, edge["split_group_key"]], ensure_ascii=False, separators=(",", ":"))
        edge["export_key"] = "r5row:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ContractError("output generation directory is not empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {"entities_v3.json": nodes, "edges_v3.json": edges, "_bucket_map.json": relation_map}
    for name, content in artifacts.items():
        (output_dir / name).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    edge_artifact_sha = _sha256(output_dir / "edges_v3.json")
    for name, values in (("entity2id.txt", sorted(n["canonical_id"] for n in nodes)),
                         ("relation2id.txt", sorted(relation_map))):
        (output_dir / name).write_text(str(len(values)) + "\n" + "".join(f"{value}\t{i}\n" for i, value in enumerate(values)), encoding="utf-8")
    (output_dir / "triples_no_selfloop.txt").write_text(
        "".join(f"{e['subject_canonical_id']}\t{e['predicate']}\t{e['object_canonical_id']}\n" for e in edges), encoding="utf-8")
    (output_dir / "r5_row_provenance.jsonl").write_text(
        "".join(json.dumps({"row_index": index, "export_row_index": index,
                            "export_key": edge["export_key"],
                            "triple": [edge["subject_canonical_id"], edge["predicate"], edge["object_canonical_id"]],
                            "head_canonical_id": edge["subject_canonical_id"],
                            "predicate_id": edge["predicate"],
                            "tail_canonical_id": edge["object_canonical_id"],
                            "split_group_key": edge["split_group_key"],
                            "canonical_fact_key": edge["canonical_fact_key"],
                            "canonical_fact_keys": edge["canonical_fact_keys"],
                            "graph_edge_ids": edge["graph_edge_ids"],
                            "graph_edge_fact_ids": edge["fact_ids"],
                            "fact_occurrence_ids": edge["fact_ids"],
                            "article_ids": edge["article_ids"],
                            "evidence_ids": edge["evidence_ids"],
                            "decision_ids": sorted({d for row in edge["provenance_rows"] for d in row["decision_ids"]}),
                            "observation_ids": edge["corp_observation_ids"],
                            "provenance_rows": edge["provenance_rows"],
                            **generation, "artifact_sha256": edge_artifact_sha},
                           ensure_ascii=False, separators=(",", ":")) + "\n"
                for index, edge in enumerate(edges)), encoding="utf-8")
    hashes = {name: _sha256(output_dir / name) for name in OUTPUTS if name != "manifest.json"}
    manifest = {"run_id": run_id, "parent_run_id": None, "input_sha256": export_input_sha,
                "code_commit": export_commit, "contract_version": CONTRACT_VERSION,
                "kb_versions": kb_versions, "fixture_namespace": fixture_namespace,
                "model_id": None, "model_digest": None, "prompt_sha256": None, "config_sha256": None,
                "tokenizer_id": None, "output_root": str(output_dir.resolve()),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "article_counts": None, "call_counts": None, "raw_counts": None,
                "fact_status_counts": counts["fact_status_counts"],
                "graph_counts": {"nodes": counts["graph_nodes"], "edges": counts["graph_edges"],
                                 "enterprise_denominator_nodes": counts["enterprise_denominator_nodes"],
                                 "enterprise_denominator_by_corp": counts["enterprise_denominator_by_corp"],
                                 "third_party_nodes": counts["third_party_nodes"]},
                "r5_counts": {"positive_edges": counts["r5_positive_edges"], "row_provenance": len(edges),
                              "entity_vocab": counts["graph_nodes"], "relation_vocab": counts["relations"]},
                "conservation": counts, "artifact_sha256": hashes,
                "exclusion_reasons": {"review": counts["fact_status_counts"].get("review", 0),
                                      "noise": counts["fact_status_counts"].get("noise", 0)},
                "missing_reason": {"model_id": "adapter_does_not_call_model", "tokenizer_id": "adapter_does_not_tokenize",
                                   "article_counts": "not_supplied_to_adapter", "call_counts": "not_supplied_to_adapter",
                                   "raw_counts": "not_supplied_to_adapter",
                                    **({"code_commit": "fixture_only_marker"} if code_commit is None else {})},
                "fixture_only": fixture_only}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _v12_require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _v12_index(rows: list[dict], key: str) -> dict[str, dict]:
    _v12_require(isinstance(rows, list), f"v1.2 missing {key} table")
    result = {}
    for row in rows:
        _v12_require(isinstance(row, dict), f"v1.2 invalid {key} row")
        ident = _required(row, key, "v1.2")
        _v12_require(ident not in result, f"v1.2 duplicate {key}: {ident}")
        result[ident] = row
    return result


def _v12_meta(data: dict) -> dict:
    return {field: data[field] for field in V12_META} | {
        "fixture_only": data["fixture_only"], "fixture_namespace": data.get("fixture_namespace"),
        "decision_cutoff_seq": data["decision_cutoff_seq"]}


def validate_v1_2_source(data: dict, *, fixture_only: bool) -> tuple[list[dict], list[list[str]], list[dict], dict]:
    """Validate the v1.2 source chain, then reproject graph and R5 rows at the cutoff."""
    _v12_require(data.get("contract_version") == V12_CONTRACT, "v1.2 contract_version required")
    _v12_require(data.get("fixture_only") is fixture_only, "v1.2 fixture mode mismatch")
    _v12_require(data.get("as_of_run_id") == data.get("run_id"), "v1.2 as_of_run_id mismatch")
    _v12_require(isinstance(data.get("decision_cutoff_seq"), int) and
                 data["decision_cutoff_seq"] > 0, "v1.2 decision cutoff required")
    for field in V12_META:
        _v12_require(data.get(field) is not None, f"v1.2 missing {field}")
    _v12_require(isinstance(data["kb_versions"], dict) and data["kb_versions"],
                 "v1.2 kb_versions must be a nonempty map")
    synthetic_sha = sha256_text("P1-v1.2 synthetic CSV\n")
    if fixture_only:
        _v12_require(data.get("fixture_namespace") == SYNTHETIC_NAMESPACE and
                     data["input_sha256"] == synthetic_sha and
                     data["input_sha256"] != REAL_INPUT_SHA256,
                     "v1.2 synthetic namespace/digest mismatch")
        if data["decision_cutoff_seq"] == len(data["decision_events"]):
            try:
                validate_v12_fixture(data)
            except (ValueError, KeyError, TypeError) as exc:
                raise ContractError(f"v1.2 fixture contract failed: {exc}") from exc
        predicate_table = "fixture_predicate_kb"
    else:
        _v12_require(data.get("fixture_namespace") is None and
                     data["input_sha256"] == REAL_INPUT_SHA256 and
                     not str(data["run_id"]).startswith("synthetic") and
                     isinstance(data["code_commit"], str) and len(data["code_commit"]) == 40 and
                     all(c in "0123456789abcdef" for c in data["code_commit"].lower()),
                     "v1.2 formal generation or synthetic digest rejected")
        _v12_require(all(not str(v).lower().startswith(("fixture", "test", "synthetic"))
                         for v in data["kb_versions"].values()),
                     "v1.2 fixture/test KB rejected")
        _v12_require("canonical_nodes" in data, "v1.2 formal canonical_nodes required")
        predicate_table = "predicate_kb"
    tables = (*V12_TABLES, predicate_table, *(("canonical_nodes",) if not fixture_only else ()))
    meta_fields = V12_META + ("fixture_only", "fixture_namespace")
    for table in tables:
        rows = data.get(table)
        _v12_require(isinstance(rows, list), f"v1.2 missing {table}")
        if table == "decision_events":
            continue
        for row in rows:
            _v12_require(isinstance(row, dict) and
                         all(row.get(field) == data.get(field) for field in meta_fields),
                         f"v1.2 mixed or missing generation in {table}")
            _v12_require(not row.get("is_bg_generated") and not row.get("synthetic_bg"),
                         f"v1.2 fabricated background row in {table}")
            if "decision_cutoff_seq" in row:
                _v12_require(isinstance(row["decision_cutoff_seq"], int) and
                             row["decision_cutoff_seq"] <= data["decision_cutoff_seq"],
                             f"v1.2 future cutoff in {table}")
            if not fixture_only:
                _v12_require(not row.get("is_synthetic") and
                             not str(row.get("namespace", "")).startswith("synthetic:") and
                             not str(row.get("source", "")).lower() in ("synthetic", "mock", "fake"),
                             f"v1.2 synthetic row in {table}")
    sources = _v12_index(data["source_rows"], "source_row_id")
    observations = _v12_index(data["corp_observations"], "corp_observation_id")
    articles = _v12_index(data["articles"], "article_id")
    mentions = _v12_index(data["mentions"], "mention_id")
    evidence = _v12_index(data["evidence"], "evidence_id")
    facts = _v12_index(data["fact_occurrences"], "fact_occurrence_id")
    bridges = _v12_index(data["fact_observations"], "fact_observation_id")
    predicates = _v12_index(data[predicate_table], "predicate_id")
    registry = _v12_index(data["external_identity_registry"], "external_identity_key")
    attributes = _v12_index(data["attribute_assertions"], "attribute_assertion_id")
    _v12_require(len(sources) == len(observations), "v1.2 source/observation count mismatch")
    namespace = SYNTHETIC_NAMESPACE if fixture_only else data.get("namespace", "real:p1-v1.2")
    for source in sources.values():
        _v12_require(source.get("namespace") == namespace and
                     source["input_sha256"] == data["input_sha256"] and
                     source["source_row_id"] == stable_id("source_row", namespace,
                                                          data["input_sha256"], source["row_number"]),
                     "v1.2 source_row ID or namespace mismatch")
        _v12_require(source["corp_observation_id"] in observations,
                     "v1.2 missing source observation")
    for obs in observations.values():
        _v12_require(obs["source_row_id"] in sources and obs["article_id"] in articles and
                     obs["corp_observation_id"] == stable_id("corp_observation",
                                                              obs["source_row_id"], obs["observation_corp_id"]),
                     "v1.2 observation ID/FK mismatch")
        _v12_require(sources[obs["source_row_id"]]["article_id"] == obs["article_id"],
                     "v1.2 observation/source article mismatch")
    for article in articles.values():
        _v12_require(article["body_sha256"] == sha256_text(article["body"]) and
                     article["article_id"] == stable_id("article", namespace, article["body_sha256"]),
                     "v1.2 article ID/body mismatch")
    _v12_require(len(data["article_qualifications"]) == len(sources),
                 "v1.2 source/qualification conservation mismatch")
    for qual in data["article_qualifications"]:
        _v12_require(qual["source_row_id"] in sources and
                     qual["article_id"] == sources[qual["source_row_id"]]["article_id"] and
                     qual["status"] in ("extractable", "duplicate", "skipped", "review_input"),
                     "v1.2 qualification source/status mismatch")
    sentences = _v12_index(data["sentences"], "sentence_id")
    for sentence in sentences.values():
        article = articles.get(sentence["article_id"])
        _v12_require(article is not None and
                     sentence["sentence_id"] == stable_id("sentence", sentence["article_id"],
                           sentence["boundary_version"], sentence["start"], sentence["end"]) and
                     article["body"][sentence["start"]:sentence["end"]] == sentence["text"],
                     "v1.2 sentence ID/span mismatch")
    calls = _v12_index(data["model_calls"], "call_id")
    for call in calls.values():
        _v12_require(call["article_id"] in articles and
                     all(sid in sentences and sentences[sid]["article_id"] == call["article_id"]
                         for sid in call["window_sentence_ids"]) and
                     call["call_id"] == stable_id("model_call", data["run_id"], call["article_id"],
                                                  call["window_sentence_ids"], call["request_sha256"],
                                                  call["attempt"]),
                     "v1.2 model call ID/FK mismatch")
    responses = _v12_index(data["model_response_raw"], "raw_response_id")
    for response in responses.values():
        _v12_require(response["call_id"] in calls and
                     response["raw_response_id"] == stable_id("raw_response", response["call_id"],
                            response["attempt"], response["response_sha256"]),
                     "v1.2 raw response ID/FK mismatch")
        if response.get("raw_bytes_b64") is not None:
            raw_bytes = base64.b64decode(response["raw_bytes_b64"], validate=True)
            _v12_require(sha256_bytes(raw_bytes) == response["response_sha256"] and
                         len(raw_bytes) == response["byte_length"],
                         "v1.2 raw response byte digest mismatch")
    parses = _v12_index(data["parse_attempts"], "parse_attempt_id")
    for parse in parses.values():
        _v12_require(parse["raw_response_id"] in responses and
                     parse["parse_attempt_id"] == stable_id("parse_attempt", parse["raw_response_id"],
                            parse["parser_id"], parse["parser_version"], parse["attempt_ordinal"]),
                     "v1.2 parse attempt ID/FK mismatch")
    raw_triples = _v12_index(data["raw_extractions"], "raw_triple_id")
    for triple in raw_triples.values():
        _v12_require(triple["parse_attempt_id"] in parses and
                     triple["raw_response_id"] == parses[triple["parse_attempt_id"]]["raw_response_id"] and
                     triple["article_id"] == calls[responses[triple["raw_response_id"]]["call_id"]]["article_id"] and
                     triple["raw_triple_id"] == stable_id("raw_triple", triple["parse_attempt_id"],
                            triple["json_path"], triple["triple_ordinal"]),
                     "v1.2 raw triple ID/FK mismatch")
    for mention in mentions.values():
        _v12_require(mention["raw_triple_id"] in raw_triples and
                     mention["article_id"] == raw_triples[mention["raw_triple_id"]]["article_id"] and
                     mention["mention_id"] == stable_id("mention", mention["article_id"],
                            mention["raw_triple_id"], mention["endpoint_role"],
                            mention["occurrence_ordinal"], mention["start"], mention["end"]),
                     "v1.2 mention ID/FK mismatch")
        if mention["source_anchor_status"] == "unresolved":
            _v12_require(all(mention.get(key) is None for key in
                             ("sentence_id", "start", "end", "occurrence_ordinal")),
                         "v1.2 unresolved mention fabricated anchor")
        else:
            sentence = sentences.get(mention["sentence_id"])
            _v12_require(sentence is not None and sentence["article_id"] == mention["article_id"] and
                         articles[mention["article_id"]]["body"][mention["start"]:mention["end"]] == mention["surface"],
                         "v1.2 mention span mismatch")
    for ev in evidence.values():
        sentence = sentences.get(ev["sentence_id"])
        _v12_require(sentence is not None and sentence["article_id"] == ev["article_id"] and
                     ev["evidence_id"] == stable_id("evidence", ev["article_id"],
                                                    ev["sentence_id"], ev["start"], ev["end"]) and
                     articles[ev["article_id"]]["body"][ev["start"]:ev["end"]] == ev["text"],
                     "v1.2 evidence ID/span mismatch")
    for fact in facts.values():
        _v12_require(fact["fact_occurrence_id"] == stable_id("fact_occurrence", fact["article_id"],
                       fact["raw_triple_id"], fact["head_mention_id"], fact["tail_mention_id"]) and
                     fact["article_id"] in articles and fact["raw_triple_id"] in raw_triples and
                     fact["head_mention_id"] in mentions and fact["tail_mention_id"] in mentions,
                     "v1.2 fact occurrence ID/FK mismatch")
        _v12_require(all(mentions[mid]["article_id"] == fact["article_id"] for mid in
                         (fact["head_mention_id"], fact["tail_mention_id"])) and
                     all(eid in evidence and evidence[eid]["article_id"] == fact["article_id"]
                         for eid in fact["evidence_ids"]), "v1.2 fact evidence/article mismatch")
        _v12_require(fact["canonical_fact_key"] == v12_fact_key(fact) and
                     fact["split_group_key"] == v12_split_key(fact),
                     "v1.2 canonical fact or split key mismatch")
    for bridge in bridges.values():
        _v12_require(bridge["fact_occurrence_id"] in facts and
                     bridge["corp_observation_id"] in observations and
                     bridge["fact_observation_id"] == stable_id("fact_observation",
                          bridge["fact_occurrence_id"], bridge["corp_observation_id"]),
                     "v1.2 fact_observation ID/FK mismatch")
        obs = observations[bridge["corp_observation_id"]]
        _v12_require(bridge["source_row_id"] == obs["source_row_id"] and
                     facts[bridge["fact_occurrence_id"]]["article_id"] == obs["article_id"],
                     "v1.2 fact_observation source/article mismatch")
    try:
        states = replay_events(data, data["decision_cutoff_seq"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ContractError(f"v1.2 decision replay failed: {exc}") from exc
    events = {(e["target_kind"], e["target_id"], e["stage"]): e
              for e in data["decision_events"][:data["decision_cutoff_seq"]]}
    target_ids = {"source_row": sources, "predicate": predicates,
                  "external_identity_key": registry, "mention": mentions,
                  "fact_occurrence": facts, "fact_observation": bridges,
                  "attribute_assertion": attributes}
    for event in data["decision_events"]:
        _v12_require(event["target_kind"] in target_ids and
                     event["target_id"] in target_ids[event["target_kind"]] and
                     all(eid in evidence for eid in event["evidence_ids"]) and
                     all(cid in predicates for cid in event["candidate_ids"]),
                     "v1.2 decision target/evidence/candidate FK mismatch")
    allowed = "fixture_approved" if fixture_only else "approved"
    for pred in predicates.values():
        state = states.get(("predicate", pred["predicate_id"], "predicate_kb"))
        _v12_require(pred.get("review_status") == allowed and state == {"status": "approved"} and
                     events[("predicate", pred["predicate_id"], "predicate_kb")]["status"] == "active",
                     "v1.2 unreviewed predicate")
    relevant_by_fact = defaultdict(list)
    for bridge in bridges.values():
        state = states.get(("fact_observation", bridge["fact_observation_id"], "relevance"))
        _v12_require(state and state.get("status") in ("relevant", "irrelevant", "review"),
                     "v1.2 missing relevance decision")
        _v12_require(bridge.get("relevance_status") == state["status"] and
                     bridge.get("decision_id") == events[("fact_observation",
                           bridge["fact_observation_id"], "relevance")]["decision_id"] and
                     events[("fact_observation", bridge["fact_observation_id"], "relevance")]["status"] == "active",
                     "v1.2 fact_observation decision/state mismatch")
        if state["status"] == "relevant":
            relevant_by_fact[bridge["fact_occurrence_id"]].append(bridge)
    held = []
    for fact in facts.values():
        state = states.get(("fact_occurrence", fact["fact_occurrence_id"], "fact_status"))
        _v12_require(state and state.get("status") in ("accepted", "review", "noise"),
                     "v1.2 missing fact status decision")
        if state["status"] != "accepted":
            continue
        _v12_require(events[("fact_occurrence", fact["fact_occurrence_id"], "fact_status")]["status"] == "active",
                     "v1.2 inactive accepted fact decision")
        if not relevant_by_fact[fact["fact_occurrence_id"]]:
            held.append(fact["fact_occurrence_id"])
            continue
        pred = fact.get("predicate_id")
        _v12_require(pred in predicates and pred not in ("OTHER", "UNMAPPED", "PENDING") and
                     not fact.get("predicate_pending") and
                     fact.get("assertion_state") == "actual_candidate" and
                     fact["head_canonical_id"] != fact["tail_canonical_id"],
                     "v1.2 unlicensed, pending or self-loop accepted fact")
        role = fact.get("value_role")
        _v12_require(role is None or role in predicates[pred].get("allowed_numeric_roles", []),
                     "v1.2 disallowed numeric role")
        for bridge in relevant_by_fact[fact["fact_occurrence_id"]]:
            obs = observations[bridge["corp_observation_id"]]
            for mention_id, canonical_id in ((fact["head_mention_id"], fact["head_canonical_id"]),
                                             (fact["tail_mention_id"], fact["tail_canonical_id"])):
                mention = mentions[mention_id]
                type_state = states.get(("mention", mention_id, "type"))
                type_event = events.get(("mention", mention_id, "type"))
                _v12_require(all(field in mention for field in
                                 ("raw_type", "parsed_type", "final_type", "type_reason_code")) and
                             mention["final_type"] in TYPE_24 and
                             bool(mention["type_reason_code"]) and
                             isinstance(type_state, dict) and type_event and
                             type_event["status"] == "active" and
                             type_state.get("final_type") == mention["final_type"] and
                             type_state.get("type_reason_code") == mention["type_reason_code"],
                             "v1.2 accepted mention lacks reviewed final type")
                identity = states.get(("mention", mention_id, "identity"))
                _v12_require(identity and identity.get("canonical_id") == canonical_id and
                             identity.get("scope") in ("enterprise", "third_party") and
                             events[("mention", mention_id, "identity")]["status"] == "active",
                             "v1.2 unreviewed identity")
                if identity["scope"] == "enterprise":
                    _v12_require(identity.get("corp_id") == obs["observation_corp_id"],
                                 "v1.2 enterprise scope/denominator mismatch")
                else:
                    _v12_require(identity.get("corp_id") is None,
                                 "v1.2 third party corp_id must be null")
                    ext = identity.get("external_identity_key")
                    registration = registry.get(ext)
                    reg_state = states.get(("external_identity_key", ext, "identity_registry"))
                    reg_event = events.get(("external_identity_key", ext, "identity_registry"))
                    _v12_require(registration is not None and
                                 registration.get("review_status") == allowed and
                                 registration.get("canonical_id") == canonical_id and
                                 canonical_id == stable_id("canonical_third_party", namespace, ext) and
                                 reg_state == {"status": "approved", "canonical_id": canonical_id} and
                                 reg_event is not None and reg_event["status"] == "active" and
                                 registration.get("decision_id") == reg_event["decision_id"] and
                                 reg_event["evidence_ids"] == sorted(registration.get("evidence_ids", [])) and
                                 all(eid in evidence for eid in registration.get("evidence_ids", [])) and
                                 (registration.get("legal_identifier") is not None or
                                  bool(registration.get("missing_reason"))),
                                 "v1.2 accepted third party lacks reviewed external key")
            if fact.get("numeric_evidence"):
                tail_mention = mentions[fact["tail_mention_id"]]
                _v12_require(tail_mention["final_type"] == "指标",
                             "v1.2 accepted numeric tail is not a reviewed indicator")
    try:
        projected = project_snapshot(data, data["decision_cutoff_seq"])
        triples, ledger, artifact = make_r5(projected, data["run_id"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ContractError(f"v1.2 graph/R5 projection failed: {exc}") from exc
    strip = set(V12_META) | {"fixture_only", "fixture_namespace", "decision_cutoff_seq"}
    supplied_graph = [{k: v for k, v in edge.items() if k not in strip} for edge in data["graph_edges"]]
    _v12_require(supplied_graph == projected, "v1.2 graph projection/provenance mismatch")
    if "r5_export" in data:
        _v12_require(data["r5_export"] == triples, "v1.2 independent R5 triples mismatch")
    if "r5_row_ledger" in data:
        ledger_strip = strip - {"run_id"}
        supplied_ledger = [{k: v for k, v in row.items() if k not in ledger_strip}
                           for row in data["r5_row_ledger"]]
        _v12_require(supplied_ledger == ledger, "v1.2 row ledger/provenance mismatch")
    if "r5_artifact_sha256" in data:
        _v12_require(data["r5_artifact_sha256"] == sha256_bytes(artifact),
                     "v1.2 R5 physical artifact digest mismatch")
    return projected, triples, ledger, {"held_no_relevant_observation": sorted(held),
                                        "fact_status_counts": dict(Counter(
                                            states[("fact_occurrence", f, "fact_status")]["status"]
                                            for f in facts)),
                                        "source_rows": len(sources), "fact_occurrences": len(facts),
                                        "relevant_bridges": sum(map(len, relevant_by_fact.values()))}


def write_export_v1_2(data: dict, output_dir: Path, *, fixture_only: bool,
                      adapter_code_commit: str | None = None) -> dict:
    """Write the independent v1.2 triple array and loader-compatible R5 views."""
    projected, triples, ledger, counts = validate_v1_2_source(data, fixture_only=fixture_only)
    migrations = data.get("id_migrations", [])
    _v12_require(isinstance(migrations, list), "v1.2 ID migrations must be a list")
    for row in migrations:
        _v12_require(isinstance(row, dict) and
                     all(field in row for field in ("old_id", "new_id", "old_version", "new_version",
                                                     "reason", "source_anchor", "affected_artifact", "status")) and
                     row["new_version"] == V12_CONTRACT,
                     "v1.2 invalid ID migration record")
    _v12_require(bool(projected and triples), "v1.2 R5 export needs positive graph rows")
    if adapter_code_commit is not None:
        _v12_require(len(adapter_code_commit) == 40 and
                     all(c in "0123456789abcdef" for c in adapter_code_commit.lower()),
                     "v1.2 adapter code commit must be a full Git SHA")
    _v12_require(not output_dir.exists() or not any(output_dir.iterdir()),
                 "v1.2 output generation directory is not empty")
    meta = _v12_meta(data)
    states = replay_events(data, data["decision_cutoff_seq"])
    mentions = _v12_index(data["mentions"], "mention_id")
    facts = _v12_index(data["fact_occurrences"], "fact_occurrence_id")
    evidence = _v12_index(data["evidence"], "evidence_id")
    raw = _v12_index(data["raw_extractions"], "raw_triple_id")
    observations = _v12_index(data["corp_observations"], "corp_observation_id")
    external_registry = _v12_index(data["external_identity_registry"], "external_identity_key")
    pred_table = "fixture_predicate_kb" if fixture_only else "predicate_kb"
    predicates = _v12_index(data[pred_table], "predicate_id")
    canonical_nodes = (_v12_index(data["canonical_nodes"], "canonical_id")
                       if not fixture_only else {})
    endpoint_ids = sorted({edge[side] for edge in projected for side in ("head", "tail")})
    nodes = []
    for canonical_id in endpoint_ids:
        matched = sorted((m for m in mentions.values()
                          if states.get(("mention", m["mention_id"], "identity"), {}).get("canonical_id") == canonical_id),
                         key=lambda m: m["mention_id"])
        _v12_require(bool(matched), f"v1.2 R5 node lacks reviewed mention: {canonical_id}")
        mention = matched[0]
        identity = states[("mention", mention["mention_id"], "identity")]
        connected = next((p for e in projected for p in e["provenance_paths"]
                          if e["head"] == canonical_id or e["tail"] == canonical_id), None)
        _v12_require(connected is not None, "v1.2 R5 node lacks graph provenance")
        ev = evidence[connected["evidence_id"]]
        if fixture_only:
            canonical_name = mention["surface"]
            entity_type = mention["final_type"]
        else:
            node = canonical_nodes.get(canonical_id)
            _v12_require(node and node.get("review_status") == "approved" and
                         node.get("canonical_name") and node.get("entity_type") and
                         node.get("scope") == identity["scope"] and
                         node.get("corp_id") == identity.get("corp_id") and
                         node.get("external_identity_key") == identity.get("external_identity_key") and
                         node.get("entity_type") == mention["final_type"],
                         f"v1.2 missing approved canonical node: {canonical_id}")
            canonical_name, entity_type = node["canonical_name"], node["entity_type"]
        nodes.append({"canonical_id": canonical_id, "canonical_name": canonical_name,
                      "company": identity.get("corp_id"), "corp_id": identity.get("corp_id"),
                      "scope": identity["scope"], "external_identity_key": identity.get("external_identity_key"),
                      "external_identity_decision_id":
                          external_registry[identity["external_identity_key"]]["decision_id"]
                          if identity.get("external_identity_key") else None,
                      "identity_review_status": "fixture_approved" if fixture_only else "approved",
                      "identity_decision_ids": sorted({e["decision_id"] for e in data["decision_events"][:data["decision_cutoff_seq"]]
                                                       if e["target_kind"] == "mention" and e["stage"] == "identity"
                                                       and e["target_id"] in {m["mention_id"] for m in matched}}),
                      "type_review_status": "fixture_approved" if fixture_only else "approved",
                      "type_decision_ids": sorted({e["decision_id"] for e in data["decision_events"][:data["decision_cutoff_seq"]]
                                                  if e["target_kind"] == "mention" and e["stage"] == "type"
                                                  and e["target_id"] in {m["mention_id"] for m in matched}}),
                      "observation_corp_ids": sorted({observations[p["corp_observation_id"]]["observation_corp_id"]
                                                     for e in projected for p in e["provenance_paths"]
                                                     if e["head"] == canonical_id or e["tail"] == canonical_id}),
                      "type": entity_type, "mention_name": mention["surface"],
                      "news_id": mention["article_id"], "source_text": ev["text"],
                      "is_synthetic": fixture_only, **meta})
    node_by_id = {n["canonical_id"]: n for n in nodes}
    edges = []
    for graph in projected:
        path = graph["provenance_paths"][0]
        fact = facts[path["fact_occurrence_id"]]
        observed_corps = {observations[oid]["observation_corp_id"] for oid in graph["observation_ids"]}
        head, tail = node_by_id[graph["head"]], node_by_id[graph["tail"]]
        edges.append({"graph_edge_id": graph["graph_edge_id"],
                      "canonical_fact_key": graph["canonical_fact_key"],
                      "split_group_key": graph["split_group_key"], "export_key": graph["split_group_key"],
                      "subject_canonical_id": graph["head"], "subject_name": head["canonical_name"],
                      "subject_type": head["type"], "object_canonical_id": graph["tail"],
                      "object_name": tail["canonical_name"], "object_type": tail["type"],
                      "predicate": graph["predicate"],
                      "predicate_name": predicates[graph["predicate"]]["canonical_name"],
                      "pred_raw": raw[fact["raw_triple_id"]]["raw_predicate"],
                      "source_text": evidence[path["evidence_id"]]["text"],
                      "news_id": path["article_id"],
                      "company": next(iter(observed_corps)) if len(observed_corps) == 1 else None,
                      "status": "accepted", "predicate_pending": False,
                      "predicate_review_status": "fixture_approved" if fixture_only else "approved",
                      "head_identity_review_status": head["identity_review_status"],
                      "tail_identity_review_status": tail["identity_review_status"],
                      "head_type_review_status": head["type_review_status"],
                      "tail_type_review_status": tail["type_review_status"],
                      "head_type_decision_ids": head["type_decision_ids"],
                      "tail_type_decision_ids": tail["type_decision_ids"],
                      "observation_relevance_status": "relevant",
                      "is_bg_generated": False, "is_synthetic": fixture_only,
                      "fact_occurrence_ids": graph["fact_occurrence_ids"],
                      "article_ids": graph["article_ids"], "evidence_ids": graph["evidence_ids"],
                      "decision_ids": graph["decision_ids"], "observation_ids": graph["observation_ids"],
                      "provenance_paths": graph["provenance_paths"], **meta})
    # The independent triple array is the authority for zero-based R5 row positions.
    triple_bytes = json.dumps(triples, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    triple_sha = sha256_bytes(triple_bytes)
    _v12_require(all(row["artifact_sha256"] == triple_sha and
                     row["export_key"] == row["split_group_key"] and
                     row["export_row_index"] == i and
                     [row["head"], row["predicate"], row["tail"]] == triples[i]
                     for i, row in enumerate(ledger)), "v1.2 R5 row index/hash mismatch")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "r5_v1_2.json").write_bytes(triple_bytes)
    artifacts = {"entities_v3.json": nodes, "edges_v3.json": edges,
                 "_bucket_map.json": {p: p for p in sorted({t[1] for t in triples})}}
    for name, content in artifacts.items():
        (output_dir / name).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, values in (("entity2id.txt", sorted(endpoint_ids)),
                         ("relation2id.txt", sorted(artifacts["_bucket_map.json"]))):
        (output_dir / name).write_text(str(len(values)) + "\n" +
                                       "".join(f"{value}\t{i}\n" for i, value in enumerate(values)),
                                       encoding="utf-8")
    (output_dir / "triples_no_selfloop.txt").write_text(
        "".join("\t".join(triple) + "\n" for triple in triples), encoding="utf-8")
    (output_dir / "r5_row_ledger.jsonl").write_text(
        "".join(json.dumps({**row, **meta}, ensure_ascii=False, separators=(",", ":")) + "\n"
                for row in ledger), encoding="utf-8")
    new_ids = {"source_row": sorted(_v12_index(data["source_rows"], "source_row_id")),
               "corp_observation": sorted(_v12_index(data["corp_observations"], "corp_observation_id")),
               "external_identity_key": sorted(external_registry),
               "canonical_entity": endpoint_ids,
               "fact_occurrence": sorted(facts),
               "canonical_fact": sorted({edge["canonical_fact_key"] for edge in projected}),
               "graph_edge": sorted({edge["graph_edge_id"] for edge in projected}),
               "split_group": sorted({edge["split_group_key"] for edge in projected})}
    migration_scope = {"old_versions": ["P1-v1", "P1-v1.1"], "new_version": V12_CONTRACT,
                       "mapping_status": "provided" if migrations else "pending_I1_source_anchor_join",
                       "provided_mappings": migrations, "enumerated_new_ids": new_ids,
                       "affected_artifacts": ["source_rows", "corp_observations", "decision_events",
                                              "external_identity_registry", "canonical_nodes",
                                              "fact_occurrences", "graph_edges",
                                              "entities_v3.json", "edges_v3.json",
                                              "r5_v1_2.json", "r5_row_ledger.jsonl",
                                              "entity2id.txt", "relation2id.txt", "train_valid_test"]}
    (output_dir / "migration_scope.json").write_text(
        json.dumps(migration_scope, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    hashes = {path.name: _sha256(path) for path in output_dir.iterdir() if path.is_file()}
    denominator = dict(sorted(Counter(n["corp_id"] for n in nodes if n["scope"] == "enterprise").items()))
    manifest = {**meta, "adapter_code_commit": adapter_code_commit,
                "adapter_source_sha256": _sha256(Path(__file__)),
                "artifact_sha256": hashes, "r5_artifact_sha256": triple_sha,
                "counts": {**counts, "graph_edges": len(projected), "r5_rows": len(triples),
                           "entity_vocab": len(endpoint_ids),
                           "relation_vocab": len(artifacts["_bucket_map.json"]),
                           "enterprise_denominator_by_corp": denominator,
                           "third_party_nodes": sum(n["scope"] == "third_party" for n in nodes)},
                "migration_scope_sha256": hashes["migration_scope.json"],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "output_root": str(output_dir.resolve())}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, help="P1 synthetic fixture JSON (test only)")
    parser.add_argument("--v1-2-input", type=Path, help="assembled P1-v1.2 JSON asset")
    parser.add_argument("--allow-v1-2-fixture", action="store_true", help="isolated v1.2 fixture smoke only")
    for section in SECTIONS:
        parser.add_argument("--" + section.replace("_", "-"), type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--code-commit")
    args = parser.parse_args()
    if args.v1_2_input:
        if args.fixture or any(getattr(args, section) for section in SECTIONS):
            parser.error("--v1-2-input cannot be mixed with v1 inputs")
        data = json.loads(args.v1_2_input.read_text(encoding="utf-8"),
                          object_pairs_hook=_json_no_duplicates)
        if args.run_id and args.run_id != data.get("run_id"):
            parser.error("v1.2 run_id must equal source generation")
        if data.get("fixture_only") and not args.allow_v1_2_fixture:
            parser.error("v1.2 fixture requires --allow-v1-2-fixture")
        if args.allow_v1_2_fixture and not data.get("fixture_only"):
            parser.error("--allow-v1-2-fixture requires a marked fixture")
        manifest = write_export_v1_2(data, args.output_dir,
                                     fixture_only=args.allow_v1_2_fixture,
                                     adapter_code_commit=args.code_commit)
        print(json.dumps({"counts": manifest["counts"], "output_root": manifest["output_root"]},
                         ensure_ascii=False))
        return 0
    if not args.run_id:
        parser.error("--run-id required for P1-v1 input")
    if args.fixture:
        if any(getattr(args, section) for section in SECTIONS):
            parser.error("--fixture cannot be mixed with JSONL inputs")
        data = json.loads(args.fixture.read_text(encoding="utf-8"), object_pairs_hook=_json_no_duplicates)
        if not data.get("fixture_only"):
            parser.error("fixture marker required")
    else:
        if any(getattr(args, section) is None for section in SECTIONS):
            parser.error("all P1 JSONL inputs are required")
        data = {section: read_jsonl(getattr(args, section)) for section in SECTIONS}
        data["contract_version"] = CONTRACT_VERSION
        data["fixture_only"] = False
    manifest = write_export(data, args.output_dir, run_id=args.run_id,
                            fixture_only=bool(args.fixture), code_commit=args.code_commit)
    print(json.dumps({"r5_counts": manifest["r5_counts"], "output_root": manifest["output_root"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
