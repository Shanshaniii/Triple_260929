"""Strict P1-v1.1 graph projection and company-slice reconciliation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from identity_ledger import (CONTRACT_VERSION, materialize,
                             materialize_external_registry)

FORBIDDEN = {"SAME_AS", "SIMILAR_TO", "has_form", "HAS_CONCEPT"}
PROPERTY_FIELDS = ("concept_id", "concept_label", "specific_forms", "specific_label",
                   "broad_label", "general_tech_domain", "induced_tech_domain")


def _fact_key(fact: dict) -> str:
    parts = [fact["head_canonical_id"], fact["final_predicate_id"],
             fact["tail_canonical_id"], fact.get("value"), fact.get("unit"),
             fact.get("time"), fact.get("modality"), fact.get("direction")]
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return "gfact:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _split_key(head: str, predicate: str, tail: str) -> str:
    payload = json.dumps([head, predicate, tail], ensure_ascii=False, separators=(",", ":"))
    return "kgtrip:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _effective_fact_statuses(events: list[dict]) -> dict[str, tuple[str, str]]:
    """Replay append-order fact decisions; revocation removes an old positive."""
    current: dict[str, tuple[str, str]] = {}
    decision_ids = set()
    for row in events:
        if row.get("target_kind") != "fact" or row.get("stage") != "fact_status":
            continue
        fid, did = row.get("target_id"), row.get("decision_id")
        if not fid or not did or did in decision_ids:
            raise ValueError("事实决议事件键缺失或重复")
        decision_ids.add(did)
        previous = current.get(fid)
        if row.get("supersedes") != (previous[1] if previous else None):
            raise ValueError(f"事实决议事件链断裂: {fid}")
        if not row.get("reviewer") or not row.get("decided_at") or row.get("status") != "active":
            raise ValueError(f"事实决议事件未审: {fid}")
        after = row.get("after") or {}
        status = "review" if after.get("action") == "revoke" else after.get("status")
        if status not in {"accepted", "review", "noise"}:
            raise ValueError(f"事实决议状态无效: {fid}")
        current[fid] = (status, did)
    return current


def _licensed_properties(row: dict) -> list[dict]:
    """Accept only versioned, mention-backed assertions; names never infer tags."""
    assertions = list(row.get("property_assertions") or [])
    if not assertions and any(row.get(key) is not None for key in PROPERTY_FIELDS):
        if row.get("property_review_status") != "approved" or not row.get("property_decision_id"):
            raise ValueError("未审 concept/SpecificForms/技术域属性不得进入正式图")
        for field in PROPERTY_FIELDS:
            if row.get(field) is not None:
                assertions.append({"property_name": field, "value": row[field],
                                   "version": row.get("property_version"),
                                   "decision_id": row["property_decision_id"],
                                   "evidence_ids": row.get("property_evidence_ids") or [],
                                   "review_status": "approved",
                                   "mention_id": row.get("mention_id"),
                                   "article_id": row.get("article_id")})
    validated = []
    for item in assertions:
        field = item.get("property_name") or item.get("field")
        if field not in PROPERTY_FIELDS or item.get("value") is None:
            raise ValueError("属性断言字段或值无效")
        if (item.get("review_status") != "approved" or not item.get("decision_id")
                or not item.get("version") or not item.get("evidence_ids")):
            raise ValueError("属性断言缺人工决议、证据或版本")
        if item.get("mention_id") != row.get("mention_id") or \
                item.get("article_id") != row.get("article_id"):
            raise ValueError("属性断言与 mention/文章源锚不一致")
        if field == "specific_forms" and (not isinstance(item["value"], list)
                                          or not all(isinstance(x, str) and x for x in item["value"])):
            raise ValueError("SpecificForms 必须为有证据的字符串列表")
        validated.append({**item, "property_name": field})
    if row.get("property_assertions"):
        for field in PROPERTY_FIELDS:
            if row.get(field) is None:
                continue
            matching = [item["value"] for item in validated if item["property_name"] == field]
            expected = (sorted({value for values in matching for value in values})
                        if field == "specific_forms" else matching[0] if matching else None)
            if row[field] != expected:
                raise ValueError(f"属性扁平值与断言不一致: {field}")
    return validated


def project_graph(entities: list[dict], identities: list[dict], facts: list[dict],
                  approved_predicate_ids: set[str], *, run_id: str,
                  fixture_only: bool = False,
                  decision_events: list[dict] | None = None,
                  mentions: list[dict] | None = None,
                  identity_events: list[dict] | None = None,
                  external_registry_events: list[dict] | None = None,
                  predicate_specs: dict[str, dict] | None = None) -> dict:
    """Build graph tables from effective reviewed identities and accepted facts.

    ``entities`` are entity observations keyed by mention_id.  Unknown or
    unresolved mentions remain outside the node table.  No candidate table is
    consulted by this function.
    """
    if not run_id:
        raise ValueError("图代次缺失")
    registry: dict[str, dict] = {}
    if not fixture_only:
        if mentions is None or identity_events is None or external_registry_events is None:
            raise ValueError("正式图缺 mention/身份事件/外部键注册账")
        identity_runs = {row.get("run_id") for row in identities}
        if len(identity_runs) != 1 or None in identity_runs:
            raise ValueError("身份决议派生代次不唯一")
        registry = materialize_external_registry(external_registry_events)
        replayed = materialize(mentions, identity_events, run_id=next(iter(identity_runs)),
                               external_registry=registry)
        replay_by_id = {row["mention_id"]: row for row in replayed}
        checked_fields = ("news_entity_id", "company_entity_id", "canonical_id", "scope",
                          "corp_id", "external_identity_key", "decision_id", "merge_applied")
        if len(replayed) != len(identities):
            raise ValueError("身份决议行数与事件重放不一致")
        for row in identities:
            reference = replay_by_id.get(row.get("mention_id"))
            if not reference or any(row.get(field) != reference.get(field) for field in checked_fields):
                raise ValueError(f"身份决议与事件重放不一致: {row.get('mention_id')}")
    identity_by_mention = {}
    for row in identities:
        if not fixture_only and (not row.get("run_id") or row.get("contract_version") != CONTRACT_VERSION):
            raise ValueError("身份决议缺派生代次或合同版本")
        mid = row.get("mention_id")
        if not mid or mid in identity_by_mention:
            raise ValueError("identity_decision 的 mention_id 缺失或重复")
        identity_by_mention[mid] = row
    observations = defaultdict(list)
    seen_observations = set()
    observation_by_mention = {}
    for row in entities:
        if not fixture_only and (not row.get("run_id") or row.get("contract_version") != CONTRACT_VERSION):
            raise ValueError("实体观察缺派生代次或合同版本")
        mid = row.get("mention_id")
        if not mid or mid not in identity_by_mention:
            raise ValueError(f"实体观察缺少身份记录: {mid}")
        if mid in seen_observations:
            raise ValueError(f"实体观察 mention_id 重复: {mid}")
        seen_observations.add(mid)
        observation_by_mention[mid] = row
        if row.get("source_anchor_status") != "exact":
            raise ValueError(f"实体观察没有原文精确源锚: {mid}")
        identity = identity_by_mention[mid]
        eid = identity.get("canonical_id")
        if eid:
            if not identity.get("decision_id") or identity.get("scope") not in {"enterprise", "third_party"}:
                raise ValueError("已决身份缺审定事件或作用域")
            if identity["scope"] == "third_party" and identity.get("corp_id") is not None:
                raise ValueError("第三方不得有 corp_id")
            if identity["scope"] == "enterprise" and not identity.get("corp_id"):
                raise ValueError("企业实体必须有 corp_id")
            observations[eid].append((row, identity))
    nodes = []
    for eid, group in sorted(observations.items()):
        first, state = group[0]
        scope, corp = state["scope"], state.get("corp_id")
        types = {row.get("final_type") or row.get("type") for row, _ in group}
        if len(types) != 1 or None in types:
            raise ValueError(f"同 ID 类型冲突或类型缺失: {eid}")
        names = {row.get("canonical_name") for row, _ in group if row.get("canonical_name")}
        external_key = state.get("external_identity_key")
        if not fixture_only and scope == "third_party" and external_key:
            canonical_name = registry[external_key]["normalized_name"]
        elif not fixture_only and len(names) != 1:
            raise ValueError(f"同 ID 规范名冲突或缺失: {eid}")
        else:
            canonical_name = next(iter(names), first.get("surface"))
        for row, other in group[1:]:
            if (other["scope"], other.get("corp_id"), other.get("external_identity_key")) != \
                    (scope, corp, state.get("external_identity_key")):
                raise ValueError(f"同 ID 作用域冲突: {eid}")
        assertions = [item for row, _ in group for item in _licensed_properties(row)]
        resolved = {field: None for field in PROPERTY_FIELDS}
        property_versions = {field: None for field in PROPERTY_FIELDS}
        for field in PROPERTY_FIELDS:
            items = [item for item in assertions if item["property_name"] == field]
            if not items:
                continue
            versions = {json.dumps(item["version"], ensure_ascii=False, sort_keys=True)
                        for item in items}
            if len(versions) != 1:
                raise ValueError(f"同 ID 属性版本冲突: {eid}/{field}")
            property_versions[field] = items[0]["version"]
            if field == "specific_forms":
                resolved[field] = sorted({form for item in items for form in item["value"]})
            else:
                values = {json.dumps(item["value"], ensure_ascii=False, sort_keys=True)
                          for item in items}
                if len(values) != 1:
                    raise ValueError(f"同 ID 属性冲突: {eid}/{field}")
                resolved[field] = items[0]["value"]
        node = {"canonical_id": eid, "entity_id": eid, "scope": scope,
                "corp_id": corp, "external_identity_key": state.get("external_identity_key"),
                "canonical_name": canonical_name,
                "entity_type": next(iter(types)),
                "mention_ids": sorted({row["mention_id"] for row, _ in group}),
                "article_ids": sorted({row["article_id"] for row, _ in group if row.get("article_id")}),
                "observed_in_corp": sorted({str(row["corp_observation_id"]) for row, _ in group
                                             if row.get("corp_observation_id")}),
                "run_id": run_id, "contract_version": CONTRACT_VERSION,
                **resolved, "property_versions": property_versions,
                "property_assertions": sorted(assertions,
                    key=lambda x: (x["property_name"], x["decision_id"], x["mention_id"])),
                "property_decision_ids": sorted({item["decision_id"] for item in assertions})}
        nodes.append(node)
    node_ids = {node["canonical_id"] for node in nodes}
    nodes_by_id = {node["canonical_id"]: node for node in nodes}
    if len(node_ids) != len(nodes):
        raise ValueError("图节点 ID 碰撞")
    edges_by_key: dict[str, dict] = {}
    accepted_facts = 0
    revoked_facts = 0
    seen_facts = set()
    effective = _effective_fact_statuses(decision_events or [])
    for fact in facts:
        if not fixture_only and (not fact.get("run_id") or fact.get("contract_version") != CONTRACT_VERSION):
            raise ValueError("事实缺派生代次或合同版本")
        fid = fact.get("fact_id")
        if not fid or fid in seen_facts:
            raise ValueError("事实 ID 缺失或重复")
        seen_facts.add(fid)
        status_entry = effective.get(fid)
        if not fixture_only and fact.get("status") == "accepted" and not status_entry:
            raise ValueError(f"accepted 事实缺决议事件: {fid}")
        status = status_entry[0] if status_entry else fact.get("status")
        if status != "accepted":
            if fact.get("status") == "accepted":
                revoked_facts += 1
            continue
        if not fixture_only and fact.get("status") != "accepted":
            raise ValueError(f"事实状态与有效决议不一致: {fid}")
        accepted_facts += 1
        head = identity_by_mention.get(fact.get("head_mention_id"))
        tail = identity_by_mention.get(fact.get("tail_mention_id"))
        if not head or not tail or not head.get("canonical_id") or not tail.get("canonical_id"):
            raise ValueError(f"accepted 事实端点身份未决: {fact.get('fact_id')}")
        head_observation = observation_by_mention.get(fact.get("head_mention_id"))
        tail_observation = observation_by_mention.get(fact.get("tail_mention_id"))
        if not head_observation or not tail_observation or \
                head_observation.get("article_id") != fact.get("article_id") or \
                tail_observation.get("article_id") != fact.get("article_id"):
            raise ValueError(f"accepted 事实 mention 与文章不一致: {fid}")
        if not fixture_only and (not fact.get("corp_observation_id") or
                                 fact.get("modality") != "actual"):
            raise ValueError(f"accepted 事实缺观察作用域或实际语气: {fid}")
        h, t = head["canonical_id"], tail["canonical_id"]
        if (fact.get("head_canonical_id"), fact.get("tail_canonical_id")) != (h, t):
            raise ValueError(f"accepted 事实端点与当前身份决议不一致: {fact.get('fact_id')}")
        if h not in node_ids or t not in node_ids:
            raise ValueError(f"图端点缺节点: {fact.get('fact_id')}")
        pred = fact.get("final_predicate_id")
        if not pred or pred not in approved_predicate_ids or pred in FORBIDDEN:
            raise ValueError(f"accepted 事实谓词未审: {fact.get('fact_id')}")
        if not fixture_only:
            spec = (predicate_specs or {}).get(pred)
            if not spec or fact.get("upper_class") != spec.get("upper_class") or \
                    fact.get("direction") != spec.get("direction"):
                raise ValueError(f"accepted 事实谓词上类/方向与 KB 冲突: {fid}")
            if nodes_by_id[h]["entity_type"] not in spec["allowed_head_types"] or \
                    nodes_by_id[t]["entity_type"] not in spec["allowed_tail_types"]:
                raise ValueError(f"accepted 事实端点类型不符合 KB: {fid}")
        if not fact.get("decision_ids") or not fact.get("evidence_ids") or not fact.get("raw_triple_id"):
            raise ValueError(f"accepted 事实缺少决议或证据链: {fact.get('fact_id')}")
        if not fact.get("upper_class") or not fact.get("direction"):
            raise ValueError(f"accepted 事实缺少上类或方向: {fact.get('fact_id')}")
        if h == t:
            raise ValueError(f"accepted 事实形成自环: {fact.get('fact_id')}")
        key = _fact_key(fact)
        edge = edges_by_key.setdefault(key, {
            "canonical_fact_key": key, "head_id": h, "tail_id": t,
            "split_group_key": _split_key(h, pred, t),
            "head_canonical_id": h, "tail_canonical_id": t,
            "predicate_id": pred, "predicate": pred,
            "upper_class": fact.get("upper_class"), "direction": fact.get("direction"),
            "value": fact.get("value"), "unit": fact.get("unit"),
            "time": fact.get("time"), "modality": fact.get("modality"),
            "fact_ids": [], "raw_triple_ids": [], "article_ids": [],
            "corp_observation_ids": [], "source_row_ids": [],
            "evidence_ids": [], "decision_ids": [], "status": "accepted",
            "run_id": run_id, "contract_version": CONTRACT_VERSION})
        for field, values in (("fact_ids", [fact.get("fact_id")]),
                              ("raw_triple_ids", [fact["raw_triple_id"]]),
                              ("article_ids", [fact.get("article_id")]),
                              ("corp_observation_ids", [fact.get("corp_observation_id")]),
                              ("source_row_ids", fact.get("source_row_ids") or []),
                              ("evidence_ids", fact["evidence_ids"]),
                              ("decision_ids", [*fact["decision_ids"],
                                                status_entry[1]] if status_entry else fact["decision_ids"])):
            edge[field].extend(value for value in values if value is not None)
    edges = sorted(edges_by_key.values(), key=lambda e: e["canonical_fact_key"])
    for edge in edges:
        for field in ("fact_ids", "raw_triple_ids", "article_ids", "corp_observation_ids",
                      "source_row_ids", "evidence_ids", "decision_ids"):
            edge[field] = sorted(set(edge[field]))
    if any(e["head_id"] not in node_ids or e["tail_id"] not in node_ids for e in edges):
        raise ValueError("图端点对账失败")
    return {"nodes": nodes, "edges": edges,
            "reconciliation": {"accepted_facts": accepted_facts,
                               "graph_edges": len(edges),
                               "accepted_fact_lineage": sum(len(e["fact_ids"]) for e in edges),
                               "endpoint_orphans": 0,
                               "revoked_or_downgraded_facts": revoked_facts,
                               "deduplicated_facts": accepted_facts - len(edges)}}


def company_slices(nodes: list[dict], edges: list[dict]) -> tuple[dict[str, dict], dict]:
    """Retain incident third parties while counting only enterprise-owned nodes."""
    by_id = {node["canonical_id"]: node for node in nodes}
    if len(by_id) != len(nodes):
        raise ValueError("节点 ID 重复")
    corps = sorted({str(n["corp_id"]) for n in nodes if n.get("scope") == "enterprise"})
    slices = {}
    for corp in corps:
        owned = {eid for eid, node in by_id.items()
                 if node.get("scope") == "enterprise" and str(node.get("corp_id")) == corp}
        incident = [edge for edge in edges if edge["head_id"] in owned or edge["tail_id"] in owned]
        selected = owned | {eid for edge in incident for eid in (edge["head_id"], edge["tail_id"])}
        slice_nodes = [by_id[eid] for eid in sorted(selected)]
        if any(edge["head_id"] not in selected or edge["tail_id"] not in selected for edge in incident):
            raise ValueError(f"企业切片悬空边: {corp}")
        slices[corp] = {"nodes": slice_nodes, "edges": incident,
                        "denominator_node_ids": sorted(owned),
                        "counts": {"denominator_nodes": len(owned),
                                   "connected_external_nodes": sum(by_id[eid]["scope"] == "third_party"
                                                                   for eid in selected),
                                   "slice_nodes": len(selected), "edges": len(incident)}}
    report = {"global_nodes": len(nodes), "global_edges": len(edges),
              "enterprise_denominator_nodes": sum(n.get("scope") == "enterprise" for n in nodes),
              "third_party_nodes": sum(n.get("scope") == "third_party" for n in nodes),
              "corp_slices": {corp: value["counts"] for corp, value in slices.items()}}
    if sum(item["counts"]["denominator_nodes"] for item in slices.values()) != \
            report["enterprise_denominator_nodes"]:
        raise ValueError("企业分母对账失败")
    return slices, report
