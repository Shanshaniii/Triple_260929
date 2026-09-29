"""Strict P1-v1 graph projection and company-slice reconciliation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from identity_ledger import CONTRACT_VERSION

FORBIDDEN = {"SAME_AS", "SIMILAR_TO", "has_form", "HAS_CONCEPT"}
PROPERTY_FIELDS = ("concept_id", "concept_label", "specific_forms", "specific_label",
                   "broad_label", "general_tech_domain", "induced_tech_domain")


def _fact_key(fact: dict) -> str:
    parts = [fact["head_canonical_id"], fact["final_predicate_id"],
             fact["tail_canonical_id"], fact.get("value"), fact.get("unit"),
             fact.get("time"), fact.get("modality"), fact.get("direction")]
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return "gfact:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _licensed_properties(row: dict) -> dict:
    """Load only externally approved property assignments; null is the default."""
    approved = row.get("property_review_status") == "approved" and bool(row.get("property_decision_id"))
    if not approved and any(row.get(key) is not None for key in PROPERTY_FIELDS):
        raise ValueError("未审 concept/SpecificForms/技术域属性不得进入正式图")
    props = {key: row.get(key) if approved else None for key in PROPERTY_FIELDS}
    props["property_version"] = row.get("property_version") if approved else None
    props["property_decision_id"] = row.get("property_decision_id") if approved else None
    return props


def project_graph(entities: list[dict], identities: list[dict], facts: list[dict],
                  approved_predicate_ids: set[str], *, run_id: str,
                  fixture_only: bool = False) -> dict:
    """Build graph tables from effective reviewed identities and accepted facts.

    ``entities`` are entity observations keyed by mention_id.  Unknown or
    unresolved mentions remain outside the node table.  No candidate table is
    consulted by this function.
    """
    if not run_id:
        raise ValueError("图代次缺失")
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
    for row in entities:
        if not fixture_only and (not row.get("run_id") or row.get("contract_version") != CONTRACT_VERSION):
            raise ValueError("实体观察缺派生代次或合同版本")
        mid = row.get("mention_id")
        if not mid or mid not in identity_by_mention:
            raise ValueError(f"实体观察缺少身份记录: {mid}")
        if mid in seen_observations:
            raise ValueError(f"实体观察 mention_id 重复: {mid}")
        seen_observations.add(mid)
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
        for row, other in group[1:]:
            if (other["scope"], other.get("corp_id"), other.get("external_identity_key")) != \
                    (scope, corp, state.get("external_identity_key")):
                raise ValueError(f"同 ID 作用域冲突: {eid}")
            if row.get("type") and first.get("type") and row["type"] != first["type"]:
                raise ValueError(f"同 ID 类型冲突: {eid}")
        properties = [_licensed_properties(row) for row, _ in group]
        nonempty = [p for p in properties if p["property_decision_id"]]
        if nonempty and any(p != nonempty[0] for p in nonempty):
            raise ValueError(f"同 ID 属性冲突: {eid}")
        node = {"canonical_id": eid, "entity_id": eid, "scope": scope,
                "corp_id": corp, "external_identity_key": state.get("external_identity_key"),
                "canonical_name": first.get("canonical_name") or first.get("surface"),
                "entity_type": first.get("type") or first.get("final_type"),
                "mention_ids": sorted({row["mention_id"] for row, _ in group}),
                "article_ids": sorted({row["article_id"] for row, _ in group if row.get("article_id")}),
                "observed_in_corp": sorted({str(row["corp_observation_id"]) for row, _ in group
                                             if row.get("corp_observation_id")}),
                "run_id": run_id, "contract_version": CONTRACT_VERSION,
                **(nonempty[0] if nonempty else _licensed_properties({}))}
        nodes.append(node)
    node_ids = {node["canonical_id"] for node in nodes}
    if len(node_ids) != len(nodes):
        raise ValueError("图节点 ID 碰撞")
    edges_by_key: dict[str, dict] = {}
    accepted_facts = 0
    seen_facts = set()
    for fact in facts:
        if not fixture_only and (not fact.get("run_id") or fact.get("contract_version") != CONTRACT_VERSION):
            raise ValueError("事实缺派生代次或合同版本")
        fid = fact.get("fact_id")
        if not fid or fid in seen_facts:
            raise ValueError("事实 ID 缺失或重复")
        seen_facts.add(fid)
        if fact.get("status") != "accepted":
            continue
        accepted_facts += 1
        head = identity_by_mention.get(fact.get("head_mention_id"))
        tail = identity_by_mention.get(fact.get("tail_mention_id"))
        if not head or not tail or not head.get("canonical_id") or not tail.get("canonical_id"):
            raise ValueError(f"accepted 事实端点身份未决: {fact.get('fact_id')}")
        h, t = head["canonical_id"], tail["canonical_id"]
        if (fact.get("head_canonical_id"), fact.get("tail_canonical_id")) != (h, t):
            raise ValueError(f"accepted 事实端点与当前身份决议不一致: {fact.get('fact_id')}")
        if h not in node_ids or t not in node_ids:
            raise ValueError(f"图端点缺节点: {fact.get('fact_id')}")
        pred = fact.get("final_predicate_id")
        if not pred or pred not in approved_predicate_ids or pred in FORBIDDEN:
            raise ValueError(f"accepted 事实谓词未审: {fact.get('fact_id')}")
        if not fact.get("decision_ids") or not fact.get("evidence_ids") or not fact.get("raw_triple_id"):
            raise ValueError(f"accepted 事实缺少决议或证据链: {fact.get('fact_id')}")
        if not fact.get("upper_class") or not fact.get("direction"):
            raise ValueError(f"accepted 事实缺少上类或方向: {fact.get('fact_id')}")
        if h == t:
            raise ValueError(f"accepted 事实形成自环: {fact.get('fact_id')}")
        key = _fact_key(fact)
        edge = edges_by_key.setdefault(key, {
            "canonical_fact_key": key, "head_id": h, "tail_id": t,
            "head_canonical_id": h, "tail_canonical_id": t,
            "predicate_id": pred, "predicate": pred,
            "upper_class": fact.get("upper_class"), "direction": fact.get("direction"),
            "value": fact.get("value"), "unit": fact.get("unit"),
            "time": fact.get("time"), "modality": fact.get("modality"),
            "fact_ids": [], "raw_triple_ids": [], "article_ids": [],
            "evidence_ids": [], "decision_ids": [], "status": "accepted",
            "run_id": run_id, "contract_version": CONTRACT_VERSION})
        for field, values in (("fact_ids", [fact.get("fact_id")]),
                              ("raw_triple_ids", [fact["raw_triple_id"]]),
                              ("article_ids", [fact.get("article_id")]),
                              ("evidence_ids", fact["evidence_ids"]),
                              ("decision_ids", fact["decision_ids"])):
            edge[field].extend(value for value in values if value is not None)
    edges = sorted(edges_by_key.values(), key=lambda e: e["canonical_fact_key"])
    for edge in edges:
        for field in ("fact_ids", "raw_triple_ids", "article_ids", "evidence_ids", "decision_ids"):
            edge[field] = sorted(set(edge[field]))
    if any(e["head_id"] not in node_ids or e["tail_id"] not in node_ids for e in edges):
        raise ValueError("图端点对账失败")
    return {"nodes": nodes, "edges": edges,
            "reconciliation": {"accepted_facts": accepted_facts,
                               "graph_edges": len(edges),
                               "accepted_fact_lineage": sum(len(e["fact_ids"]) for e in edges),
                               "endpoint_orphans": 0,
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
