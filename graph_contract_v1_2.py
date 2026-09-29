"""P4 graph projection for P1-v1.2 occurrence/relevance and attribute ledgers."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

from contracts.v1_2_identity import (CONTRACT, canonical_bytes, canonical_fact_key,
                                     sha256_text, split_group_key, stable_id)
from extract_batch import TYPE_24
from identity_ledger_v1_2 import identity_states_v1_2, replay_events_v1_2

SYNTHETIC_NAMESPACE = "synthetic:p1-v1.2"
META = ("run_id", "contract_version", "input_sha256", "code_commit", "kb_versions")
TABLES = ("source_rows", "corp_observations", "articles", "mentions", "evidence",
          "fact_occurrences", "fact_observations", "attribute_assertions",
          "external_identity_registry")
FORBIDDEN_PREDICATES = {"OTHER", "unmapped", "pending", "has_form", "SAME_AS",
                        "SIMILAR_TO", "HAS_CONCEPT"}
ATTRIBUTE_KINDS = {"concept_id", "concept_label", "specific_label", "broad_label",
                   "SpecificForms", "general_tech_domain", "induced_tech_domain"}


def _unique(rows: list[dict], field: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        key = row.get(field)
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"missing or duplicate {field}: {key}")
        result[key] = row
    return result


def _meta(data: dict, cutoff: int) -> dict:
    return {**{key: data[key] for key in META},
            "decision_cutoff_seq": cutoff, "as_of_run_id": data["run_id"],
            "fixture_only": data.get("fixture_only", False),
            "fixture_namespace": data.get("fixture_namespace")}


def _validate_generation(data: dict, cutoff: int) -> None:
    if data.get("contract_version") != CONTRACT or not all(data.get(k) for k in META):
        raise ValueError("P1-v1.2 generation metadata incomplete")
    if data.get("as_of_run_id") != data["run_id"]:
        raise ValueError("as_of_run_id differs from event run")
    if not isinstance(data["kb_versions"], dict) or not data["kb_versions"]:
        raise ValueError("KB versions missing")
    fixture = data.get("fixture_only") is True
    if fixture:
        if (data.get("fixture_namespace") != SYNTHETIC_NAMESPACE or
                data["input_sha256"] != sha256_text("P1-v1.2 synthetic CSV\n")):
            raise ValueError("fixture namespace or synthetic digest mismatch")
    else:
        if (data.get("fixture_only") not in (None, False) or data.get("fixture_namespace") or
                data["input_sha256"] == sha256_text("P1-v1.2 synthetic CSV\n") or
                len(data["input_sha256"]) != 64 or
                any(str(v).startswith("fixture") for v in data["kb_versions"].values())):
            raise ValueError("synthetic asset in formal graph")
    for table in TABLES + ("decision_events",):
        if not isinstance(data.get(table), list):
            raise ValueError(f"v1.2 input table missing: {table}")
        for row in data[table]:
            if table != "decision_events" and any(row.get(k) != data[k] for k in META):
                raise ValueError(f"mixed generation metadata: {table}")
            if table != "decision_events":
                if fixture and (row.get("fixture_only") is not True or
                                row.get("fixture_namespace") != SYNTHETIC_NAMESPACE):
                    raise ValueError(f"fixture marker lost: {table}")
                if not fixture and (row.get("fixture_only") or row.get("fixture_namespace") or
                                    row.get("namespace") == SYNTHETIC_NAMESPACE):
                    raise ValueError(f"synthetic row in formal graph: {table}")
    if not isinstance(cutoff, int) or cutoff < 1 or cutoff > len(data["decision_events"]):
        raise ValueError("decision cutoff absent from ledger")


def _collections(data: dict) -> dict:
    indexed = {name: _unique(data[name], key) for name, key in (
        ("source_rows", "source_row_id"), ("corp_observations", "corp_observation_id"),
        ("articles", "article_id"), ("mentions", "mention_id"),
        ("evidence", "evidence_id"), ("fact_occurrences", "fact_occurrence_id"),
        ("fact_observations", "fact_observation_id"),
        ("attribute_assertions", "attribute_assertion_id"))}
    namespaces = {row.get("namespace") for row in data["source_rows"]}
    if len(namespaces) != 1 or not next(iter(namespaces)):
        raise ValueError("source namespace mixed or missing")
    namespace = next(iter(namespaces))
    if data.get("fixture_only") and namespace != SYNTHETIC_NAMESPACE:
        raise ValueError("fixture source namespace mismatch")
    indexed["namespace"] = namespace
    for source in indexed["source_rows"].values():
        expected = stable_id("source_row", namespace, data["input_sha256"], source["row_number"])
        if source["source_row_id"] != expected:
            raise ValueError("source row ID does not follow v1.2 tuple")
    for obs in indexed["corp_observations"].values():
        source = indexed["source_rows"].get(obs.get("source_row_id"))
        if (not source or obs.get("article_id") != source.get("article_id") or
                obs.get("corp_observation_id") != stable_id(
                    "corp_observation", obs["source_row_id"], obs["observation_corp_id"])):
            raise ValueError("corp observation source/article/ID mismatch")
    if (len(indexed["source_rows"]) != len(indexed["corp_observations"]) or
            {row["source_row_id"] for row in indexed["corp_observations"].values()} !=
            set(indexed["source_rows"])):
        raise ValueError("source row to corp observation is not one-to-one")
    for source in indexed["source_rows"].values():
        obs = indexed["corp_observations"].get(source.get("corp_observation_id"))
        if not obs or obs["source_row_id"] != source["source_row_id"]:
            raise ValueError("source row observation reverse FK mismatch")
    for article in indexed["articles"].values():
        if (article.get("body_sha256") != sha256_text(article.get("body", "")) or
                article["article_id"] != stable_id("article", namespace, article["body_sha256"])):
            raise ValueError("article body/ID mismatch")
    for bridge in indexed["fact_observations"].values():
        fact = indexed["fact_occurrences"].get(bridge.get("fact_occurrence_id"))
        obs = indexed["corp_observations"].get(bridge.get("corp_observation_id"))
        if (not fact or not obs or fact["article_id"] != obs["article_id"] or
                bridge.get("source_row_id") != obs["source_row_id"] or
                bridge["fact_observation_id"] != stable_id(
                    "fact_observation", fact["fact_occurrence_id"], obs["corp_observation_id"])):
            raise ValueError("fact observation cross-article/source or ID mismatch")
    return indexed


def _validate_event_targets(data: dict, idx: dict) -> None:
    predicate_rows = data.get("fixture_predicate_kb") if data.get("fixture_only") else data.get("predicate_kb")
    predicates = _unique(predicate_rows or [], "predicate_id")
    registry = _unique(data["external_identity_registry"], "external_identity_key")
    targets = {
        ("source_row", "qualification"): idx["source_rows"],
        ("predicate", "predicate_kb"): predicates,
        ("external_identity_key", "identity_registry"): registry,
        ("mention", "type"): idx["mentions"],
        ("mention", "identity"): idx["mentions"],
        ("fact_occurrence", "fact_status"): idx["fact_occurrences"],
        ("fact_observation", "relevance"): idx["fact_observations"],
        ("attribute_assertion", "attribute_status"): idx["attribute_assertions"],
    }
    for event in data["decision_events"]:
        target = targets.get((event.get("target_kind"), event.get("stage")))
        if target is None or event.get("target_id") not in target:
            raise ValueError("decision event target/stage has no source row")


def _reviewed_types_at_cutoff(data: dict, idx: dict, states: dict,
                              cutoff: int) -> dict[str, str]:
    """Use the decision ledger as the source of endpoint types at this cutoff."""
    result = {}
    for mid, mention in idx["mentions"].items():
        decision = states.get(("mention", mid, "type"))
        if decision is None:
            continue
        if (not isinstance(decision, dict) or decision.get("final_type") not in TYPE_24 or
                (decision["final_type"] == "未知" and not decision.get("type_reason_code"))):
            raise ValueError("mention type decision invalid at cutoff")
        if cutoff == data["decision_cutoff_seq"] and decision != {
                "final_type": mention.get("final_type"),
                "type_reason_code": mention.get("type_reason_code")}:
            raise ValueError("mention type row differs from cutoff decision")
        result[mid] = decision["final_type"]
    return result


def _validate_identity_and_facts(data: dict, idx: dict, states: dict, identities: dict,
                                 reviewed_types: dict[str, str], cutoff: int) -> dict[str, dict]:
    predicate_rows = data.get("fixture_predicate_kb") if data.get("fixture_only") else data.get("predicate_kb")
    if not isinstance(predicate_rows, list):
        raise ValueError("reviewed predicate KB table missing")
    predicates = _unique(predicate_rows, "predicate_id")
    for pred in predicates.values():
        if any(pred.get(k) != data[k] for k in META):
            raise ValueError("predicate KB generation mismatch")
        if data.get("fixture_only"):
            if pred.get("review_status") != "fixture_approved":
                raise ValueError("fixture predicate not approved")
        elif (pred.get("review_status") != "approved" or
              not pred.get("decision_id") or not pred.get("version") or
              not isinstance(pred.get("allowed_numeric_roles"), list) or
              not pred.get("allowed_head_types") or not pred.get("allowed_tail_types") or
              not pred.get("direction") or not pred.get("upper_class")):
            raise ValueError("formal predicate KB lacks review/type/role gate")
        decision = states.get(("predicate", pred["predicate_id"], "predicate_kb"))
        if not decision or decision.get("status") != "approved":
            raise ValueError("predicate not approved at decision cutoff")
        history = [e for e in data["decision_events"][:cutoff] if
                   (e["target_kind"], e["target_id"], e["stage"]) ==
                   ("predicate", pred["predicate_id"], "predicate_kb")]
        if pred.get("decision_id") != history[-1]["decision_id"]:
            raise ValueError("predicate KB decision does not match cutoff ledger")
    for fact in idx["fact_occurrences"].values():
        fid = fact["fact_occurrence_id"]
        if (fid != stable_id("fact_occurrence", fact["article_id"], fact["raw_triple_id"],
                            fact["head_mention_id"], fact["tail_mention_id"]) or
                fact.get("canonical_fact_key") != canonical_fact_key(fact) or
                fact.get("split_group_key") != split_group_key(fact)):
            raise ValueError("fact occurrence ID or canonical/split key mismatch")
        head = idx["mentions"].get(fact.get("head_mention_id"))
        tail = idx["mentions"].get(fact.get("tail_mention_id"))
        if (not head or not tail or any(m.get("article_id") != fact["article_id"] or
                                        m.get("raw_triple_id") != fact["raw_triple_id"]
                                        for m in (head, tail))):
            raise ValueError("fact occurrence mention/article mismatch")
        if not fact.get("evidence_ids") or any(e not in idx["evidence"] for e in fact["evidence_ids"]):
            raise ValueError("fact evidence missing")
        for evid in fact["evidence_ids"]:
            if idx["evidence"][evid]["article_id"] != fact["article_id"]:
                raise ValueError("fact evidence cross-article")
        effective = states.get(("fact_occurrence", fid, "fact_status"))
        if not effective or effective.get("status") != "accepted":
            continue
        if (head["mention_id"] not in reviewed_types or
                tail["mention_id"] not in reviewed_types):
            raise ValueError("accepted fact endpoint lacks reviewed type at cutoff")
        if fact.get("numeric_evidence") and reviewed_types[tail["mention_id"]] != "指标":
            raise ValueError("accepted numeric fact tail lacks reviewed indicator type")
        differentiators = ("direction", "value_role", "value", "unit",
                           "comparison_kind", "comparison_period", "measurement_period",
                           "event_time", "assertion_state")
        if any(fact.get(field) in ("", "unresolved") for field in differentiators):
            raise ValueError("accepted fact uses non-null placeholder in canonical key")
        if (fact.get("assertion_state") != "actual_candidate" or
                fact.get("predicate_id") in FORBIDDEN_PREDICATES or
                fact.get("predicate_id") not in predicates or
                identities[head["mention_id"]]["scope"] == "unresolved" or
                identities[tail["mention_id"]]["scope"] == "unresolved" or
                fact["head_canonical_id"] != identities[head["mention_id"]]["canonical_id"] or
                fact["tail_canonical_id"] != identities[tail["mention_id"]]["canonical_id"] or
                fact["head_canonical_id"] == fact["tail_canonical_id"]):
            raise ValueError("accepted fact has unreviewed predicate/identity or invalid endpoints")
        pred = predicates[fact["predicate_id"]]
        if fact.get("value_role") is not None and fact["value_role"] not in pred["allowed_numeric_roles"]:
            raise ValueError("accepted numeric role not licensed by predicate KB")
        if not data.get("fixture_only") and (
                reviewed_types[head["mention_id"]] not in pred["allowed_head_types"] or
                reviewed_types[tail["mention_id"]] not in pred["allowed_tail_types"] or
                fact.get("direction") != pred["direction"]):
            raise ValueError("accepted fact predicate endpoint or direction mismatch")
    return predicates


def _project_attributes(data: dict, idx: dict, states: dict, identities: dict,
                        cutoff: int) -> tuple[list[dict], dict[str, dict]]:
    rows = []
    active: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for attr in idx["attribute_assertions"].values():
        aid = attr["attribute_assertion_id"]
        mention = idx["mentions"].get(attr.get("mention_id"))
        obs = idx["corp_observations"].get(attr.get("corp_observation_id"))
        if (attr.get("attribute_kind") not in ATTRIBUTE_KINDS or not mention or not obs or
                attr.get("article_id") != mention["article_id"] or
                attr["article_id"] != obs["article_id"] or
                attr.get("source_row_id") != obs["source_row_id"] or
                attr.get("canonical_id") != identities[mention["mention_id"]]["canonical_id"] or
                aid != stable_id("attribute_assertion", attr["canonical_id"],
                                 attr["attribute_kind"], attr["value_id_or_literal"],
                                 attr["mention_id"], attr["article_id"],
                                 attr["corp_observation_id"])):
            raise ValueError("attribute assertion source/identity/ID mismatch")
        if (not attr.get("kb_version") or
                attr["kb_version"] not in data["kb_versions"].values() or
                not attr.get("evidence_ids") or
                any(e not in idx["evidence"] or
                    idx["evidence"][e]["article_id"] != attr["article_id"]
                    for e in attr["evidence_ids"])):
            raise ValueError("attribute assertion KB/evidence missing")
        start, end = attr.get("valid_from_seq"), attr.get("valid_through_seq")
        if start is not None and (not isinstance(start, int) or start < 1 or
                                  (end is not None and
                                   (not isinstance(end, int) or end <= start))):
            raise ValueError("attribute validity interval invalid")
        history = [e for e in data["decision_events"] if
                   (e["target_kind"], e["target_id"], e["stage"]) ==
                   ("attribute_assertion", aid, "attribute_status")]
        approvals = [e["ledger_seq"] for e in history if e["after"].get("status") == "approved"]
        revocations = [e["ledger_seq"] for e in history if e["after"].get("status") == "revoked"]
        if not history:
            if (attr.get("status") != "pending" or attr.get("decision_id") is not None or
                    start is not None or end is not None):
                raise ValueError("pending attribute carries false approval interval")
        elif not approvals:
            if (attr.get("status") != "pending" or start is not None or end is not None or
                    attr.get("decision_id") != history[-1]["decision_id"] or
                    any(e["after"].get("status") != "pending" for e in history)):
                raise ValueError("pending attribute event/interval mismatch")
        elif (start != approvals[0] or
              end != (revocations[0] if revocations else None) or
              attr.get("decision_id") != history[-1]["decision_id"] or
              attr.get("status") != history[-1]["after"].get("status")):
            raise ValueError("attribute validity/status does not match event history")
        effective = states.get(("attribute_assertion", aid, "attribute_status"))
        status = effective.get("status") if effective else "pending"
        if status not in {"pending", "approved", "revoked"}:
            raise ValueError("attribute event status invalid")
        in_interval = start is not None and cutoff >= start and (end is None or cutoff < end)
        if in_interval and status == "approved":
            active[attr["canonical_id"]][attr["attribute_kind"]].append(attr)
        rows.append({**attr, "effective_status": status,
                     "active_at_cutoff": in_interval and status == "approved"})
    flat: dict[str, dict] = {}
    for canonical, by_kind in active.items():
        values = {kind: None for kind in ATTRIBUTE_KINDS}
        conflicts = []
        for kind, assertions in by_kind.items():
            distinct = {canonical_bytes(a["value_id_or_literal"]): a["value_id_or_literal"]
                        for a in assertions}
            if kind == "SpecificForms":
                values[kind] = sorted(distinct.values())
            elif len(distinct) == 1:
                values[kind] = next(iter(distinct.values()))
            else:
                conflicts.append(kind)
        flat[canonical] = {"values": values, "attribute_conflicts": sorted(conflicts)}
    return rows, flat


def _summarize_paths(edge: dict) -> None:
    paths = edge["provenance_paths"]
    if not paths:
        raise ValueError("graph edge without relevant provenance")
    paths.sort(key=canonical_bytes)
    if len({canonical_bytes(path) for path in paths}) != len(paths):
        raise ValueError("duplicate graph provenance path")
    for output, key in (("fact_occurrence_ids", "fact_occurrence_id"),
                        ("article_ids", "article_id"), ("evidence_ids", "evidence_id"),
                        ("observation_ids", "corp_observation_id"),
                        ("source_row_ids", "source_row_id")):
        edge[output] = sorted({path[key] for path in paths})
    edge["decision_ids"] = sorted({path[key] for path in paths
                                   for key in ("fact_decision_id", "relevance_decision_id")})


def company_slices_v1_2(nodes: list[dict], edges: list[dict],
                        observations: dict[str, dict]) -> tuple[dict[str, dict], dict]:
    by_id = _unique(nodes, "canonical_id")
    corps = sorted({node["corp_id"] for node in nodes
                    if node["scope"] == "enterprise"})
    slices = {}
    for corp in corps:
        owned = {eid for eid, node in by_id.items()
                 if node["scope"] == "enterprise" and node["corp_id"] == corp}
        selected_edges = []
        for edge in edges:
            if edge["head"] not in owned and edge["tail"] not in owned:
                continue
            paths = [path for path in edge["provenance_paths"]
                     if observations[path["corp_observation_id"]]["observation_corp_id"] == corp]
            if paths:
                copy = {**edge, "provenance_paths": deepcopy(paths)}
                _summarize_paths(copy)
                selected_edges.append(copy)
        selected = owned | {node_id for edge in selected_edges
                            for node_id in (edge["head"], edge["tail"])}
        slices[corp] = {"nodes": [by_id[eid] for eid in sorted(selected)],
                        "edges": selected_edges,
                        "denominator_node_ids": sorted(owned),
                        "counts": {"denominator_nodes": len(owned),
                                   "slice_nodes": len(selected),
                                   "edges": len(selected_edges),
                                   "connected_external_nodes": sum(
                                       by_id[eid]["scope"] == "third_party" for eid in selected)}}
    report = {"global_nodes": len(nodes), "global_edges": len(edges),
              "enterprise_denominator_nodes": sum(n["scope"] == "enterprise" for n in nodes),
              "third_party_nodes": sum(n["scope"] == "third_party" for n in nodes),
              "corp_slices": {corp: row["counts"] for corp, row in slices.items()}}
    return slices, report


def project_graph_v1_2(data: dict, *, cutoff_seq: int | None = None) -> dict:
    """Build one immutable P4 graph generation from same-run upstream ledgers."""
    cutoff = data.get("decision_cutoff_seq") if cutoff_seq is None else cutoff_seq
    _validate_generation(data, cutoff)
    idx = _collections(data)
    _validate_event_targets(data, idx)
    states, latest = replay_events_v1_2(data["decision_events"], run_id=data["run_id"],
                                          cutoff_seq=cutoff)
    reviewed_types = _reviewed_types_at_cutoff(data, idx, states, cutoff)
    identities = identity_states_v1_2(data["mentions"], data["decision_events"],
                                       data["external_identity_registry"],
                                       run_id=data["run_id"], cutoff_seq=cutoff,
                                       namespace=idx["namespace"])
    identity_rows = [{"mention_id": mention["mention_id"],
                      "article_id": mention["article_id"],
                      **identities[mention["mention_id"]], **_meta(data, cutoff)}
                     for mention in sorted(data["mentions"], key=lambda row: row["mention_id"])]
    _validate_identity_and_facts(data, idx, states, identities, reviewed_types, cutoff)
    attrs, flat_attrs = _project_attributes(data, idx, states, identities, cutoff)
    nodes_by_id = {}
    for mention in data["mentions"]:
        state = identities[mention["mention_id"]]
        if state["scope"] == "unresolved":
            continue
        eid = state["canonical_id"]
        item = nodes_by_id.setdefault(eid, {
            "canonical_id": eid, "entity_id": eid, "scope": state["scope"],
            "corp_id": state["corp_id"], "external_identity_key": state["external_identity_key"],
            "canonical_name": mention.get("surface") or mention.get("raw_name"),
            "entity_type": reviewed_types.get(mention["mention_id"]), "mention_ids": [],
            "article_ids": [], **_meta(data, cutoff)})
        if (item["scope"], item["corp_id"], item["external_identity_key"]) != (
                state["scope"], state["corp_id"], state["external_identity_key"]):
            raise ValueError("canonical ID crosses identity scopes")
        item["mention_ids"].append(mention["mention_id"])
        item["article_ids"].append(mention["article_id"])
    for eid, node in nodes_by_id.items():
        node["mention_ids"] = sorted(set(node["mention_ids"]))
        node["article_ids"] = sorted(set(node["article_ids"]))
        property_state = flat_attrs.get(eid, {"values": {k: None for k in ATTRIBUTE_KINDS},
                                         "attribute_conflicts": []})
        node.update(property_state["values"])
        node["attribute_conflicts"] = property_state["attribute_conflicts"]
        node["property_review_status"] = (
            "review" if property_state["attribute_conflicts"] else
            "approved" if any(value is not None for value in property_state["values"].values())
            else None)
        node["attribute_assertion_ids"] = sorted(
            a["attribute_assertion_id"] for a in attrs if a["canonical_id"] == eid)
    edges_by_key = {}
    held = []
    backlinks = []
    bridges_by_fact = defaultdict(list)
    for bridge in idx["fact_observations"].values():
        bridges_by_fact[bridge["fact_occurrence_id"]].append(bridge)
        anchor_seq = bridge.get("decision_cutoff_seq")
        if bridge.get("decision_id") is None:
            if (bridge.get("relevance_status") != "review" or anchor_seq is not None or
                    any(e["target_kind"] == "fact_observation" and
                        e["target_id"] == bridge["fact_observation_id"] and
                        e["stage"] == "relevance" for e in data["decision_events"])):
                raise ValueError("undecided fact observation must remain review")
        elif (not isinstance(anchor_seq, int) or
              not 1 <= anchor_seq <= len(data["decision_events"]) or
              data["decision_events"][anchor_seq - 1].get("decision_id") != bridge["decision_id"] or
              data["decision_events"][anchor_seq - 1].get("target_id") != bridge["fact_observation_id"] or
              data["decision_events"][anchor_seq - 1].get("after", {}).get("status") !=
              bridge.get("relevance_status")):
            raise ValueError("fact observation row not anchored to relevance event")
        state = states.get(("fact_observation", bridge["fact_observation_id"], "relevance"))
        status = state.get("status") if state else "review"
        if status not in {"relevant", "irrelevant", "review"}:
            raise ValueError("fact observation relevance status invalid")
        backlinks.append({"fact_observation_id": bridge["fact_observation_id"],
                          "fact_occurrence_id": bridge["fact_occurrence_id"],
                          "corp_observation_id": bridge["corp_observation_id"],
                          "source_row_id": bridge["source_row_id"],
                          "article_id": idx["fact_occurrences"][bridge["fact_occurrence_id"]]["article_id"],
                          "relevance_status": status,
                          "relevance_reason": bridge.get("relevance_reason"),
                          "decision_id": latest.get(("fact_observation", bridge["fact_observation_id"],
                                                     "relevance")), **_meta(data, cutoff)})
    for fact in idx["fact_occurrences"].values():
        fid = fact["fact_occurrence_id"]
        status = states.get(("fact_occurrence", fid, "fact_status"))
        if not status or status.get("status") != "accepted":
            continue
        relevant = [bridge for bridge in bridges_by_fact[fid]
                    if states.get(("fact_observation", bridge["fact_observation_id"],
                                   "relevance"), {}).get("status") == "relevant"]
        if not relevant:
            held.append({"fact_occurrence_id": fid,
                         "status": "held_no_relevant_observation", **_meta(data, cutoff)})
            continue
        key = canonical_fact_key(fact)
        split = split_group_key(fact)
        edge = edges_by_key.setdefault(key, {
            "graph_edge_id": stable_id("graph_edge", key), "canonical_fact_key": key,
            "split_group_key": split, "head": fact["head_canonical_id"],
            "predicate": fact["predicate_id"], "tail": fact["tail_canonical_id"],
            "status": "accepted", "provenance_paths": [], **_meta(data, cutoff)})
        if (edge["head"], edge["predicate"], edge["tail"], edge["split_group_key"]) != (
                fact["head_canonical_id"], fact["predicate_id"], fact["tail_canonical_id"], split):
            raise ValueError("canonical fact key maps to conflicting triple")
        fact_decision = latest[("fact_occurrence", fid, "fact_status")]
        for bridge in relevant:
            obs = idx["corp_observations"][bridge["corp_observation_id"]]
            rel_decision = latest[("fact_observation", bridge["fact_observation_id"],
                                   "relevance")]
            for evidence_id in fact["evidence_ids"]:
                edge["provenance_paths"].append({
                    "graph_edge_id": edge["graph_edge_id"], "canonical_fact_key": key,
                    "fact_occurrence_id": fid, "article_id": fact["article_id"],
                    "evidence_id": evidence_id, "fact_decision_id": fact_decision,
                    "relevance_decision_id": rel_decision,
                    "corp_observation_id": obs["corp_observation_id"],
                    "source_row_id": obs["source_row_id"]})
    edges = sorted(edges_by_key.values(), key=lambda e: e["graph_edge_id"])
    for edge in edges:
        _summarize_paths(edge)
    # A private third party cannot quietly become a cross-company shared node.
    private_companies = defaultdict(set)
    for edge in edges:
        for endpoint in (edge["head"], edge["tail"]):
            node = nodes_by_id[endpoint]
            if node["scope"] == "third_party" and not node["external_identity_key"]:
                private_companies[endpoint].update(
                    idx["corp_observations"][p["corp_observation_id"]]["observation_corp_id"]
                    for p in edge["provenance_paths"])
    if any(len(companies) > 1 for companies in private_companies.values()):
        raise ValueError("third-party private ID shared across observation companies")
    nodes = [nodes_by_id[eid] for eid in sorted(nodes_by_id)]
    slices, report = company_slices_v1_2(nodes, edges, idx["corp_observations"])
    return {"nodes": nodes, "edges": edges, "identity_decisions": identity_rows,
            "attribute_assertions": attrs,
            "fact_observation_backlinks": sorted(backlinks,
                key=lambda row: row["fact_observation_id"]),
            "held_fact_occurrences": sorted(held,
                key=lambda row: row["fact_occurrence_id"]),
            "company_slices": slices,
            "reconciliation": {**report, "accepted_fact_occurrences": sum(
                states.get(("fact_occurrence", f, "fact_status"), {}).get("status") == "accepted"
                for f in idx["fact_occurrences"]),
                "held_no_relevant_observation": len(held),
                "graph_provenance_paths": sum(len(e["provenance_paths"]) for e in edges)},
            "meta": _meta(data, cutoff)}
