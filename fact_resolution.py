"""Conservative P1 fact gate. No predicate, identity, or type is approved here."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Iterable, Mapping

from decision_ledger import latest_event
from kb_loader import PredicateKB
from predicate_schema import is_ambiguous_expression
from quality_rules import relation_modality_reasons
from type_schema import validate_type

NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _fact_digest(fact: Mapping) -> str:
    payload = {key: value for key, value in fact.items() if key != "p3_gate"}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _anchored(record: Mapping, body: str) -> bool:
    start, end = record.get("start"), record.get("end")
    surface = record.get("surface", record.get("text"))
    return (record.get("source_anchor_status", "exact") == "exact" and
            isinstance(start, int) and isinstance(end, int) and
            0 <= start < end <= len(body) and body[start:end] == surface)


def _identity_decided(record: Mapping | None, canonical_id: str | None) -> bool:
    return bool(record and canonical_id and record.get("canonical_id") == canonical_id
                and record.get("decision_id") and record.get("scope") in
                {"enterprise", "third_party"})


def _inside(child: Mapping, parent: Mapping) -> bool:
    cs, ce, ps, pe = (child.get("start"), child.get("end"),
                      parent.get("start"), parent.get("end"))
    return (all(isinstance(x, int) for x in (cs, ce, ps, pe)) and
            ps <= cs < ce <= pe)


def _status_value(event: Mapping | None) -> str | None:
    if not event:
        return None
    after = event.get("after") or {}
    if after.get("step") == "final":
        return after.get("value")
    return after.get("status")  # P1 fixture's compact event representation


def _numeric_reasons(fact: Mapping, head: Mapping, tail: Mapping,
                     evidence: Mapping, body: str) -> list[str]:
    """Validate absolute Unicode code-point [start, end) spans in original body.

    `numeric_evidence` carries number_span, quantity_span, unit_span,
    time_span, modality_span and missing_reasons. Optional absent spans are
    explicit JSON null plus a missing reason; no numeric acceptance is inferred
    from a normalized string or a rewritten sentence.
    """
    numeric = (fact.get("value") is not None or fact.get("numeric_claim") or
               (tail.get("final_type", tail.get("parsed_type")) == "指标" and
                NUMBER.search(evidence.get("text") or "")))
    if not numeric:
        return []
    reasons = []
    if tail.get("final_type", tail.get("parsed_type")) != "指标":
        reasons.append("numeric_tail_not_abstract_indicator")
    if not head.get("surface") or not _anchored(head, body):
        reasons.append("numeric_head_not_referable")
    fields = fact.get("numeric_evidence") or {}
    missing = fields.get("missing_reasons") or {}
    def within(span: object) -> bool:
        return (isinstance(span, list) and len(span) == 2 and
                all(isinstance(x, int) for x in span) and
                isinstance(evidence.get("start"), int) and
                isinstance(evidence.get("end"), int) and
                evidence["start"] <= span[0] < span[1] <= evidence["end"])

    span = fields.get("number_span")
    if span is None and not missing.get("number_span"):
        reasons.append("numeric_number_missing_reason_required")
    if not within(span) or not NUMBER.search(body[span[0]:span[1]]):
        reasons.append("numeric_literal_unanchored")
    elif fact.get("value") is not None and str(fact["value"]) not in body[span[0]:span[1]]:
        reasons.append("numeric_value_mismatch")
    if fields.get("quantity_span") is None and not missing.get("quantity_span"):
        reasons.append("numeric_quantity_missing_reason_required")
    if not within(fields.get("quantity_span")):
        reasons.append("numeric_quantity_unanchored")
    elif within(span) and not (fields["quantity_span"][0] <= span[0] < span[1] <= fields["quantity_span"][1]):
        reasons.append("numeric_quantity_excludes_number")
    for name in ("unit", "time"):
        value = fact.get(name)
        key = f"{name}_span"
        if value is None and fields.get(key) is None and not missing.get(key):
            reasons.append(f"numeric_{name}_missing_reason_required")
        elif value is not None and not within(fields.get(key)):
            reasons.append(f"numeric_{name}_unanchored")
        elif value is not None and isinstance(value, str) and value not in body[fields[key][0]:fields[key][1]]:
            reasons.append(f"numeric_{name}_mismatch")
        if within(fields.get(key)) and within(fields.get("quantity_span")) and name == "unit":
            us, ue = fields[key]
            qs, qe = fields["quantity_span"]
            if not qs <= us < ue <= qe:
                reasons.append("numeric_quantity_excludes_unit")
    modality_span = fields.get("modality_span")
    if modality_span is None and not missing.get("modality_span"):
        reasons.append("numeric_modality_missing_reason_required")
    elif modality_span is not None and not within(modality_span):
        reasons.append("numeric_modality_unanchored")
    if fact.get("modality") in {"planned", "predicted", "negated"} and not within(modality_span):
        reasons.append("numeric_nonactual_modality_unanchored")
    return reasons


def numeric_evidence_reasons(fact: Mapping, head: Mapping, tail: Mapping,
                             evidence: Mapping, body: str) -> list[str]:
    """Integration hook for P2/P4 source spans before fact resolution."""
    return _numeric_reasons(fact, head, tail, evidence, body)


def resolve_fact(fact: Mapping, *, raw_extraction: Mapping, head: Mapping,
                 tail: Mapping, evidence: Mapping, body: str,
                 head_identity: Mapping | None, tail_identity: Mapping | None,
                 kb: PredicateKB, decision_events: Iterable[dict]) -> dict:
    """Return a new fact with accepted/review/noise and explicit gate reasons.

    Inputs are all P1 logical records. The caller writes a fact-status decision
    separately; a proposed `status=accepted` in an input is never trusted.
    """
    out = dict(fact)
    reasons = []
    events = list(decision_events)
    if fact.get("raw_triple_id") != raw_extraction.get("raw_triple_id"):
        reasons.append("raw_lineage_mismatch")
    if fact.get("pred_raw") != raw_extraction.get("raw_predicate"):
        reasons.append("raw_predicate_changed")
    if not _anchored(head, body) or not _anchored(tail, body):
        reasons.append("endpoint_anchor_unresolved")
    if not _anchored(evidence, body) or evidence.get("evidence_id") not in (fact.get("evidence_ids") or []):
        reasons.append("source_evidence_unresolved")
    if not (head.get("sentence_id") == tail.get("sentence_id") == evidence.get("sentence_id")):
        reasons.append("single_sentence_relation_unresolved")
    if not (_inside(head, evidence) and _inside(tail, evidence)):
        reasons.append("endpoint_outside_evidence")
    pred_raw = fact.get("pred_raw") or ""
    if not pred_raw or pred_raw not in (evidence.get("text") or ""):
        reasons.append("relation_literal_unresolved")
    if fact.get("modality") != "actual":
        reasons.append("relation_not_actual")
    reasons.extend(relation_modality_reasons(pred_raw, evidence.get("text") or ""))
    if not _identity_decided(head_identity, fact.get("head_canonical_id")) or not _identity_decided(
            tail_identity, fact.get("tail_canonical_id")):
        reasons.append("identity_unresolved")
    types = []
    for mention in (head, tail):
        value = mention.get("final_type") or mention.get("parsed_type")
        try:
            validate_type(value)
        except ValueError:
            reasons.append("endpoint_type_outside_24")
        if value == "未知" and not mention.get("type_reason_code"):
            reasons.append("unknown_type_without_reason")
        types.append(value)
    predicate_id = fact.get("final_predicate_id")
    entry = kb.approved(predicate_id) if predicate_id else None
    if not entry:
        reasons.append("predicate_not_approved")
    else:
        if types[0] not in entry["allowed_head_types"] or types[1] not in entry["allowed_tail_types"]:
            reasons.append("predicate_endpoint_type_conflict")
        if fact.get("upper_class") != entry["upper_class"] or fact.get("direction") != entry["direction"]:
            reasons.append("predicate_class_or_direction_conflict")
        if pred_raw not in entry["allowed_expressions"]:
            reasons.append("predicate_expression_unlicensed")
        if any(token and token in (evidence.get("text") or "") for token in entry["exclusion_context"]):
            reasons.append("predicate_exclusion_context")
        if entry["modality_policy"] == "actual_only" and fact.get("modality") != "actual":
            reasons.append("predicate_modality_conflict")
    if is_ambiguous_expression(pred_raw) and not latest_event(events, "fact", fact.get("fact_id"), "predicate"):
        reasons.append("ambiguous_predicate_unreviewed")
    reasons.extend(_numeric_reasons(fact, head, tail, evidence, body))
    status_decision = latest_event(events, "fact", fact.get("fact_id"), "fact_status")
    if not status_decision or status_decision.get("status") != "active" or _status_value(status_decision) != "accepted":
        reasons.append("fact_acceptance_decision_missing")
    elif status_decision["decision_id"] not in fact.get("decision_ids", []):
        reasons.append("fact_decision_lineage_missing")
    if not kb.fixture_only:
        if status_decision and (status_decision.get("method") not in {"human_review", "deterministic_rule"} or
                                not status_decision.get("reviewer") or
                                not status_decision.get("evidence_ids") or
                                not status_decision.get("rule_id")):
            reasons.append("fact_acceptance_not_reviewed")
        pred_decision = latest_event(events, "fact", fact.get("fact_id"), "predicate")
        if (not pred_decision or pred_decision.get("status") != "active" or
                pred_decision.get("after") != {"step": "final", "value": predicate_id} or
                pred_decision.get("method") not in {"human_review", "approved_kb_rule"} or
                not pred_decision.get("reviewer") or
                pred_decision.get("kb_version") != kb.version or
                predicate_id not in pred_decision.get("candidate_ids", [])):
            reasons.append("predicate_final_decision_missing")
        elif is_ambiguous_expression(pred_raw) and pred_decision.get("method") != "human_review":
            reasons.append("ambiguous_predicate_requires_human_review")
    noise_decision = _status_value(status_decision) == "noise"
    documented_noise = (noise_decision and status_decision.get("status") == "active" and
                        status_decision.get("reason_code") in {
                            "confirmed_hallucination", "confirmed_fragment",
                            "confirmed_irrelevant", "confirmed_forbidden_edge"} and
                        status_decision.get("evidence_ids") and
                        status_decision.get("reviewer") and
                        status_decision["decision_id"] in fact.get("decision_ids", []))
    out["status"] = "noise" if documented_noise else "accepted" if not reasons else "review"
    if documented_noise:
        reasons.append(status_decision["reason_code"])
    out["reason_codes"] = sorted(set(reasons)) if reasons else list(fact.get("reason_codes", []))
    out["predicate_candidate_ids"] = list(fact.get("predicate_candidate_ids", []))
    out.pop("p3_gate", None)
    if out["status"] == "accepted":
        out["p3_gate"] = {"kb_sha256": kb.sha256, "fact_sha256": _fact_digest(out)}
    return out


def assert_exportable(fact: Mapping, kb: PredicateKB) -> None:
    """Last line of defence for graph/KGE writers."""
    if fact.get("status") != "accepted" or not kb.approved(fact.get("final_predicate_id")):
        raise ValueError("only accepted facts with approved predicates may enter graph/KGE")
    if not fact.get("head_canonical_id") or not fact.get("tail_canonical_id"):
        raise ValueError("unresolved graph endpoint")
    gate = fact.get("p3_gate") or {}
    if gate.get("kb_sha256") != kb.sha256 or gate.get("fact_sha256") != _fact_digest(fact):
        raise ValueError("fact lacks a current P3 resolution gate")
