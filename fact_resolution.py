"""Conservative P1 fact gate. No predicate, identity, or type is approved here."""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from typing import Iterable, Mapping

from contracts.v1_2_identity import (CONTRACT as V12_CONTRACT,
                                     canonical_fact_key as v12_canonical_fact_key,
                                     split_group_key as v12_split_group_key,
                                     stable_id as v12_id)
from decision_ledger import replay_decisions
from kb_loader import NUMERIC_VALUE_ROLES, PredicateKB
from predicate_schema import is_ambiguous_expression
from quality_rules import assess_relation_event, relation_modality_reasons
from type_schema import validate_type

NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
CHANGE_CUE = re.compile(r"同比|环比|增长|增加|下降|减少|提升|降低|涨幅|降幅")


def _canonical_numeric_literal(surface: str) -> str | None:
    """Normalize an unambiguous source number to P1's decimal-string form."""
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", surface):
        surface = surface.replace(",", "")
    elif not re.fullmatch(r"\d+(?:\.\d+)?", surface):
        return None
    try:
        number = Decimal(surface)
    except InvalidOperation:
        return None
    return "0" if number == 0 else format(number.normalize(), "f")


def _is_numeric_claim(fact: Mapping, tail: Mapping, evidence: Mapping) -> bool:
    return bool(fact.get("value") is not None or fact.get("numeric_claim") or
                (tail.get("final_type", tail.get("parsed_type")) == "指标" and
                 NUMBER.search(evidence.get("text") or "")))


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
    if not _is_numeric_claim(fact, tail, evidence):
        return []
    reasons = []
    if fact.get("value") is None:
        reasons.append("numeric_value_missing")
    if tail.get("final_type", tail.get("parsed_type")) != "指标":
        reasons.append("numeric_tail_not_abstract_indicator")
    if NUMBER.search(str(tail.get("surface") or "")):
        reasons.append("numeric_value_used_as_tail_node")
    if not head.get("surface") or not _anchored(head, body):
        reasons.append("numeric_head_not_referable")
    fields = fact.get("numeric_evidence") or {}
    missing = fields.get("missing_reasons") or {}
    event_span = (fact.get("relation_event") or {}).get("event_span")
    role = fields.get("value_role")
    if role not in NUMERIC_VALUE_ROLES:
        reasons.append("numeric_value_role_unresolved")
    if role in {"target", "forecast"}:
        reasons.append("numeric_nonactual_value_role")
    def within(span: object) -> bool:
        if not (isinstance(span, list) and len(span) == 2 and
                all(isinstance(x, int) for x in span)):
            return False
        event_ok = (not isinstance(event_span, list) or
                    (len(event_span) == 2 and all(isinstance(x, int) for x in event_span) and
                     event_span[0] <= span[0] < span[1] <= event_span[1]))
        return (isinstance(evidence.get("start"), int) and
                isinstance(evidence.get("end"), int) and
                evidence["start"] <= span[0] < span[1] <= evidence["end"] and
                event_ok)

    span = fields.get("number_span")
    if span is None and not missing.get("number_span"):
        reasons.append("numeric_number_missing_reason_required")
    if not within(span) or _canonical_numeric_literal(body[span[0]:span[1]]) is None:
        reasons.append("numeric_literal_unanchored")
    elif fact.get("value") is not None and str(fact["value"]) != _canonical_numeric_literal(
            body[span[0]:span[1]]):
        reasons.append("numeric_value_mismatch")
    if fields.get("quantity_span") is None and not missing.get("quantity_span"):
        reasons.append("numeric_quantity_missing_reason_required")
    if not within(fields.get("quantity_span")):
        reasons.append("numeric_quantity_unanchored")
    elif within(span) and not (fields["quantity_span"][0] <= span[0] < span[1] <= fields["quantity_span"][1]):
        reasons.append("numeric_quantity_excludes_number")
    binding = fields.get("binding_span")
    if not within(binding):
        reasons.append("numeric_metric_value_binding_unresolved")
    elif within(span):
        tail_start, tail_end = tail.get("start"), tail.get("end")
        if not (isinstance(tail_start, int) and isinstance(tail_end, int) and
                binding[0] <= tail_start < tail_end <= binding[1] and
                binding[0] <= span[0] < span[1] <= binding[1]):
            reasons.append("numeric_binding_excludes_metric_or_value")
        number_hits = [(binding[0] + m.start(), binding[0] + m.end())
                       for m in NUMBER.finditer(body[binding[0]:binding[1]])]
        if number_hits != [(span[0], span[1])]:
            reasons.append("numeric_binding_has_competing_number")
        binding_text = body[binding[0]:binding[1]]
        if role in {"level", "count"} and CHANGE_CUE.search(binding_text):
            reasons.append("numeric_level_vs_change_conflict")
        if (role in {"yoy_growth_rate", "mom_growth_rate", "growth_rate"} and
                fact.get("unit") not in {"%", "％"}):
            reasons.append("numeric_rate_unit_conflict")
    comparison_kind = fields.get("comparison_kind")
    marker = fields.get("comparison_marker_span")
    scoped_text = (body[binding[0]:binding[1]] if within(binding) else
                   body[event_span[0]:event_span[1]] if isinstance(event_span, list) and
                   len(event_span) == 2 and all(isinstance(x, int) for x in event_span) and
                   0 <= event_span[0] < event_span[1] <= len(body) else
                   body[evidence["start"]:evidence["end"]] if isinstance(evidence.get("start"), int)
                   and isinstance(evidence.get("end"), int) else "")
    cue = "同比" if "同比" in scoped_text else "环比" if "环比" in scoped_text else None
    required_kind = {"同比": "year_over_year", "环比": "month_over_month"}.get(cue, "none")
    if comparison_kind != required_kind:
        reasons.append("numeric_comparison_kind_conflict")
    if cue:
        if not within(marker) or body[marker[0]:marker[1]] != cue:
            reasons.append("numeric_comparison_marker_unanchored")
        elif within(binding) and not (binding[0] <= marker[0] < marker[1] <= binding[1]):
            reasons.append("numeric_comparison_marker_outside_binding")
        if role == "level":
            reasons.append("numeric_level_vs_change_conflict")
        if role != {"同比": "yoy_growth_rate", "环比": "mom_growth_rate"}[cue]:
            reasons.append("numeric_comparison_value_role_conflict")
    elif marker is not None or not missing.get("comparison_marker_span"):
        reasons.append("numeric_comparison_marker_missing_reason_required")
    comparison_period = fields.get("comparison_period_span")
    if comparison_period is None and not missing.get("comparison_period_span"):
        reasons.append("numeric_comparison_period_missing_reason_required")
    elif comparison_period is not None and not within(comparison_period):
        reasons.append("numeric_comparison_period_unanchored")
    for name in ("unit", "time"):
        value = fact.get(name)
        key = f"{name}_span"
        if value is None and fields.get(key) is None and not missing.get(key):
            reasons.append(f"numeric_{name}_missing_reason_required")
        elif value is not None and not within(fields.get(key)):
            reasons.append(f"numeric_{name}_unanchored")
        elif name == "unit" and value is not None and isinstance(value, str) and value != body[fields[key][0]:fields[key][1]]:
            reasons.append(f"numeric_{name}_mismatch")
        if name == "unit" and value is None and within(fields.get(key)):
            reasons.append("numeric_unit_value_missing")
        if within(fields.get(key)) and within(fields.get("quantity_span")) and name == "unit":
            us, ue = fields[key]
            qs, qe = fields["quantity_span"]
            if not qs <= us < ue <= qe:
                reasons.append("numeric_quantity_excludes_unit")
    time_span = fields.get("time_span")
    if within(time_span):
        if fields.get("time_surface") != body[time_span[0]:time_span[1]]:
            reasons.append("numeric_time_surface_mismatch")
        if fields.get("time_role") not in {"measurement_period", "event_time"}:
            reasons.append("numeric_time_role_unresolved")
    for key in ("measurement_period_span", "event_time_span"):
        value = fields.get(key)
        if value is None and not missing.get(key):
            reasons.append(f"numeric_{key}_missing_reason_required")
        elif value is not None and not within(value):
            reasons.append(f"numeric_{key}_unanchored")
    if fields.get("time_role") == "measurement_period" and time_span != fields.get("measurement_period_span"):
        reasons.append("numeric_measurement_period_mismatch")
    if fields.get("time_role") == "event_time" and time_span != fields.get("event_time_span"):
        reasons.append("numeric_event_time_mismatch")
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


def _resolve_fact_v12(fact: Mapping, *, raw_extraction: Mapping, head: Mapping,
                      tail: Mapping, evidence: Mapping, body: str,
                      head_identity: Mapping | None, tail_identity: Mapping | None,
                      kb: PredicateKB, decision_events: Iterable[dict],
                      manifest: Mapping | None) -> dict:
    """Resolve one P1-v1.2 occurrence; enterprise relevance is a separate axis."""
    out = dict(fact)
    reasons: list[str] = []
    manifest = manifest or {}
    required_meta = ("run_id", "contract_version", "input_sha256", "code_commit", "kb_versions")
    if not all(manifest.get(field) for field in required_meta):
        reasons.append("same_generation_manifest_missing")
    if manifest.get("contract_version") != V12_CONTRACT or fact.get("contract_version") != V12_CONTRACT:
        reasons.append("contract_version_mismatch")
    for record in (fact, raw_extraction, head, tail, evidence):
        if any(record.get(field) != manifest.get(field) for field in required_meta):
            reasons.append("same_generation_record_mismatch")
            break
    fixture = manifest.get("fixture_only") is True
    if fixture != (fact.get("fixture_only") is True) or fixture != kb.fixture_only:
        reasons.append("fixture_namespace_or_kb_mismatch")
    if fixture:
        if fact.get("fixture_namespace") != manifest.get("fixture_namespace") or not str(
                manifest.get("fixture_namespace") or "").startswith("synthetic:"):
            reasons.append("fixture_namespace_mismatch")
    elif fact.get("fixture_namespace") or kb.fixture_only:
        reasons.append("fixture_in_formal_fact")
    if (manifest.get("kb_versions") or {}).get("predicate") != kb.version:
        reasons.append("predicate_kb_generation_mismatch")
    run = manifest.get("run_id")
    cutoff = fact.get("decision_cutoff_seq", manifest.get("decision_cutoff_seq"))
    if type(cutoff) is not int or cutoff < 1 or type(manifest.get("decision_cutoff_seq")) is not int:
        reasons.append("decision_cutoff_missing")
    if fact.get("decision_cutoff_seq") is not None and fact["decision_cutoff_seq"] != manifest.get(
            "decision_cutoff_seq"):
        reasons.append("decision_cutoff_manifest_mismatch")
    as_of = fact.get("as_of_run_id", manifest.get("as_of_run_id"))
    if as_of != run or (fact.get("as_of_run_id") is not None and
                        fact["as_of_run_id"] != manifest.get("as_of_run_id")):
        reasons.append("as_of_run_id_mismatch")
    events = list(decision_events)
    try:
        if not events or not run or events[0].get("run_id") != run:
            raise ValueError("decision run mismatch")
        current = replay_decisions(events, strict=True, cutoff_seq=cutoff)
    except (KeyError, TypeError, ValueError):
        current = {}
        reasons.append("decision_replay_invalid")

    def decided(kind: str, target: str | None, stage: str) -> dict | None:
        return current.get((kind, target, stage))

    occurrence_id = fact.get("fact_occurrence_id")
    try:
        expected_occurrence = v12_id("fact_occurrence", fact["article_id"], fact["raw_triple_id"],
                                     fact["head_mention_id"], fact["tail_mention_id"])
        if occurrence_id != expected_occurrence or fact.get("corp_observation_id") is not None:
            reasons.append("fact_occurrence_id_or_scope_mismatch")
    except (KeyError, TypeError, ValueError):
        reasons.append("fact_occurrence_lineage_unresolved")
    try:
        expected_raw = v12_id("raw_triple", raw_extraction["parse_attempt_id"],
                              raw_extraction["json_path"], raw_extraction["triple_ordinal"])
        if fact.get("raw_triple_id") != raw_extraction.get("raw_triple_id"):
            reasons.append("raw_triple_lineage_mismatch")
        if raw_extraction.get("raw_triple_id") != expected_raw:
            reasons.append("raw_triple_id_mismatch")
    except (KeyError, TypeError, ValueError):
        reasons.append("raw_triple_lineage_unresolved")
    if fact.get("article_id") != raw_extraction.get("article_id"):
        reasons.append("raw_article_mismatch")
    for role, mention in (("head", head), ("tail", tail)):
        if fact.get(f"{role}_mention_id") != mention.get("mention_id"):
            reasons.append(f"{role}_mention_id_mismatch")
        try:
            expected = v12_id("mention", mention["article_id"], mention["raw_triple_id"],
                              mention["endpoint_role"], mention["occurrence_ordinal"],
                              mention["start"], mention["end"])
            if expected != mention.get("mention_id") or mention.get("endpoint_role") != role:
                reasons.append(f"{role}_mention_identity_mismatch")
        except (KeyError, TypeError, ValueError):
            reasons.append(f"{role}_mention_identity_unresolved")
        if (mention.get("article_id") != fact.get("article_id") or
                mention.get("raw_triple_id") != fact.get("raw_triple_id") or
                not _anchored(mention, body)):
            reasons.append(f"{role}_mention_source_unresolved")
        typ = mention.get("final_type") or mention.get("parsed_type")
        try:
            validate_type(typ)
            if typ == "未知":
                reasons.append(f"{role}_type_unresolved")
                if not mention.get("type_reason_code"):
                    reasons.append(f"{role}_unknown_type_unreviewed")
        except ValueError:
            reasons.append(f"{role}_type_outside_24")
        type_event = decided("mention", mention.get("mention_id"), "type")
        type_after = (type_event or {}).get("after") or {}
        if (not type_event or type_after.get("final_type") != typ or
                type_after.get("type_reason_code") != mention.get("type_reason_code")):
            reasons.append(f"{role}_type_decision_missing_or_mismatch")
    try:
        expected_evidence = v12_id("evidence", evidence["article_id"],
                                   evidence["sentence_id"], evidence["start"], evidence["end"])
        if evidence.get("evidence_id") != expected_evidence:
            reasons.append("evidence_id_mismatch")
    except (KeyError, TypeError, ValueError):
        reasons.append("evidence_id_unresolved")
    if (evidence.get("article_id") != fact.get("article_id") or
            evidence.get("evidence_id") not in (fact.get("evidence_ids") or []) or
            not _anchored(evidence, body) or not _inside(head, evidence) or
            not _inside(tail, evidence) or
            not (head.get("sentence_id") == tail.get("sentence_id") == evidence.get("sentence_id"))):
        reasons.append("evidence_sentence_or_endpoint_unresolved")

    pred_raw = raw_extraction.get("raw_predicate") or ""
    if not pred_raw or pred_raw not in (evidence.get("text") or ""):
        reasons.append("relation_literal_unresolved")
    if fact.get("pred_raw") not in (None, pred_raw):
        reasons.append("raw_predicate_changed")
    relation_event = fact.get("relation_event") or {}
    if not relation_event:
        reasons.append("relation_event_scope_missing")
    else:
        if (relation_event.get("sentence_id") != evidence.get("sentence_id") or
                relation_event.get("head_mention_id") != fact.get("head_mention_id") or
                relation_event.get("tail_mention_id") != fact.get("tail_mention_id") or
                relation_event.get("predicate_surface") != pred_raw):
            reasons.append("relation_event_foreign_key_mismatch")
        assessment = assess_relation_event(body, dict(evidence), relation_event,
                                           pred_raw, dict(head), dict(tail))
        reasons.extend(assessment["reason_codes"])
        if (relation_event.get("cue_spans") != assessment["cue_spans"] or
                relation_event.get("assertion_state") != assessment["state"] or
                fact.get("assertion_state") != assessment["state"]):
            reasons.append("relation_event_replay_mismatch")
        if assessment["state"] != "actual_candidate":
            reasons.append("relation_event_not_actual")

    for role, mention, supplied in (("head", head, head_identity),
                                    ("tail", tail, tail_identity)):
        identity = decided("mention", mention.get("mention_id"), "identity")
        after = (identity or {}).get("after") or {}
        if (not identity or after.get("canonical_id") != fact.get(f"{role}_canonical_id") or
                after.get("scope") not in {"enterprise", "third_party"} or
                (after.get("scope") == "third_party" and after.get("corp_id") is not None)):
            reasons.append(f"{role}_identity_unresolved")
        if supplied and (supplied.get("decision_id") != (identity or {}).get("decision_id") or
                         supplied.get("canonical_id") != after.get("canonical_id")):
            reasons.append(f"{role}_identity_lineage_mismatch")

    predicate_id = fact.get("predicate_id")
    entry = kb.approved(predicate_id) if predicate_id else None
    approval = decided("predicate", predicate_id, "predicate_kb")
    if not entry or not approval or (approval.get("after") or {}).get("status") != "approved" or (
            entry.get("decision_id") != approval.get("decision_id")):
        reasons.append("predicate_not_approved_in_generation")
    else:
        head_type = head.get("final_type") or head.get("parsed_type")
        tail_type = tail.get("final_type") or tail.get("parsed_type")
        if head_type not in entry["allowed_head_types"] or tail_type not in entry["allowed_tail_types"]:
            reasons.append("predicate_endpoint_type_conflict")
        if (fact.get("direction") != entry["direction"] or
                (fact.get("upper_class") is not None and fact.get("upper_class") != entry["upper_class"])):
            reasons.append("predicate_class_or_direction_conflict")
        if pred_raw not in entry["allowed_expressions"]:
            reasons.append("predicate_expression_unlicensed")
        if any(token and token in (evidence.get("text") or "") for token in entry["exclusion_context"]):
            reasons.append("predicate_exclusion_context")
        if fact.get("value_role") is not None and fact["value_role"] not in entry.get("allowed_numeric_roles", []):
            reasons.append("predicate_numeric_role_unapproved")
    if is_ambiguous_expression(pred_raw):
        review = decided("fact_occurrence", occurrence_id, "predicate")
        if not review or review.get("method") != "human_review" or (
                review.get("after") or {}).get("value") != predicate_id:
            reasons.append("ambiguous_predicate_unreviewed")

    numeric = fact.get("numeric_evidence") or {}
    if fact.get("value") is not None or numeric:
        if fact.get("value_role") != numeric.get("value_role") or fact.get("comparison_kind") != numeric.get(
                "comparison_kind"):
            reasons.append("numeric_role_or_comparison_mismatch")
        if fact.get("value_role") in {"range", "share", "change_amount", "target", "forecast"}:
            reasons.append("numeric_role_requires_special_review")
        for norm_field, span_field in (("comparison_period", "comparison_period_span"),
                                       ("measurement_period", "measurement_period_span"),
                                       ("event_time", "event_time_span")):
            if fact.get(norm_field) is not None and numeric.get(span_field) is None:
                reasons.append(f"numeric_{norm_field}_span_unresolved")
        time_role = numeric.get("time_role")
        if time_role in {"measurement_period", "event_time"}:
            if (fact.get(time_role) is None or fact.get("time") != fact.get(time_role) or
                    numeric.get("time_span") != numeric.get(f"{time_role}_span")):
                reasons.append("numeric_selected_time_unresolved")
        elif fact.get("time") is not None:
            reasons.append("numeric_selected_time_unresolved")
        if fact.get("comparison_kind") in {"year_over_year", "month_over_month"} and fact.get(
                "comparison_period") is None:
            reasons.append("numeric_comparison_period_unresolved")
        reasons.extend(_numeric_reasons(fact, head, tail, evidence, body))
    elif fact.get("value_role") is not None:
        reasons.append("numeric_value_missing")
    try:
        if fact.get("canonical_fact_key") != v12_canonical_fact_key(fact):
            reasons.append("canonical_fact_key_mismatch")
        if fact.get("split_group_key") != v12_split_group_key(fact):
            reasons.append("split_group_key_mismatch")
    except (KeyError, TypeError, ValueError):
        reasons.append("canonical_fact_key_unresolved")

    status_event = decided("fact_occurrence", occurrence_id, "fact_status")
    status = _status_value(status_event)
    if not status_event or status not in {"accepted", "review", "noise"}:
        reasons.append("fact_status_decision_missing")
    elif status == "review":
        reasons.append(status_event.get("reason_code") or "fact_status_review")
    elif status == "accepted" and not fixture and (
            status_event.get("method") not in {"human_review", "deterministic_rule"} or
            not status_event.get("reviewer") or not status_event.get("rule_id") or
            not status_event.get("evidence_ids")):
        reasons.append("fact_acceptance_not_reviewed")
    decision_ids = [event["decision_id"] for event in (
        status_event, approval, decided("mention", head.get("mention_id"), "identity"),
        decided("mention", tail.get("mention_id"), "identity")) if event]
    if status == "noise" and status_event and status_event.get("reason_code") in {
            "confirmed_hallucination", "confirmed_fragment", "confirmed_irrelevant",
            "confirmed_forbidden_edge"}:
        out["status"] = "noise"
    else:
        out["status"] = "accepted" if status == "accepted" and not reasons else "review"
    out["decision_ids"] = sorted(set(decision_ids))
    out["as_of_run_id"] = as_of
    out["decision_cutoff_seq"] = cutoff
    out["reason_codes"] = sorted(set(reasons))
    out.pop("p3_gate", None)
    if out["status"] == "accepted":
        out["p3_gate"] = {"kb_sha256": kb.sha256, "fact_sha256": _fact_digest(out),
                          "run_id": run, "contract_version": V12_CONTRACT,
                          "decision_cutoff_seq": cutoff}
    return out


def resolve_fact(fact: Mapping, *, raw_extraction: Mapping, head: Mapping,
                 tail: Mapping, evidence: Mapping, body: str,
                 head_identity: Mapping | None, tail_identity: Mapping | None,
                 kb: PredicateKB, decision_events: Iterable[dict],
                 manifest: Mapping | None = None) -> dict:
    """Return a new fact with accepted/review/noise and explicit gate reasons.

    Inputs are all P1 logical records. The caller writes a fact-status decision
    separately; a proposed `status=accepted` in an input is never trusted.
    """
    if fact.get("contract_version") == V12_CONTRACT:
        return _resolve_fact_v12(fact, raw_extraction=raw_extraction, head=head,
                                 tail=tail, evidence=evidence, body=body,
                                 head_identity=head_identity, tail_identity=tail_identity,
                                 kb=kb, decision_events=decision_events, manifest=manifest)
    out = dict(fact)
    reasons = []
    if not kb.fixture_only:
        reasons.append("legacy_contract_read_only")
    events = list(decision_events)
    cutoff = fact.get("decision_cutoff_seq")
    if not kb.fixture_only and (not isinstance(cutoff, int) or cutoff < 1):
        reasons.append("decision_cutoff_missing")
    try:
        current = replay_decisions(events, strict=not kb.fixture_only,
                                   cutoff_seq=cutoff if isinstance(cutoff, int) else None)
    except (KeyError, TypeError, ValueError):
        current = {}
        reasons.append("decision_replay_invalid")
    def decision(stage: str) -> dict | None:
        return current.get(("fact", fact.get("fact_id"), stage))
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
    relation_event = fact.get("relation_event") or {}
    if relation_event:
        assessment = assess_relation_event(body, dict(evidence), relation_event,
                                           pred_raw, dict(head), dict(tail))
        reasons.extend(assessment["reason_codes"])
        if relation_event.get("cue_spans") != assessment["cue_spans"]:
            reasons.append("relation_event_cues_not_replayed")
        if relation_event.get("assertion_state") != assessment["state"]:
            reasons.append("relation_event_assertion_mismatch")
    elif kb.fixture_only:
        reasons.extend(relation_modality_reasons(pred_raw, evidence.get("text") or ""))
    else:
        reasons.append("relation_event_scope_missing")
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
        if (_is_numeric_claim(fact, tail, evidence) and
                (fact.get("numeric_evidence") or {}).get("value_role") not in
                entry.get("allowed_numeric_roles", [])):
            reasons.append("predicate_numeric_role_unapproved")
    if is_ambiguous_expression(pred_raw) and not decision("predicate"):
        reasons.append("ambiguous_predicate_unreviewed")
    reasons.extend(_numeric_reasons(fact, head, tail, evidence, body))
    status_decision = decision("fact_status")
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
        pred_decision = decision("predicate")
        if (not pred_decision or pred_decision.get("status") != "active" or
                pred_decision.get("after") != {"step": "final", "value": predicate_id} or
                pred_decision.get("method") not in {"human_review", "approved_kb_rule"} or
                not pred_decision.get("reviewer") or
                pred_decision.get("kb_version") != kb.version or
                predicate_id not in pred_decision.get("candidate_ids", [])):
            reasons.append("predicate_final_decision_missing")
        elif is_ambiguous_expression(pred_raw) and pred_decision.get("method") != "human_review":
            reasons.append("ambiguous_predicate_requires_human_review")
        if pred_decision and pred_decision["decision_id"] not in (fact.get("decision_ids") or []):
            reasons.append("predicate_decision_lineage_missing")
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


def assert_exportable(fact: Mapping, kb: PredicateKB, *, allow_fixture: bool = False) -> None:
    """Last line of defence for graph/KGE writers."""
    if fact.get("contract_version") != V12_CONTRACT:
        raise ValueError("legacy fact cannot enter a v1.2 graph/KGE export")
    if (fact.get("fixture_only") or kb.fixture_only) and not allow_fixture:
        raise ValueError("fixture fact or KB cannot enter formal graph/KGE")
    predicate_id = fact.get("predicate_id")
    if fact.get("status") != "accepted" or not kb.approved(predicate_id):
        raise ValueError("only accepted facts with approved predicates may enter graph/KGE")
    if not fact.get("head_canonical_id") or not fact.get("tail_canonical_id"):
        raise ValueError("unresolved graph endpoint")
    gate = fact.get("p3_gate") or {}
    if (not fact.get("run_id") or fact.get("as_of_run_id") != fact.get("run_id") or
            type(fact.get("decision_cutoff_seq")) is not int or
            gate.get("run_id") != fact.get("run_id") or
            gate.get("contract_version") != V12_CONTRACT or
            gate.get("decision_cutoff_seq") != fact.get("decision_cutoff_seq")):
        raise ValueError("fact lacks a matching v1.2 generation and decision cutoff")
    if gate.get("kb_sha256") != kb.sha256 or gate.get("fact_sha256") != _fact_digest(fact):
        raise ValueError("fact lacks a current P3 resolution gate")
