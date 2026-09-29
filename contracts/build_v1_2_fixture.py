"""Rebuild the isolated, fully synthetic P1-v1.2 trace fixture."""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

from v1_2_identity import (CONTRACT, append_decision_event, canonical_fact_key,
                           sha256_bytes, sha256_text, split_group_key, stable_id)
from validate_v1_2_fixture import (SYNTHETIC_NAMESPACE, make_r5,
                                   project_snapshot, validate)

ROOT = Path(__file__).parent
BODY1 = "甲公司与乙公司合作。甲公司营收达到13亿元。甲公司计划建设云平台。甲公司推出甲型产品。"
BODY2 = "甲公司营收达到15亿元。甲公司推出乙型产品。"


def build():
    data = {
        "run_id": "synthetic-run-p1-v1.2", "as_of_run_id": "synthetic-run-p1-v1.2",
        "contract_version": CONTRACT, "input_sha256": sha256_text("P1-v1.2 synthetic CSV\n"),
        "code_commit": "synthetic-fixture-generator-v1", "kb_versions": {"predicate": "fixture-v1.2", "identity": "fixture-v1.2"},
        "fixture_only": True, "fixture_namespace": SYNTHETIC_NAMESPACE,
        "source_rows": [], "corp_observations": [], "articles": [],
        "article_qualifications": [], "sentences": [], "model_calls": [],
        "model_response_raw": [], "parse_attempts": [], "raw_extractions": [],
        "mentions": [], "evidence": [], "fact_occurrences": [],
        "fact_observations": [], "attribute_assertions": [], "decision_events": [],
        "external_identity_registry": [], "fixture_predicate_kb": [],
        "graph_edges": [], "r5_export": [],
        "r5_row_ledger": [], "r5_entities": [], "r5_relations": [],
    }
    meta = {key: data[key] for key in ("run_id", "contract_version", "input_sha256", "code_commit", "kb_versions",
                                          "fixture_only", "fixture_namespace")}

    def record(table, **fields):
        row = {**meta, **fields}
        data[table].append(row)
        return row

    def decision(kind, target, stage, after, reason, *, candidate_ids=(), evidence_ids=(),
                 origin_ref="fixture", kb_version="fixture-v1.2"):
        prior_count = sum(1 for e in data["decision_events"] if
                          (e["target_kind"], e["target_id"], e["stage"]) == (kind, target, stage))
        request = {
            "run_id": data["run_id"], "contract_version": CONTRACT,
            "target_kind": kind, "target_id": target, "stage": stage,
            "after": after,
            "candidate_ids": list(candidate_ids), "evidence_ids": list(evidence_ids),
            "method": "synthetic_fixture", "rule_id": "fixture-only",
            "kb_version": kb_version, "reviewer": "synthetic-fixture",
            "decided_at": "2026-09-29T00:00:00Z", "status": "active", "reason_code": reason,
            "step": stage, "origin_kind": "synthetic_case", "origin_ref": origin_ref,
            "origin_action_ordinal": prior_count + 1, "request_value": after,
        }
        return append_decision_event(data["decision_events"], request)["decision_id"]

    def article(body, primary):
        body_hash = sha256_text(body)
        aid = stable_id("article", SYNTHETIC_NAMESPACE, body_hash)
        record("articles", article_id=aid, primary_source_row_id=primary,
               body=body, body_sha256=body_hash, body_ref="inline:synthetic",
               body_length=len(body), sentence_boundary_version="fixture-boundary-v1")
        start = 0
        sentence_rows = []
        for i, chunk in enumerate(body.split("。")):
            if not chunk:
                continue
            end = start + len(chunk) + 1
            sid = stable_id("sentence", aid, "fixture-boundary-v1", start, end)
            sentence_rows.append(record("sentences", sentence_id=sid, article_id=aid,
                                        sentence_index=i, boundary_version="fixture-boundary-v1",
                                        start=start, end=end, text=body[start:end]))
            start = end
        return aid, sentence_rows

    def source(number, corp, aid, body, status, primary):
        sid = stable_id("source_row", SYNTHETIC_NAMESPACE, data["input_sha256"], number)
        oid = stable_id("corp_observation", sid, corp)
        record("source_rows", source_row_id=sid, namespace=SYNTHETIC_NAMESPACE,
               row_number=number, corp_observation_id=oid, corp_id=corp,
               article_id=aid, body_sha256=sha256_text(body))
        record("corp_observations", corp_observation_id=oid, source_row_id=sid,
               observation_corp_id=corp, article_id=aid, source_context="synthetic")
        did = decision("source_row", sid, "qualification", {"status": status},
                       "synthetic_qualification", origin_ref=f"source-{number}")
        data["article_qualifications"].append({**meta, "source_row_id": sid,
            "article_id": aid, "status": status, "reason_code": "synthetic_fixture",
            "decision_id": did, "primary_source_row_id": primary})
        return sid, oid

    src1 = stable_id("source_row", SYNTHETIC_NAMESPACE, data["input_sha256"], 1)
    src3 = stable_id("source_row", SYNTHETIC_NAMESPACE, data["input_sha256"], 3)
    a1, s1 = article(BODY1, src1)
    a2, s2 = article(BODY2, src3)
    row1, obs1 = source(1, "synthetic-corp-A", a1, BODY1, "extractable", src1)
    row2, obs2 = source(2, "synthetic-corp-B", a1, BODY1, "duplicate", src1)
    row3, obs3 = source(3, "synthetic-corp-A", a2, BODY2, "extractable", src3)

    def model_response(aid, sentences, attempt, raw_text, status):
        windows = [row["sentence_id"] for row in sentences]
        request_sha = sha256_text("fixture request " + aid)
        cid = stable_id("model_call", data["run_id"], aid, windows, request_sha, attempt)
        record("model_calls", call_id=cid, article_id=aid, window_sentence_ids=windows,
               request_sha256=request_sha, attempt=attempt, status=status,
               model_id="synthetic-no-model", prompt_sha256=sha256_text("fixture prompt"))
        raw = raw_text.encode("utf-8")
        digest = sha256_bytes(raw)
        data["model_calls"][-1]["response_sha256"] = digest
        rid = stable_id("raw_response", cid, attempt, digest)
        record("model_response_raw", raw_response_id=rid, call_id=cid, attempt=attempt,
               response_sha256=digest, byte_length=len(raw), encoding="utf-8",
               raw_bytes_b64=base64.b64encode(raw).decode("ascii"),
               received_at="2026-09-29T00:00:00Z", provider_metadata={"kind": "synthetic"})
        return rid

    payload1 = {"triples": [
        {"head": "甲公司", "tail": "乙公司", "predicate": "合作"},
        {"head": "甲公司", "tail": "营收", "predicate": "达到"},
        {"head": "甲公司", "tail": "云平台", "predicate": "建设"},
        {"head": "甲公司", "tail": "不存在的实体", "predicate": "关联"},
    ]}
    payload2 = {"triples": [{"head": "甲公司", "tail": "营收", "predicate": "达到"}]}
    failed_raw = model_response(a1, s1, 1, "{invalid", "failed")
    good_raw1 = model_response(a1, s1, 2, json.dumps(payload1, ensure_ascii=False), "succeeded")
    good_raw2 = model_response(a2, s2, 1, json.dumps(payload2, ensure_ascii=False), "succeeded")

    def parse(raw_id, version, ordinal):
        pid = stable_id("parse_attempt", raw_id, "fixture-json", version, ordinal)
        response = next(r for r in data["model_response_raw"] if r["raw_response_id"] == raw_id)
        parsed = json.loads(base64.b64decode(response["raw_bytes_b64"]).decode("utf-8"))
        record("parse_attempts", parse_attempt_id=pid, raw_response_id=raw_id,
               parser_id="fixture-json", parser_version=version,
               parser_config_sha256=sha256_text("{}"), attempt_ordinal=ordinal,
               status="parsed", error_code=None, parsed_ref="inline:synthetic",
               parsed_payload=parsed,
               parsed_sha256=sha256_bytes(json.dumps(parsed, ensure_ascii=False,
                    sort_keys=True, separators=(",", ":")).encode("utf-8")))
        return pid

    parse(good_raw1, "v1", 1)  # historical replay, never overwritten
    parse1 = parse(good_raw1, "v2", 1)
    parse2 = parse(good_raw2, "v2", 1)
    assert failed_raw not in [p["raw_response_id"] for p in data["parse_attempts"]]

    def triple(aid, raw_id, parse_id, i, payload):
        path = f"$.triples[{i}]"
        tid = stable_id("raw_triple", parse_id, path, i)
        record("raw_extractions", raw_triple_id=tid, article_id=aid,
               raw_response_id=raw_id, parse_attempt_id=parse_id, json_path=path,
               triple_ordinal=i, raw_head=payload["head"], raw_tail=payload["tail"],
               raw_predicate=payload["predicate"], raw_head_type=None, raw_tail_type=None,
               raw_paths={"raw_head": path + ".head", "raw_tail": path + ".tail",
                          "raw_predicate": path + ".predicate"})
        return tid

    triple_ids1 = [triple(a1, good_raw1, parse1, i, item)
                   for i, item in enumerate(payload1["triples"])]
    triple_id2 = triple(a2, good_raw2, parse2, 0, payload2["triples"][0])

    def mention(aid, tid, role, surface, sentence, *, unresolved=False):
        body = BODY1 if aid == a1 else BODY2
        if unresolved:
            start = end = ordinal = sid = None
            status = "unresolved"
        else:
            start = body.index(surface, sentence["start"], sentence["end"])
            end = start + len(surface)
            ordinal, sid, status = 0, sentence["sentence_id"], "exact"
        mid = stable_id("mention", aid, tid, role, ordinal, start, end)
        parsed_type = ("未知" if unresolved else "指标" if surface == "营收" else
                       "企业主体" if surface.endswith("公司") else "未知")
        record("mentions", mention_id=mid, article_id=aid, raw_triple_id=tid,
               sentence_id=sid, start=start, end=end, surface=surface if not unresolved else None,
               endpoint_role=role, occurrence_ordinal=ordinal, raw_endpoint_ordinal=0,
               raw_name=surface, raw_type=None, parsed_type=parsed_type,
               final_type=parsed_type,
               type_reason_code="synthetic_type_unresolved" if parsed_type == "未知" else
                                "synthetic_type_reviewed",
               source_anchor_status=status)
        return mid

    def evidence(aid, sentence):
        eid = stable_id("evidence", aid, sentence["sentence_id"],
                        sentence["start"], sentence["end"])
        record("evidence", evidence_id=eid, article_id=aid,
               sentence_id=sentence["sentence_id"], start=sentence["start"],
               end=sentence["end"], text=sentence["text"])
        return eid

    evidences1 = [evidence(a1, s) for s in s1]
    evidences2 = [evidence(a2, s) for s in s2]
    ent_a = stable_id("canonical_enterprise", SYNTHETIC_NAMESPACE,
                      "synthetic-corp-A", "synthetic-approved-A")
    ent_b_key = stable_id("external_key", SYNTHETIC_NAMESPACE, "synthetic-B")
    ent_b = stable_id("canonical_third_party", SYNTHETIC_NAMESPACE, ent_b_key)
    ent_revenue_key = stable_id("external_key", SYNTHETIC_NAMESPACE, "synthetic-metric-revenue")
    ent_revenue = stable_id("canonical_third_party", SYNTHETIC_NAMESPACE, ent_revenue_key)
    pred_collab = stable_id("predicate", SYNTHETIC_NAMESPACE, "synthetic-collaboration")
    pred_revenue = stable_id("predicate", SYNTHETIC_NAMESPACE, "synthetic-revenue-level")
    for pid, name in ((pred_collab, "合作"), (pred_revenue, "达到")):
        did = decision("predicate", pid, "predicate_kb", {"status": "approved"},
                       "synthetic_predicate", origin_ref=pid)
        record("fixture_predicate_kb", predicate_id=pid, canonical_name=name,
               review_status="fixture_approved", decision_id=did,
               version="fixture-v1.2", allowed_numeric_roles=["level"] if pid == pred_revenue else [])
    for external_key, canonical, kind, name, anchor_ids in (
        (ent_b_key, ent_b, "synthetic_third_party", "乙公司", [evidences1[0]]),
        (ent_revenue_key, ent_revenue, "synthetic_metric_indicator", "营收",
         [evidences1[1], evidences2[0]]),
    ):
        did = decision("external_identity_key", external_key, "identity_registry",
                       {"status": "approved", "canonical_id": canonical},
                       "synthetic_external_key", evidence_ids=anchor_ids,
                       origin_ref=external_key)
        record("external_identity_registry", external_identity_key=external_key,
               identity_kind=kind, canonical_id=canonical,
               legal_identifier=None,
               missing_reason="synthetic_fixture_no_legal_identifier",
               normalized_name=name, evidence_ids=anchor_ids, decision_id=did,
               supersedes=None, version="fixture-v1.2",
               review_status="fixture_approved")

    def fact(aid, sentence, tid, ev_id, head_surface, tail_surface, predicate_surface,
             head_canonical, tail_canonical, predicate_id, status, value=None,
             numeric=False, planned=False):
        body = BODY1 if aid == a1 else BODY2
        hmid = mention(aid, tid, "head", head_surface, sentence)
        tmid = mention(aid, tid, "tail", tail_surface, sentence)
        tail_scope = "unresolved" if tail_canonical is None else "third_party"
        if tail_canonical is None:
            tail_canonical = stable_id("canonical_unresolved", SYNTHETIC_NAMESPACE, aid, tmid)
        for mid, canonical, scope in ((hmid, head_canonical, "enterprise"),
                                      (tmid, tail_canonical, tail_scope)):
            mention_row = next(m for m in data["mentions"] if m["mention_id"] == mid)
            decision("mention", mid, "type", {
                "final_type": mention_row["final_type"],
                "type_reason_code": mention_row["type_reason_code"]},
                "synthetic_type_review", evidence_ids=[ev_id], origin_ref=mid)
            decision("mention", mid, "identity", {"canonical_id": canonical,
                     "scope": scope, "corp_id": "synthetic-corp-A" if scope == "enterprise" else None,
                     "external_identity_key": ent_b_key if canonical == ent_b else
                                              ent_revenue_key if canonical == ent_revenue else None},
                     "synthetic_identity", evidence_ids=[ev_id], origin_ref=mid)
        oid = stable_id("fact_occurrence", aid, tid, hmid, tmid)
        pstart = body.index(predicate_surface, sentence["start"], sentence["end"])
        event = {"sentence_id": sentence["sentence_id"], "head_mention_id": hmid,
                 "tail_mention_id": tmid, "event_span": [sentence["start"], sentence["end"]],
                 "predicate_span": [pstart, pstart + len(predicate_surface)],
                 "predicate_surface": predicate_surface,
                 "cue_spans": [{"kind": "planned", "span": [body.index("计划", sentence["start"]),
                                body.index("计划", sentence["start"]) + 2], "surface": "计划"}]
                 if planned else [],
                 "assertion_state": "planned" if planned else "actual_candidate"}
        number = None
        if numeric:
            token = str(value)
            nstart = body.index(token, sentence["start"], sentence["end"])
            number = {"number_span": [nstart, nstart + len(token)],
                      "quantity_span": [nstart, nstart + len(token) + 2],
                      "unit_span": [nstart + len(token), nstart + len(token) + 2],
                      "binding_span": [body.index("营收", sentence["start"]), nstart + len(token) + 2],
                      "value_role": "level", "comparison_kind": "none",
                      "comparison_marker_span": None, "comparison_period_span": None,
                      "measurement_period_span": None, "event_time_span": None,
                      "time_span": None, "time_surface": None, "time_role": None,
                      "modality_span": None,
                      "missing_reasons": {key: "not_stated" for key in
                        ("comparison_marker_span", "comparison_period_span",
                         "measurement_period_span", "event_time_span", "time_span", "modality_span")}}
        row = record("fact_occurrences", fact_occurrence_id=oid, article_id=aid,
                     raw_triple_id=tid, head_mention_id=hmid, tail_mention_id=tmid,
                     head_canonical_id=head_canonical, tail_canonical_id=tail_canonical,
                     predicate_id=predicate_id, direction="head_to_tail",
                     value_role="level" if numeric else None, value=str(value) if numeric else None,
                     unit="亿元" if numeric else None, comparison_kind="none" if numeric else None,
                     comparison_period=None, measurement_period=None, event_time=None,
                     assertion_state=event["assertion_state"], relation_event=event,
                     numeric_evidence=number, evidence_ids=[ev_id])
        row["canonical_fact_key"] = canonical_fact_key(row)
        row["split_group_key"] = split_group_key(row)
        decision("fact_occurrence", oid, "fact_status", {"status": status},
                 "synthetic_fact", candidate_ids=[predicate_id] if predicate_id else [],
                 evidence_ids=[ev_id], origin_ref=oid)
        return row, hmid

    collab, head1 = fact(a1, s1[0], triple_ids1[0], evidences1[0],
                         "甲公司", "乙公司", "合作", ent_a, ent_b, pred_collab, "accepted")
    rev13, head13 = fact(a1, s1[1], triple_ids1[1], evidences1[1],
                         "甲公司", "营收", "达到", ent_a, ent_revenue, pred_revenue,
                         "accepted", 13, numeric=True)
    planned, _ = fact(a1, s1[2], triple_ids1[2], evidences1[2],
                      "甲公司", "云平台", "建设", ent_a, None, None, "review", planned=True)
    rev15, head15 = fact(a2, s2[0], triple_id2, evidences2[0],
                         "甲公司", "营收", "达到", ent_a, ent_revenue, pred_revenue,
                         "accepted", 15, numeric=True)
    # Parsed phantom endpoint: no fabricated position and no fact occurrence.
    mention(a1, triple_ids1[3], "tail", "不存在的实体", s1[3], unresolved=True)

    def bridge(fact_row, observation_id, source_id, state):
        bid = stable_id("fact_observation", fact_row["fact_occurrence_id"], observation_id)
        did = decision("fact_observation", bid, "relevance", {"status": state},
                       "synthetic_relevance", evidence_ids=fact_row["evidence_ids"], origin_ref=bid)
        record("fact_observations", fact_observation_id=bid,
               fact_occurrence_id=fact_row["fact_occurrence_id"],
               corp_observation_id=observation_id, source_row_id=source_id,
               relevance_status=state, relevance_reason="synthetic_case",
               evidence_ids=fact_row["evidence_ids"], decision_id=did,
               decision_cutoff_seq=len(data["decision_events"]))

    for item in (collab, rev13, planned):
        bridge(item, obs1, row1, "review" if item is planned else "relevant")
        bridge(item, obs2, row2, "irrelevant")
    bridge(rev15, obs3, row3, "relevant")
    data["before_revocation_cutoff_seq"] = len(data["decision_events"])
    decision("fact_occurrence", rev13["fact_occurrence_id"], "fact_status",
             {"status": "review"}, "synthetic_revocation", origin_ref=rev13["fact_occurrence_id"])

    def attribute(aid, obs_id, src_id, mid, ev_id, value):
        attid = stable_id("attribute_assertion", ent_a, "SpecificForms", value,
                          mid, aid, obs_id)
        did = decision("attribute_assertion", attid, "attribute_status",
                       {"status": "approved"}, "synthetic_attribute",
                       evidence_ids=[ev_id], origin_ref=attid)
        row = record("attribute_assertions", attribute_assertion_id=attid,
                     canonical_id=ent_a, attribute_kind="SpecificForms",
                     value_id_or_literal=value, mention_id=mid, article_id=aid,
                     source_row_id=src_id, corp_observation_id=obs_id,
                     evidence_ids=[ev_id], decision_id=did, kb_version="fixture-v1.2",
                     status="approved", valid_from_seq=len(data["decision_events"]),
                     valid_through_seq=None,
                     value_span=[(BODY1 if aid == a1 else BODY2).index(value),
                                 (BODY1 if aid == a1 else BODY2).index(value) + len(value)])
        return row

    attr1 = attribute(a1, obs1, row1, head1, evidences1[3], "甲型产品")
    attr2 = attribute(a2, obs3, row3, head15, evidences2[1], "乙型产品")
    decision("attribute_assertion", attr1["attribute_assertion_id"], "attribute_status",
             {"status": "revoked"}, "synthetic_attribute_revocation",
             evidence_ids=[evidences1[3]], origin_ref=attr1["attribute_assertion_id"])
    attr1["status"] = "revoked"
    attr1["valid_through_seq"] = len(data["decision_events"])
    attr1["decision_id"] = data["decision_events"][-1]["decision_id"]
    data["decision_cutoff_seq"] = len(data["decision_events"])

    edges = project_snapshot(data, data["decision_cutoff_seq"])
    data["graph_edges"] = [copy.deepcopy({**meta, **edge}) for edge in edges]
    triples, ledger, artifact = make_r5(edges, data["run_id"])
    data["r5_export"] = triples
    data["r5_row_ledger"] = [copy.deepcopy({**meta, **row}) for row in ledger]
    data["r5_artifact_sha256"] = sha256_bytes(artifact)
    data["r5_entities"] = sorted({part for row in triples for part in (row[0], row[2])})
    data["r5_relations"] = sorted({row[1] for row in triples})
    data["expected"] = {"source_rows": 3, "articles": 2, "model_calls": 3,
                        "raw_responses": 3, "parse_attempts": 3,
                        "facts": 4, "decision_events": len(data["decision_events"]),
                        "graph_edges_before_revocation": 3,
                        "graph_edges_after_revocation": 2, "r5_rows": 2,
                        "enterprise_denominator_nodes": 1}
    validate(data)
    return data


if __name__ == "__main__":
    path = ROOT / "fixtures" / "trace_v1_2.json"
    fixture = build()
    path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    artifact = json.dumps(fixture["r5_export"], ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
    (ROOT / "fixtures" / "r5_v1_2.json").write_bytes(artifact)
    print(path)
