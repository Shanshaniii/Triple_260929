"""Strict synthetic P1-v1.2 contract validator and provenance projection."""

from __future__ import annotations

import base64
import copy
import json
from collections import defaultdict
from pathlib import Path

try:
    from .v1_2_identity import (CONTRACT, canonical_bytes, canonical_fact_key,
                                decision_id, request_fingerprint, sha256_bytes,
                                sha256_text, source_event_key, split_group_key,
                                stable_id)
except ImportError:
    from v1_2_identity import (CONTRACT, canonical_bytes, canonical_fact_key,
                               decision_id, request_fingerprint, sha256_bytes,
                               sha256_text, source_event_key, split_group_key,
                               stable_id)

REAL_INPUT_SHA256 = "ec1145c6c8c65e099f1403efa1ecd61bb504729cd9fbc7a86c85bbb1427bdec1"
SYNTHETIC_NAMESPACE = "synthetic:p1-v1.2"
META_FIELDS = ("run_id", "contract_version", "input_sha256", "code_commit", "kb_versions")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(rows, name, field):
    result = {}
    for row in rows:
        value = row[field]
        require(value not in result, f"duplicate {name}.{field}: {value}")
        result[value] = row
    return result


def _span(body, span, surface=None, within=None):
    require(isinstance(span, list) and len(span) == 2, "span must be [start,end)")
    start, end = span
    require(isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(body),
            "span outside body")
    if within is not None:
        require(within[0] <= start < end <= within[1], "span outside parent")
    if surface is not None:
        require(body[start:end] == surface, f"surface mismatch: {surface}")


def replay_events(data, cutoff=None):
    events = data["decision_events"]
    if cutoff is None:
        cutoff = len(events)
    require(isinstance(cutoff, int) and 1 <= cutoff <= len(events), "cutoff not in ledger")
    states, latest, counts, seen_keys = {}, {}, defaultdict(int), {}
    for position, event in enumerate(events, 1):
        require(event["ledger_seq"] == position, "ledger sequence gap or reorder")
        require(event["run_id"] == data["run_id"] and
                event["contract_version"] == CONTRACT, "cross-generation decision")
        target = (event["target_kind"], event["target_id"], event["stage"])
        counts[target] += 1
        require(event["target_seq"] == counts[target], "target sequence gap")
        require(event["supersedes"] == latest.get(target), "broken supersedes chain")
        require(event["before"] == states.get(target), "before state mismatch")
        require(event["source_event_key"] == source_event_key(event), "source event ID mismatch")
        require(event["decision_id"] == decision_id(event), "decision ID mismatch")
        require(event["request_fingerprint"] == request_fingerprint(event),
                "request fingerprint mismatch")
        unique = (*target, event["step"], event["source_event_key"])
        if unique in seen_keys:
            require(seen_keys[unique] == event["request_fingerprint"],
                    "conflicting retry on source event key")
            raise ValueError("duplicate event stored instead of idempotent return")
        seen_keys[unique] = event["request_fingerprint"]
        states[target] = event["after"]
        latest[target] = event["decision_id"]
        if position == cutoff:
            snapshot = copy.deepcopy(states)
    return snapshot


def project_snapshot(data, cutoff):
    """Reference projection; joins occurrence, relevance and source paths at cutoff."""
    states = replay_events(data, cutoff)
    observations = index(data["corp_observations"], "observation", "corp_observation_id")
    bridges = data["fact_observations"]
    edges = {}
    for fact in data["fact_occurrences"]:
        state = states.get(("fact_occurrence", fact["fact_occurrence_id"], "fact_status"))
        if not state or state["status"] != "accepted":
            continue
        relevant = []
        for bridge in bridges:
            if bridge["fact_occurrence_id"] != fact["fact_occurrence_id"]:
                continue
            rel_state = states.get(("fact_observation", bridge["fact_observation_id"], "relevance"))
            if rel_state and rel_state["status"] == "relevant":
                relevant.append((bridge, observations[bridge["corp_observation_id"]]))
        if not relevant:
            continue
        key = canonical_fact_key(fact)
        split = split_group_key(fact)
        edge = edges.setdefault(key, {
            "graph_edge_id": stable_id("graph_edge", key), "canonical_fact_key": key,
            "split_group_key": split, "head": fact["head_canonical_id"],
            "predicate": fact["predicate_id"], "tail": fact["tail_canonical_id"],
            "provenance_paths": [],
        })
        for bridge, observation in relevant:
            for evidence_id in fact["evidence_ids"]:
                path = {
                    "graph_edge_id": edge["graph_edge_id"],
                    "canonical_fact_key": key, "fact_occurrence_id": fact["fact_occurrence_id"],
                    "article_id": fact["article_id"], "evidence_id": evidence_id,
                    "fact_decision_id": latest_event_id(data, "fact_occurrence",
                                                        fact["fact_occurrence_id"], "fact_status", cutoff),
                    "relevance_decision_id": latest_event_id(data, "fact_observation",
                                                             bridge["fact_observation_id"], "relevance", cutoff),
                    "corp_observation_id": observation["corp_observation_id"],
                    "source_row_id": observation["source_row_id"],
                }
                edge["provenance_paths"].append(path)
    out = []
    for edge in edges.values():
        edge["provenance_paths"].sort(key=lambda p: canonical_bytes(p))
        for field, path_field in (("fact_occurrence_ids", "fact_occurrence_id"),
                                  ("article_ids", "article_id"), ("evidence_ids", "evidence_id"),
                                  ("observation_ids", "corp_observation_id"),
                                  ("source_row_ids", "source_row_id")):
            edge[field] = sorted({p[path_field] for p in edge["provenance_paths"]})
        edge["decision_ids"] = sorted({p[k] for p in edge["provenance_paths"]
                                       for k in ("fact_decision_id", "relevance_decision_id")})
        out.append(edge)
    return sorted(out, key=lambda e: e["graph_edge_id"])


def latest_event_id(data, kind, target_id, stage, cutoff):
    selected = None
    for event in data["decision_events"][:cutoff]:
        if (event["target_kind"], event["target_id"], event["stage"]) == (kind, target_id, stage):
            selected = event["decision_id"]
    return selected


def make_r5(edges, run_id):
    grouped = defaultdict(list)
    for edge in edges:
        grouped[(edge["head"], edge["predicate"], edge["tail"])].append(edge)
    triples = [list(key) for key in sorted(grouped)]
    # UTF-8 JSON array is exactly the loader artifact being hashed.
    artifact = json.dumps(triples, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = sha256_bytes(artifact)
    ledger = []
    for row_index, triple in enumerate(triples):
        parts = grouped[tuple(triple)]
        split_keys = {e["split_group_key"] for e in parts}
        require(len(split_keys) == 1, "same triple has conflicting split keys")
        paths = sorted((p for e in parts for p in e["provenance_paths"]),
                       key=lambda p: canonical_bytes(p))
        ledger.append({
            "export_row_index": row_index, "export_key": next(iter(split_keys)),
            "head": triple[0], "predicate": triple[1], "tail": triple[2],
            "split_group_key": next(iter(split_keys)),
            "graph_edge_ids": sorted({e["graph_edge_id"] for e in parts}),
            "canonical_fact_keys": sorted({e["canonical_fact_key"] for e in parts}),
            "fact_occurrence_ids": sorted({p["fact_occurrence_id"] for p in paths}),
            "article_ids": sorted({p["article_id"] for p in paths}),
            "evidence_ids": sorted({p["evidence_id"] for p in paths}),
            "decision_ids": sorted({p[k] for p in paths for k in
                                    ("fact_decision_id", "relevance_decision_id")}),
            "observation_ids": sorted({p["corp_observation_id"] for p in paths}),
            "run_id": run_id, "artifact_sha256": digest, "provenance_paths": paths,
        })
    return triples, ledger, artifact


def reject_formal_pollution(data):
    """Public assembly gate; reject markers and known fixture-only values."""
    require(not data.get("fixture_only"), "fixture asset in formal assembly")
    require(data.get("fixture_namespace") is None, "fixture namespace in formal assembly")
    require(isinstance(data.get("input_sha256"), str) and len(data["input_sha256"]) == 64,
            "missing input digest")
    require(data["input_sha256"] != sha256_text("P1-v1.2 synthetic CSV\n"),
            "synthetic input digest in formal assembly")
    require(not any(str(value).startswith("fixture") for value in data.get("kb_versions", {}).values()),
            "fixture KB in formal assembly")
    for table, rows in data.items():
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                require(not row.get("fixture_only") and
                        row.get("fixture_namespace") is None and
                        row.get("namespace") != SYNTHETIC_NAMESPACE,
                        f"synthetic row in formal assembly: {table}")


def validate(data):
    require(data["contract_version"] == CONTRACT, "wrong contract version")
    require(data["fixture_only"] is True and data["fixture_namespace"] == SYNTHETIC_NAMESPACE,
            "fixture isolation missing")
    require(data["input_sha256"] != REAL_INPUT_SHA256, "fixture aliases real input digest")
    require(data["input_sha256"] == sha256_text("P1-v1.2 synthetic CSV\n"),
            "fixture input digest changed")
    require(data["decision_cutoff_seq"] == len(data["decision_events"]), "fixture cutoff mismatch")
    require(data["as_of_run_id"] == data["run_id"], "as_of run mismatch")
    for collection in ("source_rows", "corp_observations", "articles", "sentences",
                       "model_calls", "model_response_raw", "parse_attempts", "raw_extractions",
                       "mentions", "evidence", "fact_occurrences", "fact_observations",
                       "attribute_assertions", "fixture_predicate_kb",
                       "external_identity_registry",
                       "graph_edges", "r5_row_ledger"):
        for row in data[collection]:
            require(all(row.get(k) == data[k] for k in META_FIELDS), f"mixed metadata: {collection}")
            require(row.get("fixture_only") is True and
                    row.get("fixture_namespace") == SYNTHETIC_NAMESPACE,
                    f"fixture marker lost: {collection}")
    rows = index(data["source_rows"], "source", "source_row_id")
    obs = index(data["corp_observations"], "observation", "corp_observation_id")
    articles = index(data["articles"], "article", "article_id")
    sentences = index(data["sentences"], "sentence", "sentence_id")
    calls = index(data["model_calls"], "call", "call_id")
    responses = index(data["model_response_raw"], "raw response", "raw_response_id")
    parses = index(data["parse_attempts"], "parse", "parse_attempt_id")
    triples = index(data["raw_extractions"], "triple", "raw_triple_id")
    mentions = index(data["mentions"], "mention", "mention_id")
    evidence = index(data["evidence"], "evidence", "evidence_id")
    facts = index(data["fact_occurrences"], "fact", "fact_occurrence_id")
    bridges = index(data["fact_observations"], "bridge", "fact_observation_id")
    decisions = index(data["decision_events"], "decision", "decision_id")
    predicates = index(data["fixture_predicate_kb"], "predicate", "predicate_id")
    index(data["attribute_assertions"], "attribute", "attribute_assertion_id")
    require(len(rows) == len(obs) == len(data["article_qualifications"]),
            "source/observation/qualification conservation")
    for row in rows.values():
        require(row["namespace"] == SYNTHETIC_NAMESPACE and row["input_sha256"] == data["input_sha256"],
                "source row namespace/digest mismatch")
        require(row["source_row_id"] == stable_id("source_row", SYNTHETIC_NAMESPACE,
                                                  data["input_sha256"], row["row_number"]),
                "source row ID mismatch")
        require(row["corp_observation_id"] in obs, "source observation missing")
        require(obs[row["corp_observation_id"]]["source_row_id"] == row["source_row_id"],
                "source observation reverse FK mismatch")
    for observation in obs.values():
        require(observation["source_row_id"] in rows and observation["article_id"] in articles,
                "observation FK missing")
        require(observation["article_id"] == rows[observation["source_row_id"]]["article_id"],
                "observation source article mismatch")
        require(observation["corp_observation_id"] == stable_id("corp_observation",
                observation["source_row_id"], observation["observation_corp_id"]),
                "observation ID mismatch")
    for article in articles.values():
        require(article["body_sha256"] == sha256_text(article["body"]), "body hash mismatch")
        require(article["primary_source_row_id"] in rows, "article primary source missing")
        require(article["article_id"] == stable_id("article", SYNTHETIC_NAMESPACE,
                                                  article["body_sha256"]), "article ID mismatch")
    for qual in data["article_qualifications"]:
        require(qual["source_row_id"] in rows and qual["article_id"] in articles,
                "qualification FK missing")
        require(qual["decision_id"] in decisions, "qualification decision FK missing")
        require(qual["status"] in ("extractable", "duplicate", "skipped", "review_input"),
                "invalid qualification state")
        if qual["status"] == "duplicate":
            require(qual["primary_source_row_id"] in rows, "duplicate missing primary")
            require(rows[qual["primary_source_row_id"]]["article_id"] == qual["article_id"],
                    "duplicate primary article mismatch")
        require(decisions[qual["decision_id"]]["target_id"] == qual["source_row_id"] and
                decisions[qual["decision_id"]]["after"] == {"status": qual["status"]},
                "qualification decision mismatch")
    for pred in predicates.values():
        require(pred["decision_id"] in decisions and
                decisions[pred["decision_id"]]["target_id"] == pred["predicate_id"] and
                decisions[pred["decision_id"]]["after"] == {"status": "approved"},
                "predicate KB decision missing")
    for registration in data["external_identity_registry"]:
        require(registration["external_identity_key"].startswith("extkey:") and
                registration["canonical_id"].startswith("ent:"),
                "external identity registry malformed")
        require(registration["canonical_id"] == stable_id("canonical_third_party",
                SYNTHETIC_NAMESPACE, registration["external_identity_key"]),
                "third-party canonical/key mismatch")
        require(registration["decision_id"] in decisions and
                decisions[registration["decision_id"]]["target_id"] ==
                registration["external_identity_key"] and
                decisions[registration["decision_id"]]["stage"] == "identity_registry" and
                decisions[registration["decision_id"]]["after"] ==
                {"status": "approved", "canonical_id": registration["canonical_id"]} and
                decisions[registration["decision_id"]]["evidence_ids"] ==
                sorted(registration["evidence_ids"]),
                "external identity decision missing")
        require(registration["legal_identifier"] is not None or
                registration["missing_reason"] == "synthetic_fixture_no_legal_identifier",
                "external identity identifier reason missing")
    for sentence in sentences.values():
        article = articles[sentence["article_id"]]
        _span(article["body"], [sentence["start"], sentence["end"]], sentence["text"])
        require(sentence["sentence_id"] == stable_id("sentence", sentence["article_id"],
                sentence["boundary_version"], sentence["start"], sentence["end"]),
                "sentence ID mismatch")
    for call in calls.values():
        require(call["article_id"] in articles and all(s in sentences for s in call["window_sentence_ids"]),
                "model call FK missing")
        require(call["call_id"] == stable_id("model_call", data["run_id"], call["article_id"],
                call["window_sentence_ids"], call["request_sha256"], call["attempt"]),
                "model call ID mismatch")
    for response in responses.values():
        require(response["call_id"] in calls and
                response["attempt"] == calls[response["call_id"]]["attempt"],
                "raw response call FK mismatch")
        raw = base64.b64decode(response["raw_bytes_b64"], validate=True)
        require(response["response_sha256"] == sha256_bytes(raw) and
                response["byte_length"] == len(raw), "raw bytes changed")
        require(response["raw_response_id"] == stable_id("raw_response", response["call_id"],
                response["attempt"], response["response_sha256"]), "raw response ID mismatch")
        require(calls[response["call_id"]]["response_sha256"] == response["response_sha256"],
                "call/response digest mismatch")
    for parse in parses.values():
        require(parse["raw_response_id"] in responses, "parse raw FK missing")
        require(parse["parse_attempt_id"] == stable_id("parse_attempt", parse["raw_response_id"],
                parse["parser_id"], parse["parser_version"], parse["attempt_ordinal"]),
                "parse ID mismatch")
        require(parse["parsed_sha256"] == sha256_bytes(canonical_bytes(parse["parsed_payload"])),
                "parsed payload digest mismatch")
    for triple in triples.values():
        require(triple["parse_attempt_id"] in parses and triple["raw_response_id"] in responses,
                "triple parse/raw FK missing")
        require(parses[triple["parse_attempt_id"]]["raw_response_id"] == triple["raw_response_id"],
                "triple parse/raw mismatch")
        require(triple["raw_triple_id"] == stable_id("raw_triple", triple["parse_attempt_id"],
                triple["json_path"], triple["triple_ordinal"]), "triple ID mismatch")
        require(all(triple["raw_paths"].get(name) for name in
                    ("raw_head", "raw_tail", "raw_predicate")), "raw value path missing")
        response = responses[triple["raw_response_id"]]
        payload = json.loads(base64.b64decode(response["raw_bytes_b64"]).decode(response["encoding"]))
        raw_item = payload["triples"][triple["triple_ordinal"]]
        require(triple["json_path"] == f'$.triples[{triple["triple_ordinal"]}]',
                "raw JSON path mismatch")
        for field, raw_field in (("raw_head", "head"), ("raw_tail", "tail"),
                                 ("raw_predicate", "predicate")):
            require(triple[field] == raw_item[raw_field] and
                    triple["raw_paths"][field] == triple["json_path"] + "." + raw_field,
                    "raw value/path mismatch")
    for mention in mentions.values():
        require(mention["raw_triple_id"] in triples and mention["article_id"] in articles,
                "mention FK missing")
        require(mention["raw_type"] is None or isinstance(mention["raw_type"], str),
                "invalid raw type")
        require(mention["raw_type"] == triples[mention["raw_triple_id"]].get(
                "raw_head_type" if mention["endpoint_role"] == "head" else "raw_tail_type"),
                "invented raw type")
        if mention["source_anchor_status"] == "unresolved":
            require(all(mention[field] is None for field in
                        ("sentence_id", "start", "end", "occurrence_ordinal")),
                    "unresolved mention has fabricated anchor")
        else:
            sentence = sentences[mention["sentence_id"]]
            require(sentence["article_id"] == mention["article_id"], "mention sentence mismatch")
            _span(articles[mention["article_id"]]["body"],
                  [mention["start"], mention["end"]], mention["surface"],
                  [sentence["start"], sentence["end"]])
        require(mention["mention_id"] == stable_id("mention", mention["article_id"],
                mention["raw_triple_id"], mention["endpoint_role"],
                mention["occurrence_ordinal"], mention["start"], mention["end"]),
                "mention ID mismatch")
    for ev in evidence.values():
        sentence = sentences[ev["sentence_id"]]
        require(sentence["article_id"] == ev["article_id"], "evidence sentence mismatch")
        _span(articles[ev["article_id"]]["body"], [ev["start"], ev["end"]], ev["text"],
              [sentence["start"], sentence["end"]])
        require(ev["evidence_id"] == stable_id("evidence", ev["article_id"],
                ev["sentence_id"], ev["start"], ev["end"]), "evidence ID mismatch")
    for fact in facts.values():
        require(fact["raw_triple_id"] in triples and fact["article_id"] in articles,
                "fact raw/article FK missing")
        require(all(mid in mentions for mid in (fact["head_mention_id"], fact["tail_mention_id"])),
                "fact mention FK missing")
        require(all(mentions[mid]["article_id"] == fact["article_id"] for mid in
                    (fact["head_mention_id"], fact["tail_mention_id"])), "fact mention article mismatch")
        require(all(mentions[mid]["raw_triple_id"] == fact["raw_triple_id"] for mid in
                    (fact["head_mention_id"], fact["tail_mention_id"])), "fact mention raw mismatch")
        require(all(eid in evidence for eid in fact["evidence_ids"]), "fact evidence FK missing")
        require(fact["fact_occurrence_id"] == stable_id("fact_occurrence", fact["article_id"],
                fact["raw_triple_id"], fact["head_mention_id"], fact["tail_mention_id"]),
                "fact occurrence ID mismatch")
        require(fact["canonical_fact_key"] == canonical_fact_key(fact) and
                fact["split_group_key"] == split_group_key(fact), "fact key mismatch")
        if fact["predicate_id"] is not None:
            require(fact["predicate_id"] in predicates, "fact predicate KB missing")
        event = fact["relation_event"]
        require(event["head_mention_id"] == fact["head_mention_id"] and
                event["tail_mention_id"] == fact["tail_mention_id"], "relation endpoint mismatch")
        require(event["assertion_state"] == fact["assertion_state"], "event state mismatch")
        sentence = sentences[event["sentence_id"]]
        body = articles[fact["article_id"]]["body"]
        bounds = [sentence["start"], sentence["end"]]
        _span(body, event["event_span"], within=bounds)
        _span(body, event["predicate_span"], event["predicate_surface"], event["event_span"])
        for mid in (fact["head_mention_id"], fact["tail_mention_id"]):
            m = mentions[mid]
            require(event["event_span"][0] <= m["start"] < m["end"] <= event["event_span"][1],
                    "relation event omits endpoint")
        for cue in event["cue_spans"]:
            _span(body, cue["span"], cue["surface"], event["event_span"])
        numeric = fact.get("numeric_evidence")
        if numeric:
            require(numeric["value_role"] == fact["value_role"], "numeric role mismatch")
            require(numeric["comparison_kind"] == fact["comparison_kind"],
                    "comparison kind mismatch")
            for key in ("number_span", "quantity_span", "unit_span", "binding_span",
                        "comparison_marker_span", "comparison_period_span",
                        "measurement_period_span", "event_time_span", "time_span", "modality_span"):
                span = numeric.get(key)
                if span is not None:
                    _span(body, span, within=event["event_span"])
                else:
                    require(key in numeric["missing_reasons"], f"missing reason: {key}")
            if numeric["number_span"] is not None:
                require(body[slice(*numeric["number_span"])] == str(fact["value"]),
                        "numeric literal/value mismatch")
                require(numeric["binding_span"][0] <= mentions[fact["tail_mention_id"]]["start"] and
                        numeric["binding_span"][1] >= numeric["quantity_span"][1],
                        "numeric binding omits metric or quantity")
            if numeric["time_span"] is not None:
                require(body[slice(*numeric["time_span"])] == numeric["time_surface"],
                        "time surface mismatch")
            if numeric["value_role"] == "range":
                require(len(numeric.get("range_endpoints", [])) == 2, "range needs two endpoints")
    for bridge in bridges.values():
        require(bridge["fact_occurrence_id"] in facts and bridge["corp_observation_id"] in obs,
                "bridge FK missing")
        observation = obs[bridge["corp_observation_id"]]
        require(bridge["source_row_id"] == observation["source_row_id"] and
                observation["article_id"] == facts[bridge["fact_occurrence_id"]]["article_id"],
                "bridge cross-article/source mismatch")
        require(bridge["fact_observation_id"] == stable_id("fact_observation",
                bridge["fact_occurrence_id"], bridge["corp_observation_id"]),
                "bridge ID mismatch")
        require(bridge["decision_id"] in decisions, "bridge decision missing")
        require(decisions[bridge["decision_id"]]["target_id"] == bridge["fact_observation_id"] and
                decisions[bridge["decision_id"]]["after"] == {"status": bridge["relevance_status"]},
                "bridge relevance decision mismatch")
    states = replay_events(data)
    registry = {r["external_identity_key"]: r for r in data["external_identity_registry"]}
    target_ids = {
        "source_row": rows, "predicate": predicates,
        "external_identity_key": {r["external_identity_key"]: r for r in data["external_identity_registry"]},
        "mention": mentions, "fact_occurrence": facts, "fact_observation": bridges,
        "attribute_assertion": {r["attribute_assertion_id"]: r for r in data["attribute_assertions"]},
    }
    for event in data["decision_events"]:
        require(event["target_kind"] in target_ids and
                event["target_id"] in target_ids[event["target_kind"]],
                "decision target FK missing")
        require(all(eid in evidence for eid in event["evidence_ids"]),
                "decision evidence FK missing")
        require(all(cid in predicates for cid in event["candidate_ids"]),
                "decision candidate FK missing")
    for fact in facts.values():
        state = states.get(("fact_occurrence", fact["fact_occurrence_id"], "fact_status"))
        require(state and state["status"] in ("accepted", "review", "noise"),
                "fact status decision missing")
        historically_accepted = any(e["target_kind"] == "fact_occurrence" and
                                    e["target_id"] == fact["fact_occurrence_id"] and
                                    e["stage"] == "fact_status" and
                                    e["after"] == {"status": "accepted"}
                                    for e in data["decision_events"])
        if historically_accepted:
            require(fact["assertion_state"] == "actual_candidate" and
                    fact["predicate_id"] in predicates, "unreviewed fact admitted")
            for mention_id in (fact["head_mention_id"], fact["tail_mention_id"]):
                identity = states.get(("mention", mention_id, "identity"))
                mention = mentions[mention_id]
                type_decision = states.get(("mention", mention_id, "type"))
                require(type_decision == {
                    "final_type": mention.get("final_type"),
                    "type_reason_code": mention.get("type_reason_code")},
                    "accepted mention type decision missing")
                require(identity and identity["canonical_id"] is not None and
                        identity["scope"] != "unresolved", "unreviewed identity admitted")
                if identity["scope"] == "third_party":
                    key = identity.get("external_identity_key")
                    require(key in registry and
                            registry[key]["canonical_id"] == identity["canonical_id"] and
                            identity["canonical_id"] == stable_id("canonical_third_party",
                            SYNTHETIC_NAMESPACE, key),
                            "accepted third-party identity lacks approved external key")
                if mention["final_type"] == "未知":
                    require(mention.get("type_reason_code"), "unknown type reason missing")
            if fact.get("numeric_evidence"):
                tail = mentions[fact["tail_mention_id"]]
                require(tail["final_type"] == "指标" and tail["surface"] == "营收",
                        "accepted numeric tail is not reviewed abstract indicator")
    for mention_id, mention in mentions.items():
        identity = states.get(("mention", mention_id, "identity"))
        if identity and identity["scope"] == "unresolved":
            require(identity["canonical_id"] == stable_id("canonical_unresolved",
                    SYNTHETIC_NAMESPACE, mention["article_id"], mention_id),
                    "unresolved canonical tuple mismatch")
    for attr in data["attribute_assertions"]:
        require(attr["mention_id"] in mentions and attr["article_id"] in articles and
                attr["corp_observation_id"] in obs and attr["source_row_id"] in rows and
                attr["decision_id"] in decisions, "attribute FK missing")
        require(attr["article_id"] == mentions[attr["mention_id"]]["article_id"] ==
                obs[attr["corp_observation_id"]]["article_id"], "attribute article mismatch")
        require(attr["source_row_id"] == obs[attr["corp_observation_id"]]["source_row_id"],
                "attribute source mismatch")
        require(attr["attribute_assertion_id"] == stable_id("attribute_assertion",
                attr["canonical_id"], attr["attribute_kind"], attr["value_id_or_literal"],
                attr["mention_id"], attr["article_id"], attr["corp_observation_id"]),
                "attribute ID mismatch")
        require(attr["valid_from_seq"] <= data["decision_cutoff_seq"] and
                (attr["valid_through_seq"] is None or
                 attr["valid_through_seq"] > attr["valid_from_seq"]), "attribute interval invalid")
        article_body = articles[attr["article_id"]]["body"]
        _span(article_body, attr["value_span"], attr["value_id_or_literal"])
        attr_state = states.get(("attribute_assertion", attr["attribute_assertion_id"],
                                 "attribute_status"))
        require(attr_state and attr_state["status"] == attr["status"],
                "attribute current state mismatch")
        require((attr["valid_through_seq"] is None) == (attr["status"] == "approved"),
                "attribute interval/state mismatch")
    projected = project_snapshot(data, data["decision_cutoff_seq"])
    require(data["graph_edges"] == [dict(edge, **_meta(data)) for edge in projected],
            "graph projection/provenance mismatch")
    expected_triples, ledger, artifact = make_r5(projected, data["run_id"])
    require(data["r5_export"] == expected_triples, "R5 triples mismatch")
    require(data["r5_artifact_sha256"] == sha256_bytes(artifact), "R5 artifact digest mismatch")
    require(data["r5_row_ledger"] == [dict(row, **_meta(data)) for row in ledger],
            "R5 row provenance mismatch")
    require(set(data["r5_entities"]) == {part for row in expected_triples for part in (row[0], row[2])},
            "R5 entity list mismatch")
    require(set(data["r5_relations"]) == {row[1] for row in expected_triples},
            "R5 relation list mismatch")
    return {"source_rows": len(rows), "articles": len(articles), "facts": len(facts),
            "graph_edges": len(projected), "r5_rows": len(expected_triples),
            "decision_events": len(data["decision_events"])}


def _meta(data):
    return {key: data[key] for key in META_FIELDS} | {
        "fixture_only": True, "fixture_namespace": SYNTHETIC_NAMESPACE}


def load_and_validate(path):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    result = validate(data)
    artifact = path.parent / "r5_v1_2.json"
    require(artifact.exists(), "R5 physical artifact missing")
    raw = artifact.read_bytes()
    require(sha256_bytes(raw) == data["r5_artifact_sha256"],
            "R5 physical artifact digest mismatch")
    require(json.loads(raw.decode("utf-8")) == data["r5_export"],
            "R5 physical artifact rows mismatch")
    return result


if __name__ == "__main__":
    import sys
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "fixtures" / "trace_v1_2.json"
    print(json.dumps(load_and_validate(path), ensure_ascii=False, sort_keys=True))
