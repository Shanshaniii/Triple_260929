"""No-model P1-v1.2 assembly gates for I1. Legacy entry points stay separate."""

from __future__ import annotations

import json
import importlib.util
import base64
from pathlib import Path

from contracts.v1_2_identity import (CONTRACT, canonical_bytes, decision_id, request_fingerprint,
                                      sha256_bytes, source_event_key, stable_id)
from contracts.validate_v1_2_fixture import load_and_validate
from raw_trace_v1_2 import read_jsonl, validate_generation

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def _project_output(path: Path) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(PROJECT.resolve()):
        raise ValueError("I1 outputs must stay under the D-root project")
    return resolved


def _index(rows: list[dict], key: str) -> dict[str, dict]:
    found = {row[key]: row for row in rows}
    if len(found) != len(rows):
        raise ValueError(f"duplicate {key}")
    return found


def inverse_provenance(data: dict) -> dict:
    """Check every exported path and provide both source→row and row→source."""
    sources = _index(data["source_rows"], "source_row_id")
    observations = _index(data["corp_observations"], "corp_observation_id")
    articles = _index(data["articles"], "article_id")
    facts = _index(data["fact_occurrences"], "fact_occurrence_id")
    evidence = _index(data["evidence"], "evidence_id")
    bridges = _index(data["fact_observations"], "fact_observation_id")
    decisions = _index(data["decision_events"], "decision_id")
    edges = _index(data["graph_edges"], "graph_edge_id")
    by_pair = {(b["fact_occurrence_id"], b["corp_observation_id"]): b
               for b in bridges.values()}
    if len(by_pair) != len(bridges):
        raise ValueError("duplicate fact-observation pair")
    rows_to_sources: dict[int, list[str]] = {}
    sources_to_rows: dict[str, set[int]] = {source_id: set() for source_id in sources}
    physical = data["r5_export"]
    if len(data["r5_row_ledger"]) != len(physical):
        raise ValueError("R5 row ledger count mismatch")
    for row in data["r5_row_ledger"]:
        number = row["export_row_index"]
        if type(number) is not int or number < 0 or number >= len(physical) or number in rows_to_sources:
            raise ValueError("R5 row index duplicate or out of range")
        if physical[number] != [row["head"], row["predicate"], row["tail"]]:
            raise ValueError("R5 physical row mismatch")
        if row["artifact_sha256"] != data["r5_artifact_sha256"]:
            raise ValueError("R5 row artifact digest mismatch")
        if row["split_group_key"] != stable_id("split_group", *physical[number]) or not row[
                "provenance_paths"]:
            raise ValueError("R5 split or provenance missing")
        linked = set()
        for path in row["provenance_paths"]:
            source = sources[path["source_row_id"]]
            observation = observations[path["corp_observation_id"]]
            article = articles[path["article_id"]]
            fact = facts[path["fact_occurrence_id"]]
            ev = evidence[path["evidence_id"]]
            bridge = by_pair[(fact["fact_occurrence_id"], observation["corp_observation_id"])]
            edge = edges[path["graph_edge_id"]]
            if (observation["source_row_id"] != source["source_row_id"] or
                    source["article_id"] != article["article_id"] or
                    observation["article_id"] != article["article_id"] or
                    fact["article_id"] != article["article_id"] or
                    ev["article_id"] != article["article_id"] or
                    bridge["source_row_id"] != source["source_row_id"] or
                    bridge["relevance_status"] != "relevant" or
                    edge["canonical_fact_key"] != path["canonical_fact_key"] or
                    [edge["head"], edge["predicate"], edge["tail"]] != physical[number] or
                    path["fact_decision_id"] not in decisions or
                    path["relevance_decision_id"] not in decisions or
                    bridge["decision_id"] != path["relevance_decision_id"]):
                raise ValueError("R5 path fails source/observation/fact/evidence/decision join")
            linked.add(source["source_row_id"])
            sources_to_rows[source["source_row_id"]].add(number)
        if "source_row_ids" in row and linked != set(row["source_row_ids"]):
            raise ValueError("R5 row source ID union differs from paths")
        rows_to_sources[number] = sorted(linked)
    if set(rows_to_sources) != set(range(len(physical))):
        raise ValueError("R5 physical row without ledger")
    return {"source_to_r5_rows": {k: sorted(v) for k, v in sources_to_rows.items()},
            "r5_row_to_sources": rows_to_sources}


def audit_trace_layers(data: dict) -> dict:
    """Independently conserve call→raw→parse→0..n extraction→fact→bridge."""
    calls = _index(data["model_calls"], "call_id")
    responses = _index(data["model_response_raw"], "raw_response_id")
    parses = _index(data["parse_attempts"], "parse_attempt_id")
    raw = _index(data["raw_extractions"], "raw_triple_id")
    facts = _index(data["fact_occurrences"], "fact_occurrence_id")
    mentions = _index(data["mentions"], "mention_id")
    articles = _index(data["articles"], "article_id")
    observations = _index(data["corp_observations"], "corp_observation_id")
    sources = _index(data["source_rows"], "source_row_id")
    bridges = _index(data["fact_observations"], "fact_observation_id")
    for call in calls.values():
        if call["call_id"] != stable_id("model_call", call["run_id"], call["article_id"],
                                        call["window_sentence_ids"], call["request_sha256"],
                                        call["attempt"]) or call["article_id"] not in articles:
            raise ValueError("model call ID/article invalid")
    for response in responses.values():
        call = calls[response["call_id"]]
        original = base64.b64decode(response["raw_bytes_b64"], validate=True)
        if (response["raw_response_id"] != stable_id(
                "raw_response", call["call_id"], call["attempt"], response["response_sha256"]) or
                response["attempt"] != call["attempt"] or
                len(original) != response["byte_length"] or
                sha256_bytes(original) != response["response_sha256"]):
            raise ValueError("immutable raw response lineage invalid")
    expected_raw: dict[str, tuple[dict, dict]] = {}
    for parse in parses.values():
        response = responses[parse["raw_response_id"]]
        if parse["parse_attempt_id"] != stable_id(
                "parse_attempt", response["raw_response_id"], parse["parser_id"],
                parse["parser_version"], parse["attempt_ordinal"]):
            raise ValueError("parse attempt ID invalid")
        if parse["status"] == "parsed":
            payload = parse["parsed_payload"]
            if sha256_bytes(canonical_bytes(payload)) != parse["parsed_sha256"]:
                raise ValueError("parsed payload SHA invalid")
            for field in ("triples", "edges"):
                for ordinal, item in enumerate(payload.get(field, [])):
                    path = f"$.{field}[{ordinal}]"
                    key = stable_id("raw_triple", parse["parse_attempt_id"], path, ordinal)
                    expected_raw[key] = (parse, item)
    selected_parses = {row["parse_attempt_id"] for row in raw.values()}
    materialized = {key for key, (parse, _) in expected_raw.items()
                    if parse["parse_attempt_id"] in selected_parses}
    if set(raw) != materialized:
        raise ValueError("selected parse-to-raw extraction conservation invalid")
    for raw_id, extraction in raw.items():
        parse, item = expected_raw[raw_id]
        response = responses[parse["raw_response_id"]]
        call = calls[response["call_id"]]
        if (extraction["parse_attempt_id"] != parse["parse_attempt_id"] or
                extraction["raw_response_id"] != response["raw_response_id"] or
                extraction["article_id"] != call["article_id"] or
                extraction["raw_head"] != item.get("head") or
                extraction["raw_predicate"] != item.get("predicate") or
                extraction["raw_tail"] != item.get("tail") or
                extraction["raw_head_type"] != item.get("head_type") or
                extraction["raw_tail_type"] != item.get("tail_type")):
            raise ValueError("raw extraction differs from parsed model fields")
    for fact in facts.values():
        extraction = raw[fact["raw_triple_id"]]
        head = mentions[fact["head_mention_id"]]
        tail = mentions[fact["tail_mention_id"]]
        if (fact["fact_occurrence_id"] != stable_id(
                "fact_occurrence", fact["article_id"], extraction["raw_triple_id"],
                head["mention_id"], tail["mention_id"]) or
                fact["article_id"] != extraction["article_id"] or
                head["article_id"] != fact["article_id"] or
                tail["article_id"] != fact["article_id"]):
            raise ValueError("fact occurrence source chain invalid")
    for bridge in bridges.values():
        fact = facts[bridge["fact_occurrence_id"]]
        obs = observations[bridge["corp_observation_id"]]
        if (bridge["fact_observation_id"] != stable_id(
                "fact_observation", fact["fact_occurrence_id"], obs["corp_observation_id"]) or
                bridge["source_row_id"] != obs["source_row_id"] or
                obs["source_row_id"] not in sources or
                obs["article_id"] != fact["article_id"]):
            raise ValueError("fact-observation bridge source chain invalid")
    return {"model_calls": len(calls), "raw_responses": len(responses),
            "parse_attempts": len(parses), "raw_extractions": len(raw),
            "materialized_parse_attempts": len(selected_parses),
            "unmaterialized_parse_attempts": len(parses) - len(selected_parses),
            "fact_occurrences": len(facts), "fact_observations": len(bridges)}


def validate_prepared(directory: Path) -> dict:
    """Validate the P2 no-model source generation without approving semantics."""
    directory = Path(directory)
    manifest = json.loads((directory / "generation_manifest.json").read_text(encoding="utf-8"))
    validate_generation({**manifest, "fixture_namespace": manifest.get("fixture_namespace")})
    if manifest.get("contract_version") != CONTRACT or manifest.get("code_dirty"):
        raise ValueError("prepare generation is dirty or legacy")
    if manifest.get("call_counts", {}).get("total") != 0 or manifest.get("raw_counts", {}).get("total") != 0:
        raise ValueError("prepare-only generation contains model artifacts")
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_bytes((directory / name).read_bytes()) != digest:
            raise ValueError(f"prepared artifact SHA changed: {name}")
    sources = read_jsonl(directory / "source_rows.jsonl")
    observations = read_jsonl(directory / "corp_observations.jsonl")
    qualifications = read_jsonl(directory / "article_qualifications.jsonl")
    events = read_jsonl(directory / "article_qualification_events.jsonl")
    articles = read_jsonl(directory / "articles.jsonl")
    sentences = read_jsonl(directory / "sentences.jsonl")
    bodies = _index(read_jsonl(directory / "source_bodies.jsonl"), "source_row_id")
    source_by_id = _index(sources, "source_row_id")
    observation_by_id = _index(observations, "corp_observation_id")
    qualification_by_source = _index(qualifications, "source_row_id")
    article_by_id = _index(articles, "article_id")
    if not (len(sources) == len(observations) == len(qualifications) == len(bodies)):
        raise ValueError("P2 source/observation/qualification conservation failed")
    if len(events) != len(sources):
        raise ValueError("P2 qualification decision conservation failed")
    event_by_id = _index(events, "decision_id")
    meta = ("run_id", "contract_version", "input_sha256", "code_commit", "kb_versions",
            "fixture_only", "fixture_namespace")
    for table in (sources, observations, qualifications, articles, sentences):
        for record in table:
            if any(record.get(key) != manifest.get(key) for key in meta):
                raise ValueError("P2 mixed-generation source asset")
    for sequence, event in enumerate(events, 1):
        if (event["run_id"] != manifest["run_id"] or
                event["contract_version"] != manifest["contract_version"] or
                event["ledger_seq"] != sequence or event["target_seq"] != 1 or
                event["supersedes"] is not None or
                event["source_event_key"] != source_event_key(event) or
                event["request_fingerprint"] != request_fingerprint(event) or
                event["decision_id"] != decision_id(event)):
            raise ValueError("P2 qualification event identity/order invalid")
    if {q["status"] for q in qualifications} - {"extractable", "duplicate", "skipped", "review_input"}:
        raise ValueError("P2 qualification outside four states")
    for source_id, source in source_by_id.items():
        obs = observation_by_id[source["corp_observation_id"]]
        qual = qualification_by_source[source_id]
        if (source_id != stable_id("source_row", source["namespace"],
                                   source["source_input_sha256"], source["row_number"]) or
                obs["corp_observation_id"] != stable_id("corp_observation", source_id,
                                                         obs["observation_corp_id"]) or
                obs["source_row_id"] != source_id or
                obs["article_id"] != source["article_id"] or
                qual["article_id"] != source["article_id"] or
                qual["decision_id"] not in event_by_id or
                event_by_id[qual["decision_id"]]["target_id"] != source_id or
                event_by_id[qual["decision_id"]]["after"]["status"] != qual["status"] or
                sha256_bytes(bodies[source_id]["body"].encode("utf-8")) != source["body_sha256"]):
            raise ValueError("P2 source/observation/qualification/body mismatch")
        if source["article_id"] is not None and source["article_id"] not in article_by_id:
            raise ValueError("P2 article foreign key missing")
        if source["article_id"] is not None and source["article_id"] != stable_id(
                "article", source["namespace"], source["body_sha256"]):
            raise ValueError("P2 article ID differs from source body")
    for sentence in sentences:
        article = article_by_id[sentence["article_id"]]
        body = bodies[article["primary_source_row_id"]]["body"]
        if (body[sentence["start"]:sentence["end"]] != sentence["text"] or
                sentence["sentence_id"] != stable_id(
                    "sentence", sentence["article_id"], sentence["boundary_version"],
                    sentence["start"], sentence["end"])):
            raise ValueError("P2 sentence span does not round-trip")
    return {"run_id": manifest["run_id"], "source_rows": len(sources),
            "corp_observations": len(observations), "articles": len(articles),
            "sentences": len(sentences), "qualification_counts": manifest["article_counts"]}


def check_fixture_p3(data: dict) -> dict:
    """Run the P3 fact gate on each synthetic occurrence at the P1 cutoff."""
    from fact_resolution import assert_exportable, resolve_fact
    from kb_loader import load_predicate_kb

    old = json.loads((ROOT / "contracts" / "fixtures" / "trace_minimal.json").read_text(encoding="utf-8"))
    template = old["fixture_predicate_kb"][0]
    facts = data["fact_occurrences"]
    raw = _index(data["raw_extractions"], "raw_triple_id")
    mentions = _index(data["mentions"], "mention_id")
    evidence = _index(data["evidence"], "evidence_id")
    articles = _index(data["articles"], "article_id")
    entries = []
    for index, source in enumerate(data["fixture_predicate_kb"]):
        fact = next(f for f in facts if f["predicate_id"] == source["predicate_id"])
        extraction = raw[fact["raw_triple_id"]]
        head = mentions[fact["head_mention_id"]]
        tail = mentions[fact["tail_mention_id"]]
        entries.append({**template, "predicate_id": source["predicate_id"],
                        "canonical_name": source["canonical_name"],
                        "definition": "synthetic v1.2 predicate",
                        "upper_class": "合作协同" if index == 0 else "成效产出",
                        "allowed_head_types": [head["parsed_type"]],
                        "allowed_tail_types": [tail["parsed_type"]],
                        "positive_examples": [extraction["raw_predicate"]],
                        "negative_examples": ["synthetic counterexample"],
                        "allowed_expressions": [extraction["raw_predicate"]],
                        "exclusion_context": [],
                        "allowed_numeric_roles": source["allowed_numeric_roles"],
                        "review_status": "fixture_approved",
                        "decision_id": source["decision_id"], "version": source["version"]})
    kb = load_predicate_kb({"version": "fixture-v1.2", "fixture_only": True,
                            "predicates": entries}, allow_fixture=True)
    manifest = {key: data[key] for key in ("run_id", "as_of_run_id", "contract_version",
                                          "input_sha256", "code_commit", "kb_versions",
                                          "fixture_only", "fixture_namespace",
                                          "decision_cutoff_seq")}
    statuses = {}
    for fact in facts:
        result = resolve_fact(fact, raw_extraction=raw[fact["raw_triple_id"]],
                              head=mentions[fact["head_mention_id"]],
                              tail=mentions[fact["tail_mention_id"]],
                              evidence=evidence[fact["evidence_ids"][0]],
                              body=articles[fact["article_id"]]["body"],
                              head_identity=None, tail_identity=None, kb=kb,
                              decision_events=data["decision_events"], manifest=manifest)
        statuses[fact["fact_occurrence_id"]] = result["status"]
        if result["status"] == "accepted":
            assert_exportable(result, kb, allow_fixture=True)
    if sorted(statuses.values()) != ["accepted", "accepted", "review", "review"]:
        raise ValueError("P3 and P1 fixture fact statuses disagree")
    return {"accepted": 2, "review": 2, "status_by_occurrence": statuses}


def _read_original_r5_loader(loader_path: Path, adapter_dir: Path) -> dict:
    """Read the emitted JSON arrays with the untouched R5 loader functions."""
    loader_path = Path(loader_path).resolve()
    if not loader_path.is_file():
        raise FileNotFoundError(loader_path)
    spec = importlib.util.spec_from_file_location("i1_original_r5_load_v7", loader_path)
    if spec is None or spec.loader is None:
        raise ValueError("R5 loader could not be imported")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entities = module.load_entities(adapter_dir / "entities_v3.json")
    edges = module.load_edges(adapter_dir / "edges_v3.json")
    if not module.is_synthetic_payload(entities) or not module.is_synthetic_payload(edges):
        raise ValueError("synthetic R5 payload lost its rejection marker")
    return {"loader_source_sha256": sha256_bytes(loader_path.read_bytes()),
            "entities_read": len(entities), "edges_read": len(edges),
            "formal_synthetic_gate": "reject_expected"}


def run_fixture(trace_path: Path, output_root: Path,
                *, original_r5_loader: Path | None = None) -> dict:
    """Exercise P1/P4/P5 no-model synthetic graph and compare independent outputs."""
    output_root = _project_output(output_root)
    if not any("synthetic" in part.lower() or "fixture" in part.lower()
               for part in output_root.parts):
        raise ValueError("synthetic output must be isolated by path")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError("v1.2 synthetic generation already exists")
    counts = load_and_validate(trace_path)
    data = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    inverse = inverse_provenance(data)
    layered = audit_trace_layers(data)
    p3_result = check_fixture_p3(data)
    try:
        from build_global_graph import build_graph_v1_2
        from export_kge import export_v1_2
        from r5_adapter import write_export_v1_2
    except ImportError as exc:
        raise RuntimeError("P4/P5 v1.2 branches must be integrated before G1") from exc
    graph_dir = output_root / "graph"
    r5_dir = output_root / "p4_r5"
    adapter_dir = output_root / "p5_r5"
    graph = build_graph_v1_2(trace_path, graph_dir, fixture_only=True)
    p4 = export_v1_2(graph_dir, r5_dir, fixture_only=True)
    p5 = write_export_v1_2(data, adapter_dir, fixture_only=True)
    expected = (Path(trace_path).parent / "r5_v1_2.json").read_bytes()
    if ((r5_dir / "r5_export.json").read_bytes() != expected or
            (adapter_dir / "r5_v1_2.json").read_bytes() != expected):
        raise ValueError("P1/P4/P5 R5 physical JSON differs")
    report = {"fixture_counts": counts, "layered_lineage": layered,
              "p3_fact_gate": p3_result,
              "inverse": inverse,
              "graph_edges": graph["global_edges"], "p4_r5_rows": p4["r5_rows"],
              "p5_r5_rows": p5["counts"]["r5_rows"],
              "r5_artifact_sha256": sha256_bytes(expected)}
    if original_r5_loader is not None:
        report["original_r5_loader"] = _read_original_r5_loader(
            original_r5_loader, adapter_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "i1_g1_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
